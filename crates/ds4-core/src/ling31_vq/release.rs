//! `release.json` selects independent GGUF parts (not numbered splits) by
//! feature before anything maps them: trunk always, `mtp` (Ling-3.3:
//! `drafter`) only on request, so MTP-off serving maps no layer-72 bytes.
//! Ling-3.3 also names a 12-bit alternate for each 13-bit expert part. Native
//! maps the returned page-aligned shard plan; offsets stay file-backed.

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{
    all12, book_layer, draft_role, embedding_part, fail, fp8_finite, has_vision, identity,
    part_recipe_ok, q4_scales_finite, q8_scale_finite, Result, ALIGN, DRAFTERS_33, FORMAT_VERSION,
    FP8, PROFILE_ENV, Q4_BYTES, Q4_K, Q8_0, Q8_BYTES, RECIPE_33, VARIANT, VARIANT_32, VARIANT_33,
};
use crate::gguf::{GgufError, GgufFile};
use crate::mapped::page_size;
use crate::tensors::{ShardPlan, TensorError, TensorInventory};

const MAX_METADATA: u64 = 64 * 1024 * 1024;
const RELEASE: &str = "release.json";
const FILES: &str = "files.json";
/// The directory of Ling-3.3's 12-bit alternates.
const ALTERNATES: &str = "alt-r12";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Trunk,
    /// The draft parts: Ling-3.1/3.2's MTP block, Ling-3.3's DSpark drafter.
    Mtp,
    Embedding,
    /// The CLIP mmproj: listed and hashed with the release, opened by the
    /// vision reader, never part of the language inventory.
    Vision,
}

/// The expert parts a Ling-3.3 session maps (`DS4_LING33_PROFILE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Profile {
    Default,
    All12,
}

fn profile() -> Result<Profile> {
    match std::env::var(PROFILE_ENV).as_deref() {
        Err(_) | Ok("") | Ok("default") => Ok(Profile::Default),
        Ok("all12") => Ok(Profile::All12),
        Ok(_) => Err(fail("DS4_LING33_PROFILE is default or all12")),
    }
}

/// `release.json` features. MTP adds the draft parts to the trunk;
/// Vision names the CLIP part alone (`vision_part`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Feature {
    Trunk,
    Mtp,
    Vision,
}

fn json_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(GgufError::Io)?
        .take(MAX_METADATA + 1)
        .read_to_end(&mut bytes)
        .map_err(GgufError::Io)?;
    if bytes.len() as u64 > MAX_METADATA {
        return Err(fail("oversized release metadata"));
    }
    Ok(bytes)
}

fn json(bytes: &[u8]) -> Result<Value> {
    serde_json::from_slice(bytes).map_err(|_| fail("invalid release JSON"))
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or(fail("missing release string"))
}

fn number(value: &Value, key: &str) -> Result<u64> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or(fail("missing release integer"))
}

fn array<'a>(value: &'a Value, key: &str) -> Result<&'a [Value]> {
    value
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or(fail("missing release array"))
}

fn filename(name: &str) -> Result<()> {
    let mut parts = Path::new(name).components();
    if name.contains(['/', '\\'])
        || !matches!(parts.next(), Some(Component::Normal(_)))
        || parts.next().is_some()
    {
        return Err(fail("release path must be one filename"));
    }
    Ok(())
}

fn check_hash(bytes: &[u8], expected: &str) -> Result<()> {
    check_digest(&Sha256::digest(bytes), expected)
}

fn check_digest(digest: &[u8], expected: &str) -> Result<()> {
    if expected.len() != 64 || !expected.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(fail("invalid release SHA256"));
    }
    for (i, byte) in digest.iter().enumerate() {
        if u8::from_str_radix(&expected[2 * i..2 * i + 2], 16).ok() != Some(*byte) {
            return Err(fail("release SHA256 mismatch"));
        }
    }
    Ok(())
}

fn check_file(bytes: &[u8], entry: &Value) -> Result<()> {
    if number(entry, "bytes")? != bytes.len() as u64 {
        return Err(fail("release file size mismatch"));
    }
    check_hash(bytes, text(entry, "sha256")?)
}

// files.json also lists documentation below subdirectories (licenses/,
// source/); those stay relative, while parts and assets are flat names.
fn relative(name: &str) -> Result<()> {
    if name.contains('\\')
        || name.is_empty()
        || !Path::new(name)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err(fail("release path must be relative"));
    }
    Ok(())
}

fn file_index(root: &Path) -> Result<HashMap<String, Value>> {
    let files = json(&json_bytes(&root.join(FILES))?)?;
    let mut index = HashMap::new();
    for entry in array(&files, "files")? {
        let name = text(entry, "path")?;
        relative(name)?;
        if index.insert(name.to_owned(), entry.clone()).is_some() {
            return Err(fail("duplicate release file"));
        }
    }
    Ok(index)
}

pub(super) fn is_release(root: &Path) -> bool {
    let Ok(bytes) = json_bytes(&root.join(RELEASE)) else {
        return false;
    };
    json(&bytes).is_ok_and(|v| {
        let format = v.get("format").and_then(Value::as_str).map(str::as_bytes);
        matches!(format, Some(VARIANT) | Some(VARIANT_32) | Some(VARIANT_33))
    })
}

pub(super) fn asset(root: &Path, name: &str) -> Result<Vec<u8>> {
    filename(name)?;
    let index = file_index(root)?;
    let entry = index.get(name).ok_or(fail("missing release asset"))?;
    let bytes = json_bytes(&root.join(name))?;
    check_file(&bytes, entry)?;
    Ok(bytes)
}

struct Part {
    name: String,
    role: Role,
    entry: Value,
    recipe: String,
    source: String,
    /// Replaces a 13-bit part in the all12 profile.
    alternate: bool,
}

/// `expert_profiles.all12.replace`: each 13-bit part and its 12-bit alternate.
fn alternates(release: &Value) -> Result<HashMap<String, String>> {
    let replace = release
        .pointer("/expert_profiles/all12/replace")
        .and_then(Value::as_object)
        .ok_or(fail("missing expert profile"))?;
    let mut out = HashMap::new();
    for (part, alternate) in replace {
        filename(part)?;
        if alternate.as_str() != Some(&format!("{ALTERNATES}/{part}")) {
            return Err(fail("alternate part path"));
        }
        out.insert(part.clone(), format!("{ALTERNATES}/{part}"));
    }
    Ok(out)
}

/// The verified release entrypoint and the parts the feature selects, in
/// manifest order (trunk first, as published).
fn parts(root: &Path, feature: Feature, profile: Profile) -> Result<Vec<Part>> {
    let index = file_index(root)?;
    let bytes = json_bytes(&root.join(RELEASE))?;
    check_file(
        &bytes,
        index.get(RELEASE).ok_or(fail("unlisted release.json"))?,
    )?;
    let release = json(&bytes)?;
    let recipe = text(&release, "recipe_id")?.as_bytes();
    if Some(text(&release, "format")?.as_bytes()) != identity(recipe).map(|(_, format, _)| format)
        || number(&release, "format_version")? != u64::from(FORMAT_VERSION)
        || !part_recipe_ok(
            text(&release, "recipe_id")?.as_bytes(),
            text(&release, "recipe_id")?.as_bytes(),
        )
        || Some(text(&release, "source_revision")?)
            != super::source_revision(text(&release, "recipe_id")?.as_bytes())
        || text(&release, "entrypoint")? != RELEASE
    {
        return Err(fail("release format/recipe/source revision"));
    }
    let source = text(&release, "source_revision")?;
    let (swaps, drafter) = if recipe == RECIPE_33 {
        let revision = text(&release, "drafter_revision")?;
        if !DRAFTERS_33.contains(&revision) {
            return Err(fail("drafter revision"));
        }
        (alternates(&release)?, revision)
    } else {
        (HashMap::new(), source)
    };
    let mut names = HashSet::new();
    let mut selected = Vec::new();
    let (mut trunk, mut mtp) = (false, false);
    for entry in array(&release, "parts")? {
        let name = text(entry, "path")?;
        let replaces = entry.get("replaces").and_then(Value::as_str);
        match replaces {
            Some(part) if swaps.get(part).is_some_and(|a| a == name) => {}
            Some(_) => return Err(fail("undeclared alternate part")),
            None => filename(name)?,
        }
        let role = match text(entry, "role")? {
            "trunk" => Role::Trunk,
            role if role == draft_role(recipe) => Role::Mtp,
            "embedding" if embedding_part(recipe) => Role::Embedding,
            "vision" if has_vision(recipe) => Role::Vision,
            _ => return Err(fail("unknown part role")),
        };
        let listed = index
            .get(name)
            .ok_or(fail("part missing from files.json"))?;
        if !name.ends_with(".gguf")
            || !names.insert(name.to_owned())
            || entry.get("required").and_then(Value::as_bool)
                != Some(!matches!(role, Role::Mtp | Role::Vision) && replaces.is_none())
            || listed.get("sha256") != entry.get("sha256")
            || listed.get("bytes") != entry.get("bytes")
        {
            return Err(fail("part identity/role"));
        }
        trunk |= role == Role::Trunk;
        mtp |= role == Role::Mtp;
        // Vision selects the CLIP part alone; the language features never map it.
        let wanted = match role {
            Role::Vision => feature == Feature::Vision,
            Role::Mtp => feature == Feature::Mtp,
            Role::Trunk | Role::Embedding => feature != Feature::Vision,
        };
        // One expert part per layer: the 13-bit fit or its alternate.
        let served = match profile {
            Profile::Default => replaces.is_none(),
            Profile::All12 => !swaps.contains_key(name),
        };
        if wanted && served {
            selected.push(Part {
                name: name.to_owned(),
                role,
                entry: entry.clone(),
                recipe: text(&release, "recipe_id")?.to_owned(),
                source: if role == Role::Mtp { drafter } else { source }.to_owned(),
                alternate: replaces.is_some(),
            });
        }
    }
    if !trunk || (feature == Feature::Mtp && !mtp) {
        return Err(fail("missing release feature parts"));
    }
    if feature == Feature::Vision {
        return if selected.len() == 1 {
            Ok(selected)
        } else {
            Err(fail("need exactly one vision part"))
        };
    }
    // Every GGUF on disk is a declared part; an unlisted one is not this model.
    for item in std::fs::read_dir(root).map_err(GgufError::Io)? {
        let name = item.map_err(GgufError::Io)?.file_name();
        let name = name
            .into_string()
            .map_err(|_| fail("non-UTF8 release path"))?;
        if name.ends_with(".gguf") && !names.contains(&name) {
            return Err(fail("unexpected GGUF part"));
        }
    }
    if embedding_part(recipe) {
        if selected
            .iter()
            .filter(|p| p.role == Role::Embedding)
            .count()
            != 1
        {
            return Err(fail("need exactly one embedding part"));
        }
        // Keep the host-only table last, so it has no GPU pointer record.
        selected.sort_by_key(|p| p.role == Role::Embedding);
    }
    Ok(selected)
}

/// The release's CLIP part with its listed size and SHA-256 checked, or None
/// for a release without one. The vision reader validates its tensors.
pub(super) fn vision_part(root: &Path) -> Result<Option<PathBuf>> {
    let bytes = json_bytes(&root.join(RELEASE))?;
    if !has_vision(text(&json(&bytes)?, "recipe_id")?.as_bytes()) {
        return Ok(None);
    }
    let part = parts(root, Feature::Vision, profile()?)?.remove(0);
    let path = root.join(&part.name);
    let file = crate::mapped::MappedFile::open_ro(&path).map_err(GgufError::Io)?;
    if number(&part.entry, "bytes")? != file.as_slice().len() as u64 {
        return Err(fail("release file size mismatch"));
    }
    let digest = part_digest(&path, file.as_slice(), Scan::new(&[], &[], &[]))?;
    check_digest(&digest, text(&part.entry, "sha256")?)?;
    drop(file);
    drop_cache(&path);
    Ok(Some(path))
}

pub(super) fn first_part(root: &Path) -> Result<PathBuf> {
    Ok(root.join(&parts(root, Feature::Trunk, profile()?)?[0].name))
}

pub(super) fn part_count(root: &Path, feature: Feature) -> Result<u32> {
    Ok(parts(root, feature, profile()?)?.len() as u32)
}

/// Device-resident bytes of the selected parts, excluding the SSD
/// embedding. Hashes are checked when the release opens, not here.
pub(super) fn part_bytes(root: &Path, feature: Feature) -> Result<u64> {
    parts(root, feature, profile()?)?
        .iter()
        .filter(|p| p.role != Role::Embedding)
        .try_fold(0u64, |total, part| {
            let len = std::fs::metadata(root.join(&part.name))
                .map_err(GgufError::Io)?
                .len();
            Ok(total.saturating_add(len))
        })
}

const MAX_VERIFIERS: usize = 16;
/// File mtimes are coarse (one jiffy); only entries this old are cached, so
/// any later rewrite is guaranteed a different mtime.
const SETTLED: Duration = Duration::from_secs(2);

type Stamp = Vec<(OsString, u64, SystemTime)>;

/// Inventories already verified in this process, keyed by directory,
/// feature, profile and the size/mtime of every entry. Each load path
/// (validation, binding, serving identity) reopens the directory; one check
/// is enough.
struct Verified {
    root: PathBuf,
    feature: Feature,
    profile: Profile,
    stamp: Stamp,
    inventory: TensorInventory,
}

static VERIFIED: Mutex<Vec<Verified>> = Mutex::new(Vec::new());

fn settled(stamp: &Stamp) -> bool {
    let Some(limit) = SystemTime::now().checked_sub(SETTLED) else {
        return false;
    };
    stamp.iter().all(|(_, _, modified)| *modified <= limit)
}

fn stamp(root: &Path) -> Result<Stamp> {
    let mut entries = Vec::new();
    let alternates = std::fs::read_dir(root.join(ALTERNATES))
        .into_iter()
        .flatten();
    for entry in std::fs::read_dir(root)
        .map_err(GgufError::Io)?
        .chain(alternates)
    {
        let entry = entry.map_err(GgufError::Io)?;
        let meta = entry.metadata().map_err(GgufError::Io)?;
        entries.push((
            entry.file_name(),
            meta.len(),
            meta.modified().map_err(GgufError::Io)?,
        ));
    }
    entries.sort();
    Ok(entries)
}

pub(super) fn open_dir(root: &Path, feature: Feature) -> Result<TensorInventory> {
    let key = root.canonicalize().map_err(GgufError::Io)?;
    let (before, profile) = (stamp(root)?, profile()?);
    let known = VERIFIED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|v| {
            v.root == key && v.feature == feature && v.profile == profile && v.stamp == before
        })
        .map(|v| v.inventory.clone());
    if let Some(inventory) = known {
        return Ok(inventory);
    }
    let inventory = verify_dir(root, feature, profile)?;
    // A part rewritten during verification must not be cached as verified.
    if settled(&before) && stamp(root)? == before {
        VERIFIED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Verified {
                root: key,
                feature,
                profile,
                stamp: before,
                inventory: inventory.clone(),
            });
    }
    Ok(inventory)
}

/// recipe.json, the part's release entry and its codebooks give each expert
/// layer the same number of codewords.
fn check_allocation(recipe: &Value, part: &Part, inv: &TensorInventory) -> Result<()> {
    let mixed = part.recipe.as_bytes() == RECIPE_33;
    let owner = match part.role {
        Role::Mtp if mixed => &recipe["drafter"],
        _ => recipe,
    };
    if text(recipe, "recipe_id")? != part.recipe || text(owner, "source_revision")? != part.source {
        return Err(fail("recipe identity mismatch"));
    }
    let allocation = owner
        .get("layer_k")
        .and_then(Value::as_object)
        .ok_or(fail("missing precision allocation"))?;
    let words = |layer: u32| allocation.get(&layer.to_string()).and_then(Value::as_u64);
    if all12(part.recipe.as_bytes())
        && (allocation.len() != 69 || (4..73).any(|i| words(i) != Some(4096)))
    {
        return Err(fail("invalid all-12-bit precision allocation"));
    }
    for tensor in inv.tensors.iter().filter(|t| t.typ == super::CODEBOOK) {
        let layer = book_layer(&tensor.name).ok_or(fail("codebook name"))?;
        let stored = tensor.dim[1];
        // An alternate stands in for a layer the recipe fits with 13 bits.
        let expected = if part.alternate { 4096 } else { stored };
        let listed = !mixed
            || (number(&part.entry, "layer")? == u64::from(layer)
                && 1u64.checked_shl(number(&part.entry, "index_bits")? as u32) == Some(stored));
        if stored != expected || !listed || (!part.alternate && words(layer) != Some(stored)) {
            return Err(fail("stored codebook differs from selected allocation"));
        }
    }
    Ok(())
}

/// Hash and parse one part with part-relative offsets.
fn verify_part(root: &Path, part: &Part) -> Result<(PathBuf, u64, TensorInventory)> {
    let path = root.join(&part.name);
    let g = GgufFile::open(&path)?;
    random_access(g.as_bytes());
    let role: &[u8] = match part.role {
        Role::Trunk => b"trunk",
        Role::Mtp => draft_role(part.recipe.as_bytes()).as_bytes(),
        Role::Embedding => b"embedding",
        Role::Vision => return Err(fail("vision part in the language inventory")),
    };
    if g.get_string("ling_vq.part_role") != Some(role)
        || g.get_string("ling_vq.source_revision") != Some(part.source.as_bytes())
        || !part_recipe_ok(
            part.recipe.as_bytes(),
            g.get_string("ling_vq.recipe_id").unwrap_or_default(),
        )
    {
        return Err(fail("part role/source revision/recipe mismatch"));
    }
    let inv = super::streamed(|| TensorInventory::from_file(&path, &g))?;
    if embedding_part(part.recipe.as_bytes()) {
        let embedding = inv.tensors.len() == 1 && inv.tensors[0].name == super::EMBEDDING;
        if (part.role == Role::Embedding) != embedding
            || inv.tensors.iter().any(|t| t.name == super::EMBEDDING) != embedding
        {
            return Err(fail("embedding tensor outside its part"));
        }
        check_allocation(&json(&asset(root, "recipe.json")?)?, part, &inv)?;
    }
    if inv.shards.len() != 1 || inv.alignment != ALIGN {
        return Err(fail("part is not one aligned GGUF"));
    }
    if number(&part.entry, "bytes")? != g.as_bytes().len() as u64 {
        return Err(fail("release file size mismatch"));
    }
    let spans = |typ| -> Vec<(u64, u64)> {
        inv.tensors
            .iter()
            .filter(|t| t.typ == typ)
            .map(|t| (t.abs_offset, t.bytes))
            .collect()
    };
    let (q4, q8, fp8) = (spans(Q4_K), spans(Q8_0), spans(FP8));
    let digest = part_digest(&path, g.as_bytes(), Scan::new(&q4, &q8, &fp8))?;
    check_digest(&digest, text(&part.entry, "sha256")?)?;
    let size = g.as_bytes().len() as u64;
    drop(g);
    drop_cache(&path);
    Ok((path, size, inv))
}

/// Parts hash through O_DIRECT reads: streaming ~110 GiB through the page
/// cache fragments the free memory the native 2 MiB device pages come from
/// (GB10 UMA). The mapped bytes are the fallback.
/// The same pass runs the whole-tensor content checks of `scan`.
fn part_digest(path: &Path, mapped: &[u8], mut scan: Scan) -> Result<Vec<u8>> {
    #[cfg(target_os = "linux")]
    if let Some(digest) = direct_digest(path, &mut scan)? {
        return Ok(digest);
    }
    scan.feed(0, mapped)?;
    Ok(Sha256::digest(mapped).to_vec())
}

/// Content checks run as a part streams by (spans in part offsets): every
/// Q4_K and Q8_0 block's f16 scales and every FP8 byte. A block's scale
/// bytes may straddle two chunks; the previous chunk's last three bytes carry.
struct Scan<'a> {
    q4: &'a [(u64, u64)],
    q8: &'a [(u64, u64)],
    fp8: &'a [(u64, u64)],
    tail: [u8; 3],
}

impl<'a> Scan<'a> {
    fn new(q4: &'a [(u64, u64)], q8: &'a [(u64, u64)], fp8: &'a [(u64, u64)]) -> Self {
        Self {
            q4,
            q8,
            fp8,
            tail: [0; 3],
        }
    }

    fn feed(&mut self, pos: u64, chunk: &[u8]) -> Result<()> {
        let end = pos + chunk.len() as u64;
        for &(start, bytes) in self.fp8 {
            let (from, to) = (start.max(pos), (start + bytes).min(end));
            if from < to && !fp8_finite(&chunk[(from - pos) as usize..(to - pos) as usize]) {
                return Err(fail("nonfinite FP8 weight"));
            }
        }
        // Blocks starting in the previous chunk's last three bytes waited.
        let from = pos.saturating_sub(3);
        let tail = self.tail;
        let byte = |at: u64| {
            if at >= pos {
                chunk[(at - pos) as usize]
            } else {
                tail[(3 - (pos - at)) as usize]
            }
        };
        for &(start, bytes) in self.q4 {
            let stop = start + bytes;
            if stop <= from || start >= end {
                continue;
            }
            let mut at = start + from.saturating_sub(start).div_ceil(Q4_BYTES) * Q4_BYTES;
            while at < stop && at + 4 <= end {
                if !q4_scales_finite(&[byte(at), byte(at + 1), byte(at + 2), byte(at + 3)]) {
                    return Err(fail("nonfinite Q4_K scale"));
                }
                at += Q4_BYTES;
            }
        }
        for &(start, bytes) in self.q8 {
            let stop = start + bytes;
            if stop <= from || start >= end {
                continue;
            }
            let mut at = start + from.saturating_sub(start).div_ceil(Q8_BYTES) * Q8_BYTES;
            while at < stop && at + 2 <= end {
                if !q8_scale_finite(&[byte(at), byte(at + 1)]) {
                    return Err(fail("nonfinite Q8_0 scale"));
                }
                at += Q8_BYTES;
            }
        }
        // The last three bytes of tail ++ chunk.
        let take = chunk.len().min(3);
        self.tail.copy_within(take.., 0);
        self.tail[3 - take..].copy_from_slice(&chunk[chunk.len() - take..]);
        Ok(())
    }
}

/// A page-aligned O_DIRECT buffer that returns its pages on drop. A freed
/// 16 MiB Vec raises glibc's mmap threshold, so later ones stay in the
/// verifier threads' arenas: ~0.5 GiB of a loaded server's RSS.
#[cfg(target_os = "linux")]
struct DirectBuf(*mut u8, usize);

#[cfg(target_os = "linux")]
impl DirectBuf {
    fn new(len: usize) -> Option<Self> {
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        (p != libc::MAP_FAILED).then_some(Self(p.cast(), len))
    }

    fn slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.0, self.1) }
    }
}

#[cfg(target_os = "linux")]
impl Drop for DirectBuf {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.0.cast(), self.1) };
    }
}

#[cfg(target_os = "linux")]
fn direct_digest(path: &Path, scan: &mut Scan) -> Result<Option<Vec<u8>>> {
    use std::os::unix::fs::OpenOptionsExt;
    const DIRECT_CHUNK: usize = 16 << 20;
    let Ok(mut file) = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
    else {
        return Ok(None);
    };
    let Some(mut raw) = DirectBuf::new(DIRECT_CHUNK) else {
        return Ok(None);
    };
    let buf = raw.slice();
    let mut hasher = Sha256::new();
    let mut pos = 0u64;
    loop {
        match file.read(buf) {
            Ok(0) => return Ok(Some(hasher.finalize().to_vec())),
            Ok(n) => {
                hasher.update(&buf[..n]);
                scan.feed(pos, &buf[..n])?;
                pos += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Ok(None),
        }
    }
}

/// Validation reads headers, gains, books and padding through the map;
/// readahead around each would cache ~200 MiB per part.
#[cfg(target_os = "linux")]
fn random_access(bytes: &[u8]) {
    unsafe {
        libc::madvise(
            bytes.as_ptr() as *mut libc::c_void,
            bytes.len(),
            libc::MADV_RANDOM,
        )
    };
}

#[cfg(not(target_os = "linux"))]
fn random_access(_: &[u8]) {}

/// Validation still faults headers, books and scales through the map;
/// return those pages once a part is verified.
#[cfg(target_os = "linux")]
fn drop_cache(path: &Path) {
    use std::os::fd::AsRawFd;
    if let Ok(file) = File::open(path) {
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
}

#[cfg(not(target_os = "linux"))]
fn drop_cache(_: &Path) {}

fn verify_dir(root: &Path, feature: Feature, profile: Profile) -> Result<TensorInventory> {
    let parts = parts(root, feature, profile)?;
    let page = page_size();
    let mut result = TensorInventory {
        shards: Vec::new(),
        tensors: Vec::new(),
        data_pos: 0,
        alignment: ALIGN,
        page,
    };
    // Parts hash independently (~110 GiB); workers pull parts in release
    // order and assembly below stays sequential, so offsets and the first
    // reported error match a serial pass.
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(MAX_VERIFIERS)
        .min(parts.len());
    let mut verified: Vec<Option<Result<(PathBuf, u64, TensorInventory)>>> =
        parts.iter().map(|_| None).collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(part) = parts.get(i) else {
                            return done;
                        };
                        done.push((i, verify_part(root, part)));
                    }
                })
            })
            .collect();
        for handle in handles {
            for (i, part) in handle.join().expect("Ling VQ part verifier panicked") {
                verified[i] = Some(part);
            }
        }
    });
    let mut names = HashSet::new();
    let mut base = 0u64;
    for part in verified {
        let (path, size, mut inv) = part.expect("every part is verified")?;
        let shard = result.shards.len() as u32;
        if shard == 0 {
            result.data_pos = inv.data_pos;
        }
        for tensor in &mut inv.tensors {
            if !names.insert(tensor.name.clone()) {
                return Err(fail("duplicate tensor across parts"));
            }
            tensor.shard = shard;
            tensor.abs_offset = tensor
                .abs_offset
                .checked_add(base)
                .ok_or(TensorError::Overflow)?;
        }
        result.shards.push(ShardPlan { path, size, base });
        result.tensors.extend(inv.tensors);
        let span = size.checked_add(page - 1).ok_or(TensorError::Overflow)? / page * page;
        base = base.checked_add(span).ok_or(TensorError::Overflow)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The JSON half of a small Ling-3.3 release: a 12-bit layer, a 13-bit
    /// layer with its alternate, a drafter layer, the embedding and vision.
    struct Release(PathBuf);

    impl Release {
        fn new(name: &str, edit: impl FnOnce(&mut Value)) -> Self {
            let part = |path: &str, role: &str, required: bool| {
                json!({"path": path, "role": role, "required": required,
                    "bytes": 1, "sha256": "0".repeat(64)})
            };
            let mut alternate = part("alt-r12/b.gguf", "trunk", false);
            alternate["replaces"] = json!("b.gguf");
            let mut release = json!({
                "format": "ling33-vq8", "format_version": 1, "entrypoint": RELEASE,
                "recipe_id": std::str::from_utf8(RECIPE_33).unwrap(),
                "source_revision": super::super::SOURCE_33,
                "drafter_revision": DRAFTERS_33[0],
                "expert_profiles": {"all12": {"replace": {"b.gguf": "alt-r12/b.gguf"}}},
                "parts": [
                    part("a.gguf", "trunk", true),
                    part("b.gguf", "trunk", true),
                    alternate,
                    part("e.gguf", "embedding", true),
                    part("d.gguf", "drafter", false),
                    part("v.gguf", "vision", false),
                ],
            });
            edit(&mut release);
            let root = std::env::temp_dir().join(format!("ds4-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            let bytes = release.to_string();
            let digest = Sha256::digest(bytes.as_bytes());
            let digest: String = digest.iter().map(|b| format!("{b:02x}")).collect();
            let mut files = release["parts"].as_array().unwrap().clone();
            files.push(json!({"path": RELEASE, "bytes": bytes.len(), "sha256": digest}));
            std::fs::write(root.join(RELEASE), &bytes).unwrap();
            std::fs::write(root.join(FILES), json!({"files": files}).to_string()).unwrap();
            Self(root)
        }

        fn names(&self, feature: Feature, profile: Profile) -> Result<Vec<String>> {
            Ok(parts(&self.0, feature, profile)?
                .into_iter()
                .map(|p| p.name)
                .collect())
        }
    }

    impl Drop for Release {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    // The profile swaps a 13-bit part for its alternate, the draft feature
    // adds the drafter, and the host-read embedding stays last.
    #[test]
    fn ling33_features_and_profiles() {
        let release = Release::new("ling33-parts", |_| {});
        assert!(is_release(&release.0));
        for (feature, profile, want) in [
            (
                Feature::Trunk,
                Profile::Default,
                &["a.gguf", "b.gguf", "e.gguf"][..],
            ),
            (
                Feature::Trunk,
                Profile::All12,
                &["a.gguf", "alt-r12/b.gguf", "e.gguf"],
            ),
            (
                Feature::Mtp,
                Profile::Default,
                &["a.gguf", "b.gguf", "d.gguf", "e.gguf"],
            ),
            (Feature::Vision, Profile::Default, &["v.gguf"]),
        ] {
            assert_eq!(release.names(feature, profile).unwrap(), want);
        }
    }

    #[test]
    fn ling33_refuses_undeclared_parts() {
        let edits: [(&str, fn(&mut Value)); 5] = [
            ("revision", |r| r["drafter_revision"] = json!("209b980d")),
            ("role", |r| r["parts"][4]["role"] = json!("mtp")),
            ("swap", |r| r["parts"][2]["replaces"] = json!("a.gguf")),
            ("escape", |r| r["parts"][2]["replaces"] = Value::Null),
            ("path", |r| {
                r["expert_profiles"]["all12"]["replace"]["b.gguf"] = json!("other/b.gguf");
            }),
        ];
        for (name, edit) in edits {
            let release = Release::new(&format!("ling33-{name}"), edit);
            let result = release.names(Feature::Trunk, Profile::Default);
            assert!(result.is_err(), "accepted {name}");
        }
    }

    // Two Q4_K spans of three blocks; any chunking must find a NaN scale,
    // including one whose four bytes straddle a chunk boundary.
    fn scan(data: &[u8], spans: &[(u64, u64)], chunk: usize) -> Result<()> {
        scan_fp8(data, spans, &[], chunk)
    }

    fn scan_fp8(data: &[u8], q4: &[(u64, u64)], fp8: &[(u64, u64)], chunk: usize) -> Result<()> {
        scan_q8(data, q4, &[], fp8, chunk)
    }

    fn scan_q8(
        data: &[u8],
        q4: &[(u64, u64)],
        q8: &[(u64, u64)],
        fp8: &[(u64, u64)],
        chunk: usize,
    ) -> Result<()> {
        let mut scan = Scan::new(q4, q8, fp8);
        for (i, part) in data.chunks(chunk).enumerate() {
            scan.feed((i * chunk) as u64, part)?;
        }
        Ok(())
    }

    // A Q8_0 block's f16 scale may straddle a chunk boundary too.
    #[test]
    fn q8_scan_finds_straddling_scales() {
        let spans = [(128, 3 * Q8_BYTES)];
        let clean = vec![0u8; 512];
        let at = 128 + 2 * Q8_BYTES as usize;
        let mut bad = clean.clone();
        bad[at + 1] = 0x7c; // +inf d of the last block
        for chunk in [1, 2, 3, 34, at + 1, 512] {
            assert!(
                scan_q8(&clean, &[], &spans, &[], chunk).is_ok(),
                "chunk {chunk}"
            );
            assert!(
                scan_q8(&bad, &[], &spans, &[], chunk).is_err(),
                "chunk {chunk}"
            );
        }
    }

    #[test]
    fn q4_scan_finds_straddling_scales() {
        let spans = [(128, 3 * Q4_BYTES), (1024, 3 * Q4_BYTES)];
        let clean = vec![0u8; 1536];
        let at = 1024 + 2 * Q4_BYTES as usize;
        // +inf d (high byte at +1) or dmin (+3) of the last block.
        for byte in [at + 1, at + 3] {
            let mut bad = clean.clone();
            bad[byte] = 0x7c;
            for chunk in [1, 2, 3, 7, 144, at + 2, 1536] {
                assert!(scan(&clean, &spans, chunk).is_ok(), "chunk {chunk}");
                assert!(
                    scan(&bad, &spans, chunk).is_err(),
                    "byte {byte} chunk {chunk}"
                );
            }
        }
    }

    #[test]
    fn fp8_scan_finds_nan_bytes() {
        let fp8 = [(64, 50)];
        let clean = vec![0x7eu8; 256];
        for chunk in [1, 7, 33, 256] {
            assert!(scan_fp8(&clean, &[], &fp8, chunk).is_ok(), "chunk {chunk}");
            let mut bad = clean.clone();
            bad[113] = 0xff; // last byte of the span: E4M3FN NaN
            assert!(scan_fp8(&bad, &[], &fp8, chunk).is_err(), "chunk {chunk}");
            bad[113] = 0x7e;
            bad[114] = 0x7f; // outside the span
            assert!(scan_fp8(&bad, &[], &fp8, chunk).is_ok(), "chunk {chunk}");
        }
    }
}
