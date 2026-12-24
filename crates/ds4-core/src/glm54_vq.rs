//! Named GLM-5.4 GGUF parts. The pinned release manifest identifies the exact
//! payloads. Routed experts and embedding rows stay in their files; native
//! reads them into its pool.
mod layout;
pub(crate) use layout::layouts;

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{
    GgufError, GgufFile, Identified, IdentifyError, TensorError, TensorInfo, TensorInventory,
};

type Result<T> = std::result::Result<T, TensorError>;
const RELEASE: &str = "776094b881e63f866166bca4f44574884b26075d1b2b12ffaf51040d0194fdb3";
const CONFIG: &str = "ba027299a802475dab5c850239736383e191098fe92ab003166aa18e67ea8ff0";
const TOKENIZER: &str = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d";
const TOKENIZER_CONFIG: &str = "1bcaf12d1c8d92dbeda0c41c93de2907f2f4053a0e3029fc2ceffd09dee8dd81";
const TEMPLATE: &str = "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4";
const RECIPE: &[u8] = b"glm54-hvq-loop13-rest12-full256-ssdtail-mtp12-q4k-v1";
const ARCH: &[u8] = b"glm54_vq";
const SCHEMA: &str = "glm54_vq-release-v1";
const BODY: &str = "body-nonexpert.gguf";
const BODY_TENSORS: u64 = 1197;
const SMALL_MAX: u64 = 64 << 10;
const USAGE_MAX: u64 = 1 << 20;
// tokenizer.json is 20.2 MB.
const TOKENIZER_MAX: u64 = 32 << 20;

// Tensors start on direct-I/O boundaries, so one expert is one aligned read.
const ALIGN: u64 = 4096;
const VQ_ALIGN: u64 = 128;
const VQ_HEADER: usize = 128;
const BOOK: u32 = 0x4756_4342;
const GVQ1: u32 = 0x4756_5138;
const E4M3: u32 = 1;

const LAYERS: u32 = 78;
const DRAFT_LAYER: u32 = LAYERS;
const FIRST_MOE: u32 = 3;
const LOOP: std::ops::Range<u32> = 26..54;
const EXPERTS: u32 = 256;
const HIDDEN: u64 = 6144;
const EXPERT_FF: u64 = 2048;

fn fail(message: impl Into<String>) -> TensorError {
    TensorError::Glm54Vq(message.into())
}

// The layers the loop runs twice carry one more index bit.
fn codewords(layer: u32) -> u64 {
    if LOOP.contains(&layer) {
        8192
    } else {
        4096
    }
}

fn read_asset(path: &Path, max: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(GgufError::Io)?
        .take(max + 1)
        .read_to_end(&mut bytes)
        .map_err(GgufError::Io)?;
    if bytes.len() as u64 > max {
        return Err(fail(format!("oversized {}", path.display())));
    }
    Ok(bytes)
}

fn check_hash(digest: &[u8], expected: &str, path: &Path) -> Result<()> {
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    for b in digest {
        write!(hex, "{b:02x}").unwrap();
    }
    if hex != expected {
        return Err(fail(format!("checksum {}", path.display())));
    }
    Ok(())
}

fn pinned(root: &Path, name: &str, sha: &str, max: u64) -> Result<Vec<u8>> {
    let path = root.join(name);
    let bytes = read_asset(&path, max)?;
    check_hash(&Sha256::digest(&bytes), sha, &path)?;
    Ok(bytes)
}

pub(crate) fn asset(root: &Path, name: &str) -> Result<Vec<u8>> {
    let (sha, max) = match name {
        "tokenizer.json" => (TOKENIZER, TOKENIZER_MAX),
        "tokenizer_config.json" => (TOKENIZER_CONFIG, SMALL_MAX),
        "chat_template.jinja" => (TEMPLATE, SMALL_MAX),
        _ => return Err(fail("unknown input asset")),
    };
    pinned(root, name, sha, max)
}

#[derive(Deserialize)]
struct Part {
    file: String,
    role: String,
    kind: String,
    bytes: u64,
    sha256: String,
}

impl Part {
    /// Read per expert or per row, never bound to device memory as a whole.
    fn streamed(&self) -> bool {
        matches!(self.kind.as_str(), "routed-experts" | "embedding")
    }
}

#[derive(Deserialize)]
struct Release {
    parts: Vec<Part>,
}

pub(crate) fn is_release(root: &Path) -> bool {
    read_asset(&root.join("release.json"), SMALL_MAX)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|v| v["schema"] == SCHEMA)
}

/// The body first: its metadata stands for the release.
fn parts(root: &Path) -> Result<Vec<Part>> {
    let bytes = pinned(root, "release.json", RELEASE, SMALL_MAX)?;
    let release: Release = serde_json::from_slice(&bytes).map_err(|e| fail(e.to_string()))?;
    let mut parts = release.parts;
    parts.sort_by_key(|p| p.file != BODY);
    Ok(parts)
}

pub(crate) fn drafting(draft: i32) -> bool {
    draft > 1 && std::env::var_os("DS4_MTP_SPEC_DISABLE").is_none()
}

/// Bytes held for the whole run: the body and, when drafting, the drafter.
pub(crate) fn resident_bytes(root: &Path, draft: bool) -> Result<u64> {
    Ok(parts(root)?
        .iter()
        .filter(|p| p.kind == "body" || (draft && p.role == "drafter"))
        .map(|p| p.bytes)
        .sum())
}

pub(crate) fn metadata(root: &Path) -> Result<GgufFile> {
    pinned(root, "config.json", CONFIG, SMALL_MAX)?;
    let g = GgufFile::open(&root.join(BODY))?;
    if g.get_string("general.architecture") != Some(ARCH)
        || g.get_string("glm54_vq.recipe_id") != Some(RECIPE)
        || g.get_string("glm54_vq.part_role") != Some(b"trunk")
        || g.n_tensors != BODY_TENSORS
    {
        return Err(fail("body metadata"));
    }
    Ok(g)
}

pub(crate) fn identify(root: &Path) -> std::result::Result<Identified, IdentifyError> {
    let error = |e: TensorError| IdentifyError::Artifact(e.token());
    let mut id = crate::identify_file(&metadata(root).map_err(error)?)?;
    id.split_count = parts(root).map_err(error)?.len() as u32;
    Ok(id)
}

// GVQ1: F16 gains, 12 low index bits per vector, then one high bit per vector
// in 13-bit layers. Returns gains, low plane, high plane and payload end.
fn gvq_offsets(rows: u64, cols: u64, words: u64) -> [u64; 4] {
    let low = (VQ_ALIGN + 2 * rows).next_multiple_of(VQ_ALIGN);
    let end = (low + rows * cols * 3 / 16).next_multiple_of(VQ_ALIGN);
    if words == 4096 {
        return [VQ_ALIGN, low, 0, end];
    }
    [
        VQ_ALIGN,
        low,
        end,
        (end + rows * cols / 64).next_multiple_of(VQ_ALIGN),
    ]
}

// Tag, rows, columns, K, E4M3 precision, no flags and the canonical offsets.
fn vq_bytes(t: &TensorInfo, words: u64, header: &[u8]) -> Option<u64> {
    let (rows, cols) = (t.dim[1], t.dim[0]);
    let offsets = gvq_offsets(rows, cols, words);
    let mut expected = b"GVQ1\x01\x00".to_vec();
    expected.extend([words.ilog2() as u8, 8]);
    for word in [rows as u32, cols as u32, words as u32, E4M3] {
        expected.extend(word.to_le_bytes());
    }
    let flags = header[28..32] == [0; 4];
    let placed = offsets
        .iter()
        .zip(header[32..64].as_chunks::<8>().0)
        .all(|(&offset, v)| *v == offset.to_le_bytes());
    (header[..24] == expected[..] && flags && placed).then_some(offsets[3])
}

fn expert_dims(t: &TensorInfo) -> bool {
    t.ndim == 2 && matches!(t.dim[..2], [HIDDEN, EXPERT_FF] | [EXPERT_FF, HIDDEN])
}

// One header page per matrix: without this each fault reads a window ahead.
fn random_access(file: &[u8]) {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::madvise(file.as_ptr() as *mut _, file.len(), libc::MADV_RANDOM);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

/// Check every span before giving an offset to native, including when
/// inspecting a lone part. Every tensor's padding belongs to its part.
pub(crate) fn part_layout(g: &GgufFile, tensors: &mut [TensorInfo], data_pos: u64) -> Result<()> {
    if g.alignment != ALIGN
        || g.split_count() > 1
        || g.get_string("glm54_vq.recipe_id") != Some(RECIPE)
    {
        return Err(fail("part metadata"));
    }
    let words = g.get_u32("glm54_vq.layer").map(codewords);
    let mut end = data_pos;
    let file = g.as_bytes();
    if words.is_some() {
        random_access(file);
    }
    for t in tensors {
        let pos = end.next_multiple_of(ALIGN);
        if t.abs_offset != pos {
            return Err(fail(format!("noncanonical offset {}", t.name)));
        }
        t.bytes = match (t.typ, words) {
            (BOOK, Some(words)) if t.ndim == 2 && t.dim[..2] == [8, words] => t.elements,
            (GVQ1, Some(words)) if expert_dims(t) => {
                let header = file
                    .get(pos as usize..)
                    .and_then(|b| b.get(..VQ_HEADER))
                    .ok_or(TensorError::OutsideFile)?;
                vq_bytes(t, words, header).ok_or_else(|| fail(format!("VQ header {}", t.name)))?
            }
            (0 | 8 | 12 | 30, _) if t.bytes > 0 => t.bytes,
            _ => return Err(fail(format!("unsupported tensor {}", t.name))),
        };
        end = pos.checked_add(t.bytes).ok_or(TensorError::Overflow)?;
        if end > file.len() as u64 {
            return Err(TensorError::OutsideFile);
        }
    }
    // The last tensor's padding may be left out.
    if ![end, end.next_multiple_of(ALIGN)].contains(&(file.len() as u64)) {
        return Err(fail("part length"));
    }
    Ok(())
}

// Only verified, unchanged part files skip their SHA pass on a second open in
// the same process. In particular enabling the drafter still hashes its parts.
type Stamp = (PathBuf, u64, SystemTime, i64, i64, u64);
static VERIFIED: Mutex<Vec<Stamp>> = Mutex::new(Vec::new());

fn stamp(path: &Path) -> Result<Stamp> {
    use std::os::unix::fs::MetadataExt;
    let m = path.metadata().map_err(GgufError::Io)?;
    Ok((
        path.to_owned(),
        m.len(),
        m.modified().map_err(GgufError::Io)?,
        m.ctime(),
        m.ctime_nsec(),
        m.ino(),
    ))
}

fn verify(path: &Path, part: &Part, g: &GgufFile) -> Result<()> {
    let before = stamp(path)?;
    if before.1 != part.bytes || g.as_bytes().len() as u64 != part.bytes {
        return Err(fail(format!("incomplete {}", part.file)));
    }
    if VERIFIED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&before)
    {
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    let direct = crate::mapped::direct_digest(path, |_, _| Ok(()))?;
    #[cfg(not(target_os = "linux"))]
    let direct: Option<Vec<u8>> = None;
    let digest = direct.unwrap_or_else(|| Sha256::digest(g.as_bytes()).to_vec());
    check_hash(&digest, &part.sha256, path)?;
    if stamp(path)? != before {
        return Err(fail(format!("changed during verification {}", part.file)));
    }
    let mut cache = VERIFIED.lock().unwrap_or_else(|p| p.into_inner());
    cache.retain(|s| s.0 != path);
    cache.push(before);
    Ok(())
}

/// Calibration routes per expert, layers 3 to 78: what the pool loads before
/// any request ranks them. A missing or malformed file leaves them unranked.
pub(crate) fn expert_usage(root: &Path) -> Option<Vec<u64>> {
    #[derive(Deserialize)]
    struct Usage {
        counts: std::collections::BTreeMap<String, Vec<u64>>,
    }
    let bytes = read_asset(&root.join("expert-usage.json"), USAGE_MAX).ok()?;
    let usage: Usage = serde_json::from_slice(&bytes).ok()?;
    let mut total = vec![0u64; ((DRAFT_LAYER + 1 - FIRST_MOE) * EXPERTS) as usize];
    // Keys are layer.cycle: both cycles read the same experts.
    for (key, counts) in &usage.counts {
        let layer: u32 = key.split('.').next()?.parse().ok()?;
        let at = (layer.checked_sub(FIRST_MOE)? * EXPERTS) as usize;
        let row = total.get_mut(at..at + EXPERTS as usize)?;
        if counts.len() != row.len() {
            return None;
        }
        for (sum, count) in row.iter_mut().zip(counts) {
            *sum = sum.saturating_add(*count);
        }
    }
    Some(total)
}

/// The verified vision part: mapped on demand, never in the main inventory.
pub(crate) fn vision_path(root: &Path) -> Result<PathBuf> {
    let part = parts(root)?
        .into_iter()
        .find(|p| p.role == "vision")
        .ok_or_else(|| fail("no vision part"))?;
    let path = root.join(&part.file);
    verify(&path, &part, &GgufFile::open(&path)?)?;
    Ok(path)
}

pub(crate) fn inventory(root: &Path, draft: bool) -> Result<TensorInventory> {
    let root = root.canonicalize().map_err(GgufError::Io)?;
    let page = crate::mapped::page_size();
    let mut inv = TensorInventory {
        shards: Vec::new(),
        tensors: Vec::new(),
        data_pos: 0,
        alignment: ALIGN,
        page,
    };
    // Resident parts lead, so the streamed ones form one cold address range.
    let mut active: Vec<_> = parts(&root)?
        .into_iter()
        .filter(|p| match p.role.as_str() {
            "trunk" | "embedding" => true,
            "drafter" => draft,
            _ => false,
        })
        .collect();
    active.sort_by_key(Part::streamed);

    // Each direct reader owns a 16 MiB buffer. Hashing takes longer than
    // reading, so eight of them keep up with the drive.
    const READERS: usize = 8;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let read = |part: &Part| {
        let path = root.join(&part.file);
        let g = GgufFile::open(&path)?;
        verify(&path, part, &g)?;
        TensorInventory::from_file(&path, &g)
    };
    let worker = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(part) = active.get(i) else {
                return Ok(done);
            };
            done.push((i, read(part)?));
        }
    };
    let mut singles = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..READERS).map(|_| scope.spawn(worker)).collect();
        jobs.into_iter()
            .map(|job| {
                job.join()
                    .map_err(|_| fail("part verification worker panicked"))?
            })
            .collect::<Result<Vec<_>>>()
    })?
    .concat();
    singles.sort_by_key(|(i, _)| *i);

    let mut base = 0;
    for (part, (_, mut one)) in active.iter().zip(singles) {
        if inv.shards.is_empty() {
            inv.data_pos = one.data_pos;
        }
        for t in &mut one.tensors {
            t.abs_offset = t
                .abs_offset
                .checked_add(base)
                .ok_or(TensorError::Overflow)?;
            t.shard = inv.shards.len() as u32;
        }
        one.shards[0].base = base;
        inv.shards.extend(one.shards);
        inv.tensors.append(&mut one.tensors);
        base += part.bytes.next_multiple_of(page);
    }
    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_payloads_match_the_format() {
        assert_eq!(
            gvq_offsets(EXPERT_FF, HIDDEN, 4096),
            [128, 4224, 0, 2_363_520]
        );
        assert_eq!(
            gvq_offsets(EXPERT_FF, HIDDEN, 8192),
            [128, 4224, 2_363_520, 2_560_128]
        );
        // One record is gate, up and down, each padded to a direct-I/O block.
        for (words, record) in [(4096, 7_110_656), (8192, 7_700_480)] {
            let padded = |r, c| gvq_offsets(r, c, words)[3].next_multiple_of(ALIGN);
            assert_eq!(
                2 * padded(EXPERT_FF, HIDDEN) + padded(HIDDEN, EXPERT_FF),
                record
            );
        }
    }

    #[test]
    fn header_fields_are_checked() {
        let t = TensorInfo {
            name: String::new(),
            ndim: 2,
            dim: [HIDDEN, EXPERT_FF, 0, 0, 0, 0, 0, 0],
            typ: GVQ1,
            rel_offset: 0,
            abs_offset: 0,
            elements: HIDDEN * EXPERT_FF,
            bytes: 0,
            shard: 0,
        };
        for (words, bits, end) in [(4096u64, 12u8, 2_363_520), (8192, 13, 2_560_128)] {
            let mut good = b"GVQ1\x01\x00".to_vec();
            good.extend([bits, 8]);
            for word in [t.dim[1] as u32, t.dim[0] as u32, words as u32, E4M3, 12, 0] {
                good.extend(word.to_le_bytes());
            }
            for offset in gvq_offsets(EXPERT_FF, HIDDEN, words) {
                good.extend(offset.to_le_bytes());
            }
            good.resize(VQ_HEADER, 0);
            assert_eq!(vq_bytes(&t, words, &good), Some(end));
            assert_eq!(vq_bytes(&t, words ^ 0x3000, &good), None);
            // One damaged byte in each checked field.
            for at in [5, 6, 8, 12, 16, 20, 28, 32, 40, 48, 56] {
                let mut bad = good.clone();
                bad[at] ^= 1;
                assert_eq!(vq_bytes(&t, words, &bad), None, "byte {at}");
            }
        }
    }

    #[test]
    fn layouts_cover_the_schedule() {
        let all = layouts();
        let count = |f: &dyn Fn(&str) -> bool| all.iter().filter(|s| f(&s.name)).count();
        let trunk = |n: &str| !n.starts_with("layers.78.");
        assert_eq!(count(&|n| trunk(n) && n.ends_with("indexer.wk.weight")), 21);
        assert_eq!(count(&|n| n.ends_with("vq_codebook")), 76);
        let expert = |n: &str| n.contains(".experts.") || n.ends_with("vq_codebook");
        // The body's directory plus the embedding part's one tensor.
        assert_eq!(count(&|n| trunk(n) && !expert(n)) as u64, BODY_TENSORS + 1);
    }

    // DS4_GLM54_MODEL names the complete release directory.
    #[test]
    #[ignore = "needs the released parts"]
    fn released_parts_match_layouts() {
        let root = PathBuf::from(std::env::var_os("DS4_GLM54_MODEL").unwrap());
        let id = identify(&root).unwrap();
        let inv = inventory(&root, true).unwrap();
        crate::validate_layouts(&crate::BindPlan::resolve(id.shape, &inv)).unwrap();
        let vision = vision_path(&root).unwrap();
        assert!(inv.shards.iter().all(|s| s.path != vision));
    }
}
