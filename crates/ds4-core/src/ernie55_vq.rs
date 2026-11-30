//! Named ERNIE Preview GGUF parts. The pinned release manifest identifies the
//! exact payloads, including both codebook links, gains and Q8_0 scales.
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
const RELEASE: &str = "fdd0677983509765036d4e585a72c6e638307b49f0c68271f2f1c9ab1b39a958";
const CONFIG: &str = "fb8d14f2a3ed267d2ec3acff9bdb4921bb264e538fe97264b245a4f3e11e1b36";
const TOKENIZER: &str = "20e7c81f36fdfb90db664583fc6426d5c2ac6d6bcaf631c910941a8d8f30f2d9";
const RECIPE: &[u8] = b"ernie55fp-vq8-r13x42-r8x42-dspark3-q8-fp8kv-embssd-v1";
const BOOK: u32 = 0x4756_4342;
const GVQ1: u32 = 0x4756_5138;
const GVR8: u32 = 0x4756_5238;

fn fail(message: impl Into<String>) -> TensorError {
    TensorError::Ernie55Vq(message.into())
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

pub(crate) fn tokenizer(root: &Path) -> Result<Vec<u8>> {
    pinned(root, "tokenizer.json", TOKENIZER, 32 << 20)
}

#[derive(Deserialize)]
struct Part {
    file: String,
    role: String,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
struct Release {
    parts: Vec<Part>,
}

pub(crate) fn is_release(root: &Path) -> bool {
    read_asset(&root.join("release.json"), 64 << 10)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|v| v["schema"] == "ernie55_vq-release-v1")
}

fn parts(root: &Path) -> Result<Vec<Part>> {
    let bytes = pinned(root, "release.json", RELEASE, 64 << 10)?;
    let release: Release = serde_json::from_slice(&bytes).map_err(|e| fail(e.to_string()))?;
    Ok(release.parts)
}

pub(crate) fn drafting(draft: i32) -> bool {
    draft > 1 && std::env::var_os("DS4_MTP_SPEC_DISABLE").is_none()
}

/// The trunk, the input embedding (native copies it at bind so no row faults
/// on the SSD part) and, when drafting, the drafter.
pub(crate) fn resident_bytes(root: &Path, draft: bool) -> Result<u64> {
    Ok(parts(root)?
        .iter()
        .filter(|p| p.role == "trunk" || p.role == "embedding" || (draft && p.role == "drafter"))
        .map(|p| p.bytes)
        .sum())
}

pub(crate) fn metadata(root: &Path) -> Result<GgufFile> {
    pinned(root, "config.json", CONFIG, 64 << 10)?;
    let g = GgufFile::open(&root.join("body-nonexpert.gguf"))?;
    if g.get_string("general.architecture") != Some(b"ernie55_vq")
        || g.get_string("ernie55_vq.recipe_id") != Some(RECIPE)
        || g.get_string("ernie55_vq.part_role") != Some(b"trunk")
        || g.n_tensors != 1609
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

/// The artifact fixes all routed projections at [2048, 2048]. Check the
/// span before giving an offset to native, including when inspecting a lone part.
pub(crate) fn part_layout(g: &GgufFile, tensors: &mut [TensorInfo], data_pos: u64) -> Result<()> {
    if g.alignment != 128
        || g.split_count() > 1
        || g.get_string("ernie55_vq.recipe_id") != Some(RECIPE)
    {
        return Err(fail("part metadata"));
    }
    let mut pos = data_pos;
    let file = g.as_bytes();
    for t in tensors {
        if t.abs_offset != pos {
            return Err(fail(format!("noncanonical offset {}", t.name)));
        }
        t.bytes = match t.typ {
            BOOK if t.ndim == 2 && t.dim[0] == 8 && matches!(t.dim[1], 8192 | 256) => t.elements,
            GVQ1 | GVR8 if t.ndim == 2 && t.dim[..2] == [2048, 2048] => {
                let header = file
                    .get(pos as usize..)
                    .and_then(|b| b.get(..128))
                    .ok_or(TensorError::OutsideFile)?;
                let (tag, offsets): (&[u8], [u64; 4]) = if t.typ == GVQ1 {
                    (b"GVQ1\x01\x00\x0d\x08", [128, 4224, 790_656, 856_192])
                } else {
                    (b"GVR1\x01\x00\x08\x08", [128, 0, 0, 524_416])
                };
                if &header[..8] != tag
                    || !offsets
                        .iter()
                        .zip(header[32..64].as_chunks::<8>().0)
                        .all(|(&expected, v)| *v == expected.to_le_bytes())
                {
                    return Err(fail(format!("VQ header {}", t.name)));
                }
                offsets[3]
            }
            0 | 8 | 30 if t.bytes > 0 => t.bytes,
            _ => return Err(fail(format!("unsupported tensor {}", t.name))),
        };
        let end = pos.checked_add(t.bytes).ok_or(TensorError::Overflow)?;
        if end > file.len() as u64 {
            return Err(TensorError::OutsideFile);
        }
        pos = end.next_multiple_of(128);
    }
    if pos != file.len() as u64 {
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

pub(crate) fn inventory(root: &Path, draft: bool) -> Result<TensorInventory> {
    let root = root.canonicalize().map_err(GgufError::Io)?;
    let page = crate::mapped::page_size();
    let mut inv = TensorInventory {
        shards: Vec::new(),
        tensors: Vec::new(),
        data_pos: 0,
        alignment: 128,
        page,
    };
    // The manifest fixes residency and ordering, including the final SSD embedding.
    let active: Vec<_> = parts(&root)?
        .into_iter()
        .filter(|p| draft || p.role != "drafter")
        .collect();
    let read = |part: &Part| {
        let path = root.join(&part.file);
        let g = GgufFile::open(&path)?;
        verify(&path, part, &g)?;
        TensorInventory::from_file(&path, &g)
    };
    // Each direct reader owns a 16 MiB buffer. Four independent parts cover
    // device queueing and CPU hashing while bounding transient load memory.
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let batches = std::thread::scope(|scope| {
        let jobs: Vec<_> = active
            .chunks(active.len().div_ceil(workers))
            .map(|parts| scope.spawn(|| parts.iter().map(&read).collect::<Result<Vec<_>>>()))
            .collect();
        jobs.into_iter()
            .map(|job| {
                job.join()
                    .map_err(|_| fail("part verification worker panicked"))?
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let mut base = 0;
    for (part, mut one) in active.iter().zip(batches.into_iter().flatten()) {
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
