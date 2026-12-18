//! Named NemoChonk GGUF parts. The pinned release manifest identifies the
//! exact payloads, including the codebook links, gains and quantized blocks.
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
const RELEASE: &str = "ae425d434c17107f88045cd6b143273ee0e808bc6fcc8ba863294fe9fede5ae4";
const CONFIG: &str = "3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65";
const TOKENIZER: &str = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c";
const RECIPE: &[u8] = b"nemochonk-flash-vq8-r13x36-r8x12-mtp1-q4k-fp8idx-ssdkv-embssd-v1";
const ARCH: &[u8] = b"nemochonk_vq";
const BODY: &str = "body-nonexpert.gguf";
const BODY_TENSORS: u64 = 1355;
const SMALL_MAX: u64 = 64 << 10;
// tekken.json is 33.5 MB.
const TOKENIZER_MAX: u64 = 64 << 20;
const ALIGN: u64 = 128;
const BOOK: u32 = 0x4756_4342;
const GVQ1: u32 = 0x4756_5138;
const GVR8: u32 = 0x4756_5238;
const GVQ_TAG: &[u8; 8] = b"GVQ1\x01\x00\x0d\x08";
const GVR_TAG: &[u8; 8] = b"GVR1\x01\x00\x08\x08";
const GVQ_WORDS: u32 = 8192;
const GVR_WORDS: u32 = 256;
const E4M3: u32 = 1;
// Routed expert projections: w1 [7168, 1536], w2 [1536, 7168].
const LATENT: u64 = 1536;
const EXPERT_FF: u64 = 7168;

fn fail(message: impl Into<String>) -> TensorError {
    TensorError::NemochonkVq(message.into())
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
    pinned(root, "tekken.json", TOKENIZER, TOKENIZER_MAX)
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
    read_asset(&root.join("release.json"), SMALL_MAX)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|v| v["schema"] == "nemochonk_vq-release-v1")
}

fn parts(root: &Path) -> Result<Vec<Part>> {
    let bytes = pinned(root, "release.json", RELEASE, SMALL_MAX)?;
    let release: Release = serde_json::from_slice(&bytes).map_err(|e| fail(e.to_string()))?;
    Ok(release.parts)
}

pub(crate) fn drafting(draft: i32) -> bool {
    draft > 1 && std::env::var_os("DS4_MTP_SPEC_DISABLE").is_none()
}

/// The trunk and, when drafting, the drafter. Embedding rows stay on SSD.
pub(crate) fn resident_bytes(root: &Path, draft: bool) -> Result<u64> {
    Ok(parts(root)?
        .iter()
        .filter(|p| p.role == "trunk" || (draft && p.role == "drafter"))
        .map(|p| p.bytes)
        .sum())
}

pub(crate) fn metadata(root: &Path) -> Result<GgufFile> {
    pinned(root, "params.json", CONFIG, SMALL_MAX)?;
    let g = GgufFile::open(&root.join(BODY))?;
    if g.get_string("general.architecture") != Some(ARCH)
        || g.get_string("nemochonk_vq.recipe_id") != Some(RECIPE)
        || g.get_string("nemochonk_vq.part_role") != Some(b"trunk")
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

// GVQ1: F16 gains, 12 low index bits per vector, one high bit per vector.
fn gvq_offsets(rows: u64, cols: u64) -> [u64; 4] {
    let low = (ALIGN + 2 * rows).next_multiple_of(ALIGN);
    let high = (low + rows * cols * 3 / 16).next_multiple_of(ALIGN);
    let end = (high + rows * cols / 64).next_multiple_of(ALIGN);
    [ALIGN, low, high, end]
}

// GVR8: one residual index byte per vector.
fn gvr_offsets(rows: u64, cols: u64) -> [u64; 4] {
    [
        ALIGN,
        0,
        0,
        (ALIGN + rows * cols / 8).next_multiple_of(ALIGN),
    ]
}

fn expert_dims(t: &TensorInfo) -> bool {
    t.ndim == 2 && matches!(t.dim[..2], [LATENT, EXPERT_FF] | [EXPERT_FF, LATENT])
}

// Tag, rows, columns, K, E4M3 precision, no flags and the canonical offsets.
fn vq_bytes(t: &TensorInfo, header: &[u8]) -> Option<u64> {
    let (rows, cols) = (t.dim[1], t.dim[0]);
    let (tag, words, offsets) = if t.typ == GVQ1 {
        (GVQ_TAG, GVQ_WORDS, gvq_offsets(rows, cols))
    } else {
        (GVR_TAG, GVR_WORDS, gvr_offsets(rows, cols))
    };
    let mut expected = tag.to_vec();
    for word in [rows as u32, cols as u32, words, E4M3] {
        expected.extend(word.to_le_bytes());
    }
    let flags = header[28..32] == [0; 4];
    let placed = offsets
        .iter()
        .zip(header[32..64].as_chunks::<8>().0)
        .all(|(&offset, v)| *v == offset.to_le_bytes());
    (header[..24] == expected[..] && flags && placed).then_some(offsets[3])
}

/// Check every span before giving an offset to native, including when
/// inspecting a lone part. The last tensor ends the file unpadded.
pub(crate) fn part_layout(g: &GgufFile, tensors: &mut [TensorInfo], data_pos: u64) -> Result<()> {
    if g.alignment != ALIGN
        || g.split_count() > 1
        || g.get_string("nemochonk_vq.recipe_id") != Some(RECIPE)
    {
        return Err(fail("part metadata"));
    }
    let mut end = data_pos;
    let file = g.as_bytes();
    for t in tensors {
        let pos = end.next_multiple_of(ALIGN);
        if t.abs_offset != pos {
            return Err(fail(format!("noncanonical offset {}", t.name)));
        }
        t.bytes = match t.typ {
            BOOK if t.ndim == 2 && t.dim[0] == 8 && matches!(t.dim[1], 8192 | 256) => t.elements,
            GVQ1 | GVR8 if expert_dims(t) => {
                let header = file
                    .get(pos as usize..)
                    .and_then(|b| b.get(..ALIGN as usize))
                    .ok_or(TensorError::OutsideFile)?;
                vq_bytes(t, header).ok_or_else(|| fail(format!("VQ header {}", t.name)))?
            }
            0 | 8 | 12 | 30 if t.bytes > 0 => t.bytes,
            _ => return Err(fail(format!("unsupported tensor {}", t.name))),
        };
        end = pos.checked_add(t.bytes).ok_or(TensorError::Overflow)?;
        if end > file.len() as u64 {
            return Err(TensorError::OutsideFile);
        }
    }
    if end != file.len() as u64 {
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
    // The manifest fixes residency and ordering, including the final SSD embedding.
    let active: Vec<_> = parts(&root)?
        .into_iter()
        .filter(|p| match p.role.as_str() {
            "trunk" | "embedding" => true,
            "drafter" => draft,
            _ => false,
        })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_payloads_match_the_format() {
        assert_eq!(
            gvq_offsets(EXPERT_FF, LATENT),
            [128, 14_464, 2_078_848, 2_250_880]
        );
        assert_eq!(
            gvq_offsets(LATENT, EXPERT_FF),
            [128, 3_200, 2_067_584, 2_239_616]
        );
        assert_eq!(gvr_offsets(EXPERT_FF, LATENT)[3], 1_376_384);
        assert_eq!(gvr_offsets(LATENT, EXPERT_FF)[3], 1_376_384);
    }

    #[test]
    fn header_fields_are_checked() {
        let mut t = TensorInfo {
            name: String::new(),
            ndim: 2,
            dim: [LATENT, EXPERT_FF, 0, 0, 0, 0, 0, 0],
            typ: GVQ1,
            rel_offset: 0,
            abs_offset: 0,
            elements: LATENT * EXPERT_FF,
            bytes: 0,
            shard: 0,
        };
        let header = |t: &TensorInfo, tag: &[u8; 8], words: u32, offsets: [u64; 4]| {
            let mut h = tag.to_vec();
            for word in [t.dim[1] as u32, t.dim[0] as u32, words, E4M3, 20, 0] {
                h.extend(word.to_le_bytes());
            }
            for offset in offsets {
                h.extend(offset.to_le_bytes());
            }
            h.resize(ALIGN as usize, 0);
            h
        };
        let good = header(&t, GVQ_TAG, GVQ_WORDS, gvq_offsets(EXPERT_FF, LATENT));
        assert_eq!(vq_bytes(&t, &good), Some(2_250_880));
        // One damaged byte in each checked field.
        for at in [5, 8, 12, 16, 20, 28, 32, 40, 48, 56] {
            let mut bad = good.clone();
            bad[at] ^= 1;
            assert_eq!(vq_bytes(&t, &bad), None, "byte {at}");
        }
        t.typ = GVR8;
        let residual = header(&t, GVR_TAG, GVR_WORDS, gvr_offsets(EXPERT_FF, LATENT));
        assert_eq!(vq_bytes(&t, &residual), Some(1_376_384));
        assert_eq!(vq_bytes(&t, &good), None);
    }

    // DS4_NEMOCHONK_MODEL names the complete release directory.
    #[test]
    #[ignore = "needs the released parts"]
    fn released_parts_match_layouts() {
        let root = PathBuf::from(std::env::var_os("DS4_NEMOCHONK_MODEL").unwrap());
        let id = identify(&root).unwrap();
        let inv = inventory(&root, true).unwrap();
        crate::validate_layouts(&crate::BindPlan::resolve(id.shape, &inv)).unwrap();
        let vision = vision_path(&root).unwrap();
        assert!(inv.shards.iter().all(|s| s.path != vision));
    }
}
