//! Agnes-3.1-Pro hVQ release: a body GGUF, one expert part per unique block,
//! a BF16 vision tower and the FP8 n-gram table on SSD.
//!
//! An expert matrix is an `HSS4` version 3 payload. Four weights are a 12-bit
//! magnitude codeword with four sign bits, plus a 6-bit residual codeword,
//! times one F16 gain per 128 columns:
//!
//!   W[r, 4j + d] = gain[r, 4j / 128] * (sign_d * C[word & 4095][d] + R[k][d])
//!
//!   part:  [six books][expert 0: gate up down][expert 1] ... [expert 511]
//!                      `------- RECORD -------'   matrices on 4 KiB bounds
//!
//! Blocks 24-27 and 28-31 repeat 20-23 byte for byte. The inventory gives
//! every block its own names; a repeated block's rows point at the bytes of
//! the block it repeats, so native binds 56 blocks and maps 48.
pub(crate) mod dflash2;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::tensors::{align_up, TensorInfo};
use crate::{GgufError, GgufFile, TensorError, TensorInventory};

pub(crate) const REVISION: &[u8] = b"dee00f89ec797912d6edc350e737b75887aa23d1";
/// Positions the release declares, YaRN 4x over 262,144.
pub(crate) const CONTEXT: u64 = 1_000_000;
const BLOCKS: u32 = 56;
/// First block that repeats, one past the last, and the repeated period.
const LOOP: std::ops::Range<u32> = 24..32;
const LOOP_PERIOD: u32 = 4;

const BODY_TENSORS: usize = 1246;
const BODY_BYTES: u64 = 7_290_361_952;
const VISION: &str = "mmproj-Agnes-3.1-Pro-BF16.gguf";
const VISION_TENSORS: usize = 333;
const VISION_BYTES: u64 = 898_696_384;

/// GGUF type ids: the matrix payload and an E4M3 codebook.
pub(crate) const HSS4: u32 = 0x4853_5334;
pub(crate) const BOOK: u32 = 0x4751_4638;
const ALIGN: u64 = 4096;
const HIDDEN: u64 = 2560;
const FF: u64 = 640;
const EXPERTS: u64 = 512;
const WORDS: u64 = 4096;
const RESIDUALS: u64 = 64;
const GROUP: u64 = 128;
const HEADER: u64 = 128;
// One matrix: header, F16 gains, u16 words, 6-bit residual words. Gate and up
// are 640 x 2560, down 2560 x 640: every plane has the same size.
const WORD_POS: u64 = HEADER + 2 * FF * (HIDDEN / GROUP);
const RESIDUAL_POS: u64 = WORD_POS + 2 * FF * (HIDDEN / 4);
const PAYLOAD: u64 = RESIDUAL_POS + FF * (HIDDEN / 16 * 3);
const MATRIX: u64 = PAYLOAD.next_multiple_of(ALIGN);
const RECORD: u64 = 3 * MATRIX;
// Gate, up and down each lead with a magnitude and a residual book.
const PROJECTIONS: [&str; 3] = ["gate", "up", "down"];
const BOOKS: usize = 2 * PROJECTIONS.len();

type Result<T> = std::result::Result<T, TensorError>;

fn fail(message: impl Into<String>) -> TensorError {
    TensorError::AgnesVq(message.into())
}

/// The block whose bytes `il` uses.
fn source(il: u32) -> u32 {
    if LOOP.contains(&il) {
        return LOOP.start - LOOP_PERIOD + (il - LOOP.start) % LOOP_PERIOD;
    }
    il
}

/// Whether a `qwen4exp` GGUF is this release's body.
pub(crate) fn owns(g: &GgufFile) -> bool {
    g.get_string("qwen4exp.experts.storage") == Some(b"hvq_parts")
}

/// Whether a GGUF is one of the expert parts.
pub(crate) fn is_part(g: &GgufFile) -> bool {
    g.get_u32("agnes_vq.format_version").is_some()
}

/// The GGUF layer maps, which must name the loop `source` implements.
pub(crate) fn loops(maps: [Vec<u32>; 2]) -> bool {
    maps.iter()
        .all(|m| m.iter().copied().eq((0..BLOCKS).map(source)))
}

/// (columns, rows) of a projection.
fn shape(projection: usize) -> [u64; 2] {
    if projection == 2 {
        [FF, HIDDEN]
    } else {
        [HIDDEN, FF]
    }
}

/// The first 64 bytes every matrix of one projection starts with; the
/// book digest and the payload digest follow.
fn header(projection: usize, book: u32) -> [u8; 64] {
    let mut h = [0; 64];
    h[..4].copy_from_slice(b"HSS4");
    h[4..6].copy_from_slice(&3u16.to_le_bytes());
    h[6] = 12;
    h[7] = 4;
    let [cols, rows] = shape(projection);
    let fields = [rows, cols, WORDS, RESIDUALS, GROUP, u64::from(book)];
    for (i, v) in fields.into_iter().enumerate() {
        h[8 + 4 * i..12 + 4 * i].copy_from_slice(&(v as u32).to_le_bytes());
    }
    for (i, v) in [HEADER, WORD_POS, RESIDUAL_POS, PAYLOAD]
        .into_iter()
        .enumerate()
    {
        h[32 + 8 * i..40 + 8 * i].copy_from_slice(&v.to_le_bytes());
    }
    h
}

fn random_access(file: &[u8]) {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::madvise(file.as_ptr() as *mut _, file.len(), libc::MADV_RANDOM);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

/// Check every span before giving an offset to native, including when
/// inspecting a lone part. Payload digests are left to `sha256sum -c`.
pub(crate) fn part_layout(g: &GgufFile, tensors: &mut [TensorInfo], data_pos: u64) -> Result<()> {
    let layer = g.get_u32("agnes_vq.layer").unwrap_or(BLOCKS);
    let experts = u64::from(g.get_u32("agnes_vq.expert_count").unwrap_or(0));
    if g.alignment != ALIGN
        || g.split_count() > 1
        || g.get_u32("agnes_vq.format_version") != Some(1)
        || g.get_string("agnes_vq.variant") != Some(b"hVQ")
        || g.get_string("agnes_vq.part") != Some(b"experts")
        || g.get_string("agnes_vq.source_revision") != Some(REVISION)
        || u64::from(g.get_u32("agnes_vq.expert_record_bytes").unwrap_or(0)) != RECORD
        || layer >= BLOCKS
        || source(layer) != layer
        || tensors.len() as u64 != BOOKS as u64 + 3 * experts
    {
        return Err(fail("expert part metadata"));
    }

    let file = g.as_bytes();
    random_access(file);
    let mut end = data_pos;
    let mut digests = [[0u8; 32]; PROJECTIONS.len()];
    let mut books = Sha256::new();
    for (i, t) in tensors.iter_mut().enumerate() {
        let pos = end.next_multiple_of(ALIGN);
        let projection = if i < BOOKS { i / 2 } else { (i - BOOKS) % 3 };
        let stem = format!("blk.{layer}.ffn_{}_exps", PROJECTIONS[projection]);
        let (name, typ, dims, bytes) = match i {
            i if i < BOOKS && i % 2 == 0 => {
                (format!("{stem}.ss_book"), BOOK, [4, WORDS], 4 * WORDS)
            }
            i if i < BOOKS => (
                format!("{stem}.ss_residual_book"),
                BOOK,
                [4, RESIDUALS],
                4 * RESIDUALS,
            ),
            i => (
                format!("{stem}.{}.weight", (i - BOOKS) / 3),
                HSS4,
                shape(projection),
                PAYLOAD,
            ),
        };
        if t.abs_offset != pos
            || t.name != name
            || t.typ != typ
            || t.ndim != 2
            || t.dim[..2] != dims
        {
            return Err(fail(format!("expert part tensor {}", t.name)));
        }

        end = pos.checked_add(bytes).ok_or(TensorError::Overflow)?;
        let data = file
            .get(pos as usize..end as usize)
            .ok_or(TensorError::OutsideFile)?;
        t.bytes = bytes;
        if i < BOOKS {
            // A matrix header carries the digest of its two books.
            books.update(data);
            if i % 2 == 1 {
                digests[projection] = books.finalize_reset().into();
            }
            continue;
        }

        let book = 8 * layer + 2 * projection as u32;
        if data[..64] != header(projection, book) || data[64..96] != digests[projection] {
            return Err(fail(format!("HSS4 header {}", t.name)));
        }
    }

    // The last matrix is not padded.
    if end != file.len() as u64 {
        return Err(fail("expert part length"));
    }
    Ok(())
}

fn part_path(body: &Path, layer: u32) -> PathBuf {
    let common = body.parent().unwrap_or(Path::new("."));
    common.join(format!("../hVQ/layer-{layer:02}-experts.gguf"))
}

fn vision_path(body: &Path) -> PathBuf {
    body.with_file_name(VISION)
}

/// One part as native binds it: six books and the span of its matrices.
fn layer_part(body: &Path, layer: u32) -> Result<TensorInventory> {
    let path = part_path(body, layer);
    let g = GgufFile::open(&path)?;
    let mut inv = TensorInventory::from_file(&path, &g)?;
    if g.get_u32("agnes_vq.layer") != Some(layer)
        || g.get_u32("agnes_vq.expert_count").map(u64::from) != Some(EXPERTS)
    {
        return Err(fail(format!("expert part {}", path.display())));
    }
    let first = inv.tensors[BOOKS].clone();
    let mut dim = [0; crate::tensors::MAX_DIMS as usize];
    dim[..3].copy_from_slice(&[HIDDEN, FF, 3 * EXPERTS]);
    inv.tensors.truncate(BOOKS);
    inv.tensors.push(TensorInfo {
        name: format!("blk.{layer}.ffn_exps.weight"),
        ndim: 3,
        dim,
        elements: HIDDEN * FF * 3 * EXPERTS,
        // Every record but the unpadded last one.
        bytes: EXPERTS * RECORD - (MATRIX - PAYLOAD),
        ..first
    });
    Ok(inv)
}

/// Read the parts' 1,542 headers each from several threads.
fn parts(body: &Path) -> Result<Vec<TensorInventory>> {
    const READERS: usize = 8;
    let layers: Vec<u32> = (0..BLOCKS).filter(|&il| source(il) == il).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let worker = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(&layer) = layers.get(i) else {
                return Ok(done);
            };
            done.push((i, layer_part(body, layer)?));
        }
    };
    let mut read = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..READERS).map(|_| scope.spawn(worker)).collect();
        jobs.into_iter()
            .map(|job| {
                job.join()
                    .map_err(|_| fail("expert part reader panicked"))?
            })
            .collect::<Result<Vec<_>>>()
    })?
    .concat();
    read.sort_by_key(|(i, _)| *i);
    Ok(read.into_iter().map(|(_, one)| one).collect())
}

/// Point a repeated block at the block it repeats, adding the rows the body
/// does not store (the expert span and its books).
fn share_loops(tensors: &mut Vec<TensorInfo>) -> Result<()> {
    let at: HashMap<String, usize> = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();
    for il in LOOP {
        let from = format!("blk.{}.", source(il));
        let rows: Vec<TensorInfo> = tensors
            .iter()
            .filter(|t| t.name.starts_with(&from))
            .cloned()
            .collect();
        for mut row in rows {
            row.name = format!("blk.{il}.{}", &row.name[from.len()..]);
            let Some(&i) = at.get(&row.name) else {
                tensors.push(row);
                continue;
            };
            if tensors[i].typ != row.typ || tensors[i].dim != row.dim {
                return Err(fail(format!("repeated tensor {}", row.name)));
            }
            tensors[i] = row;
        }
    }
    Ok(())
}

pub(crate) fn inventory(body: &Path, g: &GgufFile) -> Result<TensorInventory> {
    crate::validate_file(g, &crate::shape::SHAPE_AGNES31_PRO_VQ).map_err(|e| fail(e.token()))?;
    let mut inv = TensorInventory::from_file(body, g)?;
    if inv.tensors.len() != BODY_TENSORS || inv.shards[0].size != BODY_BYTES {
        return Err(fail("body tensor count or size"));
    }

    let path = vision_path(body);
    let vg = GgufFile::open(&path)?;
    let vision = TensorInventory::from_file(&path, &vg)?;
    if vg.get_string("general.source.revision") != Some(REVISION)
        || vision.tensors.len() != VISION_TENSORS
        || vision.shards[0].size != VISION_BYTES
    {
        return Err(fail("vision tower"));
    }

    for mut one in parts(body)?.into_iter().chain([vision]) {
        let last = inv.shards.last().ok_or(GgufError::TooSmall)?;
        let base = last
            .base
            .checked_add(align_up(last.size, inv.page))
            .ok_or(TensorError::Overflow)?;
        for t in &mut one.tensors {
            t.shard = inv.shards.len() as u32;
            t.abs_offset = base
                .checked_add(t.abs_offset)
                .ok_or(TensorError::Overflow)?;
        }
        one.shards[0].base = base;
        inv.shards.append(&mut one.shards);
        inv.tensors.append(&mut one.tensors);
    }
    share_loops(&mut inv.tensors)?;
    Ok(inv)
}

/// One hyper-connection visit packed in S8 (C `ds4_agnes_visit_bytes`).
const VISIT_BYTES: u64 = 7_157_760;

/// Bytes the device holds while serving text: the body without its repeated
/// blocks, the expert parts and the vision tower. Agnes's graph leaves the
/// token table in the file and packs the hyper-connections.
pub(crate) fn resident_bytes(body: &Path) -> Option<u64> {
    let g = GgufFile::open(body).ok()?;
    if !owns(&g) {
        return None;
    }
    let unique = (0..BLOCKS).filter(|&il| source(il) == il).count() as u64;
    let part = std::fs::metadata(part_path(body, 0)).ok()?.len();
    let own = crate::serving_host::agnes_graph();
    let absent = |name: &str| {
        LOOP.clone()
            .any(|il| name.starts_with(&format!("blk.{il}.")))
            || own
                && (name == "token_embd.weight"
                    || name.contains(".hc_")
                    || name.starts_with("hc_input."))
    };
    let left: u64 = TensorInventory::from_file(body, &g)
        .ok()?
        .tensors
        .iter()
        .filter(|t| absent(&t.name))
        .map(|t| t.bytes)
        .sum();
    let visits = if own { 2 * unique + 1 } else { 0 };
    Some(BODY_BYTES - left + visits * VISIT_BYTES + unique * part + VISION_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_matches_the_format() {
        assert_eq!(
            [WORD_POS, RESIDUAL_POS, PAYLOAD],
            [25_728, 844_928, 1_152_128]
        );
        assert_eq!([MATRIX, RECORD], [1_155_072, 3_465_216]);
        let map: Vec<u32> = (0..BLOCKS).map(source).collect();
        assert_eq!(map[22..33], [22, 23, 20, 21, 22, 23, 20, 21, 22, 23, 32]);
        assert!(loops([map.clone(), map.clone()]));
        assert!(!loops([(0..BLOCKS).collect(), map]));
    }

    #[test]
    #[ignore = "set AGNES_MODEL_PATH to the release's common/body-q8_0.gguf"]
    fn release_inventory() {
        let body = PathBuf::from(std::env::var_os("AGNES_MODEL_PATH").expect("AGNES_MODEL_PATH"));
        let inv = TensorInventory::open(&body).unwrap();
        // Body, 48 parts and the vision tower.
        assert_eq!(inv.shards.len(), 50);
        let rows = BODY_TENSORS + VISION_TENSORS + BLOCKS as usize * (BOOKS + 1);
        assert_eq!(inv.tensors.len(), rows);
        let span = inv.find("blk.31.ffn_exps.weight").unwrap();
        assert_eq!(span.bytes + MATRIX - PAYLOAD, EXPERTS * RECORD);
        let first = inv.find("blk.23.ffn_exps.weight").unwrap();
        assert_eq!(span.abs_offset, first.abs_offset);

        // The body stores a repeated block again: its bytes must agree.
        let g = GgufFile::open(&body).unwrap();
        let stored = TensorInventory::from_file(&body, &g).unwrap();
        for t in &stored.tensors {
            let shared = inv.find(&t.name).unwrap();
            let [a, b] = [t.abs_offset, shared.abs_offset]
                .map(|at| &g.as_bytes()[at as usize..(at + t.bytes) as usize]);
            assert!(a == b, "{}", t.name);
        }
    }

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    // One expert of block 6: real headers and books over a sparse payload.
    fn part(dir: &Path, spoil: Option<u64>) -> PathBuf {
        use std::os::unix::fs::FileExt;
        let strings = [
            ("general.architecture", "qwen4exp"),
            ("agnes_vq.variant", "hVQ"),
            ("agnes_vq.part", "experts"),
            (
                "agnes_vq.source_revision",
                std::str::from_utf8(REVISION).unwrap(),
            ),
        ];
        let numbers = [
            ("general.alignment", ALIGN as u32),
            ("agnes_vq.format_version", 1),
            ("agnes_vq.layer", 6),
            ("agnes_vq.expert_count", 1),
            ("agnes_vq.expert_record_bytes", RECORD as u32),
        ];
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(9u64.to_le_bytes());
        out.extend(((strings.len() + numbers.len()) as u64).to_le_bytes());
        for (k, v) in strings {
            string(&mut out, k);
            out.extend(8u32.to_le_bytes());
            string(&mut out, v);
        }
        for (k, v) in numbers {
            string(&mut out, k);
            out.extend(4u32.to_le_bytes());
            out.extend(v.to_le_bytes());
        }

        let mut tensors = Vec::new();
        for p in PROJECTIONS {
            tensors.push((format!("blk.6.ffn_{p}_exps.ss_book"), BOOK, [4, WORDS]));
            let name = format!("blk.6.ffn_{p}_exps.ss_residual_book");
            tensors.push((name, BOOK, [4, RESIDUALS]));
        }
        for (i, p) in PROJECTIONS.into_iter().enumerate() {
            tensors.push((format!("blk.6.ffn_{p}_exps.0.weight"), HSS4, shape(i)));
        }
        let mut offsets = Vec::new();
        let mut offset = 0u64;
        for (name, typ, dims) in &tensors {
            offset = offset.next_multiple_of(ALIGN);
            offsets.push(offset);
            string(&mut out, name);
            out.extend(2u32.to_le_bytes());
            out.extend(dims[0].to_le_bytes());
            out.extend(dims[1].to_le_bytes());
            out.extend(typ.to_le_bytes());
            out.extend(offset.to_le_bytes());
            offset += if *typ == HSS4 {
                PAYLOAD
            } else {
                dims[0] * dims[1]
            };
        }

        let base = (out.len() as u64).next_multiple_of(ALIGN);
        let path = dir.join(format!("part-{}.gguf", spoil.unwrap_or(0)));
        let file = std::fs::File::create(&path).unwrap();
        file.write_all_at(&out, 0).unwrap();
        file.set_len(base + offset).unwrap();
        for p in 0..3 {
            // Distinct books per projection, so a swapped digest fails.
            let books = [
                vec![p as u8 + 1; 4 * WORDS as usize],
                vec![p as u8 + 9; 4 * RESIDUALS as usize],
            ];
            file.write_all_at(&books[0], base + offsets[2 * p]).unwrap();
            file.write_all_at(&books[1], base + offsets[2 * p + 1])
                .unwrap();
            let mut head = header(p, 48 + 2 * p as u32).to_vec();
            head.extend(Sha256::digest(books.concat()));
            file.write_all_at(&head, base + offsets[BOOKS + p]).unwrap();
        }
        if let Some(at) = spoil {
            file.write_all_at(&[0xff], base + offsets[BOOKS + 1] + at)
                .unwrap();
        }
        path
    }

    #[test]
    fn expert_part_headers_are_checked() {
        let dir = std::env::temp_dir().join(format!("ds4-agnes-part-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = part(&dir, None);
        let g = GgufFile::open(&path).unwrap();
        let inv = TensorInventory::from_file(&path, &g).unwrap();
        assert_eq!(inv.tensors[BOOKS].bytes, PAYLOAD);
        assert_eq!(
            inv.tensors[BOOKS + 2].abs_offset,
            inv.tensors[BOOKS].abs_offset + 2 * MATRIX
        );

        // A geometry field, the book id and the book digest.
        for at in [12, 28, 70] {
            let path = part(&dir, Some(at));
            let g = GgufFile::open(&path).unwrap();
            assert!(TensorInventory::from_file(&path, &g).is_err(), "byte {at}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
