//! Hy4.1-flash VQ release: one body GGUF, a row-read token embedding, SSD
//! Engram tables and one expert part per MoE layer.
//!
//! An expert matrix is an `HSS4` payload. Four weights are a 12-bit
//! magnitude codeword with four sign bits, plus a 4-bit residual codeword,
//! times one F16 gain per 128 columns:
//!
//!   W[r, 4j + d] = gain[r, 4j / 128] * (sign_d * C[word & 4095][d] + R[nibble][d])
//!
//!   part:  [six books][expert 0: gate up down][expert 1] ... [expert 511]
//!                      `------- RECORD -------'   matrices on 4 KiB bounds
//!
//! The inventory names a layer's 1,536 matrices as one span: the layer stays
//! one device range and a kernel finds expert e at e * RECORD.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::release::{check_size, fail, pinned, PartFile};
use super::Recipe;
use crate::tensors::{align_up, TensorInfo};
use crate::{GgufError, GgufFile, TensorError, TensorInventory};

pub(super) const FORMAT: &str = "hy41-vq-release";
// Public release f881ea63.
const MANIFEST_SHA: &str = "00a1d4e58f317826c721358517cf94c9b3423e221c30df6d71dd5c764215022e";
const BODY_TENSORS: usize = 1263;
const EMBEDDING: &str = "common/embed-tokens-bf16.gguf";

/// GGUF type ids: the matrix payload and an E4M3 codebook.
pub(crate) const HSS4: u32 = 0x4853_5334;
pub(crate) const BOOK: u32 = 0x4751_4638;
const ALIGN: u64 = 4096;
const DIM: u64 = 1536;
const EXPERTS: u64 = 512;
const LAYERS: std::ops::RangeInclusive<u32> = 1..=41;
const WORDS: u64 = 4096;
const RESIDUALS: u64 = 16;
const GROUP: u64 = 128;
const HEADER: u64 = 128;
// One matrix: header, F16 gains, u16 words, residual nibbles.
const WORD_POS: u64 = HEADER + 2 * DIM * (DIM / GROUP);
const NIBBLE_POS: u64 = WORD_POS + 2 * DIM * (DIM / 4);
const PAYLOAD: u64 = NIBBLE_POS + DIM * (DIM / 8);
const MATRIX: u64 = PAYLOAD.next_multiple_of(ALIGN);
const RECORD: u64 = 3 * MATRIX;
// Gate, up and down each lead with a magnitude and a residual book.
const PROJECTIONS: [&str; 3] = ["gate", "up", "down"];
const BOOKS: usize = 2 * PROJECTIONS.len();

type Result<T> = std::result::Result<T, TensorError>;

#[derive(Deserialize)]
struct ExpertPart {
    layer: u32,
    file: String,
    bytes: u64,
}

#[derive(Deserialize)]
struct Coding {
    payload: String,
    expert_record_bytes: u64,
    expert_parts: Vec<ExpertPart>,
}

#[derive(Deserialize)]
struct Variants {
    #[serde(rename = "hVQ")]
    hvq: Coding,
}

#[derive(Deserialize)]
struct CommonFile {
    #[serde(flatten)]
    file: PartFile,
    role: String,
}

#[derive(Deserialize)]
struct Common {
    files: Vec<CommonFile>,
}

#[derive(Deserialize)]
struct Table {
    file: String,
    file_bytes: u64,
}

#[derive(Deserialize)]
struct Tables {
    tables: Vec<Table>,
}

#[derive(Deserialize)]
struct Body {
    file: String,
    bytes: u64,
}

#[derive(Deserialize)]
pub(super) struct Release {
    format: String,
    variants: Variants,
    common: Common,
    engram: Tables,
    bodies: BTreeMap<String, Body>,
    default_body: String,
}

impl Release {
    pub(super) fn load(root: &Path) -> Result<Self> {
        let bytes = pinned(&root.join(super::release::MANIFEST), MANIFEST_SHA)?;
        let release: Release = serde_json::from_slice(&bytes).map_err(|e| fail(e.to_string()))?;
        let coding = &release.variants.hvq;
        if release.format != FORMAT
            || coding.payload != "HSS4"
            || coding.expert_record_bytes != RECORD
            || !coding.expert_parts.iter().map(|p| p.layer).eq(LAYERS)
        {
            return Err(fail("release format"));
        }
        Ok(release)
    }

    /// A body file's own path selects it; the directory serves the default.
    fn body(&self, path: &Path) -> Result<(&Body, Recipe)> {
        let name = if path.is_dir() {
            self.default_body.as_str()
        } else {
            path.file_name().and_then(|n| n.to_str()).unwrap_or("")
        };
        let body = self.bodies.get(name).ok_or_else(|| fail("trunk body"))?;
        let recipe = match name {
            "body-q8_0.gguf" => Recipe::Vq,
            "body-q8_0-all.gguf" => Recipe::VqQ8,
            _ => return Err(fail("trunk body")),
        };
        Ok((body, recipe))
    }

    pub(super) fn recipe(&self, path: &Path) -> Result<Recipe> {
        Ok(self.body(path)?.1)
    }

    pub(super) fn body_path(&self, root: &Path, path: &Path) -> Result<PathBuf> {
        Ok(root.join(&self.body(path)?.0.file))
    }

    /// The body and every expert part stay on the device.
    pub(super) fn trunk_bytes(&self, path: &Path) -> Result<u64> {
        let experts = self.variants.hvq.expert_parts.iter();
        Ok(self.body(path)?.0.bytes + experts.map(|p| p.bytes).sum::<u64>())
    }

    pub(super) fn tables(&self, root: &Path) -> Vec<PathBuf> {
        let tables = self.engram.tables.iter();
        tables.map(|t| root.join(&t.file)).collect()
    }

    fn embedding(&self) -> Result<&PartFile> {
        let mut files = self.common.files.iter();
        files
            .find(|f| f.role == "embedding" && f.file.path == EMBEDDING)
            .map(|f| &f.file)
            .ok_or_else(|| fail("token embedding entry"))
    }
}

fn random_access(file: &[u8]) {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::madvise(file.as_ptr() as *mut _, file.len(), libc::MADV_RANDOM);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

/// The first 64 bytes every matrix of one projection starts with; the
/// book digest and the payload digest follow.
fn header(book: u32) -> [u8; 64] {
    let mut h = [0; 64];
    h[..4].copy_from_slice(b"HSS4");
    h[4..6].copy_from_slice(&1u16.to_le_bytes());
    h[6] = 12;
    h[7] = 4;
    let fields = [DIM, DIM, WORDS, RESIDUALS, GROUP, u64::from(book)];
    for (i, v) in fields.into_iter().enumerate() {
        h[8 + 4 * i..12 + 4 * i].copy_from_slice(&(v as u32).to_le_bytes());
    }
    for (i, v) in [HEADER, WORD_POS, NIBBLE_POS, PAYLOAD]
        .into_iter()
        .enumerate()
    {
        h[32 + 8 * i..40 + 8 * i].copy_from_slice(&v.to_le_bytes());
    }
    h
}

/// Check every span before giving an offset to native, including when
/// inspecting a lone part. Payload digests are left to `sha256sum -c`.
pub(crate) fn part_layout(g: &GgufFile, tensors: &mut [TensorInfo], data_pos: u64) -> Result<()> {
    let layer = g.get_u32("hy41_vq.layer").unwrap_or(0);
    let experts = u64::from(g.get_u32("hy41_vq.expert_count").unwrap_or(0));
    if g.alignment != ALIGN
        || g.split_count() > 1
        || g.get_string("general.architecture") != Some(super::ARCH)
        || g.get_u32("hy41_vq.format_version") != Some(1)
        || g.get_string("hy41_vq.variant") != Some(b"hVQ")
        || g.get_string("hy41_vq.part") != Some(b"experts")
        || g.get_string("hy41_vq.source_revision") != Some(super::SOURCE_41)
        || u64::from(g.get_u32("hy41_vq.expert_record_bytes").unwrap_or(0)) != RECORD
        || !LAYERS.contains(&layer)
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
                [DIM, DIM],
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
        if data[..64] != header(book) || data[64..96] != digests[projection] {
            return Err(fail(format!("HSS4 header {}", t.name)));
        }
    }
    // The last matrix is not padded.
    if end != file.len() as u64 {
        return Err(fail("expert part length"));
    }
    Ok(())
}

/// One part as native binds it: six books and the span of its matrices.
fn layer_part(path: &Path, bytes: u64) -> Result<TensorInventory> {
    let g = GgufFile::open(path)?;
    let mut inv = TensorInventory::from_file(path, &g)?;
    if g.as_bytes().len() as u64 != bytes
        || u64::from(g.get_u32("hy41_vq.expert_count").unwrap_or(0)) != EXPERTS
    {
        return Err(fail(format!("incomplete {}", path.display())));
    }
    let layer = g.get_u32("hy41_vq.layer").unwrap_or(0);
    let first = inv.tensors[BOOKS].clone();
    let mut dim = [0; crate::tensors::MAX_DIMS as usize];
    dim[..3].copy_from_slice(&[DIM, DIM, 3 * EXPERTS]);
    inv.tensors.truncate(BOOKS);
    inv.tensors.push(TensorInfo {
        name: format!("blk.{layer}.ffn_exps.weight"),
        ndim: 3,
        dim,
        elements: DIM * DIM * 3 * EXPERTS,
        // Every record but the unpadded last one.
        bytes: EXPERTS * RECORD - (MATRIX - PAYLOAD),
        ..first
    });
    Ok(inv)
}

pub(super) fn inventory(root: &Path, path: &Path) -> Result<TensorInventory> {
    let release = Release::load(root)?;
    super::release::table_manifest(root, super::Release::Hy41)?;
    for t in &release.engram.tables {
        let file = PartFile {
            path: t.file.clone(),
            bytes: t.file_bytes,
        };
        check_size(root, &file)?;
    }
    let (body, _) = release.body(path)?;
    let shard = root.join(&body.file);
    let g = GgufFile::open(&shard)?;
    super::validate(&g).map_err(|e| fail(e.token()))?;
    let mut inv = TensorInventory::from_file(&shard, &g)?;
    if inv.tensors.len() != BODY_TENSORS || inv.shards[0].size != body.bytes {
        return Err(fail("trunk body tensor count or size"));
    }

    // 41 parts of 1,542 headers each, read from wherever the drive holds them.
    const READERS: usize = 8;
    let parts = &release.variants.hvq.expert_parts;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let worker = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(part) = parts.get(i) else {
                return Ok(done);
            };
            let one = layer_part(&root.join(&part.file), part.bytes)?;
            if one.tensors[0].name != format!("blk.{}.ffn_gate_exps.ss_book", part.layer) {
                return Err(fail(format!("layer of {}", part.file)));
            }
            done.push((i, one));
        }
    };
    let mut layers = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..READERS).map(|_| scope.spawn(worker)).collect();
        jobs.into_iter()
            .map(|job| {
                job.join()
                    .map_err(|_| fail("expert part reader panicked"))?
            })
            .collect::<Result<Vec<_>>>()
    })?
    .concat();
    layers.sort_by_key(|(i, _)| *i);

    let embedding = check_size(root, release.embedding()?)?;
    let g = GgufFile::open(&embedding)?;
    if g.get_string("hy41_vq.part") != Some(b"embedding")
        || g.get_string("hy41_vq.residency") != Some(b"ssd-rows")
        || g.get_string("general.source.revision") != Some(super::SOURCE_41)
        || g.split_count() > 1
        || g.n_tensors != 1
    {
        return Err(fail("token embedding GGUF"));
    }
    let embed = TensorInventory::from_file(&embedding, &g)?;
    let t = &embed.tensors[0];
    if t.name != "token_embd.weight" || t.ndim != 2 || t.dim[..2] != [3072, 120832] || t.typ != 30 {
        return Err(fail("BF16 token embedding layout"));
    }

    for mut one in layers.into_iter().map(|(_, one)| one).chain([embed]) {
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
    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "set HY4_MODEL_PATH to the complete Hy4.1 release"]
    fn release_inventory() {
        let root = PathBuf::from(std::env::var_os("HY4_MODEL_PATH").expect("HY4_MODEL_PATH"));
        for body in [root.clone(), root.join("common/body-q8_0.gguf")] {
            let inv = TensorInventory::open(&body).unwrap();
            // Body, 41 parts of six books and a span, the embedding.
            assert_eq!(inv.shards.len(), 43);
            assert_eq!(inv.tensors.len(), BODY_TENSORS + 41 * (BOOKS + 1) + 1);
            let span = inv.find("blk.41.ffn_exps.weight").unwrap();
            assert_eq!(span.bytes + MATRIX - PAYLOAD, EXPERTS * RECORD);
            let layouts = super::super::layouts(super::super::Release::Hy41);
            assert_eq!(layouts.len(), inv.tensors.len());
        }
    }

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    // One expert of layer 6: real headers and books over a sparse payload.
    fn part(dir: &Path, spoil: Option<u64>) -> PathBuf {
        use std::os::unix::fs::FileExt;
        let strings = [
            ("general.architecture", "hy_v4_flash"),
            ("hy41_vq.variant", "hVQ"),
            ("hy41_vq.part", "experts"),
            (
                "hy41_vq.source_revision",
                "e08355106a4203e212bc512c809912a28d2509ff",
            ),
        ];
        let numbers = [
            ("general.alignment", ALIGN as u32),
            ("hy41_vq.format_version", 1),
            ("hy41_vq.layer", 6),
            ("hy41_vq.expert_count", 1),
            ("hy41_vq.expert_record_bytes", RECORD as u32),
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
        for p in PROJECTIONS {
            tensors.push((format!("blk.6.ffn_{p}_exps.0.weight"), HSS4, [DIM, DIM]));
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
            let mut head = header(48 + 2 * p as u32).to_vec();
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
        assert_eq!(
            [WORD_POS, NIBBLE_POS, PAYLOAD],
            [36_992, 1_216_640, 1_511_552]
        );
        assert_eq!([MATRIX, RECORD], [1_515_520, 4_546_560]);
        let dir = std::env::temp_dir().join(format!("ds4-hy41-part-{}", std::process::id()));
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
