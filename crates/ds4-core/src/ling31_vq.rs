//! Ling-3.1-flash VQ (`ling31_vq`, GVQ1 v1) is its own artifact contract.
//! Byte layout: Baekpica/Ling-3.1-flash-VQ-GGUF FORMAT.md at
//! c229b706131dcf200d4569cbfab1783aa9977301. GVQ1 matrices keep GLM's v1
//! geometry, but Ling stores exact zero rows as +0 gain, K4096 layers have
//! no high plane, and FP8 scales cover partial 128-blocks by ceil division.
//! Validate borrowed mmap spans; never expand experts or copy a part.

mod layout;
pub mod media;
mod model;
mod release;

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::gguf::GgufFile;
use crate::tensors::{TensorError, TensorInfo};

pub use release::Feature;

const ARCH: &[u8] = b"ling31_vq";
const VARIANT: &[u8] = b"ling31-vq8";
const SOURCE_MODEL: &[u8] = b"bailing_hybrid";
const RECIPE: &[u8] = b"ling31-vq8-mix8r13-60r12-mtp13-q4h-v1";
/// v2 (tools/ling31_vq_v2.py) re-encodes only the trunk part; the other
/// parts keep v1's bytes and recipe id.
const RECIPE_V2: &[u8] = b"ling31-vq8-mix8r13-60r12-mtp13-q4h-q8e-q4fg-v2";
/// Activation-calibrated 1019 checkpoint, with a host-read BF16 embedding.
const RECIPE_1019: &[u8] = b"ling31-1019-ivq8-all12-q4k-embssd-v1";
const SOURCE_1019: &str = "dddfee4bb43519a92761fbc5cefe3f0d3ff4aded";
/// Ling-3.2's media markers (tokenizer.json at SOURCE_32): Ling-3.0-VL's,
/// plus the video wrapper.
pub(crate) const IMAGE_PAD: i32 = crate::ling3vl::IMAGE_TOKEN as i32;
pub(crate) const VIDEO_PAD: i32 = crate::ling3vl::VIDEO_TOKEN as i32;
pub(crate) const VISION_START: i32 = crate::ling3vl::VISION_START_TOKEN as i32;
pub(crate) const VISION_END: i32 = crate::ling3vl::VISION_END_TOKEN as i32;
pub(crate) const VIDEO_START: i32 = 157_160;
pub(crate) const VIDEO_END: i32 = 157_161;
pub(crate) const MEDIA_TOKENS: [(i32, &str); 6] = [
    (IMAGE_PAD, "<|image_pad|>"),
    (VIDEO_PAD, "<|video_pad|>"),
    (VISION_START, "<|vision_start|>"),
    (VISION_END, "<|vision_end|>"),
    (VIDEO_START, "<|video_start|>"),
    (VIDEO_END, "<|video_end|>"),
];

/// Ling-3.2-flash keeps the 1019 tensor set under its own architecture
/// string and adds a CLIP vision part (release role `vision`).
const ARCH_32: &[u8] = b"ling32_vq";
const VARIANT_32: &[u8] = b"ling32-vq8";
const SOURCE_MODEL_32: &[u8] = b"bailing_moe_v3_vl";
const RECIPE_32: &[u8] = b"ling32-hvq8-all12-q4k-visbf16-embssd-v1";
const SOURCE_32: &str = "e3042e5f03c61d012b1574a0956bb03b16f464fc";
/// Ling-3.3-flash: CSA attention, no MTP block, 12- or 13-bit experts per
/// layer and a bundled DSpark drafter (release role `drafter`).
const ARCH_33: &[u8] = b"ling33_vq";
const VARIANT_33: &[u8] = b"ling33-vq8";
const RECIPE_33: &[u8] = b"ling33-hvq8-r12x60-r13x8-q4k-dspark3-visbf16-embssd-v1";
const SOURCE_33: &str = "dc830a57e4d00d675978946b7a48f33115a6af6c";
/// Revisions of inclusionAI/Ling-3.3-flash-dspark a release's drafter parts
/// may come from. The trunk does not depend on which one.
const DRAFTERS_33: [&str; 2] = [
    "75169994ab632375fed7c84011b090390ab04abc",
    "5f452e1905d30e78829b2fb0b3bdd9ad461c80db",
];
/// `default` (13-bit books on the layers the release lists) or `all12`,
/// which maps the 12-bit alternates of those layers and frees 0.94 GiB.
const PROFILE_ENV: &str = "DS4_LING33_PROFILE";
const EMBEDDING: &str = "model.word_embeddings.weight";
const ALIGN: u64 = 128;
const HEADER: u64 = 128;
const VECTOR: u8 = 8;
const FORMAT_VERSION: u32 = 1;
const FP8: u32 = 0x4751_4638;
const CODEBOOK: u32 = 0x4756_4342;
const VQ: u32 = 0x4756_5138;
const F32: u32 = 0;
const BF16: u32 = 30;
const Q4_K: u32 = 12;
const Q4_BLOCK: u64 = 256;
const Q4_BYTES: u64 = 144;
const Q8_0: u32 = 8;
const Q8_BLOCK: u64 = 32;
const Q8_BYTES: u64 = 34;
const SCALE_BLOCK: u64 = 128;

type Result<T> = std::result::Result<T, TensorError>;

thread_local! {
    /// Set while the release reader parses a part: its O_DIRECT hashing
    /// pass checks Q4_K scales and FP8 weights, so the map never streams.
    static STREAMED: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with the whole-tensor content scans left to the caller's stream.
pub(super) fn streamed<T>(f: impl FnOnce() -> T) -> T {
    STREAMED.with(|s| s.set(true));
    let out = f();
    STREAMED.with(|s| s.set(false));
    out
}

/// E4M3FN NaN encodings are rejected in the source weights.
pub(super) fn fp8_finite(bytes: &[u8]) -> bool {
    !bytes.iter().any(|x| x & 0x7f == 0x7f)
}

/// Stored types of the embedding, KDA output gates and decay projections.
fn recipe_types(recipe: &[u8]) -> Option<(u32, u32, u32)> {
    match recipe {
        RECIPE => Some((BF16, FP8, FP8)),
        RECIPE_V2 => Some((Q8_0, Q4_K, Q4_K)),
        RECIPE_1019 | RECIPE_32 | RECIPE_33 => Some((BF16, Q4_K, Q4_K)),
        _ => None,
    }
}

/// GGUF architecture, release format and source model type of a recipe.
fn identity(recipe: &[u8]) -> Option<(&'static [u8], &'static [u8], &'static [u8])> {
    match recipe {
        RECIPE | RECIPE_V2 | RECIPE_1019 => Some((ARCH, VARIANT, SOURCE_MODEL)),
        RECIPE_32 => Some((ARCH_32, VARIANT_32, SOURCE_MODEL_32)),
        RECIPE_33 => Some((ARCH_33, VARIANT_33, SOURCE_MODEL_32)),
        _ => None,
    }
}

/// Recipes with K4096 books in every layer.
pub(super) fn all12(recipe: &[u8]) -> bool {
    matches!(recipe, RECIPE_1019 | RECIPE_32)
}

/// Recipes with a host-read BF16 embedding part.
pub(super) fn embedding_part(recipe: &[u8]) -> bool {
    all12(recipe) || recipe == RECIPE_33
}

/// Recipes with a CLIP vision part.
pub(super) fn has_vision(recipe: &[u8]) -> bool {
    matches!(recipe, RECIPE_32 | RECIPE_33)
}

/// The GGUF role of the optional draft parts.
pub(super) fn draft_role(recipe: &[u8]) -> &'static str {
    if recipe == RECIPE_33 {
        "drafter"
    } else {
        "mtp"
    }
}

/// A release recipe and the recipes its parts may carry: the v2 trunk part
/// beside unchanged v1 parts.
pub(super) fn part_recipe_ok(release: &[u8], part: &[u8]) -> bool {
    recipe_types(release).is_some() && (part == release || (release == RECIPE_V2 && part == RECIPE))
}

fn source_revision(recipe: &[u8]) -> Option<&'static str> {
    match recipe {
        RECIPE | RECIPE_V2 => Some("a4ccd6b45c002ddb236f9cb77d52cc427482bf19"),
        RECIPE_1019 => Some(SOURCE_1019),
        RECIPE_32 => Some(SOURCE_32),
        RECIPE_33 => Some(SOURCE_33),
        _ => None,
    }
}

/// The f16 scale at the start of a Q8_0 block is finite.
pub(super) fn q8_scale_finite(scale: &[u8]) -> bool {
    u16::from_le_bytes([scale[0], scale[1]]) & 0x7c00 != 0x7c00
}

/// Both f16 scales (d, dmin) at the start of a Q4_K block are finite.
pub(super) fn q4_scales_finite(scales: &[u8]) -> bool {
    scales[..4]
        .chunks_exact(2)
        .all(|s| u16::from_le_bytes([s[0], s[1]]) & 0x7c00 != 0x7c00)
}

pub(super) fn open_dir(
    path: &std::path::Path,
    feature: Feature,
) -> Result<crate::tensors::TensorInventory> {
    release::open_dir(path, feature)
}

/// A directory whose `release.json` names this format.
pub(super) fn is_release(path: &std::path::Path) -> bool {
    release::is_release(path)
}

pub(super) fn identify(
    path: &std::path::Path,
) -> std::result::Result<crate::Identified, crate::IdentifyError> {
    model::identify(path)
}

pub(super) fn layouts(variant: crate::Variant) -> Vec<crate::LayoutSpec> {
    layout::layouts(variant)
}

pub(super) fn asset(root: &std::path::Path, name: &str) -> Result<Vec<u8>> {
    release::asset(root, name)
}

/// MTP drafting needs its part mapped: `--mtp-draft N` (N > 1) or
/// DS4_LING31_MTP=1, unless DS4_MTP_SPEC_DISABLE=1 (native ds4_engine_has_mtp).
pub(super) fn feature(draft: i32) -> Feature {
    let env = |name| std::env::var(name).ok();
    let requested = draft > 1 || env("DS4_LING31_MTP").as_deref() == Some("1");
    if requested && env("DS4_MTP_SPEC_DISABLE").as_deref() != Some("1") {
        Feature::Mtp
    } else {
        Feature::Trunk
    }
}

/// The release's verified CLIP part; None for the text-only releases.
pub(super) fn vision_part(root: &std::path::Path) -> Result<Option<std::path::PathBuf>> {
    release::vision_part(root)
}

pub(super) fn part_bytes(root: &std::path::Path, feature: Feature) -> Result<u64> {
    release::part_bytes(root, feature)
}

pub(super) fn metadata(root: &std::path::Path) -> Result<GgufFile> {
    Ok(GgufFile::open(&release::first_part(root)?)?)
}

pub(super) fn validate_inventory(
    shape: crate::Shape,
    inventory: &crate::TensorInventory,
) -> std::result::Result<(), crate::ValidateError> {
    let plan = crate::BindPlan::resolve(shape, inventory);
    let found = plan.slots.iter().filter(|s| s.tensor.is_some()).count();
    // The optional MTP or DSpark parts arrive together or not at all;
    // FP8 scales are optional on their own (layout::native).
    let block: HashSet<String> = layouts(shape.variant)
        .into_iter()
        .filter(|s| matches!(s.class, crate::TypeClass::OptionalExact(_)))
        .map(|s| s.name)
        .collect();
    let mtp = plan
        .slots
        .iter()
        .filter(|s| block.contains(&s.name))
        .map(|s| s.tensor.is_some())
        .collect::<HashSet<_>>();
    if found != inventory.tensors.len() || mtp.len() != 1 {
        return Err(crate::ValidateError::Token(
            "Ling-3.1 VQ tensor set mismatch",
        ));
    }
    crate::validate_layouts(&plan)
        .map_err(|e| crate::ValidateError::TokenKey("Ling-3.1 VQ tensor layout", e.to_string()))
}

fn fail(reason: &'static str) -> TensorError {
    TensorError::Ling31Vq(reason)
}

fn span(data: &[u8], start: u64, len: u64) -> Result<&[u8]> {
    let end = start.checked_add(len).ok_or(TensorError::Overflow)?;
    let start = usize::try_from(start).map_err(|_| TensorError::Overflow)?;
    let end = usize::try_from(end).map_err(|_| TensorError::Overflow)?;
    data.get(start..end).ok_or(TensorError::OutsideFile)
}

fn align(value: u64) -> Result<u64> {
    value
        .checked_add(ALIGN - 1)
        .map(|n| n / ALIGN * ALIGN)
        .ok_or(TensorError::Overflow)
}

fn zeros(data: &[u8], start: u64, end: u64) -> Result<()> {
    if end < start || span(data, start, end - start)?.iter().any(|&x| x != 0) {
        return Err(fail("nonzero padding"));
    }
    Ok(())
}

fn u32_at(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(data[off..off + 4].try_into().unwrap())
}

fn u64_at(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(data[off..off + 8].try_into().unwrap())
}

fn ceil_blocks(n: u64) -> u64 {
    n.div_ceil(SCALE_BLOCK)
}

/// GVQ1 matrix header (FORMAT.md "Matrix byte layout"). K4096 rows carry
/// 12-bit indices only; K8192 adds the separate 13th-bit plane.
struct Header {
    k: u32,
    book: u32,
    size: u64,
}

impl Header {
    fn parse(data: &[u8], tensor: &TensorInfo) -> Result<Self> {
        let h = span(data, tensor.abs_offset, HEADER)?;
        let rows = u64::from(u32_at(h, 8));
        let cols = u64::from(u32_at(h, 12));
        let k = u32_at(h, 16);
        if &h[..4] != b"GVQ1"
            || h[4..6] != [1, 0]
            || h[7] != VECTOR
            || !matches!(k, 4096 | 8192)
            || h[6] != if k == 4096 { 12 } else { 13 }
            // The release stores E4M3FN books only; F16 books are a converter control.
            || u32_at(h, 20) != 1
            || u32_at(h, 28) != 0
            || rows == 0
            || cols == 0
            || cols % 64 != 0
            || tensor.ndim != 2
            || tensor.dim[..2] != [cols, rows]
        {
            return Err(fail("invalid GVQ1 header/shape"));
        }
        let elems = rows.checked_mul(cols).ok_or(TensorError::Overflow)?;
        let main = align(HEADER + 2 * rows)?;
        let main_end = main
            .checked_add(elems / 16 * 3)
            .ok_or(TensorError::Overflow)?;
        // The high plane has its own row stride (cols/64), not main's 3*cols/16.
        let plane = if k == 8192 { align(main_end)? } else { 0 };
        let end = if plane != 0 {
            plane.checked_add(elems / 64).ok_or(TensorError::Overflow)?
        } else {
            main_end
        };
        let size = align(end)?;
        if [u64_at(h, 32), u64_at(h, 40), u64_at(h, 48), u64_at(h, 56)]
            != [HEADER, main, plane, size]
        {
            return Err(fail("noncanonical GVQ1 offsets"));
        }
        let payload = span(data, tensor.abs_offset, size)?;
        for gain in span(payload, HEADER, 2 * rows)?.chunks_exact(2) {
            let bits = u16::from_le_bytes(gain.try_into().unwrap());
            // +0 is the Ling zero-row encoding; -0 and negatives are invalid.
            if bits & 0x8000 != 0 || bits & 0x7c00 == 0x7c00 {
                return Err(fail("negative/nonfinite row gain"));
            }
        }
        zeros(payload, HEADER + 2 * rows, main)?;
        if plane != 0 {
            zeros(payload, main_end, plane)?;
        }
        zeros(payload, end, size)?;
        Ok(Self {
            k,
            book: u32_at(h, 24),
            size,
        })
    }
}

fn object(g: &GgufFile, key: &str) -> Result<Map<String, Value>> {
    let Some(bytes) = g.get_string(key) else {
        return Err(fail("missing link metadata"));
    };
    match serde_json::from_slice(bytes) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(fail("invalid link object")),
    }
}

fn raw<'a>(data: &'a [u8], tensor: &TensorInfo) -> Result<&'a [u8]> {
    span(data, tensor.abs_offset, tensor.bytes)
}

fn validate_books(g: &GgufFile, tensors: &[TensorInfo], headers: &[(usize, Header)]) -> Result<()> {
    let links = object(g, "ling_vq.codebooks")?;
    let by_name: HashMap<_, _> = tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let mut used = HashSet::new();
    let mut hashes = HashMap::new();
    for (i, header) in headers {
        let id = header.book.to_string();
        let name = links
            .get(&id)
            .and_then(Value::as_str)
            .ok_or(fail("missing codebook link"))?;
        let book = by_name.get(name).ok_or(fail("missing codebook tensor"))?;
        if book.typ != CODEBOOK
            || book.ndim != 2
            || book.dim[..2] != [u64::from(VECTOR), u64::from(header.k)]
        {
            return Err(fail("codebook type/shape"));
        }
        let hash = match hashes.get(name) {
            Some(hash) => *hash,
            None => {
                let bytes = raw(g.as_bytes(), book)?;
                // E4M3FN signed NaNs 0x7f/0xff are rejected (FORMAT.md).
                if bytes.iter().any(|x| x & 0x7f == 0x7f) {
                    return Err(fail("nonfinite codebook"));
                }
                let hash: [u8; 32] = Sha256::digest(bytes).into();
                hashes.insert(name, hash);
                hash
            }
        };
        // The payload digest (header 96..128) is the converter's own check:
        // release.json's file SHA256 already covers every payload byte.
        if raw(g.as_bytes(), &tensors[*i])?[64..96] != hash {
            return Err(fail("codebook checksum"));
        }
        used.insert(id);
    }
    if used.len() != links.len()
        || tensors
            .iter()
            .any(|t| t.typ == CODEBOOK && !hashes.contains_key(t.name.as_str()))
    {
        return Err(fail("unused codebook/link"));
    }
    Ok(())
}

fn validate_native(g: &GgufFile, tensors: &[TensorInfo]) -> Result<()> {
    let by_name: HashMap<_, _> = tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let scales = object(g, "ling_vq.fp8_scales")?;
    let mut seen = 0;
    for t in tensors.iter().filter(|t| t.typ == FP8) {
        let name = scales
            .get(&t.name)
            .and_then(Value::as_str)
            .ok_or(fail("missing FP8 scale link"))?;
        let scale = by_name.get(name).ok_or(fail("missing FP8 scale tensor"))?;
        // Scale grid [ceil(R/128), ceil(C/128)]: [576,4096] has [5,32].
        if t.ndim != 2
            || scale.typ != F32
            || scale.ndim != 2
            || scale.dim[..2] != [ceil_blocks(t.dim[0]), ceil_blocks(t.dim[1])]
        {
            return Err(fail("FP8 scale type/shape"));
        }
        // weight_scale_inv is an original multiplicative F32 scale.
        for bytes in raw(g.as_bytes(), scale)?.chunks_exact(4) {
            let value = f32::from_le_bytes(bytes.try_into().unwrap());
            if !value.is_finite() || value <= 0.0 {
                return Err(fail("nonpositive/nonfinite FP8 scale"));
            }
        }
        if !STREAMED.with(Cell::get) && !fp8_finite(raw(g.as_bytes(), t)?) {
            return Err(fail("nonfinite FP8 weight"));
        }
        seen += 1;
    }
    if seen != scales.len() {
        return Err(fail("surplus FP8 scale links"));
    }
    // A scale whose weight a v2 recipe re-encoded must be gone.
    let linked: HashSet<&str> = scales.values().filter_map(Value::as_str).collect();
    if tensors
        .iter()
        .any(|t| t.name.ends_with(".weight_scale_inv") && !linked.contains(t.name.as_str()))
    {
        return Err(fail("orphan FP8 scale"));
    }
    Ok(())
}

fn part_metadata(g: &GgufFile) -> Result<()> {
    let recipe = g.get_string("ling_vq.recipe_id").unwrap_or_default();
    let Some((arch, variant, source)) = identity(recipe) else {
        return Err(fail("unsupported format/version/recipe/alignment"));
    };
    let role = g.get_string("ling_vq.part_role").unwrap_or_default();
    if g.get_string("general.architecture") != Some(arch)
        || g.alignment != ALIGN
        || g.get_u32("ling_vq.format_version") != Some(FORMAT_VERSION)
        || g.get_string("ling_vq.variant") != Some(variant)
        || g.get_string("ling_vq.source_model_type") != Some(source)
        || !(matches!(role, b"trunk" | b"embedding") || role == draft_role(recipe).as_bytes())
        || g.split_count() > 1
    {
        return Err(fail("unsupported format/version/recipe/alignment"));
    }
    let mut keys = HashSet::new();
    for entry in g.kv_entries() {
        let key = g.key_bytes(entry);
        if !keys.insert(key) || key.starts_with(b"glm_vq.") || key.starts_with(b"split.") {
            return Err(fail("duplicate/foreign metadata"));
        }
    }
    Ok(())
}

/// Whether this part opts into the Ling validator (and out of GLM's).
/// A vision part is a plain CLIP file that the release hashes whole.
pub(super) fn requested(g: &GgufFile) -> bool {
    let arch = g.get_string("general.architecture");
    if arch == Some(b"clip") {
        return false;
    }
    matches!(arch, Some(ARCH) | Some(ARCH_32) | Some(ARCH_33))
        || g.kv_entries()
            .iter()
            .any(|e| g.key_bytes(e).starts_with(b"ling_vq."))
}

/// One independent part: metadata, sizes, geometry, links and padding.
pub(super) fn validate_part(
    g: &GgufFile,
    tensors: &mut [TensorInfo],
    dir_end: usize,
    data_pos: u64,
) -> Result<()> {
    part_metadata(g)?;
    let mut names = HashSet::new();
    let mut headers = Vec::new();
    for (i, t) in tensors.iter_mut().enumerate() {
        if !names.insert(t.name.clone())
            || t.ndim > 4
            || t.dim[..t.ndim as usize].contains(&0)
            || t.rel_offset % ALIGN != 0
        {
            return Err(fail("invalid tensor name/shape/alignment"));
        }
        t.bytes = match t.typ {
            F32 => t.elements.checked_mul(4).ok_or(TensorError::Overflow)?,
            BF16 => t.elements.checked_mul(2).ok_or(TensorError::Overflow)?,
            FP8 | CODEBOOK => t.elements,
            Q4_K => {
                if t.ndim != 2 || t.dim[0] % Q4_BLOCK != 0 {
                    return Err(fail("unsupported Q4_K shape"));
                }
                t.elements
                    .checked_div(Q4_BLOCK)
                    .and_then(|n| n.checked_mul(Q4_BYTES))
                    .ok_or(TensorError::Overflow)?
            }
            Q8_0 => {
                if t.ndim != 2 || t.dim[0] % Q8_BLOCK != 0 {
                    return Err(fail("unsupported Q8_0 shape"));
                }
                t.elements
                    .checked_div(Q8_BLOCK)
                    .and_then(|n| n.checked_mul(Q8_BYTES))
                    .ok_or(TensorError::Overflow)?
            }
            VQ => {
                let header = Header::parse(g.as_bytes(), t)?;
                let bytes = header.size;
                headers.push((i, header));
                bytes
            }
            _ => return Err(fail("unsupported tensor type")),
        };
        let bytes = raw(g.as_bytes(), t)?;
        if t.typ == Q4_K && !STREAMED.with(Cell::get) {
            for block in bytes.chunks_exact(Q4_BYTES as usize) {
                if !q4_scales_finite(block) {
                    return Err(fail("nonfinite Q4_K scale"));
                }
            }
        }
        if t.typ == Q8_0 && !STREAMED.with(Cell::get) {
            for block in bytes.chunks_exact(Q8_BYTES as usize) {
                if !q8_scale_finite(block) {
                    return Err(fail("nonfinite Q8_0 scale"));
                }
            }
        }
    }
    zeros(g.as_bytes(), dir_end as u64, data_pos)?;
    let mut order: Vec<_> = tensors.iter().collect();
    order.sort_unstable_by_key(|t| t.abs_offset);
    let mut end = data_pos;
    for tensor in order {
        if tensor.abs_offset != align(end)? {
            return Err(fail("gap/overlap"));
        }
        zeros(g.as_bytes(), end, tensor.abs_offset)?;
        end = tensor
            .abs_offset
            .checked_add(tensor.bytes)
            .ok_or(TensorError::Overflow)?;
    }
    if end != g.as_bytes().len() as u64 {
        return Err(fail("trailing/missing bytes"));
    }
    validate_books(g, tensors, &headers)?;
    validate_recipe(g, tensors)?;
    validate_native(g, tensors)
}

// The part's recipe fixes the embedding and KDA f/g types the layout leaves
// open (layout::native).
fn validate_recipe(g: &GgufFile, tensors: &[TensorInfo]) -> Result<()> {
    let recipe = g.get_string("ling_vq.recipe_id").unwrap_or_default();
    if g.get_string("ling_vq.part_role") == Some(b"embedding")
        && (!embedding_part(recipe) || tensors.len() != 1 || tensors[0].name != EMBEDDING)
    {
        return Err(fail("embedding part contract"));
    }
    for tensor in tensors.iter().filter(|t| t.typ == CODEBOOK) {
        let layer = book_layer(&tensor.name).ok_or(fail("codebook layer"))?;
        let expected = if recipe == RECIPE_33 {
            // Each expert part names its layer and width; release.json pins both.
            if g.get_u32("ling_vq.layer") != Some(layer) {
                return Err(fail("codebook layer"));
            }
            match g.get_u32("ling_vq.index_bits") {
                Some(bits @ 12..=13) => 1 << bits,
                _ => return Err(fail("codebook precision differs from recipe")),
            }
        } else if all12(recipe) {
            4096
        } else {
            layout::codewords(layer)
        };
        if tensor.dim[1] != expected {
            return Err(fail("codebook precision differs from recipe"));
        }
        let last = if recipe == RECIPE_33 {
            layout::TRUNK + layout::DRAFT_LAYERS - 1
        } else {
            layout::MTP
        };
        if !(4..=last).contains(&layer) {
            return Err(fail("unsupported codebook precision"));
        }
    }
    recipe_tensor_types(
        g.get_string("ling_vq.recipe_id").unwrap_or_default(),
        tensors,
    )
}

/// The expert layer a codebook serves; DSpark block `b` is `TRUNK + b`.
pub(super) fn book_layer(name: &str) -> Option<u32> {
    let name = name.strip_suffix(".mlp.vq_codebook")?;
    if let Some(block) = name.strip_prefix("dspark.layers.") {
        return Some(layout::TRUNK + block.parse::<u32>().ok()?);
    }
    name.strip_prefix("model.layers.")?.parse().ok()
}

fn recipe_tensor_types(recipe: &[u8], tensors: &[TensorInfo]) -> Result<()> {
    let (embedding, gate, decay) = recipe_types(recipe).ok_or(fail("unknown recipe"))?;
    for t in tensors {
        let kda = |role| {
            t.name
                .strip_prefix("model.layers.")
                .and_then(|n| n.split_once('.'))
                .is_some_and(|(il, rest)| rest == role && kda_layer(il))
        };
        let want = if t.name == "model.word_embeddings.weight" {
            embedding
        } else if kda("attention.g_proj.weight") {
            gate
        } else if kda("attention.f_proj.weight") {
            decay
        } else {
            continue;
        };
        if t.typ != want {
            return Err(fail("tensor type differs from the recipe"));
        }
    }
    Ok(())
}

// MLA blocks also have attention.g_proj (their BF16 head gate).
fn kda_layer(il: &str) -> bool {
    il.parse::<u32>()
        .is_ok_and(|il| il < layout::TRUNK && !layout::is_mla(il))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, typ: u32) -> TensorInfo {
        TensorInfo {
            name: name.into(),
            ndim: 2,
            dim: [0; crate::tensors::MAX_DIMS as usize],
            typ,
            rel_offset: 0,
            abs_offset: 0,
            elements: 0,
            bytes: 0,
            shard: 0,
        }
    }

    // Each recipe pins the embedding and KDA f/g types; MLA head gates
    // (layer 7's g_proj) and other tensors are not the recipe's.
    #[test]
    fn recipes_pin_their_types() {
        let v1 = [
            tensor("model.word_embeddings.weight", BF16),
            tensor("model.layers.0.attention.f_proj.weight", FP8),
            tensor("model.layers.0.attention.g_proj.weight", FP8),
            tensor("model.layers.7.attention.g_proj.weight", BF16),
            tensor("model.layers.72.attention.g_proj.weight", FP8),
        ];
        assert!(recipe_tensor_types(RECIPE, &v1).is_ok());
        assert!(recipe_tensor_types(RECIPE_V2, &v1).is_err());
        let mut v2 = v1.clone();
        v2[0].typ = Q8_0;
        v2[2].typ = Q4_K;
        // A Q4_K gate beside an FP8 decay is no published recipe.
        assert!(recipe_tensor_types(RECIPE_V2, &v2).is_err());
        v2[1].typ = Q4_K;
        assert!(recipe_tensor_types(RECIPE_V2, &v2).is_ok());
        assert!(recipe_tensor_types(RECIPE, &v2).is_err());
        assert!(recipe_tensor_types(b"ling31-unknown", &v1).is_err());
        let mut all12 = v2.clone();
        all12[0].typ = BF16;
        assert!(recipe_tensor_types(RECIPE_1019, &all12).is_ok());
        assert!(recipe_tensor_types(RECIPE_1019, &v2).is_err());
    }

    // v2 releases keep v1's unchanged parts; recipes do not mix otherwise.
    #[test]
    fn parts_carry_the_release_recipe_or_v1() {
        assert!(part_recipe_ok(RECIPE, RECIPE));
        assert!(part_recipe_ok(RECIPE_V2, RECIPE_V2));
        assert!(part_recipe_ok(RECIPE_V2, RECIPE));
        assert!(!part_recipe_ok(RECIPE, RECIPE_V2));
        assert!(part_recipe_ok(RECIPE_1019, RECIPE_1019));
        assert!(!part_recipe_ok(RECIPE_1019, RECIPE));
        assert!(!part_recipe_ok(RECIPE_1019, RECIPE_V2));
        assert!(!part_recipe_ok(RECIPE_V2, RECIPE_1019));
        assert!(!part_recipe_ok(b"ling31-unknown", b"ling31-unknown"));
        assert!(part_recipe_ok(RECIPE_32, RECIPE_32));
        assert!(!part_recipe_ok(RECIPE_32, RECIPE_1019));
        assert!(!part_recipe_ok(RECIPE_1019, RECIPE_32));
    }

    // Ling-3.2 parts carry their own architecture, format and source model;
    // a 3.1 identity under the 3.2 recipe (or the reverse) is another artifact.
    #[test]
    fn recipes_pin_their_identity() {
        assert_eq!(identity(RECIPE_1019), Some((ARCH, VARIANT, SOURCE_MODEL)));
        assert_eq!(
            identity(RECIPE_32),
            Some((ARCH_32, VARIANT_32, SOURCE_MODEL_32))
        );
        assert_eq!(
            identity(RECIPE_33),
            Some((ARCH_33, VARIANT_33, SOURCE_MODEL_32))
        );
        assert_eq!(identity(b"ling32-unknown"), None);
        assert!(all12(RECIPE_32) && all12(RECIPE_1019) && !all12(RECIPE_V2));
        assert_eq!(recipe_types(RECIPE_32), recipe_types(RECIPE_1019));
        assert_eq!(source_revision(RECIPE_32), Some(SOURCE_32));
    }

    // Ling-3.3 mixes 12- and 13-bit layers, so it is no all-12 recipe, and
    // its draft parts are a DSpark drafter numbered after the trunk.
    #[test]
    fn ling33_recipe_roles() {
        assert!(!all12(RECIPE_33) && embedding_part(RECIPE_33) && has_vision(RECIPE_33));
        assert!(embedding_part(RECIPE_1019) && !has_vision(RECIPE_1019));
        assert_eq!(
            (draft_role(RECIPE_33), draft_role(RECIPE_32)),
            ("drafter", "mtp")
        );
        assert_eq!(book_layer("model.layers.27.mlp.vq_codebook"), Some(27));
        assert_eq!(book_layer("dspark.layers.2.mlp.vq_codebook"), Some(74));
        assert_eq!(book_layer("dspark.target_proj.weight"), None);
        assert!(!part_recipe_ok(RECIPE_33, RECIPE_32));
    }
}
