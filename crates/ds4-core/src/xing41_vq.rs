//! Named R13+8 parts for XingChen-AGI/Xing4.1-Preview at 0b056837.
//! Tensor inventory and config come from the source checkpoint. The release
//! manifest carries file digests; only canonical file names participate in mapping.
mod layout;
pub(crate) use layout::layouts;

use crate::{
    GgufError, GgufFile, Identified, IdentifyError, TensorError, TensorInfo, TensorInventory,
    TypeClass,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

type Result<T> = std::result::Result<T, TensorError>;
const NS: &str = "xing41_vq";
const REV: &str = "0b056837dd19d4348e8d71395b340e7af0236382";
const RECIPE: &str = "xing41p-vq8-r13x42-r8x42-mtp1-q8-fp8idx-ssdlat-embssd-v1";
/// release.json of the Q8_0 body and of the Q4_K body. Each pins its parts by SHA-256.
const RELEASES: [&str; 2] = [
    "fc7f00ed2467f0c0faa92b82d02cffa8e9686d21af7cf03e9ad5ed98db28aa4c",
    "69ccf7e6da58d8da4ed6f847cd969fc2001fe4c9626082690f0b956d3bdfc94b",
];
const CONFIG: &str = "9fce8dbb39db3a463b11915f70b91e3853db5b4a918cfd12308accd34f39ecee";
const ALIGN: u64 = 128;
const Q8: u32 = 8;
const Q4K: u32 = 12;
const BOOK: u32 = 0x4756_4342;
const GVQ1: u32 = 0x4756_5138;
const GVR8: u32 = 0x4756_5238;

fn fail(reason: impl Into<String>) -> TensorError {
    TensorError::Xing41Vq(reason.into())
}

fn read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    File::open(path)
        .map_err(GgufError::Io)?
        .take(limit + 1)
        .read_to_end(&mut b)
        .map_err(GgufError::Io)?;
    if b.len() as u64 > limit {
        return Err(fail(format!("oversized asset {}", path.display())));
    }
    Ok(b)
}

fn check_hash(digest: &[u8], expected: &str, name: &str) -> Result<()> {
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    for byte in digest {
        write!(hex, "{byte:02x}").unwrap();
    }
    if hex != expected {
        return Err(fail(format!("checksum {name}")));
    }
    Ok(())
}

fn pinned(root: &Path, name: &str, hash: &str, limit: u64) -> Result<Vec<u8>> {
    let b = read(&root.join(name), limit)?;
    check_hash(&Sha256::digest(&b), hash, name)?;
    Ok(b)
}

pub(crate) fn asset(root: &Path, name: &str) -> Result<Vec<u8>> {
    let hash = match name {
        "tokenizer.json" => "a4b8b61f5f914f671e75b3f969f7d8fd8a1b28996e987c6ff4d58aa2b8606fe3",
        "tokenizer_config.json" => {
            "d7468d2e8fffcc4e90eba251d35a8af3210789a54f22221cb0b53bc44a3cd94c"
        }
        "chat_template.jinja" => "9dfe2d6edfcf86d379d5763582b52e7d618f6035c2d197b29384274653fe2a22",
        _ => return Err(fail("unknown input asset")),
    };
    pinned(root, name, hash, 16 << 20)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PartKind {
    Body,
    Expert(u32),
    Mtp,
    Embedding,
}

impl PartKind {
    fn all() -> Vec<Self> {
        // Keep the entire SSD-read embedding last in the virtual address space.
        let mut p = vec![Self::Body];
        p.extend((3..45).map(Self::Expert));
        p.extend([Self::Mtp, Self::Expert(45), Self::Embedding]);
        p
    }
    fn name(self) -> String {
        match self {
            Self::Body => "body-nonexpert.gguf".into(),
            Self::Mtp => "mtp-q8_0.gguf".into(),
            Self::Embedding => "embed-tokens-bf16.gguf".into(),
            Self::Expert(l) => format!("layer-{l:02}-experts.gguf"),
        }
    }
    fn is_draft(self) -> bool {
        matches!(self, Self::Mtp | Self::Expert(45))
    }
    fn role(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Expert(45) | Self::Mtp => "drafter",
            _ => "trunk",
        }
    }
}

#[derive(Deserialize)]
struct Source {
    repo: String,
    revision: String,
}
#[derive(Deserialize)]
struct Manifest {
    schema: String,
    family: String,
    source: Source,
    context_length: u32,
    recipe_id: String,
    parts: Vec<Part>,
}
#[derive(Deserialize)]
struct Part {
    file: String,
    role: String,
    bytes: u64,
    sha256: String,
    layer: Option<u32>,
    method: Option<String>,
    index_bits: Option<u32>,
    residual_bits: Option<u32>,
}

pub(crate) fn is_release(root: &Path) -> bool {
    read(&root.join("release.json"), 64 << 10)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|j| j["schema"] == "xing41_vq-release-v1")
}

fn parts(root: &Path) -> Result<Vec<(PartKind, Part)>> {
    let bytes = read(&root.join("release.json"), 64 << 10)?;
    let digest = Sha256::digest(&bytes);
    if !RELEASES
        .iter()
        .any(|h| check_hash(&digest, h, "release.json").is_ok())
    {
        return Err(fail("checksum release.json"));
    }
    parse_manifest(&bytes)
}

fn parse_manifest(bytes: &[u8]) -> Result<Vec<(PartKind, Part)>> {
    let m: Manifest = serde_json::from_slice(bytes).map_err(|e| fail(e.to_string()))?;
    let kinds = PartKind::all();
    if m.schema != "xing41_vq-release-v1"
        || m.family != NS
        || m.recipe_id != RECIPE
        || m.source.repo != "XingChen-AGI/Xing4.1-Preview"
        || m.source.revision != REV
        || m.context_length != 1_048_576
        || m.parts.len() != kinds.len()
    {
        return Err(fail("release identity or part count"));
    }
    let mut entries: HashMap<_, _> = m.parts.into_iter().map(|p| (p.file.clone(), p)).collect();
    let mut selected = Vec::with_capacity(kinds.len());
    for k in kinds {
        let name = k.name();
        let p = entries
            .remove(&name)
            .ok_or_else(|| fail(format!("missing {name}")))?;
        if p.role != k.role()
            || p.bytes == 0
            || p.sha256.len() != 64
            || !p.sha256.bytes().all(|c| c.is_ascii_hexdigit())
        {
            return Err(fail(format!("manifest {name}")));
        }
        if let PartKind::Expert(l) = k {
            if p.layer != Some(l)
                || p.method.as_deref() != Some("hvq")
                || p.index_bits != Some(13)
                || p.residual_bits != Some(8)
            {
                return Err(fail(format!("expert recipe {name}")));
            }
        }
        selected.push((k, p));
    }
    Ok(selected)
}

fn kind(g: &GgufFile) -> Result<PartKind> {
    if g.get_string("general.architecture") != Some(NS.as_bytes())
        || g.alignment != ALIGN
        || g.split_count() > 1
        || g.get_string("xing41_vq.recipe_id") != Some(RECIPE.as_bytes())
        || g.get_string("xing41_vq.source_revision") != Some(REV.as_bytes())
        || g.get_string("xing41_vq.variant") != Some(b"xing41-vq8")
        || g.get_string("xing41_vq.source_model_type") != Some(b"Xing4.1-Preview")
    {
        return Err(fail("part identity"));
    }
    let role = g.get_string("xing41_vq.part_role");
    let fmt = g.get_u32("xing41_vq.format_version");
    match (g.get_u32("xing41_vq.layer"), role, fmt) {
        (None, Some(b"trunk"), Some(1)) => Ok(PartKind::Body),
        (None, Some(b"drafter"), Some(1)) => Ok(PartKind::Mtp),
        (None, Some(b"embedding"), Some(1)) => Ok(PartKind::Embedding),
        (Some(l @ 3..=45), _, Some(2))
            if role == Some(PartKind::Expert(l).role().as_bytes())
                && g.get_u32("xing41_vq.index_bits") == Some(13) =>
        {
            Ok(PartKind::Expert(l))
        }
        _ => Err(fail("part role, version or expert layer")),
    }
}

pub(crate) fn metadata(root: &Path) -> Result<GgufFile> {
    pinned(root, "config.json", CONFIG, 64 << 10)?;
    let g = GgufFile::open(&root.join(PartKind::Body.name()))?;
    if kind(&g)? != PartKind::Body || g.n_tensors != 851 {
        return Err(fail("trunk metadata"));
    }
    Ok(g)
}

pub(crate) fn identify(root: &Path) -> std::result::Result<Identified, IdentifyError> {
    let error = |e: TensorError| IdentifyError::Artifact(e.token());
    let mut id = crate::identify_file(&metadata(root).map_err(error)?)?;
    id.split_count = parts(root).map_err(error)?.len() as u32;
    Ok(id)
}

fn payload_size(header: &[u8], t: &TensorInfo, layer: u32, book: &[u8]) -> Result<u64> {
    let [cols, rows, ..] = t.dim;
    // The part's per-name layout check fixes these dimensions and prevents overflow here.
    let residual = t.typ == GVR8;
    let (tag, k, main, plane, n): (&[u8], u32, u64, u64, u64) = if residual {
        (b"GVR1\x01\x00\x08\x08", 256, 0, 0, ALIGN + rows * cols / 8)
    } else {
        let main = (ALIGN + 2 * rows).next_multiple_of(ALIGN);
        let plane = (main + rows * cols * 3 / 16).next_multiple_of(ALIGN);
        (
            b"GVQ1\x01\x00\x0d\x08",
            8192,
            main,
            plane,
            plane + rows * cols / 64,
        )
    };
    let n = n.next_multiple_of(ALIGN);
    let fields = [
        rows as u32,
        cols as u32,
        k,
        1,
        4 * layer + u32::from(residual),
        0,
    ];
    let offsets = [ALIGN, main, plane, n];
    if header.len() != 128
        || &header[..8] != tag
        || &header[64..96] != book
        || fields
            .iter()
            .zip(header[8..32].chunks_exact(4))
            .any(|(x, b)| x.to_le_bytes().as_slice() != b)
        || offsets
            .iter()
            .zip(header[32..64].chunks_exact(8))
            .any(|(x, b)| x.to_le_bytes().as_slice() != b)
    {
        return Err(fail(format!("VQ header or codebook link {}", t.name)));
    }
    Ok(n)
}

// The body's native policy names the type of every Q8_0-recipe matrix.
fn body_matrix(g: &GgufFile) -> Result<u32> {
    match g.get_string("xing41_vq.native_policy") {
        Some(br#"{"q8_0": "Q8_0", "source": "source"}"#) => Ok(Q8),
        Some(br#"{"q8_0": "Q4_K", "source": "source"}"#) => Ok(Q4K),
        _ => Err(fail("native policy")),
    }
}

pub(crate) fn part_layout(g: &GgufFile, tensors: &mut [TensorInfo], data_pos: u64) -> Result<()> {
    let k = kind(g)?;
    let matrix = if k == PartKind::Body {
        body_matrix(g)?
    } else {
        Q8
    };
    let mut specs: HashMap<_, _> = layout::for_part(k, TypeClass::Exact(matrix))
        .into_iter()
        .map(|s| (s.name.clone(), s))
        .collect();
    let data = g.as_bytes();
    let mut pos = data_pos;
    let mut book_hashes = BTreeMap::new();
    if let PartKind::Expert(l) = k {
        #[derive(Deserialize)]
        struct Weighting {
            hvq: Hessian,
        }
        #[derive(Deserialize)]
        struct Hessian {
            method: String,
            t: f64,
            moment_tokens: u64,
        }
        let policy = g.get_string("xing41_vq.weighting").unwrap_or_default();
        let weighting: Weighting = serde_json::from_slice(policy)
            .map_err(|_| fail("missing expert calibration metadata"))?;
        let h = weighting.hvq;
        if h.method != "hvq" || h.t != 1.0 || h.moment_tokens == 0 {
            return Err(fail("expert calibration recipe"));
        }
        let prefix = format!("model.layers.{l}.mlp.vq_codebook");
        let links = BTreeMap::from([
            ((4 * l).to_string(), prefix.clone()),
            ((4 * l + 1).to_string(), format!("{prefix}_residual")),
        ]);
        let raw = g.get_string("xing41_vq.codebooks").unwrap_or_default();
        if serde_json::from_slice::<BTreeMap<String, String>>(raw)
            .ok()
            .as_ref()
            != Some(&links)
        {
            return Err(fail("codebook links"));
        }
        let residuals: BTreeMap<_, _> = specs
            .keys()
            .filter(|n| n.ends_with(".weight"))
            .map(|n| (n.clone(), format!("{n}_residual")))
            .collect();
        let raw = g.get_string("xing41_vq.residuals").unwrap_or_default();
        if serde_json::from_slice::<BTreeMap<String, String>>(raw).ok() != Some(residuals) {
            return Err(fail("residual links"));
        }
    }
    for t in tensors {
        let s = specs
            .remove(&t.name)
            .ok_or_else(|| fail(format!("unexpected tensor {}", t.name)))?;
        let ty = match s.class {
            TypeClass::Exact(v) | TypeClass::OptionalExact(v) => v,
            _ => unreachable!(),
        };
        if t.abs_offset != pos.next_multiple_of(ALIGN)
            || t.typ != ty
            || t.ndim != s.ndim
            || t.dim != s.dim
        {
            return Err(fail(format!("tensor layout {}", t.name)));
        }
        pos = t.abs_offset;
        if t.typ == BOOK {
            t.bytes = t.elements;
            let bytes = data
                .get(pos as usize..)
                .and_then(|b| b.get(..t.bytes as usize))
                .ok_or(TensorError::OutsideFile)?;
            if bytes.iter().any(|b| b & 0x7f == 0x7f) {
                return Err(fail("nonfinite E4M3FN codeword"));
            }
            book_hashes.insert(t.name.ends_with("_residual"), Sha256::digest(bytes));
        } else if let PartKind::Expert(l) = k {
            let book = book_hashes
                .get(&(t.typ == GVR8))
                .ok_or_else(|| fail("codebook must precede expert matrices"))?;
            let h = data
                .get(pos as usize..)
                .and_then(|b| b.get(..128))
                .ok_or(TensorError::OutsideFile)?;
            t.bytes = payload_size(h, t, l, book.as_slice())?;
        }
        pos = pos.checked_add(t.bytes).ok_or(TensorError::Overflow)?;
        if pos > data.len() as u64 {
            return Err(TensorError::OutsideFile);
        }
    }
    if !specs.is_empty() || pos != data.len() as u64 {
        return Err(fail("incomplete part layout"));
    }
    Ok(())
}

/// The optional reference probe also exports predictor logits with sampling disabled.
pub(crate) fn map_predictor() -> bool {
    std::env::var_os("DS4_MTP_SPEC_DISABLE").is_none()
        || std::env::var("DS4_XING41_VERIFY_MTP").as_deref() == Ok("1")
}

pub(crate) fn resident_bytes(root: &Path, verify_mtp: bool) -> Result<u64> {
    parts(root)?
        .into_iter()
        .filter(|(k, _)| (verify_mtp || !k.is_draft()) && *k != PartKind::Embedding)
        .try_fold(0u64, |sum, (_, p)| {
            sum.checked_add(p.bytes).ok_or(TensorError::Overflow)
        })
}

// Only skip an I/O pass if both the file and the expected digest are unchanged.
// Direct reads keep verification from filling the page cache on unified-memory hosts.
#[derive(PartialEq, Eq)]
struct Stamp {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
    change_time: (i64, i64),
    inode: u64,
    device: u64,
}

fn stamp(path: &Path) -> Result<Stamp> {
    use std::os::unix::fs::MetadataExt;
    let m = path.metadata().map_err(GgufError::Io)?;
    Ok(Stamp {
        path: path.to_owned(),
        size: m.len(),
        modified: m.modified().map_err(GgufError::Io)?,
        change_time: (m.ctime(), m.ctime_nsec()),
        inode: m.ino(),
        device: m.dev(),
    })
}

static VERIFIED: Mutex<Vec<(Stamp, String)>> = Mutex::new(Vec::new());

fn verified_open(path: &Path, part: &Part) -> Result<GgufFile> {
    let before = stamp(path)?;
    let g = GgufFile::open(path)?;
    if before.size != part.bytes || g.as_bytes().len() as u64 != part.bytes {
        return Err(fail(format!("part length {}", part.file)));
    }
    let cached = VERIFIED
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .any(|(s, digest)| *s == before && *digest == part.sha256);
    if !cached {
        #[cfg(target_os = "linux")]
        let direct = crate::mapped::direct_digest(path, |_, _| Ok(()))?;
        #[cfg(not(target_os = "linux"))]
        let direct: Option<Vec<u8>> = None;
        let digest = direct.unwrap_or_else(|| Sha256::digest(g.as_bytes()).to_vec());
        check_hash(&digest, &part.sha256, &part.file)?;
    }
    if stamp(path)? != before {
        return Err(fail(format!(
            "part changed during verification {}",
            part.file
        )));
    }
    if !cached {
        let mut verified = VERIFIED.lock().unwrap_or_else(|p| p.into_inner());
        verified.retain(|(s, _)| s.path != path);
        verified.push((before, part.sha256.clone()));
    }
    Ok(g)
}

pub(crate) fn inventory(root: &Path, draft: bool) -> Result<TensorInventory> {
    let root = root.canonicalize().map_err(GgufError::Io)?;
    let page = crate::mapped::page_size();
    let mut out = TensorInventory {
        shards: Vec::new(),
        tensors: Vec::new(),
        data_pos: 0,
        alignment: ALIGN,
        page,
    };
    let mut base = 0u64;
    for (k, part) in parts(&root)? {
        if k.is_draft() && !draft {
            continue;
        }
        let path = root.join(&part.file);
        let g = verified_open(&path, &part)?;
        if kind(&g)? != k {
            return Err(fail(format!("part role {}", part.file)));
        }
        let mut single = TensorInventory::from_file(&path, &g)?;
        if out.shards.is_empty() {
            out.data_pos = single.data_pos;
        }
        for t in &mut single.tensors {
            t.abs_offset = t
                .abs_offset
                .checked_add(base)
                .ok_or(TensorError::Overflow)?;
            t.shard = out.shards.len() as u32;
        }
        single.shards[0].base = base;
        out.shards.extend(single.shards);
        out.tensors.append(&mut single.tensors);
        base = base
            .checked_add(part.bytes.next_multiple_of(page))
            .ok_or(TensorError::Overflow)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contract_matches_checkpoint_and_container() {
        let all = PartKind::all();
        assert_eq!(all.len(), 46);
        assert_eq!(all[0], PartKind::Body);
        assert_eq!(all[42], PartKind::Expert(44));
        assert_eq!(
            all[43..],
            [PartKind::Mtp, PartKind::Expert(45), PartKind::Embedding]
        );
        for (kind, n) in [
            (PartKind::Body, 851),
            (PartKind::Mtp, 23),
            (PartKind::Expert(3), 1538),
            (PartKind::Embedding, 1),
        ] {
            assert_eq!(layout::for_part(kind, TypeClass::Exact(Q8)).len(), n);
        }
        assert_eq!(all.iter().filter(|k| k.is_draft()).count(), 2);
    }

    #[test]
    fn manifest_resolves_names_independently_of_order_and_rejects_substitutions() {
        use serde_json::json;
        let entries = PartKind::all().into_iter().rev().map(|k| {
            let mut p = json!({"file": k.name(), "role": k.role(), "bytes": 128, "sha256": "a".repeat(64)});
            if let PartKind::Expert(l) = k {
                p["layer"] = json!(l);
                p["method"] = json!("hvq");
                p["index_bits"] = json!(13);
                p["residual_bits"] = json!(8);
            }
            p
        }).collect::<Vec<_>>();
        let manifest = json!({
            "schema": "xing41_vq-release-v1", "recipe_id": RECIPE, "family": NS,
            "source": {"revision": REV, "repo": "XingChen-AGI/Xing4.1-Preview"},
            "context_length": 1_048_576, "parts": entries,
        });
        let accepted = |m: &serde_json::Value| parse_manifest(&serde_json::to_vec(m).unwrap());
        let kinds: Vec<_> = accepted(&manifest)
            .unwrap()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(kinds, PartKind::all());
        for (index, key, value) in [
            (0, "file", json!("body-nonexpert.gguf")),
            (0, "role", json!("drafter")),
            (1, "layer", json!(3)),
            (1, "method", json!("ivq")),
            (1, "index_bits", json!(12)),
        ] {
            let mut changed = manifest.clone();
            changed["parts"][index][key] = value;
            assert!(accepted(&changed).is_err());
        }
    }

    #[test]
    fn projection_headers_bind_orientation_stage_and_codebook() {
        // Independent expected file offsets from the converter's R13+8 fixture.
        for (ty, cols, rows, offsets) in [
            (GVQ1, 4096u64, 2048u64, [128u64, 4224, 1577088, 1708160]),
            (GVQ1, 2048, 4096, [128, 8320, 1581184, 1712256]),
            (GVR8, 4096, 2048, [128, 0, 0, 1048704]),
            (GVR8, 2048, 4096, [128, 0, 0, 1048704]),
        ] {
            let t = TensorInfo {
                name: "projection".into(),
                ndim: 2,
                dim: [cols, rows, 0, 0, 0, 0, 0, 0],
                typ: ty,
                rel_offset: 0,
                abs_offset: 0,
                elements: cols * rows,
                bytes: 0,
                shard: 0,
            };
            let residual = ty == GVR8;
            let mut h = [0u8; 128];
            h[..8].copy_from_slice(if residual {
                b"GVR1\x01\0\x08\x08"
            } else {
                b"GVQ1\x01\0\x0d\x08"
            });
            let fields = [
                rows as u32,
                cols as u32,
                if residual { 256 } else { 8192 },
                1,
                12 + u32::from(residual),
                0,
            ];
            for (dst, v) in h[8..32].chunks_exact_mut(4).zip(fields) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            for (dst, v) in h[32..64].chunks_exact_mut(8).zip(offsets) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            h[64..96].fill(42);
            let book = [42; 32];
            assert_eq!(payload_size(&h, &t, 3, &book).unwrap(), offsets[3]);
            assert!(payload_size(&h, &t, 4, &book).is_err());
            for byte in [8, 24, 40, 56, 64] {
                h[byte] ^= 1;
                assert!(payload_size(&h, &t, 3, &book).is_err());
                h[byte] ^= 1;
            }
        }
    }

    #[test]
    #[ignore = "requires complete R13+8 release in XING41_VQ_MODEL"]
    fn all_release_parts_bind() {
        let root = std::env::var_os("XING41_VQ_MODEL").expect("XING41_VQ_MODEL");
        let root = Path::new(&root);
        let identified = identify(root).unwrap();
        assert_eq!(identified.split_count, 46);
        for draft in [false, true] {
            let inv = inventory(root, draft).unwrap();
            assert_eq!(inv.shards.len(), if draft { 46 } else { 44 });
            let plan = crate::BindPlan::resolve(identified.shape, &inv);
            crate::validate_layouts(&plan).unwrap();
        }
    }
}
