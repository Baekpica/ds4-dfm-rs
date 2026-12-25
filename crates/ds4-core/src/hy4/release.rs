use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{vq, Recipe};
use crate::tensors::align_up;
use crate::{GgufError, GgufFile, Identified, IdentifyError, TensorError, TensorInventory};

pub(super) const MANIFEST: &str = "release.json";
const FORMAT: &str = "hy4-mxq-release";
const EMBEDDING: &str = "embed-tokens-bf16.gguf";
// Each recipe's manifest pins the part filenames, their digests, placement
// and the original model revision. MQ-Q5: public release 94cdace5.
const RELEASE_SHA: [(Recipe, &str); 2] = [
    (
        Recipe::Mq5,
        "25058aa6c69896898c0f157d255df9663ad849e6e936970c767e5c4140cd2e4e",
    ),
    (Recipe::Mq5Q8, Q8_RELEASE_SHA),
];
// MQ-Q5-Q8: derived from 94cdace5 by `reproduction/derive_q8.py`.
const Q8_RELEASE_SHA: &str = "889d2a6a8622a230e294dfc568caf5f80a7c557d0a8e38644432ee6f9abcbfbd";
const ENGRAM_SHA: &str = "fa3c6e9917a66e6ebb71cf03200605790551e130d23b524e7d83612f2ab50f6e";
const ENGRAM_SHA_41: &str = "12f1a36909cb75d64cabe315f392246d1aa7c8d36f8cdde1d8d4bffb16678850";
// A Hy4.1 release keeps everything but the expert parts under this folder.
const COMMON: &str = "common";
const BODIES: [&str; 2] = ["body-q8_0-all.gguf", "body-q8_0.gguf"];

type Result<T> = std::result::Result<T, TensorError>;

#[derive(Deserialize)]
struct Part {
    files: Vec<PartFile>,
}

#[derive(Deserialize)]
pub(super) struct PartFile {
    pub(super) path: String,
    pub(super) bytes: u64,
}

#[derive(Deserialize)]
struct Parts {
    trunk: Part,
    embedding: Part,
    engram: Part,
}

#[derive(Deserialize)]
struct Release {
    format: String,
    parts: Parts,
}

pub(super) fn fail(message: impl Into<String>) -> TensorError {
    TensorError::Hy4(message.into())
}

fn small_file(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    let mut bytes = Vec::new();
    file.take(65_537)
        .read_to_end(&mut bytes)
        .map_err(GgufError::Io)?;
    if bytes.len() > 65_536 {
        return Err(fail(format!("oversized manifest {}", path.display())));
    }
    Ok(bytes)
}

pub(super) fn pinned(path: &Path, sha: &str) -> Result<Vec<u8>> {
    let bytes = small_file(path)?;
    if Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()
        != sha
    {
        return Err(fail(format!("manifest digest {}", path.display())));
    }
    Ok(bytes)
}

fn format(root: &Path) -> Option<String> {
    let bytes = small_file(&root.join(MANIFEST)).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    Some(v["format"].as_str()?.to_owned())
}

pub(crate) fn is_release(root: &Path) -> bool {
    format(root).is_some_and(|f| f == FORMAT || f == vq::FORMAT)
}

fn hy41(root: &Path) -> bool {
    format(root).is_some_and(|f| f == vq::FORMAT)
}

fn first(recipe: Recipe) -> String {
    format!("Hy4-flash-{}-00001-of-00004.gguf", recipe.name())
}

/// The directory holding `release.json`: the path itself, the parent of a
/// Hy4-flash first shard, or two above a Hy4.1 `common/body-*.gguf`.
pub(crate) fn root(path: &Path) -> Result<&Path> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let parent = path.parent().unwrap_or(Path::new("."));
    if path.is_dir() {
        Ok(path)
    } else if [Recipe::Mq5, Recipe::Mq5Q8]
        .iter()
        .any(|&r| first(r) == name)
    {
        Ok(parent)
    } else if BODIES.contains(&name) && parent.file_name().is_some_and(|n| n == COMMON) {
        Ok(parent.parent().unwrap_or(Path::new(".")))
    } else {
        Err(fail("expected Hy4 release directory or its trunk file"))
    }
}

/// Where the template, tokenizer files, Engram tables and sidecars live.
pub(crate) fn common(path: &Path) -> Result<PathBuf> {
    let root = root(path)?;
    Ok(if hy41(root) {
        root.join(COMMON)
    } else {
        root.to_owned()
    })
}

fn manifest(root: &Path) -> Result<(Release, Recipe)> {
    let path = root.join(MANIFEST);
    let bytes = small_file(&path)?;
    let digest = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let recipe = RELEASE_SHA
        .iter()
        .find(|(_, sha)| *sha == digest)
        .map(|&(r, _)| r)
        .ok_or_else(|| fail(format!("manifest digest {}", path.display())))?;
    let release: Release = serde_json::from_slice(&bytes).map_err(|e| fail(e.to_string()))?;
    if release.format != FORMAT {
        return Err(fail("release format"));
    }
    Ok((release, recipe))
}

/// The trunk recipe a release directory (or its first shard) holds.
pub(crate) fn recipe(path: &Path) -> Result<Recipe> {
    let root = root(path)?;
    if hy41(root) {
        return vq::Release::load(root)?.recipe(path);
    }
    Ok(manifest(root)?.1)
}

pub(crate) fn trunk_bytes(path: &Path) -> Result<u64> {
    let root = root(path)?;
    if hy41(root) {
        return vq::Release::load(root)?.trunk_bytes(path);
    }
    let (release, _) = manifest(root)?;
    Ok(release.parts.trunk.files.iter().map(|f| f.bytes).sum())
}

/// External inputs that affect a Hy4 text snapshot, beyond its GGUF shards.
pub fn snapshot_inputs(path: &Path) -> Result<Vec<PathBuf>> {
    let root = root(path)?;
    let mut files = if hy41(root) {
        vq::Release::load(root)?.tables(root)
    } else {
        let tables = manifest(root)?.0.parts.engram.files.into_iter();
        tables.map(|f| root.join(f.path)).collect()
    };
    let common = common(root)?;
    files.push(root.join(MANIFEST));
    files.extend(
        [
            "engram/engram-manifest.json",
            "chat_template.jinja",
            "tokenizer_config.json",
        ]
        .map(|name| common.join(name)),
    );
    Ok(files)
}

pub(crate) fn metadata(path: &Path) -> Result<GgufFile> {
    let root = root(path)?;
    let trunk = if hy41(root) {
        vq::Release::load(root)?.body_path(root, path)?
    } else {
        root.join(first(manifest(root)?.1))
    };
    let g = GgufFile::open(&trunk)?;
    super::validate(&g).map_err(|e| fail(e.token()))?;
    Ok(g)
}

pub(crate) fn identify(path: &Path) -> std::result::Result<Identified, IdentifyError> {
    let g = metadata(path).map_err(|e| IdentifyError::Artifact(e.token()))?;
    crate::identify_file(&g)
}

pub(super) fn table_manifest(root: &Path, release: super::Release) -> Result<Vec<u8>> {
    let (dir, sha) = match release {
        super::Release::Hy4 => ("engram", ENGRAM_SHA),
        super::Release::Hy41 => ("common/engram", ENGRAM_SHA_41),
    };
    pinned(&root.join(dir).join("engram-manifest.json"), sha)
}

pub(super) fn check_size(root: &Path, file: &PartFile) -> Result<PathBuf> {
    let path = root.join(&file.path);
    let m = std::fs::metadata(&path).map_err(|e| fail(format!("{}: {e}", path.display())))?;
    if !m.is_file() || m.len() != file.bytes {
        return Err(fail(format!("incomplete {}", file.path)));
    }
    Ok(path)
}

pub(crate) fn inventory(path: &Path) -> Result<TensorInventory> {
    let root = root(path)?;
    if hy41(root) {
        return vq::inventory(root, path);
    }
    let (release, recipe) = manifest(root)?;
    table_manifest(root, super::Release::Hy4)?;
    for f in release
        .parts
        .trunk
        .files
        .iter()
        .chain(&release.parts.embedding.files)
        .chain(&release.parts.engram.files)
    {
        check_size(root, f)?;
    }
    let shard = root.join(first(recipe));
    let g = GgufFile::open(&shard)?;
    super::validate(&g).map_err(|e| fail(e.token()))?;
    let mut inv = TensorInventory::from_file(&shard, &g)?;
    if inv.tensors.len() != 1386 || inv.shards.len() != 4 {
        return Err(fail("trunk tensor or shard count"));
    }
    let path = root.join(EMBEDDING);
    let g = GgufFile::open(&path)?;
    if g.get_string("hy4_mxq.part") != Some(b"embedding")
        || g.get_string("hy4_mxq.residency") != Some(b"ssd-rows")
        || g.get_string("general.source.revision") != Some(super::SOURCE)
        || g.split_count() > 1
        || g.n_tensors != 1
    {
        return Err(fail("token embedding GGUF"));
    }
    let mut embed = TensorInventory::from_file(&path, &g)?;
    let tensor = &mut embed.tensors[0];
    if tensor.name != "token_embd.weight"
        || tensor.ndim != 2
        || tensor.dim[..2] != [3072, 120832]
        || tensor.typ != 30
    {
        return Err(fail("BF16 token embedding layout"));
    }
    let last = inv.shards.last().ok_or_else(|| fail("missing trunk"))?;
    let offset = last
        .base
        .checked_add(align_up(last.size, inv.page))
        .ok_or(TensorError::Overflow)?;
    tensor.shard = inv.shards.len() as u32;
    tensor.abs_offset = offset
        .checked_add(tensor.abs_offset)
        .ok_or(TensorError::Overflow)?;
    embed.shards[0].base = offset;
    inv.shards.extend(embed.shards);
    inv.tensors.extend(embed.tensors);
    Ok(inv)
}

/// `dir` is the release's `common` directory.
pub(crate) fn chat_assets(dir: &Path, release: super::Release) -> Result<()> {
    let template = match release {
        super::Release::Hy4 => "63ddd5de294df36f10c8f2c8e5f7b2a9dc2011c8481335422f04554256aee4ad",
        super::Release::Hy41 => "11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35",
    };
    pinned(&dir.join("chat_template.jinja"), template)?;
    pinned(
        &dir.join("tokenizer_config.json"),
        "99454b593e1f893db010ab3d8968d32ff886e3711051e3e52243f0f6fc3b92dc",
    )?;
    Ok(())
}
