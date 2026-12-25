//! A sidecar is opened only after its source, layout and dimensions match the shipped model.
use super::Release;
use crate::{Error, GgufFile, Result, TensorInventory};
use std::path::{Path, PathBuf};

/// The release's own vision tower, mapped without `--vision`.
pub(crate) fn vision_file(model: &Path) -> Result<PathBuf> {
    let release = super::recipe(model).map_err(invalid)?.release();
    let name = match release {
        Release::Hy4 => "mmproj-Hy4-flash-BF16.gguf",
        Release::Hy41 => "mmproj-Hy4.1-flash-BF16.gguf",
    };
    Ok(super::common(model).map_err(invalid)?.join(name))
}

/// Each release's sidecars name its own source revision and key prefix.
fn source(g: &GgufFile, release: Release, part: &[u8]) -> bool {
    let (key, revision) = match release {
        Release::Hy4 => ("hy4_mxq.part", super::SOURCE),
        Release::Hy41 => ("hy41_vq.part", super::SOURCE_41),
    };
    g.get_string("general.source.revision") == Some(revision) && g.get_string(key) == Some(part)
}

fn invalid(message: impl std::fmt::Display) -> Error {
    Error {
        code: 1,
        message: format!("Hy4 sidecar: {message}"),
    }
}

pub fn vision(path: &Path, release: Release) -> Result<()> {
    let g = GgufFile::open(path).map_err(invalid)?;
    if g.get_string("general.architecture") != Some(b"clip")
        || !source(&g, release, b"vision")
        || g.get_string("clip.projector_type") != Some(b"hy_v4_flash")
        || g.split_count() > 1
        || g.get_f32_compat("clip.vision.attention.layer_norm_epsilon") != Some(1e-5)
    {
        return Err(invalid("expected Hy4 CLIP projector"));
    }
    for (key, v) in [
        ("projection_dim", 3072),
        ("image_size", 2048),
        ("patch_size", 16),
        ("embedding_length", 1152),
        ("feed_forward_length", 4304),
        ("block_count", 27),
        ("attention.head_count", 16),
        ("spatial_merge_size", 2),
    ] {
        if g.get_u32(&format!("clip.vision.{key}")) != Some(v) {
            return Err(invalid(key));
        }
    }
    let inv = TensorInventory::from_file(path, &g).map_err(invalid)?;
    if inv.tensors.len() != 442 {
        return Err(invalid("vision tensor count"));
    }
    let check = |name: &str, ty, dims: &[u64]| -> Result<()> {
        let t = inv.find(name).ok_or_else(|| invalid(name))?;
        if t.typ != ty || t.ndim as usize != dims.len() || &t.dim[..dims.len()] != dims {
            return Err(invalid(name));
        }
        Ok(())
    };
    for (name, ty, dims) in [
        ("v.patch_embd.weight", 30, &[16, 16, 3, 1152][..]),
        ("v.patch_embd.bias", 0, &[1152]),
        ("v.position_embd.weight", 30, &[1152, 16384]),
        ("v.position_embd.cls.weight", 30, &[1152, 1]),
        ("mm.pre_norm.weight", 0, &[1152]),
        ("mm.0.weight", 30, &[2, 2, 1152, 4608]),
        ("mm.0.bias", 0, &[4608]),
        ("mm.2.weight", 30, &[1, 1, 4608, 3072]),
        ("mm.2.bias", 0, &[3072]),
        ("v.image_newline", 30, &[3072]),
    ] {
        check(name, ty, dims)?;
    }
    for i in 0..27 {
        for (name, input, output) in [
            ("attn_q", 1152, 1152),
            ("attn_k", 1152, 1152),
            ("attn_v", 1152, 1152),
            ("attn_out", 1152, 1152),
            ("ffn_up", 1152, 4304),
            ("ffn_down", 4304, 1152),
        ] {
            check(&format!("v.blk.{i}.{name}.weight"), 30, &[input, output])?;
            check(&format!("v.blk.{i}.{name}.bias"), 0, &[output])?;
        }
        for name in ["ln1", "ln2"] {
            for suffix in ["weight", "bias"] {
                check(&format!("v.blk.{i}.{name}.{suffix}"), 0, &[1152])?;
            }
        }
    }
    Ok(())
}

/// DFly2 (Hy4-flash) fuses the anchor into slot 0 and corrects the hidden
/// state; DFly2.1 (Hy4.1-flash) fuses into three slots and corrects each
/// slot's logits through a rank-128 update.
pub fn draft(path: &Path, release: Release) -> Result<()> {
    let hy41 = release == Release::Hy41;
    let (tensors, fusion, drafts): (u64, &[u8], u32) = if hy41 {
        (96, b"fuse012", 7)
    } else {
        (92, b"slot0", 5)
    };
    let g = GgufFile::open(path).map_err(invalid)?;
    if g.get_string("general.architecture") != Some(super::ARCH)
        || !source(&g, release, b"drafter")
        || g.split_count() > 1
        || g.n_tensors != tensors
        || g.get_string("hy_v4_flash.dfly.fusion") != Some(fusion)
        || g.get_bool("hy_v4_flash.dfly.hidden_correction") != Some(!hy41)
        || (hy41 && g.get_bool("hy_v4_flash.dfly.logit_correction") != Some(true))
    {
        return Err(invalid(
            "expected this release's DFly Q8_0 or BF16 checkpoint",
        ));
    }
    let v21: &[(&str, u32)] = &[
        ("logit_correction_rank", 128),
        ("logit_correction_num_slots", 7),
    ];
    for &(k, n) in [
        ("block_count", 5),
        ("target_index_topk", 2048),
        ("mask_token_id", 120009),
        ("num_speculative_tokens", drafts),
        ("attention.head_count", 32),
    ]
    .iter()
    .chain(if hy41 { v21 } else { &[] })
    {
        if g.get_u32(&format!("hy_v4_flash.dfly.{k}")) != Some(n) {
            return Err(invalid(k));
        }
    }
    for k in ["target_kv_layers", "target_index_layers"] {
        if g.get_array(&format!("hy_v4_flash.dfly.{k}"))
            .and_then(|a| g.array_le_u32s(&a).ok())
            .as_deref()
            != Some(&[25, 29, 33, 37, 41])
        {
            return Err(invalid(k));
        }
    }
    let inv = TensorInventory::from_file(path, &g).map_err(invalid)?;
    let quant = inv
        .find("dfly.blk.0.attn_q_b.weight")
        .ok_or_else(|| invalid("query projection"))?
        .typ;
    if !matches!(quant, 8 | 30) {
        return Err(invalid("DFly projection dtype"));
    }
    let check = |name: &str, ty, dims: &[u64]| -> Result<()> {
        if !inv.find(name).is_some_and(|t| {
            t.typ == ty && t.ndim as usize == dims.len() && &t.dim[..dims.len()] == dims
        }) {
            return Err(invalid(name));
        }
        Ok(())
    };
    for i in 0..5 {
        for (n, t, d) in [
            ("attn_norm", 0, &[3072][..]),
            ("attn_q_a", 30, &[3072, 1024]),
            ("attn_q_a_norm", 0, &[1024]),
            ("attn_q_b", quant, &[1024, 8192]),
            ("attn_kv_a_mqa", 30, &[3072, 576]),
            ("attn_kv_a_norm", 0, &[512]),
            ("attn_k_b", 30, &[192, 512, 32]),
            ("attn_v_b", 30, &[512, 256, 32]),
            ("attn_output", quant, &[8192, 3072]),
            ("attn_gate", quant, &[3072, 8192]),
            ("attn_sinks", 0, &[32]),
            ("post_attention_norm", 0, &[3072]),
            ("ffn_norm", 0, &[3072]),
            ("ffn_gate", quant, &[3072, 9216]),
            ("ffn_up", quant, &[3072, 9216]),
            ("ffn_down", quant, &[9216, 3072]),
        ] {
            check(&format!("dfly.blk.{i}.{n}.weight"), t, d)?;
        }
    }
    let shared: [(&str, u32, &[u64]); 6] = [
        ("fusion.eh_proj.weight", 30, &[6144, 3072]),
        ("fusion.enorm.weight", 0, &[3072]),
        ("fusion.hnorm.weight", 0, &[3072]),
        ("fusion.gate.weight", 0, &[3072]),
        ("output_norm.weight", 0, &[3072]),
        ("conf_proj.bias", 0, &[1]),
    ];
    let v2: [(&str, u32, &[u64]); 6] = [
        ("correction.gate_proj.weight", 30, &[6144, 3072]),
        ("correction.up_proj.weight", 30, &[6144, 3072]),
        ("correction.down_proj.weight", 30, &[3072, 3072]),
        ("correction.hidden_norm.weight", 0, &[3072]),
        ("correction.embed_norm.weight", 0, &[3072]),
        ("conf_proj.weight", 30, &[3072, 1]),
    ];
    // The confidence head also reads the 128 correction features.
    let v21: [(&str, u32, &[u64]); 10] = [
        ("fusion.gate1.weight", 0, &[3072]),
        ("fusion.gate2.weight", 0, &[3072]),
        ("logit_correction.gate_proj.weight", quant, &[6144, 3072]),
        ("logit_correction.up_proj.weight", quant, &[6144, 3072]),
        ("logit_correction.down_proj.weight", quant, &[3072, 128]),
        ("logit_correction.out_proj.weight", quant, &[128, 120832]),
        ("logit_correction.hidden_norm.weight", 0, &[3072]),
        ("logit_correction.embed_norm.weight", 0, &[3072]),
        ("logit_correction.slot_scale", 0, &[7]),
        ("conf_proj.weight", 30, &[3200, 1]),
    ];
    let own: &[(&str, u32, &[u64])] = if hy41 { &v21 } else { &v2 };
    for &(n, t, d) in shared.iter().chain(own) {
        check(&format!("dfly.{n}"), t, d)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Release;

    #[test]
    #[ignore = "set HY4_MODEL_PATH to a release with both of its DFly files"]
    fn released_dfly_variants() {
        let root = std::path::PathBuf::from(std::env::var_os("HY4_MODEL_PATH").unwrap());
        let release = super::super::recipe(&root).unwrap().release();
        let dir = super::super::common(&root).unwrap();
        let (files, other) = match release {
            Release::Hy4 => (["dfly2-bf16.gguf", "dfly2-q8_0.gguf"], Release::Hy41),
            Release::Hy41 => (["dfly21-bf16.gguf", "dfly21-q8_0.gguf"], Release::Hy4),
        };
        for f in files {
            super::draft(&dir.join(f), release).unwrap();
            assert!(super::draft(&dir.join(f), other).is_err());
        }
        let tower = super::vision_file(&root).unwrap();
        super::vision(&tower, release).unwrap();
        assert!(super::vision(&tower, other).is_err());
    }
}
