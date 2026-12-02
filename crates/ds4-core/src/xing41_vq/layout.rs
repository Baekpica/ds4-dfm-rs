//! GGUF dimensions are fastest-first. Source names follow Xing4.1-Preview
//! checkpoint 0b056837 (HF config and safetensors index).
use super::{PartKind, BOOK, GVQ1, GVR8, Q8};
use crate::{LayoutSpec, TypeClass};

type Group = &'static [(&'static str, u32, &'static [u64])];
const BF16: u32 = 30;
const F32: u32 = 0;

const ATTN: Group = &[
    ("input_layernorm.weight", BF16, &[4096]),
    ("post_attention_layernorm.weight", BF16, &[4096]),
    ("self_attn.indexer.k_norm.bias", F32, &[128]),
    ("self_attn.indexer.k_norm.weight", F32, &[128]),
    ("self_attn.indexer.weights_proj.weight", BF16, &[4096, 64]),
    ("self_attn.indexer.wk.weight", BF16, &[4096, 128]),
    ("self_attn.indexer.wq_b.weight", Q8, &[1536, 8192]),
    ("self_attn.kv_a_layernorm.weight", BF16, &[512]),
    ("self_attn.kv_a_proj_with_mqa.weight", Q8, &[4096, 576]),
    ("self_attn.kv_b_proj.weight", Q8, &[512, 32768]),
    ("self_attn.o_proj.weight", Q8, &[16384, 4096]),
    ("self_attn.q_a_layernorm.weight", BF16, &[1536]),
    ("self_attn.q_a_proj.weight", Q8, &[4096, 1536]),
    ("self_attn.q_b_proj.weight", Q8, &[1536, 24576]),
];

const DENSE: Group = &[
    ("mlp.down_proj.weight", Q8, &[18432, 4096]),
    ("mlp.gate_proj.weight", Q8, &[4096, 18432]),
    ("mlp.up_proj.weight", Q8, &[4096, 18432]),
];

const MOE: Group = &[
    ("mlp.gate.e_score_correction_bias", F32, &[256]),
    ("mlp.gate.weight", F32, &[4096, 256]),
    ("mlp.shared_experts.down_proj.weight", Q8, &[2048, 4096]),
    ("mlp.shared_experts.gate_proj.weight", Q8, &[4096, 2048]),
    ("mlp.shared_experts.up_proj.weight", Q8, &[4096, 2048]),
];

const MTP: Group = &[
    ("eh_proj.weight", Q8, &[8192, 4096]),
    ("enorm.weight", F32, &[4096]),
    ("hnorm.weight", F32, &[4096]),
    ("shared_head.norm.weight", F32, &[4096]),
];

const HEAD: Group = &[
    ("lm_head.weight", Q8, &[4096, 131072]),
    ("model.norm.weight", BF16, &[4096]),
];

const EMBED: Group = &[("model.embed_tokens.weight", BF16, &[4096, 131072])];

fn add(out: &mut Vec<LayoutSpec>, name: String, ty: u32, dims: &[u64], draft: bool) {
    let class = if draft {
        TypeClass::OptionalExact(ty)
    } else {
        TypeClass::Exact(ty)
    };
    push(out, name, class, dims);
}

fn push(out: &mut Vec<LayoutSpec>, name: String, class: TypeClass, dims: &[u64]) {
    let mut dim = [0; 8];
    dim[..dims.len()].copy_from_slice(dims);
    out.push(LayoutSpec {
        name,
        class,
        ndim: dims.len() as u32,
        dim,
    });
}

// `matrix` classes the body's Q8_0-recipe matrices; the drafter part keeps Q8_0.
fn group(out: &mut Vec<LayoutSpec>, prefix: &str, specs: Group, draft: bool, matrix: TypeClass) {
    for &(name, ty, dims) in specs {
        let name = format!("{prefix}{name}");
        if ty == Q8 && !draft {
            push(out, name, matrix, dims);
        } else {
            add(out, name, ty, dims, draft);
        }
    }
}

pub(super) fn for_part(kind: PartKind, matrix: TypeClass) -> Vec<LayoutSpec> {
    let mut out = Vec::new();
    let draft = kind.is_draft();
    match kind {
        PartKind::Body => {
            group(&mut out, "", HEAD, draft, matrix);
            for layer in 0..45 {
                let prefix = format!("model.layers.{layer}.");
                group(&mut out, &prefix, ATTN, draft, matrix);
                group(
                    &mut out,
                    &prefix,
                    if layer < 3 { DENSE } else { MOE },
                    draft,
                    matrix,
                );
            }
        }
        PartKind::Embedding => group(&mut out, "", EMBED, draft, matrix),
        PartKind::Mtp => {
            for specs in [ATTN, MOE, MTP] {
                group(&mut out, "model.layers.45.", specs, draft, matrix);
            }
        }
        PartKind::Expert(layer) => {
            let prefix = format!("model.layers.{layer}.mlp.");
            add(
                &mut out,
                format!("{prefix}vq_codebook"),
                BOOK,
                &[8, 8192],
                draft,
            );
            add(
                &mut out,
                format!("{prefix}vq_codebook_residual"),
                BOOK,
                &[8, 256],
                draft,
            );
            for e in 0..256 {
                for (p, dims) in [
                    ("gate_proj", [4096, 2048]),
                    ("up_proj", [4096, 2048]),
                    ("down_proj", [2048, 4096]),
                ] {
                    let name = format!("{prefix}experts.{e}.{p}.weight");
                    add(&mut out, format!("{name}_residual"), GVR8, &dims, draft);
                    add(&mut out, name, GVQ1, &dims, draft);
                }
            }
        }
    }
    out
}

pub(crate) fn layouts() -> Vec<LayoutSpec> {
    PartKind::all()
        .into_iter()
        .flat_map(|k| for_part(k, TypeClass::Xing41Native(Q8)))
        .collect()
}
