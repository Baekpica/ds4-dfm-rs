//! Checkpoint tensor names and GGUF dimensions (fastest dimension first).
use super::{BOOK, DRAFT_LAYER, EXPERTS, FIRST_MOE, GVQ1, HIDDEN, LAYERS};
use crate::{LayoutSpec, TypeClass};

const F32: u32 = 0;
const Q8: u32 = 8;
const Q4K: u32 = 12;
const BF16: u32 = 30;
type Weights = &'static [(&'static str, u32, &'static [u64])];

const NORMS: Weights = &[
    ("input_layernorm.weight", BF16, &[6144]),
    ("post_attention_layernorm.weight", BF16, &[6144]),
];

const ATTENTION: Weights = &[
    ("self_attn.kv_a_layernorm.weight", BF16, &[512]),
    ("self_attn.kv_a_proj_with_mqa.weight", Q8, &[6144, 576]),
    ("self_attn.kv_b_proj.weight", Q8, &[512, 28672]),
    ("self_attn.o_proj.weight", Q4K, &[16384, 6144]),
    ("self_attn.q_a_layernorm.weight", BF16, &[2048]),
    ("self_attn.q_a_proj.weight", Q4K, &[6144, 2048]),
    ("self_attn.q_b_proj.weight", Q4K, &[2048, 16384]),
];

const INDEXER: Weights = &[
    ("self_attn.indexer.k_norm.bias", BF16, &[128]),
    ("self_attn.indexer.k_norm.weight", BF16, &[128]),
    ("self_attn.indexer.weights_proj.weight", BF16, &[6144, 32]),
    ("self_attn.indexer.wk.weight", Q8, &[6144, 128]),
    ("self_attn.indexer.wq_b.weight", Q8, &[2048, 4096]),
];

const DENSE: Weights = &[
    ("mlp.down_proj.weight", Q4K, &[12288, 6144]),
    ("mlp.gate_proj.weight", Q4K, &[6144, 12288]),
    ("mlp.up_proj.weight", Q4K, &[6144, 12288]),
];

const MOE: Weights = &[
    ("mlp.gate.e_score_correction_bias", F32, &[256]),
    ("mlp.gate.weight", BF16, &[6144, 256]),
    ("mlp.shared_experts.down_proj.weight", Q4K, &[2048, 6144]),
    ("mlp.shared_experts.gate_proj.weight", Q4K, &[6144, 2048]),
    ("mlp.shared_experts.up_proj.weight", Q4K, &[6144, 2048]),
];

const HEAD: Weights = &[
    ("lm_head.weight", Q4K, &[6144, 154880]),
    ("loop_region_gate_1_0.bias", BF16, &[1]),
    ("loop_region_gate_1_0.weight", BF16, &[6144, 1]),
    ("loop_region_gate_1_1.bias", BF16, &[1]),
    ("loop_region_gate_1_1.weight", BF16, &[6144, 1]),
    ("norm.weight", BF16, &[6144]),
    ("embed_tokens.weight", BF16, &[6144, 154880]),
];

const DRAFT: Weights = &[
    ("eh_proj.weight", Q8, &[12288, 6144]),
    ("enorm.weight", BF16, &[6144]),
    ("hnorm.weight", BF16, &[6144]),
    ("shared_head.norm.weight", BF16, &[6144]),
];

const EXPERT: [(&str, [u64; 2]); 3] = [
    ("gate_proj", [HIDDEN, super::EXPERT_FF]),
    ("up_proj", [HIDDEN, super::EXPERT_FF]),
    ("down_proj", [super::EXPERT_FF, HIDDEN]),
];

/// Layers 0-2 and every fourth layer after 2 select their own keys.
pub(super) fn full_indexer(layer: u32) -> bool {
    layer == DRAFT_LAYER || layer < FIRST_MOE || layer % 4 == 2
}

fn add(out: &mut Vec<LayoutSpec>, name: String, typ: u32, dims: &[u64], draft: bool) {
    let mut dim = [0; 8];
    dim[..dims.len()].copy_from_slice(dims);
    let class = if draft {
        TypeClass::OptionalExact(typ)
    } else {
        TypeClass::Exact(typ)
    };
    out.push(LayoutSpec {
        name,
        class,
        ndim: dims.len() as u32,
        dim,
    });
}

// The drafter stores the trunk's Q4_K matrices as Q8_0.
fn group(out: &mut Vec<LayoutSpec>, prefix: &str, weights: Weights, draft: bool) {
    for &(suffix, typ, dims) in weights {
        let typ = if draft && typ == Q4K { Q8 } else { typ };
        add(out, format!("{prefix}{suffix}"), typ, dims, draft);
    }
}

fn layer(out: &mut Vec<LayoutSpec>, n: u32) {
    let draft = n == DRAFT_LAYER;
    let prefix = format!("layers.{n}.");
    group(out, &prefix, NORMS, draft);
    group(out, &prefix, ATTENTION, draft);
    if full_indexer(n) {
        group(out, &prefix, INDEXER, draft);
    }
    if n < FIRST_MOE {
        group(out, &prefix, DENSE, draft);
        return;
    }
    group(out, &prefix, MOE, draft);

    let mlp = format!("{prefix}mlp.");
    let words = super::codewords(n);
    add(out, format!("{mlp}vq_codebook"), BOOK, &[8, words], draft);
    for e in 0..EXPERTS {
        for (name, dims) in EXPERT {
            let name = format!("{mlp}experts.{e}.{name}.weight");
            add(out, name, GVQ1, &dims, draft);
        }
    }
}

pub(crate) fn layouts() -> Vec<LayoutSpec> {
    let mut out = Vec::new();
    for n in 0..LAYERS {
        layer(&mut out, n);
    }
    group(&mut out, "", HEAD, false);
    layer(&mut out, DRAFT_LAYER);
    group(&mut out, "layers.78.", DRAFT, true);
    out
}
