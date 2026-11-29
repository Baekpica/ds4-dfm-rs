//! Checkpoint tensor names and GGUF dimensions (fastest dimension first).
use super::{BOOK, GVQ1, GVR8};
use crate::{LayoutSpec, TypeClass};

const F32: u32 = 0;
const BF16: u32 = 30;
const Q8: u32 = 8;
type Weights = &'static [(&'static str, u32, &'static [u64])];

const BLOCK: Weights = &[
    ("input_layernorm.weight", BF16, &[4096]),
    ("mlp_hyper_connection.alpha_post", F32, &[1]),
    ("mlp_hyper_connection.alpha_pre", F32, &[1]),
    ("mlp_hyper_connection.alpha_res", F32, &[1]),
    ("mlp_hyper_connection.bias", F32, &[24]),
    (
        "mlp_hyper_connection.mapping_proj.weight",
        F32,
        &[24, 16384],
    ),
    ("post_attention_layernorm.weight", BF16, &[4096]),
    ("self_attention_hyper_connection.alpha_post", F32, &[1]),
    ("self_attention_hyper_connection.alpha_pre", F32, &[1]),
    ("self_attention_hyper_connection.alpha_res", F32, &[1]),
    ("self_attention_hyper_connection.bias", F32, &[24]),
    (
        "self_attention_hyper_connection.mapping_proj.weight",
        F32,
        &[24, 16384],
    ),
    ("self_attn.vha_postmix_U", BF16, &[16, 64]),
    ("self_attn.vha_postmix_V", BF16, &[16, 64]),
];

const HCA: Weights = &[
    ("self_attn.core_attention.attn_sink", F32, &[64]),
    ("self_attn.gate_proj.weight", Q8, &[1024, 8192]),
    ("self_attn.kv_layernorm.weight", BF16, &[512]),
    ("self_attn.linear_kv_proj.weight", Q8, &[4096, 512]),
    ("self_attn.linear_o_group_proj", Q8, &[4096, 8192]),
    ("self_attn.linear_q_down_proj.weight", Q8, &[4096, 1024]),
    ("self_attn.linear_q_up_proj.weight", Q8, &[1024, 32768]),
    ("self_attn.o_proj.weight", Q8, &[8192, 4096]),
    ("self_attn.q_layernorm.weight", BF16, &[1024]),
];

const COMPRESSOR: Weights = &[
    ("self_attn.core_attention.compressor.ape", F32, &[512, 128]),
    (
        "self_attn.core_attention.compressor.linear_wgate.weight",
        BF16,
        &[4096, 512],
    ),
    (
        "self_attn.core_attention.compressor.linear_wkv.weight",
        BF16,
        &[4096, 512],
    ),
    (
        "self_attn.core_attention.compressor.norm.weight",
        BF16,
        &[512],
    ),
];

const DSA: Weights = &[
    (
        "self_attn.core_attention.indexer.flashindexer_bias",
        BF16,
        &[64],
    ),
    ("self_attn.core_attention.indexer.k_norm.bias", BF16, &[128]),
    (
        "self_attn.core_attention.indexer.k_norm.weight",
        BF16,
        &[128],
    ),
    (
        "self_attn.core_attention.indexer.linear_gate.weight",
        BF16,
        &[4096, 64],
    ),
    (
        "self_attn.core_attention.indexer.weights_proj.weight",
        BF16,
        &[4096, 64],
    ),
    (
        "self_attn.core_attention.indexer.wk.weight",
        BF16,
        &[4096, 128],
    ),
    (
        "self_attn.core_attention.indexer.wq_b.weight",
        Q8,
        &[1024, 8192],
    ),
    ("self_attn.core_attention.softmax_offset", BF16, &[64]),
    ("self_attn.gate_proj.weight", Q8, &[1024, 16384]),
    ("self_attn.kv_a_layernorm.weight", BF16, &[512]),
    ("self_attn.kv_a_proj_with_mqa.weight", Q8, &[4096, 576]),
    ("self_attn.kv_b_proj.weight", Q8, &[512, 28672]),
    ("self_attn.o_proj.weight", Q8, &[16384, 4096]),
    ("self_attn.q_a_layernorm.weight", BF16, &[1024]),
    ("self_attn.q_a_proj.weight", Q8, &[4096, 1024]),
    ("self_attn.q_b_proj.weight", Q8, &[1024, 16384]),
];

const DENSE: Weights = &[
    ("mlp.down_proj.weight", Q8, &[14336, 4096]),
    ("mlp.gate_proj.weight", Q8, &[4096, 14336]),
    ("mlp.up_proj.weight", Q8, &[4096, 14336]),
];

const MOE: Weights = &[
    ("block_sparse_moe.e_score_correction_bias", F32, &[512]),
    ("block_sparse_moe.fc1_latent_proj.weight", Q8, &[4096, 2048]),
    ("block_sparse_moe.fc2_latent_proj.weight", Q8, &[2048, 4096]),
    (
        "block_sparse_moe.gate.routed_scaling_factor_param",
        F32,
        &[512],
    ),
    ("block_sparse_moe.gate.weight", BF16, &[4096, 512]),
    ("block_sparse_moe.gate.weight_1", BF16, &[4096, 512]),
    ("block_sparse_moe.latent_norm.weight", BF16, &[2048]),
    (
        "block_sparse_moe.shared_experts.w1.weight",
        Q8,
        &[4096, 2048],
    ),
    (
        "block_sparse_moe.shared_experts.w2.weight",
        Q8,
        &[2048, 4096],
    ),
    (
        "block_sparse_moe.shared_experts.w3.weight",
        Q8,
        &[4096, 2048],
    ),
];

const HEAD: Weights = &[
    ("lm_head.weight", Q8, &[4096, 201216]),
    ("model.lm_head.multimax_ranges", BF16, &[4]),
    ("model.lm_head.multimax_ts", BF16, &[4]),
    ("model.mhc_contract.hc_head_base", F32, &[4]),
    ("model.mhc_contract.hc_head_fn", F32, &[4, 16384]),
    ("model.mhc_contract.hc_head_scale", F32, &[1]),
    ("model.norm.weight", BF16, &[4096]),
];

const DRAFT_HEAD: Weights = &[
    (
        "model.mtp.confidence_head.projection.weight",
        BF16,
        &[4352, 1],
    ),
    ("model.mtp.feature_norm.weight", BF16, &[4096]),
    ("model.mtp.feature_projection.weight", Q8, &[12288, 4096]),
    (
        "model.mtp.markov_head.markov_w1.weight",
        BF16,
        &[201216, 256],
    ),
    ("model.mtp.markov_head.markov_w2.weight", Q8, &[256, 201216]),
    ("model.mtp.mhc_contract.hc_head_base", F32, &[4]),
    ("model.mtp.mhc_contract.hc_head_fn", F32, &[4, 16384]),
    ("model.mtp.mhc_contract.hc_head_scale", F32, &[1]),
    ("model.mtp.norm.weight", BF16, &[4096]),
];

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

fn group(out: &mut Vec<LayoutSpec>, prefix: &str, weights: Weights, draft: bool) {
    for &(suffix, typ, dims) in weights {
        add(out, format!("{prefix}{suffix}"), typ, dims, draft);
    }
}

pub(crate) fn layouts() -> Vec<LayoutSpec> {
    let mut out = Vec::with_capacity(140_048);
    for i in 0..46 {
        let draft = i >= 43;
        let prefix = if draft {
            format!("model.mtp.{}.", i - 43)
        } else {
            format!("model.layers.{i}.")
        };
        group(&mut out, &prefix, BLOCK, draft);
        if !draft && i != 0 && i % 7 == 0 {
            group(&mut out, &prefix, DSA, false);
        } else {
            group(&mut out, &prefix, HCA, draft);
            if !draft {
                group(&mut out, &prefix, COMPRESSOR, false);
            }
        }
        if i == 0 {
            group(&mut out, &prefix, DENSE, false);
            continue;
        }
        group(&mut out, &prefix, MOE, draft);
        let p = format!("{prefix}block_sparse_moe");
        add(
            &mut out,
            format!("{p}.vq_codebook"),
            BOOK,
            &[8, 8192],
            draft,
        );
        add(
            &mut out,
            format!("{p}.vq_codebook_residual"),
            BOOK,
            &[8, 256],
            draft,
        );
        for e in 0..512 {
            for w in ["w1", "w3", "w2"] {
                let name = format!("{p}.experts.{e}.{w}.weight");
                add(
                    &mut out,
                    format!("{name}_residual"),
                    GVR8,
                    &[2048, 2048],
                    draft,
                );
                add(&mut out, name, GVQ1, &[2048, 2048], draft);
            }
        }
    }
    group(&mut out, "", HEAD, false);
    group(&mut out, "", DRAFT_HEAD, true);
    add(
        &mut out,
        "model.embed_tokens.weight".into(),
        BF16,
        &[4096, 201216],
        false,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trunk_and_draft_match_published_part_counts() {
        let all = layouts();
        let draft = all
            .iter()
            .filter(|s| matches!(s.class, TypeClass::OptionalExact(_)))
            .count();
        assert_eq!(draft, 3 * 3074 + 108);
        assert_eq!(all.len() - draft, 42 * 3074 + 1609 + 1);
    }
}
