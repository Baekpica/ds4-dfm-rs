//! Agnes-3.1-Pro's drafter: tools/agnes_dflash2.py's conversion of
//! Dyluhn/Agnes-3.1-Pro-DFlash2.

use crate::dflash2::{Contract, Tensor, BF16, F32, Q8_0};

/// Proposals of a block: the rows behind its anchor.
pub(crate) const DRAFTS: i32 = 7;

const HIDDEN: u64 = 2560;
const TAPS: u64 = 5;
const LAYERS: u64 = 5;
const HEADS: u64 = 4096;
const KV: u64 = 1024;
const FF: u64 = 7680;
const MIX: u64 = 640;
const RANK: u64 = 256;
const VOCAB: u64 = 248_320;

pub(crate) const CONTRACT: Contract = Contract {
    target: "Agnes-3.1-Pro",
    arch: "agnes_dflash2",
    source: "Dyluhn/Agnes-3.1-Pro-DFlash2",
    // Revision 192efa07c2bf435f97929196131a57e446f7c0c6.
    sha256: "498cb60b03ea25aa7a89d9c7dd819e44a13ee4acd661585983fe94995bbae246",
    target_layers: "5,15,33,43,53",
    u32s: &[
        ("block_count", 5),
        ("embedding_length", 2560),
        ("feed_forward_length", 7680),
        ("attention.head_count", 32),
        ("attention.head_count_kv", 8),
        ("attention.key_length", 128),
        ("attention.sliding_window", 2048),
        ("vocab_size", 248_320),
        ("block_size", 8),
        ("mask_token_id", 248_077),
        ("conv_kernel_size", 2),
        ("conv_group_size", 16),
        ("selector_rank", 256),
        ("selector_top_k", 16),
        ("stream_mean", 1),
    ],
    f32s: &[
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("rope.freq_base", 10000.0),
    ],
    tensors,
};

fn tensors() -> Vec<Tensor> {
    let selector = |name| format!("candidate_selector.{name}");
    let mut out = vec![
        ("fc.weight".into(), Q8_0, vec![TAPS * HIDDEN, HIDDEN]),
        ("kv.weight".into(), Q8_0, vec![HIDDEN, LAYERS * 2 * KV]),
        ("hidden_norm.weight".into(), F32, vec![HIDDEN]),
        ("norm.weight".into(), F32, vec![HIDDEN]),
        (
            selector("hidden_projection.weight"),
            Q8_0,
            vec![HIDDEN, RANK],
        ),
        (selector("predecessor_codebook"), BF16, vec![RANK, VOCAB]),
        (selector("successor_codebook"), BF16, vec![RANK, VOCAB]),
    ];
    for il in 0..LAYERS {
        let layer: [(&str, u32, Vec<u64>); 13] = [
            ("input_layernorm.weight", F32, vec![HIDDEN]),
            ("post_attention_layernorm.weight", F32, vec![HIDDEN]),
            ("self_attn.q_proj.weight", Q8_0, vec![HIDDEN, HEADS]),
            ("self_attn.o_proj.weight", Q8_0, vec![HEADS, HIDDEN]),
            ("self_attn.q_norm.weight", F32, vec![128]),
            ("self_attn.k_norm.weight", F32, vec![128]),
            ("mlp.gate_proj.weight", Q8_0, vec![HIDDEN, FF]),
            ("mlp.up_proj.weight", Q8_0, vec![HIDDEN, FF]),
            ("mlp.down_proj.weight", Q8_0, vec![FF, HIDDEN]),
            (
                "attention_conv.kernel_projection.weight",
                Q8_0,
                vec![HIDDEN, MIX],
            ),
            ("attention_conv.base_kernel", F32, vec![HIDDEN, 2, 2]),
            ("mlp_conv.kernel_projection.weight", Q8_0, vec![HIDDEN, MIX]),
            ("mlp_conv.base_kernel", F32, vec![HIDDEN, 2, 2]),
        ];
        out.extend(
            layer
                .into_iter()
                .map(|(name, typ, dims)| (format!("layers.{il}.{name}"), typ, dims)),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn contract_covers_the_converter_output() {
        // tools/agnes_dflash2.py writes 72 tensors.
        let want = super::tensors();
        let names: std::collections::HashSet<_> = want.iter().map(|(n, _, _)| n.as_str()).collect();
        assert_eq!((want.len(), names.len()), (72, 72));
    }
}
