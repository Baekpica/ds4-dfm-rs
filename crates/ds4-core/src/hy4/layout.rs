//! GGUF dimensions (input width first) of the MQ-Q5-SSD-ENGRAM-FP8 recipe
//! and its MQ-Q5-Q8 derivation. The two Hy4.1 bodies repeat them without
//! the expert stacks, which become one `HSS4` span and six books per layer.
use super::Release;
use crate::{LayoutSpec, TypeClass};

const F32: u32 = 0;
const BF16: u32 = 30;
const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const Q5_K: u32 = 13;

pub(super) fn sparse(layer: u32) -> bool {
    layer == 0 || layer % 4 == 1
}

pub(super) fn engram(layer: u32) -> bool {
    matches!(layer, 1 | 11 | 21 | 31)
}

fn tensor(name: String, ty: u32, dims: &[u64]) -> LayoutSpec {
    let mut dim = [0; 8];
    dim[..dims.len()].copy_from_slice(dims);
    LayoutSpec {
        name,
        class: TypeClass::Exact(ty),
        ndim: dims.len() as u32,
        dim,
    }
}

/// MQ-Q5-Q8-SSD-ENGRAM-FP8 stores these BF16 projections as Q8_0 and the
/// F32 router (widened BF16 values) as BF16.
fn derived(name: &str) -> Option<u32> {
    const Q8_ROLES: [&str; 10] = [
        "attn_q_a.weight",
        "attn_kv_a_mqa.weight",
        "attn_k_b.weight",
        "attn_v_b.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "ffn_routed_down.weight",
        "ffn_routed_up.weight",
        "engram_kv.weight",
    ];
    const Q8_NAMES: [&str; 4] = [
        "output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ];
    let role = name.splitn(3, '.').nth(2).unwrap_or(name);
    if Q8_NAMES.contains(&name) || (name.starts_with("blk.") && Q8_ROLES.contains(&role)) {
        return Some(Q8_0);
    }
    name.ends_with(".ffn_gate_inp.weight").then_some(BF16)
}

pub(crate) fn layouts(release: Release) -> Vec<LayoutSpec> {
    let mut out = vec![
        tensor("token_embd.weight".into(), BF16, &[3072, 120832]),
        tensor("output.weight".into(), BF16, &[3072, 120832]),
        tensor("output_norm.weight".into(), F32, &[3072]),
        tensor("output_hc_fn.weight".into(), F32, &[12288, 4]),
        tensor("output_hc_scale.weight".into(), F32, &[1]),
        tensor("output_hc_base.weight".into(), F32, &[4]),
    ];
    for i in 0..42 {
        let heads = if sparse(i) { 32 } else { 64 };
        let projection = if i == 0 { BF16 } else { Q8_0 };
        let mut add = |name: &str, ty, dims: &[u64]| {
            out.push(tensor(format!("blk.{i}.{name}"), ty, dims));
        };
        for name in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
        ] {
            add(&format!("{name}.weight"), F32, &[3072]);
        }
        add("attn_q_a.weight", BF16, &[3072, 1024]);
        add("attn_q_a_norm.weight", F32, &[1024]);
        add("attn_q_b.weight", projection, &[1024, heads * 256]);
        add("attn_kv_a_mqa.weight", BF16, &[3072, 576]);
        add("attn_kv_a_norm.weight", F32, &[512]);
        add("attn_k_b.weight", BF16, &[192, 512, heads]);
        add("attn_v_b.weight", BF16, &[512, 256, heads]);
        add("attn_output.weight", projection, &[heads * 256, 3072]);
        add("attn_gate.weight", projection, &[3072, heads * 256]);
        add("attn_sinks.weight", F32, &[heads]);
        for sub in ["attn", "ffn"] {
            add(&format!("hc_{sub}_fn.weight"), F32, &[12288, 8]);
            add(&format!("hc_{sub}_base.weight"), F32, &[8]);
            add(&format!("hc_{sub}_scale.weight"), F32, &[2]);
        }
        if sparse(i) {
            add("indexer.attn_k.weight", BF16, &[3072, 128]);
            add("indexer.k_norm.weight", F32, &[128]);
            add("indexer.attn_q_b.weight", BF16, &[1024, 2048]);
            add("indexer.proj.weight", F32, &[3072, 16]);
            for name in ["value", "gate"] {
                add(
                    &format!("indexer_compressor_{name}.weight"),
                    F32,
                    &[128, 128],
                );
            }
            add("indexer_compressor_ape.weight", F32, &[128, 4]);
            add("indexer_compressor_norm.weight", F32, &[128]);
        }
        if engram(i) {
            add("engram_kv.weight", BF16, &[1536, 15360]);
            add("engram_kv_b.weight", F32, &[3072, 5]);
            for name in ["gate", "norm_key", "norm_query", "hc_scale"] {
                add(&format!("engram_{name}.weight"), F32, &[3072, 4]);
            }
            add("engram_lookup_norm.weight", F32, &[96, 16]);
            add("engram_pre_gamma.weight", F32, &[3072]);
        }
        if i == 0 {
            add("ffn_gate.weight", BF16, &[3072, 13824]);
            add("ffn_up.weight", BF16, &[3072, 13824]);
            add("ffn_down.weight", BF16, &[13824, 3072]);
        } else {
            let gate = if (7..=29).contains(&i) { Q5_K } else { Q4_K };
            add("ffn_gate_inp.weight", F32, &[3072, 512]);
            add("exp_probs_b.bias", F32, &[512]);
            add("ffn_routed_down.weight", BF16, &[3072, 1536]);
            add("ffn_routed_up.weight", BF16, &[1536, 3072]);
            add("ffn_gate_shexp.weight", BF16, &[3072, 1536]);
            add("ffn_up_shexp.weight", BF16, &[3072, 1536]);
            add("ffn_down_shexp.weight", BF16, &[1536, 3072]);
            if release == Release::Hy41 {
                for projection in ["gate", "up", "down"] {
                    let book = format!("ffn_{projection}_exps.ss_book");
                    add(&book, super::vq::BOOK, &[4, 4096]);
                    let book = format!("ffn_{projection}_exps.ss_residual_book");
                    add(&book, super::vq::BOOK, &[4, 16]);
                }
                // Expert-major: gate, up and down of expert 0, then expert 1.
                add("ffn_exps.weight", super::vq::HSS4, &[1536, 1536, 3 * 512]);
                continue;
            }
            add("ffn_gate_exps.weight", gate, &[1536, 1536, 512]);
            add("ffn_up_exps.weight", gate, &[1536, 1536, 512]);
            add("ffn_down_exps.weight", Q5_K, &[1536, 1536, 512]);
        }
    }
    for spec in &mut out {
        if let (TypeClass::Exact(source), Some(q8)) = (spec.class, derived(&spec.name)) {
            spec.class = TypeClass::Hy4Native(source, q8);
        }
    }
    out
}
