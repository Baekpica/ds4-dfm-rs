//! Checkpoint tensor names and GGUF dimensions (fastest dimension first).
use super::{BOOK, EXPERT_FF, GVQ1, GVR8, LATENT};
use crate::{LayoutSpec, TypeClass};

const F32: u32 = 0;
const Q8: u32 = 8;
const Q4K: u32 = 12;
const BF16: u32 = 30;
type Weights = &'static [(&'static str, u32, &'static [u64])];

const LAYERS: u32 = 92;
const EXPERTS: u32 = 512;
// release.json: the sublayers holding each mixer or feed-forward kind.
const GDP_LAYERS: [u32; 40] = [
    0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 42, 44, 46, 49, 51, 53, 55,
    58, 60, 62, 65, 67, 69, 72, 74, 76, 79, 81, 83, 86, 88, 90,
];
const DSA_LAYERS: [u32; 12] = [5, 12, 19, 26, 33, 40, 47, 56, 63, 70, 77, 84];
const MOE_LAYERS: [u32; 36] = [
    5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37, 40, 42, 44, 47, 49, 51, 53, 56, 58,
    60, 63, 65, 67, 70, 72, 74, 77, 79, 81, 84, 86,
];
const DENSE_LAYERS: [u32; 4] = [1, 3, 89, 91];
// MoE layers whose experts carry the 8-bit residual stage.
const RESIDUAL_LAYERS: [u32; 12] = [33, 35, 37, 40, 42, 44, 47, 49, 51, 56, 81, 86];

const GDP: Weights = &[
    ("attention.decay.A_log", BF16, &[40]),
    ("attention.decay.dt_bias", BF16, &[40]),
    ("attention.k_conv1d.weight", BF16, &[4, 15360]),
    ("attention.o_norm.weight", BF16, &[2560]),
    ("attention.q_conv1d.weight", BF16, &[4, 5120]),
    ("attention.v_conv1d.weight", BF16, &[4, 7680]),
    ("attention.w_beta.weight", BF16, &[5632, 120]),
    ("attention.w_decay.weight", BF16, &[5632, 40]),
    ("attention.wk.weight", Q4K, &[5632, 15360]),
    ("attention.wo.weight", Q4K, &[2560, 5632]),
    ("attention.wo_gate.weight", Q4K, &[5632, 2560]),
    ("attention.wq.weight", Q4K, &[5632, 5120]),
    ("attention.wv.weight", Q4K, &[5632, 7680]),
];

const DSA: Weights = &[
    ("attention.indexer.k_norm.bias", BF16, &[128]),
    ("attention.indexer.k_norm.weight", BF16, &[128]),
    ("attention.indexer.q_input_norm.bias", BF16, &[5632]),
    ("attention.indexer.q_input_norm.weight", BF16, &[5632]),
    ("attention.indexer.weights_proj.weight", BF16, &[5632, 8]),
    ("attention.indexer.wk.weight", BF16, &[5632, 128]),
    ("attention.indexer.wq_b.weight", Q8, &[5632, 1024]),
    ("attention.wk.weight", BF16, &[5632, 256]),
    ("attention.wv.weight", BF16, &[5632, 256]),
];

// The trunk stores the DSA projections as Q4_K, the drafter as Q8_0.
const DSA_PROJ: [(&str, &[u64]); 2] = [
    ("attention.wo.weight", &[8192, 5632]),
    ("attention.wq.weight", &[5632, 8192]),
];

const MIXER_LINK: Weights = &[
    ("attention_connection.reader.read_logit", BF16, &[3]),
    (
        "attention_connection.writer.discount.retention_logit",
        BF16,
        &[3],
    ),
    ("attention_connection.writer.write_logit", BF16, &[3]),
];

const FFN_LINK: Weights = &[
    ("ffn_connection.reader.read_logit", BF16, &[3]),
    ("ffn_connection.writer.discount.retention_logit", BF16, &[3]),
    ("ffn_connection.writer.write_logit", BF16, &[3]),
];

const DENSE: [(&str, &[u64]); 2] = [
    ("ffn.ffn.w1.weight", &[5632, 22528]),
    ("ffn.ffn.w2.weight", &[22528, 5632]),
];

const MOE: Weights = &[
    ("gate.weight", BF16, &[5632, 512]),
    ("routed_expert_norm.weight", BF16, &[1536]),
    ("router_biases", F32, &[512]),
];

const MOE_PROJ: [(&str, &[u64]); 4] = [
    ("routed_expert_down_proj.weight", &[5632, 1536]),
    ("routed_expert_up_proj.weight", &[1536, 5632]),
    ("shared_experts.w1.weight", &[5632, 7168]),
    ("shared_experts.w2.weight", &[7168, 5632]),
];

const SHORTCUT: Weights = &[
    ("shortcut_moe_pre_norm.weight", BF16, &[5632]),
    ("shortcut_moe_reader.read_logit", BF16, &[3]),
];

const NORM: &[u64] = &[5632];

const HEAD: Weights = &[
    ("norm.weight", BF16, NORM),
    ("output.weight", Q4K, &[5632, 262144]),
    ("wide_residual_readout.read_logit", BF16, &[3]),
    ("tok_embeddings.weight", BF16, &[5632, 262144]),
];

const DRAFT_HEAD: Weights = &[
    ("mtp_linear.weight", Q8, &[11264, 5632]),
    ("mtp_norm.weight", BF16, NORM),
    ("mtp_norm_e.weight", BF16, NORM),
    ("mtp_norm_h.weight", BF16, NORM),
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

fn quantized(out: &mut Vec<LayoutSpec>, prefix: &str, weights: &[(&str, &[u64])], draft: bool) {
    let typ = if draft { Q8 } else { Q4K };
    for &(suffix, dims) in weights {
        add(out, format!("{prefix}{suffix}"), typ, dims, draft);
    }
}

// The codebooks, then w1 and w2 (and their residual planes) per expert.
fn experts(out: &mut Vec<LayoutSpec>, prefix: &str, residual: bool, draft: bool) {
    let stages: &[(&str, u32, u64)] = if residual {
        &[("", GVQ1, 8192), ("_residual", GVR8, 256)]
    } else {
        &[("", GVQ1, 8192)]
    };
    for &(stage, _, words) in stages {
        let name = format!("{prefix}vq_codebook{stage}");
        add(out, name, BOOK, &[8, words], draft);
    }
    for e in 0..EXPERTS {
        for &(stage, typ, _) in stages {
            for (w, dims) in [("w1", [LATENT, EXPERT_FF]), ("w2", [EXPERT_FF, LATENT])] {
                let name = format!("{prefix}experts.{e}.{w}.weight{stage}");
                add(out, name, typ, &dims, draft);
            }
        }
    }
}

fn moe(out: &mut Vec<LayoutSpec>, prefix: &str, residual: bool, draft: bool) {
    add(out, format!("{prefix}ffn_norm.weight"), BF16, NORM, draft);
    group(out, prefix, MOE, draft);
    quantized(out, prefix, &MOE_PROJ, draft);
    experts(out, prefix, residual, draft);
}

fn dsa(out: &mut Vec<LayoutSpec>, prefix: &str, draft: bool) {
    let name = format!("{prefix}attention_norm.weight");
    add(out, name, BF16, NORM, draft);
    group(out, prefix, DSA, draft);
    quantized(out, prefix, &DSA_PROJ, draft);
}

pub(crate) fn layouts() -> Vec<LayoutSpec> {
    let mut out = Vec::with_capacity(51_605);
    for i in 0..LAYERS {
        let prefix = format!("layers.{i}.");
        if GDP_LAYERS.contains(&i) {
            let name = format!("{prefix}attention_norm.weight");
            add(&mut out, name, BF16, NORM, false);
            group(&mut out, &prefix, GDP, false);
            group(&mut out, &prefix, MIXER_LINK, false);
        }
        if DSA_LAYERS.contains(&i) {
            dsa(&mut out, &prefix, false);
            group(&mut out, &prefix, MIXER_LINK, false);
        }
        if DENSE_LAYERS.contains(&i) {
            let name = format!("{prefix}ffn_norm.weight");
            add(&mut out, name, BF16, NORM, false);
            quantized(&mut out, &prefix, &DENSE, false);
            group(&mut out, &prefix, FFN_LINK, false);
        }
        if MOE_LAYERS.contains(&i) {
            moe(&mut out, &prefix, RESIDUAL_LAYERS.contains(&i), false);
            group(&mut out, &prefix, SHORTCUT, false);
            group(&mut out, &prefix, FFN_LINK, false);
        }
    }
    group(&mut out, "", HEAD, false);
    // The drafter block: DSA attention and a MoE without the shortcut reader.
    let prefix = "mtp_layers.0.";
    dsa(&mut out, prefix, true);
    moe(&mut out, prefix, false, true);
    group(&mut out, "", DRAFT_HEAD, true);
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
        assert_eq!(draft, 1025 + 24);
        assert_eq!(all.len() - draft, 24 * 1025 + 12 * 2050 + 1355 + 1);
        let mut names: Vec<_> = all.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), all.len());
    }
}
