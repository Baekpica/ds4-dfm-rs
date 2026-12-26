//! Original HF names and the selected recipe's stored types: 505 Q4_K
//! projections (504 nonexpert + head), native FP8 KDA f/g and MLA kv_b,
//! BF16/F32 controls, and per-layer GVQ1 experts. Layer 72 is the optional
//! MTP block; its tensors are present together or not at all. The v2
//! recipe's Q8_0 embedding and Q4_K KDA f/g (super::recipe_types) are the
//! alternate types; their FP8 scales exist only beside FP8 weights.
//!
//! Ling-3.3 has no layer 72: CSA layers carry `w_kc`/`w_vc` and an indexer in
//! place of `kv_b_proj`, and the optional tensors are its DSpark drafter.
use super::{BF16, CODEBOOK, F32, FP8, Q4_K, Q8_0, SCALE_BLOCK, VECTOR, VQ};
use crate::{LayoutSpec, TypeClass, Variant};

pub(super) const EMBED: u64 = 4096;
pub(super) const VOCAB: u64 = 157_184;
pub(super) const TRUNK: u32 = 72;
pub(super) const MTP: u32 = TRUNK;
const EXPERTS: u32 = 512;
const FFN: u64 = 1280;
const DENSE_FFN: u64 = 10240;
const LEADING_DENSE: u32 = 4;
const LAYER_GROUP: u32 = 8;
const HEADS: u64 = 64;
const KDA_HEAD: u64 = 128;
const KDA_WIDTH: u64 = HEADS * KDA_HEAD;
const KDA_CONV: u64 = 4;
const Q_RANK: u64 = 1536;
const KV_RANK: u64 = 512;
const ROPE: u64 = 64;
const NOPE: u64 = 128;
const VALUE: u64 = 128;
/// CSA indexer: 32 heads of 128 over keys pooled from four rows.
const INDEX_HEADS: u64 = 32;
const INDEX_HEAD: u64 = 128;
const INDEX_POOL: u64 = 4;
/// DSpark: three blocks of 128 experts over the target's tapped layers.
pub(super) const DRAFT_LAYERS: u32 = 3;
const DRAFT_EXPERTS: u64 = 128;
const DRAFT_TAPS: u64 = 3;
const MARKOV_RANK: u64 = 256;
/// RECIPE.md: these trunk layers and MTP use K8192; the rest K4096.
const K8192_LAYERS: [u32; 9] = [4, 5, 6, 9, 12, 43, 57, 58, MTP];

pub(super) fn is_mla(il: u32) -> bool {
    il == MTP || (il + 1).is_multiple_of(LAYER_GROUP)
}

pub(super) fn codewords(il: u32) -> u64 {
    if K8192_LAYERS.contains(&il) {
        8192
    } else {
        4096
    }
}

fn tensor(out: &mut Vec<LayoutSpec>, il: u32, name: String, typ: u32, shape: &[u64]) {
    let mut dim = [0; 8];
    for (i, &n) in shape.iter().rev().enumerate() {
        dim[i] = n;
    }
    let class = if il >= TRUNK {
        TypeClass::OptionalExact(typ)
    } else {
        TypeClass::Exact(typ)
    };
    out.push(LayoutSpec {
        name,
        class,
        ndim: shape.len() as u32,
        dim,
    });
}

fn matrix(out: &mut Vec<LayoutSpec>, il: u32, prefix: &str, typ: u32, rows: u64, cols: u64) {
    tensor(out, il, format!("{prefix}.weight"), typ, &[rows, cols]);
    if typ == FP8 {
        tensor(
            out,
            il,
            format!("{prefix}.weight_scale_inv"),
            F32,
            &[rows.div_ceil(SCALE_BLOCK), cols.div_ceil(SCALE_BLOCK)],
        );
    }
}

// A trunk matrix the v2 recipes re-encode: `typ` (v1) or `v2`, its FP8
// scale optional (super::validate_native pairs scales with FP8 weights).
fn native(out: &mut Vec<LayoutSpec>, prefix: &str, typ: u32, v2: u32, rows: u64, cols: u64) {
    out.push(LayoutSpec {
        name: format!("{prefix}.weight"),
        class: TypeClass::Ling31Native(typ, v2),
        ndim: 2,
        dim: [cols, rows, 0, 0, 0, 0, 0, 0],
    });
    if typ == FP8 {
        out.push(LayoutSpec {
            name: format!("{prefix}.weight_scale_inv"),
            class: TypeClass::Ling31Scale,
            ndim: 2,
            dim: [
                cols.div_ceil(SCALE_BLOCK),
                rows.div_ceil(SCALE_BLOCK),
                0,
                0,
                0,
                0,
                0,
                0,
            ],
        });
    }
}

fn mlp(out: &mut Vec<LayoutSpec>, il: u32, prefix: &str, typ: u32, hidden: u64) {
    for name in ["gate_proj", "up_proj"] {
        matrix(out, il, &format!("{prefix}.{name}"), typ, hidden, EMBED);
    }
    matrix(out, il, &format!("{prefix}.down_proj"), typ, EMBED, hidden);
}

fn attention(out: &mut Vec<LayoutSpec>, variant: Variant, il: u32, a: &str) {
    if !is_mla(il) {
        for role in ["q", "k", "v"] {
            matrix(out, il, &format!("{a}.{role}_proj"), Q4_K, KDA_WIDTH, EMBED);
            tensor(
                out,
                il,
                format!("{a}.{role}_conv1d.weight"),
                BF16,
                &[KDA_WIDTH, 1, KDA_CONV],
            );
        }
        for role in ["f", "g"] {
            native(
                out,
                &format!("{a}.{role}_proj"),
                FP8,
                Q4_K,
                KDA_WIDTH,
                EMBED,
            );
        }
        matrix(out, il, &format!("{a}.b_proj"), BF16, HEADS, EMBED);
        matrix(out, il, &format!("{a}.o_proj"), Q4_K, EMBED, KDA_WIDTH);
        tensor(out, il, format!("{a}.o_norm.weight"), BF16, &[KDA_HEAD]);
        tensor(out, il, format!("{a}.A_log"), F32, &[HEADS]);
        tensor(out, il, format!("{a}.dt_bias"), F32, &[KDA_WIDTH]);
        return;
    }
    // MTP nonexperts keep their original FP8 (and the BF16 trunk gate).
    let (proj, gate) = if il == MTP { (FP8, FP8) } else { (Q4_K, BF16) };
    matrix(out, il, &format!("{a}.q_a_proj"), proj, Q_RANK, EMBED);
    matrix(
        out,
        il,
        &format!("{a}.q_b_proj"),
        proj,
        HEADS * (NOPE + ROPE),
        Q_RANK,
    );
    matrix(
        out,
        il,
        &format!("{a}.kv_a_proj_with_mqa"),
        proj,
        KV_RANK + ROPE,
        EMBED,
    );
    if variant == Variant::Ling33FlashVq {
        sparse(out, il, a);
    } else {
        matrix(
            out,
            il,
            &format!("{a}.kv_b_proj"),
            FP8,
            HEADS * (NOPE + VALUE),
            KV_RANK,
        );
    }
    matrix(out, il, &format!("{a}.dense"), proj, EMBED, HEADS * VALUE);
    matrix(out, il, &format!("{a}.g_proj"), gate, HEADS, EMBED);
    tensor(
        out,
        il,
        format!("{a}.q_a_layernorm.weight"),
        BF16,
        &[Q_RANK],
    );
    tensor(
        out,
        il,
        format!("{a}.kv_a_layernorm.weight"),
        BF16,
        &[KV_RANK],
    );
}

/// CSA: the per-head key and value maps and the indexer that picks 4-row blocks.
fn sparse(out: &mut Vec<LayoutSpec>, il: u32, a: &str) {
    let x = format!("{a}.indexer");
    for (name, shape) in [
        (format!("{a}.w_kc"), vec![HEADS, NOPE, KV_RANK]),
        (format!("{a}.w_vc"), vec![HEADS, KV_RANK, VALUE]),
        (
            format!("{x}.wq_b.weight"),
            vec![INDEX_HEADS * INDEX_HEAD, Q_RANK],
        ),
        (format!("{x}.wk.weight"), vec![INDEX_HEAD, EMBED]),
        (format!("{x}.wk_gate.weight"), vec![INDEX_HEAD, EMBED]),
        (format!("{x}.wk_gate_ape"), vec![INDEX_POOL, INDEX_HEAD]),
        (format!("{x}.k_norm.weight"), vec![INDEX_HEAD]),
        (format!("{x}.k_norm.bias"), vec![INDEX_HEAD]),
        (format!("{x}.weights_proj.weight"), vec![INDEX_HEADS, EMBED]),
    ] {
        tensor(out, il, name, BF16, &shape);
    }
}

fn layer(out: &mut Vec<LayoutSpec>, variant: Variant, il: u32) {
    let p = format!("model.layers.{il}");
    for name in ["input_layernorm", "post_attention_layernorm"] {
        tensor(out, il, format!("{p}.{name}.weight"), BF16, &[EMBED]);
    }
    attention(out, variant, il, &format!("{p}.attention"));
    if il < LEADING_DENSE {
        mlp(out, il, &format!("{p}.mlp"), Q4_K, DENSE_FFN);
        return;
    }
    let experts = u64::from(EXPERTS);
    matrix(out, il, &format!("{p}.mlp.gate"), BF16, experts, EMBED);
    tensor(
        out,
        il,
        format!("{p}.mlp.gate.expert_bias"),
        F32,
        &[experts],
    );
    let shared = if il == MTP { FP8 } else { Q4_K };
    mlp(out, il, &format!("{p}.mlp.shared_experts"), shared, FFN);
    for expert in 0..EXPERTS {
        mlp(out, il, &format!("{p}.mlp.experts.{expert}"), VQ, FFN);
    }
    tensor(
        out,
        il,
        format!("{p}.mlp.vq_codebook"),
        CODEBOOK,
        &[codewords(il), u64::from(VECTOR)],
    );
    if il == MTP {
        matrix(out, il, &format!("{p}.eh_proj"), BF16, EMBED, 2 * EMBED);
        for role in ["enorm", "hnorm", "final_layernorm"] {
            tensor(out, il, format!("{p}.{role}.weight"), BF16, &[EMBED]);
        }
    }
}

/// Ling-3.3's DSpark drafter, optional as a whole like the MTP block. Block
/// `b`'s experts are layer `TRUNK + b` in the release.
fn drafter(out: &mut Vec<LayoutSpec>) {
    let il = TRUNK;
    matrix(
        out,
        il,
        "dspark.target_proj",
        Q8_0,
        EMBED,
        DRAFT_TAPS * EMBED,
    );
    for name in ["target_norm", "final_layernorm"] {
        tensor(out, il, format!("dspark.{name}.weight"), BF16, &[EMBED]);
    }
    let head = "dspark.markov_head";
    matrix(
        out,
        il,
        &format!("{head}.markov_w1"),
        BF16,
        VOCAB,
        MARKOV_RANK,
    );
    matrix(
        out,
        il,
        &format!("{head}.markov_w2"),
        Q8_0,
        VOCAB,
        MARKOV_RANK,
    );
    let confidence = "dspark.confidence_head.proj";
    matrix(out, il, confidence, BF16, 1, EMBED + MARKOV_RANK);
    tensor(out, il, format!("{confidence}.bias"), BF16, &[1]);

    for b in 0..DRAFT_LAYERS {
        let p = format!("dspark.layers.{b}");
        for (name, width) in [
            ("input_layernorm", EMBED),
            ("post_attention_layernorm", EMBED),
            ("attention.q_a_layernorm", Q_RANK),
            ("attention.kv_a_layernorm", KV_RANK),
        ] {
            tensor(out, il, format!("{p}.{name}.weight"), BF16, &[width]);
        }
        for (name, typ, rows, cols) in [
            ("attention.q_a_proj", Q8_0, Q_RANK, EMBED),
            ("attention.q_b_proj", Q8_0, HEADS * (NOPE + ROPE), Q_RANK),
            ("attention.kv_a_proj_with_mqa", Q8_0, KV_RANK + ROPE, EMBED),
            ("attention.kv_b_proj", BF16, HEADS * (NOPE + VALUE), KV_RANK),
            ("attention.dense", Q8_0, EMBED, HEADS * VALUE),
            ("attention.g_proj", BF16, HEADS, EMBED),
            ("mlp.gate", BF16, DRAFT_EXPERTS, EMBED),
        ] {
            matrix(out, il, &format!("{p}.{name}"), typ, rows, cols);
        }
        let bias = format!("{p}.mlp.gate.expert_bias");
        tensor(out, il, bias, F32, &[DRAFT_EXPERTS]);
        mlp(out, il, &format!("{p}.mlp.shared_experts"), Q8_0, FFN);
        for expert in 0..DRAFT_EXPERTS {
            mlp(out, il, &format!("{p}.mlp.experts.{expert}"), VQ, FFN);
        }
        let book = format!("{p}.mlp.vq_codebook");
        tensor(out, il, book, CODEBOOK, &[4096, u64::from(VECTOR)]);
    }
}

pub(super) fn layouts(variant: Variant) -> Vec<LayoutSpec> {
    let mut out = Vec::new();
    native(&mut out, "model.word_embeddings", BF16, Q8_0, VOCAB, EMBED);
    matrix(&mut out, 0, "lm_head", Q4_K, VOCAB, EMBED);
    tensor(&mut out, 0, "model.norm.weight".into(), BF16, &[EMBED]);
    for il in 0..TRUNK {
        layer(&mut out, variant, il);
    }
    if variant == Variant::Ling33FlashVq {
        drafter(&mut out);
    } else {
        layer(&mut out, variant, MTP);
    }
    out
}
