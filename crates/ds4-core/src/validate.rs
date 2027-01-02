//! Host-owned `config_validate_model`.
//!
//! Copied from `ds4.c`. Identify selects the pinned shape; this checks
//! every required key against that shape (plus DeepSeek compress / SwiGLU
//! arrays, Solar GQA schedule, EXAONE LLLG pattern, Motif/dots3 SHAs).
//! When `Model::open` succeeds, native applies the host shape and skips
//! C `config_validate_model`.

use crate::bind::{
    dots3_layer_is_full_attention, expected_compress_ratio, glm53_layer_is_kda,
    qwen4exp_layer_is_full_attention, solar_layer_is_gqa,
};
use crate::gguf::{
    GgufError, GgufFile, GGUF_VALUE_BOOL, GGUF_VALUE_FLOAT32, GGUF_VALUE_FLOAT64, GGUF_VALUE_INT32,
    GGUF_VALUE_STRING, GGUF_VALUE_UINT32,
};
use crate::identify::{identify_file, IdentifyError};
use crate::shape::{
    route_architecture, ArchRoute, ModelFamily, Shape, Variant, SHAPE_DOTS3_NOTE_PREV, SHAPE_FLASH,
    SHAPE_GLM53_FLASH, SHAPE_K2_HORIZON_375B, SHAPE_KEXAONE_236B, SHAPE_MOTIF3, SHAPE_PRO,
    SHAPE_QWEN35, SHAPE_QWEN38_FLASH_NEXT, SHAPE_SOLAR_OPEN2_250B,
};
use crate::tensors::TensorInventory;

const MOTIF_SHA: &[u8] = b"30f14b635d3258a18c3ff7e69829f8fbfa775e87477ffabb59a79115bba820a5";
const DOTS3_SHA: &[u8] = b"99b7de680dd456111c36efb8749f8ae7177328e97b65a3e39a6700cbc1173833";
const DARWIN_REVISION: &[u8] = b"bc3c7b0410b40c085b78084e13f01c12df31087b";
const SWIFT_REVISION: &[u8] = b"0bd4fe22431372cdad1979267d3ab45aa7e6150a";
const THINKINGCAP_REVISION: &[u8] = b"d90c9fedadaf7556df4206e6bea5a6b391b1a58e";
const QWEN_REVISIONS: [&[u8]; 5] = [
    b"f5d08274bafd880402bd16f5e3e6c514136ec06c",
    b"8336e613ea508b13c2159bd0f68965d97a606b95",
    // Darwin retains the pinned Qwen graph and Community License.
    DARWIN_REVISION,
    // Swift retains the pinned Qwen graph under its own license.
    SWIFT_REVISION,
    // ThinkingCap retains the pinned Qwen graph, tokenizer and license.
    THINKINGCAP_REVISION,
];

/// V4.1 gives the compression ratio per layer from the official config and
/// there is no formula to match, so only the range 0..=2 is enforced
/// (core_validate.c:26-33). The older tables keep the derived expectation.
const V41_MAX_COMPRESS_RATIO: u32 = 2;
const QWEN_CONFIG_SHA: &[u8] = b"889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b";
const AGNES_CONFIG_SHA: &[u8] = b"5e8f3615c24a69183ce5c9d673602a2a19ce3d573e60f7af704eded2e14d64cf";
const AGNES_LICENSE_SHA: &[u8] =
    b"465dcafcac7d3542a0cfc150fc550e0b7228c22ee68c8f1f81db942e7c658cb4";
const QWEN_LICENSE_SHA: &[u8] = b"a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08";
const SWIFT_LICENSE_SHA: &[u8] =
    b"7a3af3e6b43fcb7c486ea8167252a36a9532dcbdf02d1704a749881872ec551c";

#[derive(Debug)]
pub enum ValidateError {
    Identify(IdentifyError),
    Gguf(GgufError),
    Token(&'static str),
    TokenKey(&'static str, String),
    TokenLayer(&'static str, u32),
}

impl ValidateError {
    pub fn token(&self) -> String {
        match self {
            ValidateError::Identify(e) => e.token(),
            ValidateError::Gguf(e) => e.token(),
            ValidateError::Token(t) => (*t).into(),
            ValidateError::TokenKey(kind, k) => format!("{kind} {k}"),
            ValidateError::TokenLayer(kind, n) => format!("{kind} {n}"),
        }
    }
}

impl std::fmt::Display for ValidateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.token())
    }
}

impl std::error::Error for ValidateError {}

impl From<IdentifyError> for ValidateError {
    fn from(e: IdentifyError) -> Self {
        ValidateError::Identify(e)
    }
}

impl From<GgufError> for ValidateError {
    fn from(e: GgufError) -> Self {
        ValidateError::Gguf(e)
    }
}

fn missing(key: &'static str) -> ValidateError {
    ValidateError::TokenKey("missing-key", key.into())
}

fn mismatch(name: &'static str) -> ValidateError {
    ValidateError::TokenKey("mismatch", name.into())
}

fn mismatch_f32(name: &'static str) -> ValidateError {
    ValidateError::TokenKey("mismatch-f32", name.into())
}

fn mismatch_bool(name: &'static str) -> ValidateError {
    ValidateError::TokenKey("mismatch-bool", name.into())
}

fn mismatch_u64(name: &'static str) -> ValidateError {
    ValidateError::TokenKey("mismatch-u64", name.into())
}

fn f32_eq(got: f32, expected: f32) -> bool {
    let scale = if expected.abs() > 1.0 {
        expected.abs()
    } else {
        1.0
    };
    (got - expected).abs() <= scale * 1.0e-6
}

fn req_u32(g: &GgufFile, key: &'static str) -> Result<u32, ValidateError> {
    g.get_u32(key).ok_or_else(|| missing(key))
}

fn req_u64c(g: &GgufFile, key: &'static str) -> Result<u64, ValidateError> {
    g.get_u64_compat(key).ok_or_else(|| missing(key))
}

fn req_f32(g: &GgufFile, key: &'static str) -> Result<f32, ValidateError> {
    g.get_f32_compat(key).ok_or_else(|| missing(key))
}

fn req_bool(g: &GgufFile, key: &'static str) -> Result<bool, ValidateError> {
    g.get_bool(key).ok_or_else(|| missing(key))
}

fn missing_owned(key: String) -> ValidateError {
    ValidateError::TokenKey("missing-key", key)
}

fn dots3_u32(g: &GgufFile, suffix: &str) -> Result<u32, ValidateError> {
    let neu = format!("dots3note.{suffix}");
    if let Some(v) = g.get_u32(&neu) {
        return Ok(v);
    }
    let old = format!("dots3-note.{suffix}");
    g.get_u32(&old).ok_or_else(|| missing_owned(old))
}

fn dots3_u64c(g: &GgufFile, suffix: &str) -> Result<u64, ValidateError> {
    let neu = format!("dots3note.{suffix}");
    if let Some(v) = g.get_u64_compat(&neu) {
        return Ok(v);
    }
    let old = format!("dots3-note.{suffix}");
    g.get_u64_compat(&old).ok_or_else(|| missing_owned(old))
}

fn dots3_f32(g: &GgufFile, suffix: &str) -> Result<f32, ValidateError> {
    let neu = format!("dots3note.{suffix}");
    if let Some(v) = g.get_f32_compat(&neu) {
        return Ok(v);
    }
    let old = format!("dots3-note.{suffix}");
    g.get_f32_compat(&old).ok_or_else(|| missing_owned(old))
}

fn dots3_bool(g: &GgufFile, suffix: &str) -> Result<bool, ValidateError> {
    let neu = format!("dots3note.{suffix}");
    if let Some(v) = g.get_bool(&neu) {
        return Ok(v);
    }
    let old = format!("dots3-note.{suffix}");
    g.get_bool(&old).ok_or_else(|| missing_owned(old))
}

fn dots3_string<'a>(g: &'a GgufFile, suffix: &str) -> Result<&'a [u8], ValidateError> {
    let neu = format!("dots3note.{suffix}");
    if let Some(v) = g.get_string(&neu) {
        return Ok(v);
    }
    let old = format!("dots3-note.{suffix}");
    g.get_string(&old).ok_or_else(|| missing_owned(old))
}

fn expect_u32(name: &'static str, got: u32, want: u32) -> Result<(), ValidateError> {
    if got == want {
        Ok(())
    } else {
        Err(mismatch(name))
    }
}

fn expect_u64(name: &'static str, got: u64, want: u64) -> Result<(), ValidateError> {
    if got == want {
        Ok(())
    } else {
        Err(mismatch_u64(name))
    }
}

fn expect_f32(name: &'static str, got: f32, want: f32) -> Result<(), ValidateError> {
    if f32_eq(got, want) {
        Ok(())
    } else {
        Err(mismatch_f32(name))
    }
}

fn expect_bool(name: &'static str, got: bool, want: bool) -> Result<(), ValidateError> {
    if got == want {
        Ok(())
    } else {
        Err(mismatch_bool(name))
    }
}

fn expect_string(g: &GgufFile, key: &'static str, want: &[u8]) -> Result<(), ValidateError> {
    if g.get_string(key) == Some(want) {
        Ok(())
    } else {
        Err(ValidateError::TokenKey("mismatch-string", key.into()))
    }
}

fn has_key(g: &GgufFile, key: &str) -> bool {
    g.kv_entries()
        .iter()
        .any(|e| g.key_bytes(e) == key.as_bytes())
}

fn array_nonnegative_u32s(
    g: &GgufFile,
    key: &'static str,
    len: u64,
) -> Result<Vec<u32>, ValidateError> {
    let arr = g
        .get_array(key)
        .ok_or(ValidateError::TokenKey("missing-array", key.into()))?;
    if arr.len != len || (arr.typ != GGUF_VALUE_UINT32 && arr.typ != GGUF_VALUE_INT32) {
        return Err(ValidateError::TokenKey("array-shape", key.into()));
    }
    if arr.typ == GGUF_VALUE_UINT32 {
        return Ok(g.array_le_u32s(&arr)?);
    }
    let mut out = Vec::with_capacity(len as usize);
    let mut pos = arr.data_pos;
    for _ in 0..len {
        let bytes = g
            .as_bytes()
            .get(pos..pos + 4)
            .ok_or(ValidateError::Gguf(GgufError::Truncated))?;
        let value = i32::from_le_bytes(bytes.try_into().unwrap());
        if value < 0 {
            return Err(ValidateError::TokenKey("negative-array", key.into()));
        }
        out.push(value as u32);
        pos += 4;
    }
    Ok(out)
}

fn motif3_layer_is_full_attention(shape: &Shape, il: u32) -> bool {
    shape.family == ModelFamily::Motif3
        && il < shape.n_layer
        && shape.n_swa_period != 0
        && (il % shape.n_swa_period) == 0
}

fn validate_compress(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    let key = "deepseek4.attention.compress_ratios";
    let arr = g
        .get_array(key)
        .ok_or(ValidateError::TokenKey("missing-array", key.into()))?;
    if arr.typ != GGUF_VALUE_UINT32 && arr.typ != GGUF_VALUE_INT32 {
        return Err(ValidateError::TokenKey("array-type", key.into()));
    }
    if arr.len < u64::from(shape.n_layer) {
        return Err(ValidateError::TokenKey("array-short", key.into()));
    }
    // V4.1 gives the ratio per layer from the official config (0/1/2) with no
    // formula to match, so only the range is checked
    // (core_validate.c:26-33). The older tables keep the derived expectation.
    let range_only = shape.variant == Variant::DeepSeek41Flash;
    if arr.typ == GGUF_VALUE_INT32 {
        let mut c_pos = arr.data_pos;
        let data = g.as_bytes();
        for il in 0..shape.n_layer {
            let b = data
                .get(c_pos..c_pos + 4)
                .ok_or(ValidateError::Gguf(GgufError::Truncated))?;
            let v = i32::from_le_bytes(b.try_into().unwrap());
            if v < 0 {
                return Err(ValidateError::Token("negative-array"));
            }
            let got = v as u32;
            if range_only {
                if got > V41_MAX_COMPRESS_RATIO {
                    return Err(ValidateError::TokenLayer("compress-ratio-range", il));
                }
            } else {
                let want = expected_compress_ratio(shape.variant, shape.n_layer, il);
                if got != want {
                    return Err(ValidateError::TokenLayer("compress-ratio", il));
                }
            }
            c_pos += 4;
        }
        return Ok(());
    }
    let vals = g.array_le_u32s(&arr)?;
    for il in 0..shape.n_layer {
        let got = vals[il as usize];
        if range_only {
            if got > V41_MAX_COMPRESS_RATIO {
                return Err(ValidateError::TokenLayer("compress-ratio-range", il));
            }
            continue;
        }
        let want = expected_compress_ratio(shape.variant, shape.n_layer, il);
        if got != want {
            return Err(ValidateError::TokenLayer("compress-ratio", il));
        }
    }
    Ok(())
}

fn validate_swiglu(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    let key = "deepseek4.swiglu_clamp_exp";
    let arr = g
        .get_array(key)
        .ok_or(ValidateError::TokenKey("missing-array", key.into()))?;
    if arr.typ != GGUF_VALUE_FLOAT32 && arr.typ != GGUF_VALUE_FLOAT64 {
        return Err(ValidateError::TokenKey("array-type", key.into()));
    }
    if arr.len < u64::from(shape.n_layer) {
        return Err(ValidateError::TokenKey("array-short", key.into()));
    }
    let vals = g.array_f32s(&arr)?;
    for il in 0..shape.n_layer {
        expect_f32(
            "swiglu_clamp_exp",
            vals[il as usize],
            shape.swiglu_clamp_exp,
        )?;
    }
    Ok(())
}

fn validate_deepseek(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    let n_layer = req_u32(g, "deepseek4.block_count")?;
    let n_embd = req_u32(g, "deepseek4.embedding_length")?;
    let n_vocab = req_u32(g, "deepseek4.vocab_size")?;
    let n_head = req_u32(g, "deepseek4.attention.head_count")?;
    let n_head_kv = req_u32(g, "deepseek4.attention.head_count_kv")?;
    let n_head_dim = req_u32(g, "deepseek4.attention.key_length")?;
    let n_value_dim = req_u32(g, "deepseek4.attention.value_length")?;
    let n_rot = req_u32(g, "deepseek4.rope.dimension_count")?;
    let n_lora_q = req_u32(g, "deepseek4.attention.q_lora_rank")?;
    let n_lora_o = req_u32(g, "deepseek4.attention.output_lora_rank")?;
    let n_out_group = req_u32(g, "deepseek4.attention.output_group_count")?;
    let n_expert = req_u32(g, "deepseek4.expert_count")?;
    let n_expert_used = req_u32(g, "deepseek4.expert_used_count")?;
    let n_ff_exp = req_u32(g, "deepseek4.expert_feed_forward_length")?;
    let n_expert_shared = req_u32(g, "deepseek4.expert_shared_count")?;
    let n_hash_layer = req_u32(g, "deepseek4.hash_layer_count")?;
    let n_expert_groups = g.get_u32("deepseek4.expert_group_count").unwrap_or(0);
    let n_group_used = g.get_u32("deepseek4.expert_group_used_count").unwrap_or(0);
    let n_swa = req_u32(g, "deepseek4.attention.sliding_window")?;
    let n_indexer_head = req_u32(g, "deepseek4.attention.indexer.head_count")?;
    let n_indexer_head_dim = req_u32(g, "deepseek4.attention.indexer.key_length")?;
    let n_indexer_top_k = req_u32(g, "deepseek4.attention.indexer.top_k")?;
    let n_hc = req_u32(g, "deepseek4.hyper_connection.count")?;
    let n_hc_sinkhorn = req_u32(g, "deepseek4.hyper_connection.sinkhorn_iterations")?;

    expect_u32("embedding_length", n_embd, shape.n_embd)?;
    expect_u32("vocab_size", n_vocab, shape.n_vocab)?;
    expect_u32("attention.head_count", n_head, shape.n_head)?;
    expect_u32("attention.key_length", n_head_dim, shape.n_head_dim)?;
    expect_u32("attention.head_count_kv", n_head_kv, shape.n_head_kv)?;
    expect_u32("attention.value_length", n_value_dim, shape.n_value_dim)?;
    expect_u32("rope.dimension_count", n_rot, shape.n_rot)?;
    expect_u32(
        "attention.output_group_count",
        n_out_group,
        shape.n_out_group,
    )?;
    expect_u32("attention.q_lora_rank", n_lora_q, shape.n_lora_q)?;
    expect_u32("attention.output_lora_rank", n_lora_o, shape.n_lora_o)?;
    expect_u32("expert_count", n_expert, shape.n_expert)?;
    expect_u32("expert_used_count", n_expert_used, shape.n_expert_used)?;
    expect_u32("expert_feed_forward_length", n_ff_exp, shape.n_ff_exp)?;
    expect_u32(
        "expert_shared_count",
        n_expert_shared,
        shape.n_expert_shared,
    )?;
    expect_u32("hash_layer_count", n_hash_layer, shape.n_hash_layer)?;
    expect_u32("expert_group_count", n_expert_groups, 0)?;
    expect_u32("expert_group_used_count", n_group_used, 0)?;
    expect_u32("attention.sliding_window", n_swa, shape.n_swa)?;
    expect_u32(
        "attention.indexer.head_count",
        n_indexer_head,
        shape.n_indexer_head,
    )?;
    expect_u32(
        "attention.indexer.key_length",
        n_indexer_head_dim,
        shape.n_indexer_head_dim,
    )?;
    expect_u32(
        "attention.indexer.top_k",
        n_indexer_top_k,
        shape.n_indexer_top_k,
    )?;
    expect_u32("hyper_connection.count", n_hc, shape.n_hc)?;
    expect_u32(
        "hyper_connection.sinkhorn_iterations",
        n_hc_sinkhorn,
        shape.n_hc_sinkhorn_iter,
    )?;
    expect_u32("block_count", n_layer, shape.n_layer)?;
    validate_compress(g, shape)?;
    validate_swiglu(g, shape)?;

    let mut rope_orig = shape.rope_orig_ctx;
    if let Some(v) = g.get_u64_compat("deepseek4.rope.scaling.original_context_length") {
        rope_orig = v;
    }
    expect_u64(
        "rope.scaling.original_context_length",
        rope_orig,
        shape.rope_orig_ctx,
    )?;
    expect_f32(
        "rope.freq_base",
        req_f32(g, "deepseek4.rope.freq_base")?,
        shape.rope_freq_base,
    )?;
    let mut rope_scale = shape.rope_scale_factor;
    if let Some(v) = g.get_f32_compat("deepseek4.rope.scaling.factor") {
        rope_scale = v;
    }
    expect_f32("rope.scaling.factor", rope_scale, shape.rope_scale_factor)?;
    let mut yarn_fast = shape.rope_yarn_beta_fast;
    if let Some(v) = g.get_f32_compat("deepseek4.rope.scaling.yarn_beta_fast") {
        yarn_fast = v;
    }
    expect_f32(
        "rope.scaling.yarn_beta_fast",
        yarn_fast,
        shape.rope_yarn_beta_fast,
    )?;
    let mut yarn_slow = shape.rope_yarn_beta_slow;
    if let Some(v) = g.get_f32_compat("deepseek4.rope.scaling.yarn_beta_slow") {
        yarn_slow = v;
    }
    expect_f32(
        "rope.scaling.yarn_beta_slow",
        yarn_slow,
        shape.rope_yarn_beta_slow,
    )?;
    expect_f32(
        "attention.compress_rope_freq_base",
        req_f32(g, "deepseek4.attention.compress_rope_freq_base")?,
        shape.compress_rope_freq_base,
    )?;
    expect_f32(
        "expert_weights_scale",
        req_f32(g, "deepseek4.expert_weights_scale")?,
        shape.expert_weight_scale,
    )?;
    expect_f32(
        "attention.layer_norm_rms_epsilon",
        req_f32(g, "deepseek4.attention.layer_norm_rms_epsilon")?,
        shape.rms_eps,
    )?;
    expect_f32(
        "hyper_connection.epsilon",
        req_f32(g, "deepseek4.hyper_connection.epsilon")?,
        shape.hc_eps,
    )?;
    expect_bool(
        "expert_weights_norm",
        req_bool(g, "deepseek4.expert_weights_norm")?,
        true,
    )?;
    Ok(())
}

fn validate_motif3(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    expect_u32(
        "block_count",
        req_u32(g, "motif3.block_count")?,
        shape.n_layer,
    )?;
    expect_u64(
        "context_length",
        req_u64c(g, "motif3.context_length")?,
        262144,
    )?;
    expect_u32(
        "embedding_length",
        req_u32(g, "motif3.embedding_length")?,
        shape.n_embd,
    )?;
    expect_u32(
        "vocab_size",
        req_u32(g, "motif3.vocab_size")?,
        shape.n_vocab,
    )?;
    expect_u32(
        "feed_forward_length",
        req_u32(g, "motif3.feed_forward_length")?,
        shape.n_ff_dense,
    )?;
    expect_u32(
        "leading_dense_block_count",
        req_u32(g, "motif3.leading_dense_block_count")?,
        shape.n_leading_dense,
    )?;
    expect_u32(
        "expert_count",
        req_u32(g, "motif3.expert_count")?,
        shape.n_expert,
    )?;
    expect_u32(
        "expert_used_count",
        req_u32(g, "motif3.expert_used_count")?,
        shape.n_expert_used,
    )?;
    expect_u32(
        "expert_feed_forward_length",
        req_u32(g, "motif3.expert_feed_forward_length")?,
        shape.n_ff_exp,
    )?;
    expect_u32(
        "expert_shared_count",
        req_u32(g, "motif3.expert_shared_count")?,
        shape.n_expert_shared,
    )?;
    expect_u32(
        "expert_gating_func",
        req_u32(g, "motif3.expert_gating_func")?,
        1,
    )?;
    expect_u32(
        "attention.head_count",
        req_u32(g, "motif3.attention.head_count")?,
        shape.n_head,
    )?;
    expect_u32(
        "attention.head_count_kv",
        req_u32(g, "motif3.attention.head_count_kv")?,
        shape.n_head_kv,
    )?;
    expect_u32(
        "attention.noise_head_count",
        req_u32(g, "motif3.attention.noise_head_count")?,
        shape.n_noise_head,
    )?;
    expect_u32(
        "attention.key_length",
        req_u32(g, "motif3.attention.key_length")?,
        shape.n_head_dim,
    )?;
    expect_u32(
        "attention.value_length",
        req_u32(g, "motif3.attention.value_length")?,
        shape.n_value_dim,
    )?;
    expect_u32(
        "attention.q_lora_rank",
        req_u32(g, "motif3.attention.q_lora_rank")?,
        shape.n_lora_q,
    )?;
    expect_u32(
        "attention.kv_lora_rank",
        req_u32(g, "motif3.attention.kv_lora_rank")?,
        shape.n_kv_lora,
    )?;
    expect_u32(
        "attention.rope_dimension_count",
        req_u32(g, "motif3.attention.rope_dimension_count")?,
        shape.n_rot,
    )?;
    expect_u32(
        "attention.sliding_window",
        req_u32(g, "motif3.attention.sliding_window")?,
        shape.n_swa,
    )?;
    expect_u32(
        "attention.sliding_window_period",
        req_u32(g, "motif3.attention.sliding_window_period")?,
        shape.n_swa_period,
    )?;
    expect_u32(
        "mhc.expansion_rate",
        req_u32(g, "motif3.mhc.expansion_rate")?,
        shape.n_hc,
    )?;
    expect_u32(
        "mhc.sinkhorn_iterations",
        req_u32(g, "motif3.mhc.sinkhorn_iterations")?,
        shape.n_hc_sinkhorn_iter,
    )?;
    expect_u32(
        "mtp.block_count",
        req_u32(g, "motif3.mtp.block_count")?,
        shape.n_nextn_predict,
    )?;
    expect_bool(
        "expert_weights_norm",
        req_bool(g, "motif3.expert_weights_norm")?,
        true,
    )?;
    expect_bool(
        "attention.elementwise_output_gate",
        req_bool(g, "motif3.attention.elementwise_output_gate")?,
        true,
    )?;
    expect_bool("mhc.enabled", req_bool(g, "motif3.mhc.enabled")?, true)?;
    expect_bool(
        "polynorm.sigmoid_weight",
        req_bool(g, "motif3.polynorm.sigmoid_weight")?,
        true,
    )?;
    expect_bool(
        "rope.scaling.apply_mscale",
        req_bool(g, "motif3.rope.scaling.apply_mscale")?,
        false,
    )?;
    expect_f32(
        "expert_weights_scale",
        req_f32(g, "motif3.expert_weights_scale")?,
        shape.expert_weight_scale,
    )?;
    expect_f32(
        "expert_score_correction",
        req_f32(g, "motif3.expert_score_correction")?,
        1.0e-4,
    )?;
    expect_f32(
        "attention.layer_norm_rms_epsilon",
        req_f32(g, "motif3.attention.layer_norm_rms_epsilon")?,
        shape.rms_eps,
    )?;
    expect_f32(
        "rope.freq_base",
        req_f32(g, "motif3.rope.freq_base")?,
        shape.rope_freq_base,
    )?;
    expect_f32(
        "rope.freq_base_swa",
        req_f32(g, "motif3.rope.freq_base_swa")?,
        10000.0,
    )?;
    expect_f32(
        "rope.scaling.factor",
        req_f32(g, "motif3.rope.scaling.factor")?,
        shape.rope_scale_factor,
    )?;
    expect_f32(
        "rope.scaling.beta_fast",
        req_f32(g, "motif3.rope.scaling.beta_fast")?,
        shape.rope_yarn_beta_fast,
    )?;
    expect_f32(
        "rope.scaling.beta_slow",
        req_f32(g, "motif3.rope.scaling.beta_slow")?,
        shape.rope_yarn_beta_slow,
    )?;
    expect_f32(
        "rope.scaling.mscale",
        req_f32(g, "motif3.rope.scaling.mscale")?,
        1.0,
    )?;
    expect_f32(
        "mhc.h_post_coefficient",
        req_f32(g, "motif3.mhc.h_post_coefficient")?,
        1.0,
    )?;
    expect_f32(
        "polynorm.output_scale",
        req_f32(g, "motif3.polynorm.output_scale")?,
        0.5,
    )?;
    expect_f32(
        "polynorm.bias_clamp",
        req_f32(g, "motif3.polynorm.bias_clamp")?,
        0.5,
    )?;
    expect_f32(
        "hidden_clamp",
        req_f32(g, "motif3.hidden_clamp")?,
        1_000_000.0,
    )?;

    let pattern = g
        .get_string("motif3.attention.sliding_window_pattern")
        .ok_or(ValidateError::TokenKey(
            "mismatch-string",
            "motif3.attention.sliding_window_pattern".into(),
        ))?;
    if pattern != b"interleave" {
        return Err(ValidateError::TokenKey(
            "mismatch-string",
            "motif3.attention.sliding_window_pattern".into(),
        ));
    }
    let rope_type = g
        .get_string("motif3.rope.scaling.type")
        .ok_or(ValidateError::TokenKey(
            "mismatch-string",
            "motif3.rope.scaling.type".into(),
        ))?;
    if rope_type != b"yarn" {
        return Err(ValidateError::TokenKey(
            "mismatch-string",
            "motif3.rope.scaling.type".into(),
        ));
    }
    let activation = g
        .get_string("motif3.activation")
        .ok_or(ValidateError::TokenKey(
            "mismatch-string",
            "motif3.activation".into(),
        ))?;
    if activation != b"poly_norm" {
        return Err(ValidateError::TokenKey(
            "mismatch-string",
            "motif3.activation".into(),
        ));
    }
    let sha = g
        .get_string("motif3.source.config_sha256")
        .ok_or(ValidateError::TokenKey(
            "mismatch-string",
            "motif3.source.config_sha256".into(),
        ))?;
    if sha != MOTIF_SHA {
        return Err(ValidateError::TokenKey(
            "mismatch-string",
            "motif3.source.config_sha256".into(),
        ));
    }
    let mut full = 0u32;
    for il in 0..shape.n_layer {
        if motif3_layer_is_full_attention(shape, il) {
            full += 1;
        }
    }
    expect_u32("full_attention_layer_count", full, 14)
}

fn validate_dots3(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    expect_u32("block_count", dots3_u32(g, "block_count")?, shape.n_layer)?;
    expect_u64("context_length", dots3_u64c(g, "context_length")?, 524288)?;
    expect_u32(
        "embedding_length",
        dots3_u32(g, "embedding_length")?,
        shape.n_embd,
    )?;
    expect_u32("vocab_size", dots3_u32(g, "vocab_size")?, shape.n_vocab)?;
    expect_u32(
        "feed_forward_length",
        dots3_u32(g, "feed_forward_length")?,
        shape.n_ff_dense,
    )?;
    expect_u32(
        "leading_dense_block_count",
        dots3_u32(g, "leading_dense_block_count")?,
        shape.n_leading_dense,
    )?;
    expect_u32(
        "expert_count",
        dots3_u32(g, "expert_count")?,
        shape.n_expert,
    )?;
    expect_u32(
        "expert_used_count",
        dots3_u32(g, "expert_used_count")?,
        shape.n_expert_used,
    )?;
    expect_u32(
        "expert_feed_forward_length",
        dots3_u32(g, "expert_feed_forward_length")?,
        shape.n_ff_exp,
    )?;
    expect_u32(
        "expert_shared_count",
        dots3_u32(g, "expert_shared_count")?,
        shape.n_expert_shared,
    )?;
    expect_u32(
        "attention.head_count",
        dots3_u32(g, "attention.head_count")?,
        shape.n_head,
    )?;
    expect_u32(
        "attention.head_count_kv",
        dots3_u32(g, "attention.head_count_kv")?,
        shape.n_head_kv,
    )?;
    expect_u32(
        "attention.key_length",
        dots3_u32(g, "attention.key_length")?,
        shape.n_key_mla,
    )?;
    expect_u32(
        "attention.value_length",
        dots3_u32(g, "attention.value_length")?,
        shape.n_value_mla,
    )?;
    expect_u32(
        "sliding_window",
        dots3_u32(g, "sliding_window")?,
        shape.n_swa,
    )?;
    expect_u32(
        "index_topk",
        dots3_u32(g, "index_topk")?,
        shape.n_indexer_top_k,
    )?;
    expect_u32("q_lora_rank", dots3_u32(g, "q_lora_rank")?, shape.n_lora_q)?;
    expect_u32(
        "kv_lora_rank",
        dots3_u32(g, "kv_lora_rank")?,
        shape.n_kv_lora,
    )?;
    expect_u32(
        "swa_kv_lora_rank",
        dots3_u32(g, "swa_kv_lora_rank")?,
        shape.n_swa_kv_lora,
    )?;
    expect_u32(
        "full_attention_count",
        dots3_u32(g, "full_attention_count")?,
        shape.n_full_attn_count,
    )?;
    expect_bool("language_only", dots3_bool(g, "language_only")?, true)?;
    expect_bool("mtp.present", dots3_bool(g, "mtp.present")?, true)?;
    expect_f32(
        "rope.freq_base",
        dots3_f32(g, "rope.freq_base")?,
        shape.rope_freq_base,
    )?;
    expect_f32(
        "rope.freq_base_swa",
        dots3_f32(g, "rope.freq_base_swa")?,
        shape.rope_freq_base_swa,
    )?;
    expect_f32(
        "attention.layer_norm_rms_epsilon",
        dots3_f32(g, "attention.layer_norm_rms_epsilon")?,
        shape.rms_eps,
    )?;
    let sha = dots3_string(g, "source.config_sha256").map_err(|_| {
        ValidateError::TokenKey("mismatch-string", "dots3note.source.config_sha256".into())
    })?;
    if sha != DOTS3_SHA {
        return Err(ValidateError::TokenKey(
            "mismatch-string",
            "dots3note.source.config_sha256".into(),
        ));
    }
    let mut full = 0u32;
    for il in 0..shape.n_layer {
        if dots3_layer_is_full_attention(shape, il) {
            full += 1;
        }
    }
    expect_u32("full_attention_layer_count", full, shape.n_full_attn_count)
}

fn validate_solar(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    let n_layer = req_u32(g, "solar-open2.block_count")?;
    expect_u32("block_count", n_layer, shape.n_layer)?;
    expect_u64(
        "context_length",
        req_u64c(g, "solar-open2.context_length")?,
        shape.rope_orig_ctx,
    )?;
    expect_u32(
        "embedding_length",
        req_u32(g, "solar-open2.embedding_length")?,
        shape.n_embd,
    )?;
    expect_u32(
        "vocab_size",
        req_u32(g, "solar-open2.vocab_size")?,
        shape.n_vocab,
    )?;
    expect_u32(
        "feed_forward_length",
        req_u32(g, "solar-open2.feed_forward_length")?,
        shape.n_ff_dense,
    )?;
    expect_u32(
        "attention.head_count",
        req_u32(g, "solar-open2.attention.head_count")?,
        shape.n_head,
    )?;
    expect_u32(
        "attention.key_length",
        req_u32(g, "solar-open2.attention.key_length")?,
        shape.n_head_dim,
    )?;
    expect_u32(
        "attention.value_length",
        req_u32(g, "solar-open2.attention.value_length")?,
        shape.n_value_dim,
    )?;
    expect_u32(
        "expert_count",
        req_u32(g, "solar-open2.expert_count")?,
        shape.n_expert,
    )?;
    expect_u32(
        "expert_used_count",
        req_u32(g, "solar-open2.expert_used_count")?,
        shape.n_expert_used,
    )?;
    expect_u32(
        "expert_feed_forward_length",
        req_u32(g, "solar-open2.expert_feed_forward_length")?,
        shape.n_ff_exp,
    )?;
    expect_u32(
        "expert_shared_count",
        req_u32(g, "solar-open2.expert_shared_count")?,
        shape.n_expert_shared,
    )?;
    expect_u32(
        "leading_dense_block_count",
        req_u32(g, "solar-open2.leading_dense_block_count")?,
        0,
    )?;
    expect_u32(
        "ssm.conv_kernel",
        req_u32(g, "solar-open2.ssm.conv_kernel")?,
        shape.n_ssm_conv,
    )?;
    expect_u32(
        "kda.head_dim",
        req_u32(g, "solar-open2.kda.head_dim")?,
        shape.n_kda_head_dim,
    )?;
    expect_u32(
        "expert_gating_func",
        req_u32(g, "solar-open2.expert_gating_func")?,
        2,
    )?;
    expect_f32(
        "attention.layer_norm_rms_epsilon",
        req_f32(g, "solar-open2.attention.layer_norm_rms_epsilon")?,
        shape.rms_eps,
    )?;
    expect_f32(
        "expert_weights_scale",
        req_f32(g, "solar-open2.expert_weights_scale")?,
        shape.expert_weight_scale,
    )?;
    expect_bool(
        "expert_weights_norm",
        req_bool(g, "solar-open2.expert_weights_norm")?,
        true,
    )?;
    expect_f32(
        "rope.freq_base (vestigial)",
        req_f32(g, "solar-open2.rope.freq_base")?,
        shape.rope_freq_base,
    )?;
    if let Some(rope_dim) = g.get_u32("solar-open2.rope.dimension_count") {
        expect_u32("rope.dimension_count (NoPE)", rope_dim, 0)?;
    }
    expect_bool("internal use_rope", shape.use_rope, false)?;

    let key = "solar-open2.attention.head_count_kv";
    let arr = g
        .get_array(key)
        .ok_or(ValidateError::TokenKey("missing-array", key.into()))?;
    if arr.typ != GGUF_VALUE_INT32 && arr.typ != GGUF_VALUE_UINT32 {
        return Err(ValidateError::TokenKey("array-type", key.into()));
    }
    if arr.len != u64::from(n_layer) {
        return Err(ValidateError::TokenKey("array-short", key.into()));
    }
    let data = g.as_bytes();
    let mut pos = arr.data_pos;
    for il in 0..n_layer {
        let b = data
            .get(pos..pos + 4)
            .ok_or(ValidateError::Gguf(GgufError::Truncated))?;
        let got = if arr.typ == GGUF_VALUE_UINT32 {
            u32::from_le_bytes(b.try_into().unwrap())
        } else {
            let v = i32::from_le_bytes(b.try_into().unwrap());
            if v < 0 {
                return Err(ValidateError::Token("negative-array"));
            }
            v as u32
        };
        let want = if solar_layer_is_gqa(shape.family, shape.n_layer, il) {
            shape.n_head_kv
        } else {
            0
        };
        if got != want {
            return Err(ValidateError::TokenLayer("schedule", il));
        }
        pos += 4;
    }
    expect_f32("internal KDA q/k l2 epsilon", shape.kda_l2_eps, 1.0e-6)?;
    expect_f32(
        "internal KDA gate clamp minimum",
        shape.kda_gate_clamp_min,
        -5.0,
    )?;
    Ok(())
}

fn validate_exaone(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    let n_layer = req_u32(g, "exaone-moe.block_count")?;
    expect_u32("block_count", n_layer, shape.n_layer)?;
    expect_u64(
        "context_length",
        req_u64c(g, "exaone-moe.context_length")?,
        shape.rope_orig_ctx,
    )?;
    expect_u32(
        "embedding_length",
        req_u32(g, "exaone-moe.embedding_length")?,
        shape.n_embd,
    )?;
    expect_u32(
        "vocab_size",
        req_u32(g, "exaone-moe.vocab_size")?,
        shape.n_vocab,
    )?;
    expect_u32(
        "feed_forward_length",
        req_u32(g, "exaone-moe.feed_forward_length")?,
        shape.n_ff_dense,
    )?;
    expect_u32(
        "attention.head_count",
        req_u32(g, "exaone-moe.attention.head_count")?,
        shape.n_head,
    )?;
    expect_u32(
        "attention.head_count_kv",
        req_u32(g, "exaone-moe.attention.head_count_kv")?,
        shape.n_head_kv,
    )?;
    expect_u32(
        "attention.key_length",
        req_u32(g, "exaone-moe.attention.key_length")?,
        shape.n_head_dim,
    )?;
    expect_u32(
        "attention.value_length",
        req_u32(g, "exaone-moe.attention.value_length")?,
        shape.n_value_dim,
    )?;
    expect_u32(
        "expert_count",
        req_u32(g, "exaone-moe.expert_count")?,
        shape.n_expert,
    )?;
    expect_u32(
        "expert_used_count",
        req_u32(g, "exaone-moe.expert_used_count")?,
        shape.n_expert_used,
    )?;
    expect_u32(
        "expert_feed_forward_length",
        req_u32(g, "exaone-moe.expert_feed_forward_length")?,
        shape.n_ff_exp,
    )?;
    expect_u32(
        "expert_shared_feed_forward_length",
        req_u32(g, "exaone-moe.expert_shared_feed_forward_length")?,
        shape.n_ff_shexp,
    )?;
    expect_u32(
        "expert_shared_count",
        req_u32(g, "exaone-moe.expert_shared_count")?,
        shape.n_expert_shared,
    )?;
    expect_u32(
        "expert_group_count",
        req_u32(g, "exaone-moe.expert_group_count")?,
        1,
    )?;
    expect_u32(
        "expert_group_used_count",
        req_u32(g, "exaone-moe.expert_group_used_count")?,
        1,
    )?;
    expect_u32(
        "expert_gating_func",
        req_u32(g, "exaone-moe.expert_gating_func")?,
        2,
    )?;
    expect_u32(
        "leading_dense_block_count",
        req_u32(g, "exaone-moe.leading_dense_block_count")?,
        shape.n_leading_dense,
    )?;
    expect_u32(
        "nextn_predict_layers",
        req_u32(g, "exaone-moe.nextn_predict_layers")?,
        shape.n_nextn_predict,
    )?;
    expect_u32(
        "attention.sliding_window",
        req_u32(g, "exaone-moe.attention.sliding_window")?,
        shape.n_swa,
    )?;
    expect_f32(
        "rope.freq_base",
        req_f32(g, "exaone-moe.rope.freq_base")?,
        shape.rope_freq_base,
    )?;
    expect_f32(
        "attention.layer_norm_rms_epsilon",
        req_f32(g, "exaone-moe.attention.layer_norm_rms_epsilon")?,
        shape.rms_eps,
    )?;
    expect_f32(
        "expert_weights_scale",
        req_f32(g, "exaone-moe.expert_weights_scale")?,
        shape.expert_weight_scale,
    )?;
    expect_bool(
        "expert_weights_norm",
        req_bool(g, "exaone-moe.expert_weights_norm")?,
        true,
    )?;

    let key = "exaone-moe.attention.sliding_window_pattern";
    let arr = g
        .get_array(key)
        .ok_or(ValidateError::TokenKey("missing-array", key.into()))?;
    if arr.typ != GGUF_VALUE_BOOL {
        return Err(ValidateError::TokenKey("array-type", key.into()));
    }
    if arr.len != u64::from(n_layer) {
        return Err(ValidateError::TokenKey("array-short", key.into()));
    }
    let vals = g.array_bools(&arr)?;
    let period = shape.n_swa_period;
    for il in 0..n_layer {
        let want = (il % period) != period - 1;
        if vals[il as usize] != want {
            return Err(ValidateError::TokenLayer("swa-pattern", il));
        }
    }
    Ok(())
}

fn validate_k2_horizon(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    let u32s = [
        ("block_count", "k2-horizon.block_count", shape.n_layer),
        (
            "embedding_length",
            "k2-horizon.embedding_length",
            shape.n_embd,
        ),
        (
            "feed_forward_length",
            "k2-horizon.feed_forward_length",
            shape.n_ff_dense,
        ),
        (
            "attention.head_count",
            "k2-horizon.attention.head_count",
            shape.n_head,
        ),
        (
            "attention.head_count_kv",
            "k2-horizon.attention.head_count_kv",
            shape.n_head_kv,
        ),
        (
            "attention.key_length",
            "k2-horizon.attention.key_length",
            shape.n_head_dim,
        ),
        (
            "attention.value_length",
            "k2-horizon.attention.value_length",
            shape.n_value_dim,
        ),
        (
            "attention.group_norm_groups",
            "k2-horizon.attention.group_norm_groups",
            1,
        ),
        (
            "rope.dimension_count",
            "k2-horizon.rope.dimension_count",
            shape.n_rot,
        ),
        ("expert_count", "k2-horizon.expert_count", shape.n_expert),
        (
            "expert_used_count",
            "k2-horizon.expert_used_count",
            shape.n_expert_used,
        ),
        (
            "expert_feed_forward_length",
            "k2-horizon.expert_feed_forward_length",
            shape.n_ff_exp,
        ),
        (
            "leading_dense_block_count",
            "k2-horizon.leading_dense_block_count",
            shape.n_leading_dense,
        ),
        ("moe_every_n_layers", "k2-horizon.moe_every_n_layers", 1),
        (
            "expert_shared_count",
            "k2-horizon.expert_shared_count",
            shape.n_expert_shared,
        ),
        (
            "expert_shared_feed_forward_length",
            "k2-horizon.expert_shared_feed_forward_length",
            shape.n_ff_shexp,
        ),
        ("expert_gating_func", "k2-horizon.expert_gating_func", 2),
    ];
    for (name, key, want) in u32s {
        expect_u32(name, req_u32(g, key)?, want)?;
    }
    expect_u64(
        "context_length",
        req_u64c(g, "k2-horizon.context_length")?,
        shape.rope_orig_ctx,
    )?;
    expect_f32(
        "rope.freq_base",
        req_f32(g, "k2-horizon.rope.freq_base")?,
        shape.rope_freq_base,
    )?;
    expect_f32(
        "attention.layer_norm_rms_epsilon",
        req_f32(g, "k2-horizon.attention.layer_norm_rms_epsilon")?,
        shape.rms_eps,
    )?;
    expect_f32(
        "expert_weights_scale",
        req_f32(g, "k2-horizon.expert_weights_scale")?,
        shape.expert_weight_scale,
    )?;
    expect_bool(
        "expert_weights_norm",
        req_bool(g, "k2-horizon.expert_weights_norm")?,
        true,
    )?;
    Ok(())
}

fn qwen_ssd_precision(quant: Option<&[u8]>) -> Option<(u32, u32, u32, u32)> {
    match quant {
        Some(b"MQ-Q6-SSD-PLE-BF16") => Some((14, 13, 14, 6)),
        Some(b"MQ-Q5-SSD-PLE-BF16") => Some((13, 12, 13, 6)),
        _ => None,
    }
}

fn qwen_source_revision_supported(revision: Option<&[u8]>) -> bool {
    match revision {
        Some(got) => QWEN_REVISIONS.contains(&got),
        None => false,
    }
}

// Darwin and ThinkingCap declare the source NFC/Unicode splitter
// independently of the shared inference graph and official Jinja input grammar.
fn qwen_source_declares_nfc(revision: Option<&[u8]>) -> bool {
    revision == Some(DARWIN_REVISION) || revision == Some(THINKINGCAP_REVISION)
}

// License digest and name each accepted source must declare.
fn qwen_source_license(revision: Option<&[u8]>) -> (&'static [u8], &'static [u8]) {
    if revision == Some(SWIFT_REVISION) {
        return (SWIFT_LICENSE_SHA, b"swift-open-license-1.0");
    }
    if revision == Some(crate::agnes_vq::REVISION) {
        return (AGNES_LICENSE_SHA, b"qwen-community-1.0");
    }
    (QWEN_LICENSE_SHA, b"qwen-community-1.0")
}

fn validate_glm53(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    for (name, key, want) in [
        ("block_count", "glm5-next.block_count", shape.n_layer),
        (
            "trunk_block_count",
            "glm5-next.trunk_block_count",
            shape.n_layer - shape.n_nextn_predict,
        ),
        (
            "nextn_predict_layers",
            "glm5-next.nextn_predict_layers",
            shape.n_nextn_predict,
        ),
        (
            "embedding_length",
            "glm5-next.embedding_length",
            shape.n_embd,
        ),
        ("vocab_size", "glm5-next.vocab_size", shape.n_vocab),
        (
            "feed_forward_length",
            "glm5-next.feed_forward_length",
            shape.n_ff_dense,
        ),
        (
            "expert_feed_forward_length",
            "glm5-next.expert_feed_forward_length",
            shape.n_ff_exp,
        ),
        ("expert_count", "glm5-next.expert_count", shape.n_expert),
        (
            "expert_used_count",
            "glm5-next.expert_used_count",
            shape.n_expert_used,
        ),
        (
            "expert_shared_count",
            "glm5-next.expert_shared_count",
            shape.n_expert_shared,
        ),
        (
            "leading_dense_block_count",
            "glm5-next.leading_dense_block_count",
            shape.n_leading_dense,
        ),
        (
            "attention.head_count",
            "glm5-next.attention.head_count",
            shape.n_head,
        ),
        (
            "attention.key_length",
            "glm5-next.attention.key_length",
            shape.n_key_mla,
        ),
        (
            "attention.value_length",
            "glm5-next.attention.value_length",
            shape.n_value_mla,
        ),
        (
            "attention.q_lora_rank",
            "glm5-next.attention.q_lora_rank",
            shape.n_lora_q,
        ),
        (
            "attention.kv_lora_rank",
            "glm5-next.attention.kv_lora_rank",
            shape.n_kv_lora,
        ),
        (
            "attention.rope_dimension_count",
            "glm5-next.attention.rope_dimension_count",
            shape.n_rot,
        ),
        (
            "attention.indexer.head_count",
            "glm5-next.attention.indexer.head_count",
            shape.n_indexer_head,
        ),
        (
            "attention.indexer.key_length",
            "glm5-next.attention.indexer.key_length",
            shape.n_indexer_head_dim,
        ),
        (
            "attention.indexer.top_k",
            "glm5-next.attention.indexer.top_k",
            shape.n_indexer_top_k,
        ),
        (
            "attention.indexer.pool_size",
            "glm5-next.attention.indexer.pool_size",
            4,
        ),
        (
            "linear_attention.head_count",
            "glm5-next.linear_attention.head_count",
            shape.n_head,
        ),
        (
            "linear_attention.head_dimension",
            "glm5-next.linear_attention.head_dimension",
            shape.n_kda_head_dim,
        ),
        (
            "linear_attention.conv_kernel",
            "glm5-next.linear_attention.conv_kernel",
            shape.n_ssm_conv,
        ),
        (
            "hyper_connection.count",
            "glm5-next.hyper_connection.count",
            shape.n_hc,
        ),
        (
            "hyper_connection.sinkhorn_iterations",
            "glm5-next.hyper_connection.sinkhorn_iterations",
            shape.n_hc_sinkhorn_iter,
        ),
    ] {
        expect_u32(name, req_u32(g, key)?, want)?;
    }
    expect_u64(
        "context_length",
        req_u64c(g, "glm5-next.context_length")?,
        shape.rope_orig_ctx,
    )?;
    for (name, key, want) in [
        (
            "expert_weights_scale",
            "glm5-next.expert_weights_scale",
            shape.expert_weight_scale,
        ),
        (
            "swiglu_limit",
            "glm5-next.swiglu_limit",
            shape.swiglu_clamp_exp,
        ),
        (
            "attention.layer_norm_rms_epsilon",
            "glm5-next.attention.layer_norm_rms_epsilon",
            shape.rms_eps,
        ),
        (
            "linear_attention.gate_lower_bound",
            "glm5-next.linear_attention.gate_lower_bound",
            shape.kda_gate_clamp_min,
        ),
        (
            "hyper_connection.epsilon",
            "glm5-next.hyper_connection.epsilon",
            shape.hc_eps,
        ),
    ] {
        expect_f32(name, req_f32(g, key)?, want)?;
    }
    expect_bool(
        "expert_weights_norm",
        req_bool(g, "glm5-next.expert_weights_norm")?,
        true,
    )?;

    for (il, got) in array_nonnegative_u32s(g, "glm5-next.layer_types", u64::from(shape.n_layer))?
        .into_iter()
        .enumerate()
    {
        let want = u32::from(!glm53_layer_is_kda(shape, il as u32));
        if got != want {
            return Err(ValidateError::TokenLayer("layer-type", il as u32));
        }
    }
    Ok(())
}

/// What an Agnes body states beyond Qwen3.8's keys: the block loop, the
/// expert parts, its FP8 n-gram sidecar and the declared YaRN positions.
fn validate_agnes(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    const PLE_PAYLOAD: u64 = 51_200_245_760;
    for (key, want) in [
        ("general.quantization", b"VQ-common-Q8".as_slice()),
        ("qwen4exp.experts.storage", b"hvq_parts"),
        ("qwen4exp.experts.parts_dir", b"hVQ"),
        ("qwen4exp.vision.storage", b"mmproj"),
        ("qwen4exp.rope.scaling.type", b"yarn"),
        (
            "qwen4exp.ple.weight_storage",
            b"ssd_backed_bounded_page_cache",
        ),
        ("qwen4exp.ple.storage_dtype", b"FP8_E4M3FN"),
        (
            "qwen4exp.ple.sidecar_manifest",
            b"ple-fp8/ple-manifest.json",
        ),
    ] {
        expect_string(g, key, want)?;
    }
    expect_u64(
        "ple.sidecar_payload_bytes",
        req_u64c(g, "qwen4exp.ple.sidecar_payload_bytes")?,
        PLE_PAYLOAD,
    )?;
    expect_f32(
        "rope.scaling.factor",
        req_f32(g, "qwen4exp.rope.scaling.factor")?,
        4.0,
    )?;
    expect_u64(
        "rope.scaling.original_context_length",
        req_u64c(g, "qwen4exp.rope.scaling.original_context_length")?,
        shape.rope_orig_ctx,
    )?;
    let n = u64::from(shape.n_layer);
    let maps = [
        array_nonnegative_u32s(g, "qwen4exp.experts.part_of_layer", n)?,
        array_nonnegative_u32s(g, "qwen4exp.loop.duplicate_of_layer", n)?,
    ];
    if !crate::agnes_vq::loops(maps) {
        return Err(ValidateError::Token("agnes-loop"));
    }
    Ok(())
}

fn validate_qwen_external_ple(g: &GgufFile) -> Result<(), ValidateError> {
    let external = qwen_ssd_precision(g.get_string("general.quantization")).is_some();
    if external != has_key(g, "qwen4exp.ple.weight_storage") {
        return Err(ValidateError::Token("ple-contract"));
    }
    if !external {
        return Ok(());
    }
    expect_string(
        g,
        "qwen4exp.ple.weight_storage",
        b"ssd_backed_bounded_page_cache",
    )?;
    expect_string(g, "qwen4exp.ple.storage_dtype", b"BF16")?;
    expect_string(g, "qwen4exp.ple.sidecar_manifest", b"ple/ple-manifest.json")?;
    expect_bool(
        "ple.resident_weight",
        req_bool(g, "qwen4exp.ple.resident_weight")?,
        false,
    )?;
    expect_u64(
        "ple.sidecar_payload_bytes",
        req_u64c(g, "qwen4exp.ple.sidecar_payload_bytes")?,
        102_400_491_520,
    )?;
    expect_u32(
        "ple.sidecar_alignment",
        req_u32(g, "qwen4exp.ple.sidecar_alignment")?,
        4096,
    )
}

fn validate_qwen4exp(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    let agnes = shape.variant == Variant::Agnes31ProVq;
    let u32s = [
        ("block_count", "qwen4exp.block_count", shape.n_layer),
        (
            "embedding_length",
            "qwen4exp.embedding_length",
            shape.n_embd,
        ),
        ("vocab_size", "qwen4exp.vocab_size", shape.n_vocab),
        (
            "feed_forward_length",
            "qwen4exp.feed_forward_length",
            shape.n_ff_exp,
        ),
        (
            "attention.head_count",
            "qwen4exp.attention.head_count",
            shape.n_head,
        ),
        (
            "attention.head_count_kv",
            "qwen4exp.attention.head_count_kv",
            shape.n_head_kv,
        ),
        (
            "attention.key_length",
            "qwen4exp.attention.key_length",
            shape.n_head_dim,
        ),
        (
            "attention.value_length",
            "qwen4exp.attention.value_length",
            shape.n_value_dim,
        ),
        (
            "rope.dimension_count",
            "qwen4exp.rope.dimension_count",
            shape.n_rot,
        ),
        ("expert_count", "qwen4exp.expert_count", shape.n_expert),
        (
            "expert_used_count",
            "qwen4exp.expert_used_count",
            shape.n_expert_used,
        ),
        (
            "expert_feed_forward_length",
            "qwen4exp.expert_feed_forward_length",
            shape.n_ff_exp,
        ),
        (
            "expert_shared_count",
            "qwen4exp.expert_shared_count",
            shape.n_expert_shared,
        ),
        (
            "expert_shared_feed_forward_length",
            "qwen4exp.expert_shared_feed_forward_length",
            shape.n_ff_shexp,
        ),
        (
            "nextn_predict_layers",
            "qwen4exp.nextn_predict_layers",
            shape.n_nextn_predict,
        ),
        (
            "full_attention_interval",
            "qwen4exp.full_attention_interval",
            4,
        ),
        (
            "attention.indexer.head_count",
            "qwen4exp.attention.indexer.head_count",
            shape.n_indexer_head,
        ),
        (
            "attention.indexer.key_length",
            "qwen4exp.attention.indexer.key_length",
            shape.n_indexer_head_dim,
        ),
        (
            "attention.indexer.top_k",
            "qwen4exp.attention.indexer.top_k",
            shape.n_indexer_top_k,
        ),
        (
            "attention.linear_key_head_count",
            "qwen4exp.attention.linear_key_head_count",
            16,
        ),
        (
            "attention.linear_value_head_count",
            "qwen4exp.attention.linear_value_head_count",
            48,
        ),
        (
            "attention.linear_key_length",
            "qwen4exp.attention.linear_key_length",
            128,
        ),
        (
            "attention.linear_value_length",
            "qwen4exp.attention.linear_value_length",
            128,
        ),
        (
            "attention.linear_conv_kernel",
            "qwen4exp.attention.linear_conv_kernel",
            4,
        ),
        (
            "attention.indexer.compress_ratio",
            "qwen4exp.attention.indexer.compress_ratio",
            4,
        ),
        (
            "attention.indexer.kv_head_count",
            "qwen4exp.attention.indexer.kv_head_count",
            1,
        ),
        (
            "hyper_connection.count",
            "qwen4exp.hyper_connection.count",
            shape.n_hc,
        ),
        (
            "hyper_connection.lowrank",
            "qwen4exp.hyper_connection.lowrank",
            320,
        ),
        ("ple.ngram_size", "qwen4exp.ple.ngram_size", 3),
        ("ple.heads_per_ngram", "qwen4exp.ple.heads_per_ngram", 8),
        (
            "ple.ngram_vocab_size_base",
            "qwen4exp.ple.ngram_vocab_size_base",
            20_000_000,
        ),
        ("ple.ngram_parts", "qwen4exp.ple.ngram_parts", 128),
        (
            "ple.embedding_length",
            "qwen4exp.ple.embedding_length",
            shape.n_embd,
        ),
        ("ple.conv_kernel", "qwen4exp.ple.conv_kernel", 4),
        (
            "mtp.block_count",
            "qwen4exp.mtp.block_count",
            shape.n_nextn_predict,
        ),
        ("vision.block_count", "qwen4exp.vision.block_count", 27),
        (
            "vision.embedding_length",
            "qwen4exp.vision.embedding_length",
            1152,
        ),
        (
            "vision.feed_forward_length",
            "qwen4exp.vision.feed_forward_length",
            4304,
        ),
        ("vision.head_count", "qwen4exp.vision.head_count", 16),
        (
            "vision.output_embedding_length",
            "qwen4exp.vision.output_embedding_length",
            shape.n_embd,
        ),
        ("vision.patch_size", "qwen4exp.vision.patch_size", 16),
        (
            "vision.temporal_patch_size",
            "qwen4exp.vision.temporal_patch_size",
            2,
        ),
        (
            "vision.spatial_merge_size",
            "qwen4exp.vision.spatial_merge_size",
            2,
        ),
        (
            "vision.position_count",
            "qwen4exp.vision.position_count",
            2304,
        ),
    ];
    for (name, key, want) in u32s {
        expect_u32(name, req_u32(g, key)?, want)?;
    }
    expect_u64(
        "context_length",
        req_u64c(g, "qwen4exp.context_length")?,
        if agnes {
            crate::agnes_vq::CONTEXT
        } else {
            shape.rope_orig_ctx
        },
    )?;
    expect_bool(
        "rms_norm.zero_centered",
        req_bool(g, "qwen4exp.rms_norm.zero_centered")?,
        true,
    )?;
    if agnes {
        validate_agnes(g, shape)?;
    } else {
        validate_qwen_external_ple(g)?;
    }
    expect_bool(
        "mtp.present",
        req_bool(g, "qwen4exp.mtp.present")?,
        shape.n_nextn_predict != 0,
    )?;
    expect_bool(
        "vision.present",
        req_bool(g, "qwen4exp.vision.present")?,
        true,
    )?;
    expect_f32(
        "attention.layer_norm_rms_epsilon",
        req_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon")?,
        shape.rms_eps,
    )?;
    expect_f32(
        "rope.freq_base",
        req_f32(g, "qwen4exp.rope.freq_base")?,
        shape.rope_freq_base,
    )?;
    expect_string(
        g,
        "qwen4exp.attention.output_gate_type",
        b"sigmoid".as_slice(),
    )?;
    let revision = g.get_string("general.source.revision");
    let supported = if agnes {
        revision == Some(crate::agnes_vq::REVISION)
    } else {
        qwen_source_revision_supported(revision)
    };
    if !supported {
        return Err(ValidateError::TokenKey(
            "mismatch-string",
            "general.source.revision".into(),
        ));
    }
    let (license_sha, license_name) = qwen_source_license(revision);
    let config_sha = if agnes {
        AGNES_CONFIG_SHA
    } else {
        QWEN_CONFIG_SHA
    };
    for (key, want) in [
        ("qwen4exp.source.config_sha256", config_sha),
        ("qwen4exp.source.license_sha256", license_sha),
        ("general.license", b"other".as_slice()),
        ("general.license.name", license_name),
    ] {
        expect_string(g, key, want)?;
    }

    if qwen_source_declares_nfc(g.get_string("general.source.revision")) {
        expect_string(g, "tokenizer.ggml.pre", b"qwen4exp")?;
        expect_string(g, "tokenizer.ggml.normalizer", b"nfc")?;
    }

    let types = g
        .get_array("qwen4exp.attention.layer_types")
        .ok_or(ValidateError::TokenKey(
            "missing-array",
            "qwen4exp.attention.layer_types".into(),
        ))?;
    if types.typ != GGUF_VALUE_STRING || types.len != u64::from(shape.n_layer) {
        return Err(ValidateError::TokenKey(
            "array-shape",
            "qwen4exp.attention.layer_types".into(),
        ));
    }
    for (il, got) in g.array_strings(&types)?.into_iter().enumerate() {
        let full = qwen4exp_layer_is_full_attention(shape, il as u32);
        let want: &[u8] = if full {
            b"full_attention"
        } else {
            b"linear_attention"
        };
        if got != want {
            return Err(ValidateError::TokenLayer("layer-type", il as u32));
        }
    }
    for (i, got) in array_nonnegative_u32s(
        g,
        "qwen4exp.attention.full_layers",
        u64::from(shape.n_full_attn_count),
    )?
    .into_iter()
    .enumerate()
    {
        if got != 4 * i as u32 + 3 {
            return Err(ValidateError::TokenLayer("full-layer", i as u32));
        }
    }
    for (key, want) in [
        ("qwen4exp.ple.layer_ids_one_based", 2),
        ("qwen4exp.ple.checkpoint_layer_ids_zero_based", 1),
    ] {
        if array_nonnegative_u32s(g, key, 1)? != [want] {
            return Err(mismatch(key));
        }
    }
    Ok(())
}

/// Qwen tensor-side storage and Q5/Q6 SSD precision contract.
/// Bonsai declares its whole geometry under `qwen35.*`. The gated delta-net
/// projection widths are not part of the host shape, so they are pinned against
/// the family constants; the trunk is trained at 262144 positions with no rope
/// scaling, so the rotary sections must still cover the rotated half.
fn validate_qwen35(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    let u32s = [
        ("block_count", "qwen35.block_count", shape.n_layer),
        ("embedding_length", "qwen35.embedding_length", shape.n_embd),
        (
            "feed_forward_length",
            "qwen35.feed_forward_length",
            shape.n_ff_dense,
        ),
        (
            "attention.head_count",
            "qwen35.attention.head_count",
            shape.n_head,
        ),
        (
            "attention.head_count_kv",
            "qwen35.attention.head_count_kv",
            shape.n_head_kv,
        ),
        (
            "attention.key_length",
            "qwen35.attention.key_length",
            shape.n_head_dim,
        ),
        (
            "attention.value_length",
            "qwen35.attention.value_length",
            shape.n_value_dim,
        ),
        (
            "rope.dimension_count",
            "qwen35.rope.dimension_count",
            shape.n_rot,
        ),
        (
            "ssm.conv_kernel",
            "qwen35.ssm.conv_kernel",
            crate::qwen35::LIN_CONV,
        ),
        (
            "ssm.state_size",
            "qwen35.ssm.state_size",
            crate::qwen35::LIN_HEAD_DIM,
        ),
        (
            "ssm.group_count",
            "qwen35.ssm.group_count",
            crate::qwen35::LIN_K_HEAD,
        ),
        (
            "ssm.time_step_rank",
            "qwen35.ssm.time_step_rank",
            crate::qwen35::LIN_V_HEAD,
        ),
        (
            "ssm.inner_size",
            "qwen35.ssm.inner_size",
            crate::qwen35::LIN_V_DIM as u32,
        ),
        (
            "full_attention_interval",
            "qwen35.full_attention_interval",
            crate::qwen35::FULL_ATTN_INTERVAL,
        ),
    ];
    for (name, key, want) in u32s {
        expect_u32(name, req_u32(g, key)?, want)?;
    }
    expect_u64(
        "context_length",
        req_u64c(g, "qwen35.context_length")?,
        shape.rope_orig_ctx,
    )?;
    expect_f32(
        "rope.freq_base",
        req_f32(g, "qwen35.rope.freq_base")?,
        shape.rope_freq_base,
    )?;
    expect_f32(
        "attention.layer_norm_rms_epsilon",
        req_f32(g, "qwen35.attention.layer_norm_rms_epsilon")?,
        shape.rms_eps,
    )?;

    // The multimodal axes share one position in this family (no vision tower),
    // so the split only has to cover the rotated dimensions rather than match a
    // specific layout.
    let sections = array_nonnegative_u32s(g, "qwen35.rope.dimension_sections", 4)?;
    let covered: u32 = sections.iter().sum();
    if covered != shape.n_rot / 2 {
        return Err(ValidateError::TokenKey(
            "mismatch-u32",
            "qwen35.rope.dimension_sections".into(),
        ));
    }

    validate_hadamard(g)
}

/// Prism's Hadamard fold is described by `prism.hadamard.*`. An export without
/// a version is unfolded and needs no rotation, which this family accepts
/// because the fold is applied by the loader, not here.
fn validate_hadamard(g: &GgufFile) -> Result<(), ValidateError> {
    let Some(version) = g.get_u32("prism.hadamard.version") else {
        return Ok(());
    };
    expect_u32("hadamard.version", version, 1)?;
    let block_size = req_u32(g, "prism.hadamard.block_size")?;
    if block_size == 0 || !block_size.is_power_of_two() {
        return Err(ValidateError::TokenKey(
            "mismatch-u32",
            "prism.hadamard.block_size".into(),
        ));
    }
    expect_string(
        g,
        "prism.hadamard.transform",
        b"normalized-sylvester-walsh-hadamard",
    )?;
    expect_string(g, "prism.hadamard.axis", b"input-last-dimension")?;
    let sign_mode = g
        .get_string("prism.hadamard.sign_mode")
        .ok_or_else(|| ValidateError::TokenKey("missing-key", "prism.hadamard.sign_mode".into()))?;
    if sign_mode != b"explicit" && sign_mode != b"identity" {
        return Err(ValidateError::TokenKey(
            "mismatch-string",
            "prism.hadamard.sign_mode".into(),
        ));
    }

    let names = g.get_array("prism.hadamard.weight_names").ok_or_else(|| {
        ValidateError::TokenKey("missing-array", "prism.hadamard.weight_names".into())
    })?;
    if names.typ != GGUF_VALUE_STRING || names.len == 0 {
        return Err(ValidateError::TokenKey(
            "array-shape",
            "prism.hadamard.weight_names".into(),
        ));
    }
    for name in g.array_strings(&names)? {
        if !crate::qwen35::is_foldable_weight_name(name) {
            return Err(ValidateError::TokenKey(
                "hadamard-name",
                String::from_utf8_lossy(name).into_owned(),
            ));
        }
    }
    Ok(())
}

pub fn validate_qwen_inventory(
    g: &GgufFile,
    inventory: &TensorInventory,
) -> Result<(), ValidateError> {
    let Some((edge, interior, down, tail)) =
        qwen_ssd_precision(g.get_string("general.quantization"))
    else {
        return Ok(());
    };
    for part in 0..128 {
        let name = format!("blk.1.ple.ngram_embd.part_{part:03}.weight");
        if inventory.find(&name).is_some() {
            return Err(ValidateError::TokenKey("resident-ple", name));
        }
    }
    for il in 0..48 {
        let gate = if il < 2 || il >= 46 { edge } else { interior };
        for (suffix, want) in [
            ("ffn_gate_exps.weight", gate),
            ("ffn_up_exps.weight", gate),
            ("ffn_down_exps.main.weight", down),
            ("ffn_down_exps.tail.weight", tail),
        ] {
            let name = format!("blk.{il}.{suffix}");
            let got = inventory
                .find(&name)
                .ok_or_else(|| ValidateError::TokenKey("missing-tensor", name.clone()))?;
            if got.typ != want {
                return Err(ValidateError::TokenLayer("precision-map", il));
            }
        }
    }
    Ok(())
}

/// Full C `config_validate_model` against an already-identified shape.
pub fn validate_file(g: &GgufFile, shape: &Shape) -> Result<(), ValidateError> {
    match shape.family {
        ModelFamily::Inkling => crate::inkling::validate_main(g),
        ModelFamily::Step37 => crate::Step37Plan::validate(g),
        ModelFamily::Hy4 => crate::hy4::validate(g),
        ModelFamily::Ling3Vl => crate::Ling3VlPlan::validate(g),
        ModelFamily::Mimo2 if shape.variant == Variant::Mimo26FlashVq => Err(ValidateError::Token(
            "MiMo VQ requires a complete release directory",
        )),
        ModelFamily::Mimo2 => crate::Mimo2Plan::validate(g),
        ModelFamily::NaiveN05 => crate::naive::validate_metadata(g),
        ModelFamily::IQuestQ1 => crate::iquest::validate(g),
        ModelFamily::Glm53 => validate_glm53(g, shape),
        ModelFamily::Glm53Vq => Err(ValidateError::Token(
            "GLM VQ requires a complete release directory",
        )),
        ModelFamily::Ling31Vq => Err(ValidateError::Token(
            "Ling-3.1 VQ requires a complete release directory",
        )),
        ModelFamily::BeamVq => Err(ValidateError::Token(
            "Beam VQ requires a complete release directory",
        )),
        ModelFamily::MinimaxVq => Err(ValidateError::Token(
            "MiniMax VQ requires a complete release directory",
        )),
        ModelFamily::Axk2Vq => Err(ValidateError::Token(
            "A.X-K2 VQ requires a complete release directory",
        )),
        ModelFamily::Gemma4Vq => Err(ValidateError::Token(
            "Gemma-4 VQ requires a complete release directory",
        )),
        ModelFamily::Inkling2Vq => Err(ValidateError::Token(
            "Inkling-2 VQ requires a complete release directory",
        )),
        ModelFamily::NemochonkVq => Err(ValidateError::Token(
            "NemoChonk requires its release directory",
        )),
        ModelFamily::Glm54Vq => Err(ValidateError::Token(
            "GLM-5.4 VQ requires its release directory",
        )),
        ModelFamily::Xing41Vq => Err(ValidateError::Token(
            "Xing4.1 requires its release directory",
        )),
        ModelFamily::Ernie55Vq => Err(ValidateError::Token(
            "ERNIE Preview requires its release directory",
        )),
        ModelFamily::K2hVq => Err(ValidateError::Token(
            "K2-Horizon VQ requires a complete release directory",
        )),
        ModelFamily::Qwen4Exp => validate_qwen4exp(g, shape),
        ModelFamily::Qwen35 => validate_qwen35(g, shape),
        ModelFamily::DeepSeek4 => validate_deepseek(g, shape),
        ModelFamily::Motif3 => validate_motif3(g, shape),
        ModelFamily::Dots3Note => validate_dots3(g, shape),
        ModelFamily::SolarOpen2 => validate_solar(g, shape),
        ModelFamily::ExaoneMoe if shape.variant == Variant::K2Horizon375B => {
            validate_k2_horizon(g, shape)
        }
        ModelFamily::ExaoneMoe => validate_exaone(g, shape),
    }
}

pub fn validate_gguf(path: &std::path::Path) -> Result<Shape, ValidateError> {
    if path.is_dir() && crate::nemochonk_vq::is_release(path) {
        let id = crate::nemochonk_vq::identify(path)?;
        let inv = crate::nemochonk_vq::inventory(path, false)
            .map_err(|e| ValidateError::TokenKey("NemoChonk inventory", e.token()))?;
        crate::validate_layouts(&crate::BindPlan::resolve(id.shape, &inv))
            .map_err(|e| ValidateError::TokenKey("NemoChonk layout", e.token()))?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::glm54_vq::is_release(path) {
        let id = crate::glm54_vq::identify(path)?;
        let inv = crate::glm54_vq::inventory(path, false)
            .map_err(|e| ValidateError::TokenKey("GLM-5.4 inventory", e.token()))?;
        crate::validate_layouts(&crate::BindPlan::resolve(id.shape, &inv))
            .map_err(|e| ValidateError::TokenKey("GLM-5.4 layout", e.token()))?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::xing41_vq::is_release(path) {
        let id = crate::xing41_vq::identify(path)?;
        let inv = crate::xing41_vq::inventory(path, false)
            .map_err(|e| ValidateError::TokenKey("Xing4.1 inventory", e.token()))?;
        crate::validate_layouts(&crate::BindPlan::resolve(id.shape, &inv))
            .map_err(|e| ValidateError::TokenKey("Xing4.1 layout", e.token()))?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::ernie55_vq::is_release(path) {
        let id = crate::ernie55_vq::identify(path)?;
        let inv = crate::ernie55_vq::inventory(path, false)
            .map_err(|e| ValidateError::TokenKey("ERNIE Preview inventory", e.token()))?;
        let plan = crate::BindPlan::resolve(id.shape, &inv);
        crate::validate_layouts(&plan)
            .map_err(|e| ValidateError::TokenKey("ERNIE Preview layout", e.token()))?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::mimo2_vq::is_release(path) {
        let id = crate::mimo2_vq::identify(path)?;
        let inventory = TensorInventory::open(path)
            .map_err(|e| ValidateError::TokenKey("MiMo VQ inventory", e.token()))?;
        crate::mimo2_vq::validate_inventory(&inventory)?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::minimax_vq::is_release(path) {
        let id = crate::minimax_vq::identify(path)?;
        let inventory = TensorInventory::open(path)
            .map_err(|e| ValidateError::TokenKey("MiniMax VQ inventory", e.token()))?;
        crate::minimax_vq::validate_inventory(&inventory)?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::inkling2_vq::is_release(path) {
        let id = crate::inkling2_vq::identify(path)?;
        let inventory = TensorInventory::open(path)
            .map_err(|e| ValidateError::TokenKey("Inkling-2 VQ inventory", e.token()))?;
        crate::inkling2_vq::validate_inventory(&inventory)?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::axk2_vq::is_release(path) {
        let id = crate::axk2_vq::identify(path)?;
        let inventory = TensorInventory::open(path)
            .map_err(|e| ValidateError::TokenKey("A.X-K2 VQ inventory", e.token()))?;
        crate::axk2_vq::validate_inventory(&inventory)?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::k2h_vq::is_release(path) {
        let id = crate::k2h_vq::identify(path)?;
        let inventory = TensorInventory::open(path)
            .map_err(|e| ValidateError::TokenKey("K2-Horizon VQ inventory", e.token()))?;
        crate::k2h_vq::validate_inventory(&inventory)?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::beam_vq::is_release(path) {
        let id = crate::beam_vq::identify(path)?;
        let inventory = TensorInventory::open(path)
            .map_err(|e| ValidateError::TokenKey("Beam VQ inventory", e.token()))?;
        crate::beam_vq::validate_inventory(&inventory)?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::ling31_vq::is_release(path) {
        let id = crate::ling31_vq::identify(path)?;
        let inventory = TensorInventory::open(path)
            .map_err(|e| ValidateError::TokenKey("Ling-3.1 VQ inventory", e.token()))?;
        crate::ling31_vq::validate_inventory(id.shape, &inventory)?;
        return Ok(id.shape);
    }
    if path.is_dir() && crate::gemma4_vq::is_release(path) {
        let id = crate::gemma4_vq::identify(path)?;
        let inventory = TensorInventory::open(path)
            .map_err(|e| ValidateError::TokenKey("Gemma-4 VQ inventory", e.token()))?;
        crate::gemma4_vq::validate_inventory(&inventory, crate::Gemma4VqFeature::Trunk)?;
        return Ok(id.shape);
    }
    if path.is_dir() {
        let id = crate::glm_vq::identify(path)?;
        let inventory = TensorInventory::open(path)
            .map_err(|e| ValidateError::TokenKey("GLM VQ inventory", e.token()))?;
        crate::glm_vq::validate_inventory(&inventory)?;
        return Ok(id.shape);
    }
    let g = GgufFile::open(path)?;
    let id = identify_file(&g)?;
    validate_file(&g, &id.shape)?;
    Ok(id.shape)
}

pub fn host_compress_ratios(shape: &Shape) -> Vec<u32> {
    if shape.family != ModelFamily::DeepSeek4 {
        return Vec::new();
    }
    (0..shape.n_layer)
        .map(|il| expected_compress_ratio(shape.variant, shape.n_layer, il))
        .collect()
}

/// C `validate_c_oracle PATH` stdout (one token line).
pub fn dump_validate(path: &std::path::Path) -> String {
    // A GVQ1 release is a directory of named parts, never one GGUF.
    if path.is_dir() {
        return match validate_gguf(path) {
            Ok(_) => "ok\n".into(),
            Err(e) => format!("{}\n", e.token()),
        };
    }
    match GgufFile::open(path) {
        Ok(g) => {
            let arch = g.get_string("general.architecture");
            match route_architecture(arch) {
                ArchRoute::Unsupported => {
                    let a = arch.unwrap_or(b"");
                    return format!("unsupported-arch {}\n", String::from_utf8_lossy(a));
                }
                ArchRoute::DeepSeekSelect => match identify_file(&g) {
                    Ok(id) => match validate_file(&g, &id.shape) {
                        Ok(()) => "ok\n".into(),
                        Err(e) => format!("{}\n", e.token()),
                    },
                    Err(IdentifyError::UnsupportedShape) => "unsupported\n".into(),
                    Err(e) => format!("{}\n", e.token()),
                },
                ArchRoute::Fixed(v) => {
                    let shape = match v {
                        Variant::Motif3 => SHAPE_MOTIF3,
                        Variant::SolarOpen2_250B => SHAPE_SOLAR_OPEN2_250B,
                        Variant::Kexaone236B => SHAPE_KEXAONE_236B,
                        Variant::Dots3NotePrev => SHAPE_DOTS3_NOTE_PREV,
                        Variant::Qwen38FlashNext if crate::agnes_vq::owns(&g) => {
                            crate::shape::SHAPE_AGNES31_PRO_VQ
                        }
                        Variant::Qwen38FlashNext => SHAPE_QWEN38_FLASH_NEXT,
                        Variant::Agnes31ProVq => crate::shape::SHAPE_AGNES31_PRO_VQ,
                        Variant::Qwen35_27B => SHAPE_QWEN35,
                        Variant::Glm53Flash => SHAPE_GLM53_FLASH,
                        Variant::Glm53FlashVq => crate::shape::SHAPE_GLM53_VQ,
                        Variant::Ling31FlashVq => crate::shape::SHAPE_LING31_VQ,
                        Variant::Ling32FlashVq => crate::shape::SHAPE_LING32_VQ,
                        Variant::Ling33FlashVq => crate::shape::SHAPE_LING33_VQ,
                        Variant::BeamVq => crate::shape::SHAPE_BEAM_VQ,
                        Variant::MinimaxVq => crate::shape::SHAPE_MINIMAX_VQ,
                        Variant::Axk2Vq => crate::shape::SHAPE_AXK2_VQ,
                        Variant::Gemma4A4bVq => crate::shape::SHAPE_GEMMA4_A4B_VQ,
                        Variant::Hy4FlashMxq => crate::shape::SHAPE_HY4,
                        Variant::Hy41FlashVq => crate::shape::SHAPE_HY41,
                        Variant::Xing41PreviewVq => crate::shape::SHAPE_XING41_VQ,
                        Variant::NemochonkFlashVq => crate::shape::SHAPE_NEMOCHONK_VQ,
                        Variant::Glm54Vq => crate::shape::SHAPE_GLM54_VQ,
                        Variant::Ernie55FlashPreviewVq => crate::shape::SHAPE_ERNIE55_VQ,
                        Variant::Inkling2SmallVq => crate::shape::SHAPE_INKLING2_VQ,
                        Variant::K2HorizonVq => crate::shape::SHAPE_K2H_VQ,
                        Variant::K2Horizon375B => SHAPE_K2_HORIZON_375B,
                        Variant::InklingSmall => crate::shape::SHAPE_INKLING_SMALL,
                        Variant::Step37Flash => crate::shape::SHAPE_STEP37_FLASH,
                        Variant::Ling30FlashVl => crate::shape::SHAPE_LING30_FLASH_VL,
                        Variant::Mimo26Flash => crate::shape::SHAPE_MIMO26_FLASH,
                        Variant::Mimo26FlashVq => crate::shape::SHAPE_MIMO26_FLASH_VQ,
                        Variant::NaiveN05Flash => crate::shape::SHAPE_NAIVE_N05_FLASH,
                        Variant::IQuestQ1 => crate::shape::SHAPE_IQUEST_Q1,
                        Variant::DeepSeek41Flash => crate::shape::SHAPE_V41_FLASH,
                        Variant::Flash => SHAPE_FLASH,
                        Variant::Intellect4 => crate::shape::SHAPE_INTELLECT4,
                        Variant::Pro => SHAPE_PRO,
                    };
                    match validate_file(&g, &shape) {
                        Ok(()) => "ok\n".into(),
                        Err(e) => format!("{}\n", e.token()),
                    }
                }
            }
        }
        Err(e) => format!("{}\n", e.token()),
    }
}

#[cfg(test)]
mod tests {
    use super::{qwen_source_declares_nfc, qwen_source_license, qwen_source_revision_supported};

    #[test]
    fn dump_validate_routes_release_directories() {
        // An empty directory is no GVQ1 release: the report must come from
        // the directory validator, not from opening the path as one GGUF.
        let dir = std::env::temp_dir().join(format!("ds4-validate-dir-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let expected = match super::validate_gguf(&dir) {
            Ok(_) => "ok\n".to_string(),
            Err(e) => format!("{}\n", e.token()),
        };
        assert_eq!(super::dump_validate(&dir), expected);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires DS4_GLM_VQ_MODEL, the pinned release directory"]
    fn dump_validate_accepts_the_release() {
        let root = std::env::var_os("DS4_GLM_VQ_MODEL").expect("DS4_GLM_VQ_MODEL");
        assert_eq!(super::dump_validate(std::path::Path::new(&root)), "ok\n");
    }

    #[test]
    fn qwen_source_pins_are_exact() {
        assert!(qwen_source_revision_supported(Some(
            b"f5d08274bafd880402bd16f5e3e6c514136ec06c"
        )));
        assert!(qwen_source_revision_supported(Some(
            b"8336e613ea508b13c2159bd0f68965d97a606b95"
        )));
        assert!(qwen_source_revision_supported(Some(
            b"bc3c7b0410b40c085b78084e13f01c12df31087b"
        )));
        assert!(!qwen_source_revision_supported(Some(
            b"bc3c7b0410b40c085b78084e13f01c12df31087a"
        )));
        assert!(qwen_source_revision_supported(Some(
            b"0bd4fe22431372cdad1979267d3ab45aa7e6150a"
        )));
        assert!(qwen_source_revision_supported(Some(
            b"d90c9fedadaf7556df4206e6bea5a6b391b1a58e"
        )));
        assert!(!qwen_source_revision_supported(Some(
            b"d90c9fedadaf7556df4206e6bea5a6b391b1a58f"
        )));
        assert!(!qwen_source_revision_supported(Some(b"unknown")));
        assert!(!qwen_source_revision_supported(None));
    }

    #[test]
    fn qwen_nfc_input_tracks_revision() {
        for revision in super::QWEN_REVISIONS {
            let nfc = revision == super::DARWIN_REVISION
                || revision == b"d90c9fedadaf7556df4206e6bea5a6b391b1a58e";
            assert_eq!(qwen_source_declares_nfc(Some(revision)), nfc);
        }
        assert!(!qwen_source_declares_nfc(None));
    }

    #[test]
    fn qwen_license_tracks_revision() {
        assert_eq!(
            qwen_source_license(Some(b"0bd4fe22431372cdad1979267d3ab45aa7e6150a")),
            (
                b"7a3af3e6b43fcb7c486ea8167252a36a9532dcbdf02d1704a749881872ec551c".as_slice(),
                b"swift-open-license-1.0".as_slice(),
            )
        );

        // Every other source keeps the Qwen Community License.
        for revision in super::QWEN_REVISIONS {
            if revision == super::SWIFT_REVISION {
                continue;
            }
            assert_eq!(
                qwen_source_license(Some(revision)),
                (
                    b"a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08".as_slice(),
                    b"qwen-community-1.0".as_slice(),
                )
            );
        }
    }
}
