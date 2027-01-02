//! Safe Model / Session wrappers around `ds4-sys`, plus the host-owned
//! GGUF shape catalog, tensor inventory, bind plan, validate, vocab,
//! bind lookup, layout, tokenizer, session ledger, DSV4 payload prefix,
//! live memgov census snapshot, and the host-owned memgov D0b evaluator
//! (Phase 8).
//!
//! `unsafe` is confined to the FFI calls and the mmap adapter in this
//! crate. Application crates (`ds4-cli`, `ds4-server`, …) must not call
//! `ds4-sys` directly.

mod agnes_vq;
mod axk2_vq;
mod batch;
mod beam_mtp;
mod beam_vq;
mod bind;
pub mod chat_template;
mod dflash2;
mod dots3_mtp;
mod engram;
mod ernie55_vq;
pub mod ernie_chat;
mod gemma4_vq;
mod gguf;
mod glm54_vq;
mod glm_mtp;
mod glm_vq;
mod gve8;
mod hy4;
mod xing41_vq;
pub use hy4::media as hy4_media;
pub use hy4::snapshot_inputs as hy4_snapshot_inputs;
mod identify;
mod inkling;
mod inkling2_mtp;
mod inkling2_vq;
mod inkling_audio;
mod inkling_media;
mod inkling_mtp;
mod instance_lock;
pub mod intellect4_chat;
mod iquest;
mod k2h_vq;
mod layout;
mod ling31_mtp;
mod ling31_vq;
mod ling3vl;
mod mapped;
mod mem;
mod mem_gov;
mod mem_policy;
mod mimo2;
mod mimo2_vq;
pub mod minimax_h3;
mod minimax_mtp;
mod minimax_vq;
mod naive;
mod naive_mtp;
pub mod nemo_chat;
#[path = "nemochonk_vq/media.rs"]
mod nemo_media;
mod nemochonk_vq;
pub use nemo_media::size as nemo_image_size;
mod payload;
mod ple;
mod progress;
mod qwen35;
mod sample;
mod serving;
mod serving_check;
mod serving_cuda;
mod serving_host;
mod session;
mod shape;
mod sibling;
mod sidecar;
mod spec;
mod ssd;
mod ssd_quote;
mod step37;
mod step37_mtp;
mod tensors;
mod tok;
mod uring;
mod v41;
pub mod v41_golden;
pub mod v41_media;
mod v41_run;
mod validate;
mod vit_image;
mod vq;
mod xing41_verify;
mod zchain;

pub use batch::{
    cont_sample_token, qwen_image_pixel_hash, qwen_image_probe, BankSnapshot, BatchCtx, ContAdmit,
    ContDone, ContDriver, QwenImageInfo, QwenImageInput, StaticBatchFinish, StaticBatchRequest,
    StaticBatchResult, CONT_SAMPLE_GREEDY, CONT_SAMPLE_NONE,
};
pub use bind::{
    bind_dspark_names, bind_mtp_names, bind_names, bind_names_v41, catalog_from_bind_name,
    dots3_layer_is_full_attention, dump_bind_check_oracle, dump_bind_dspark_shape,
    dump_bind_lookup_tapes, dump_bind_match_oracle, dump_bind_mtp_shape, dump_bind_names,
    dump_bind_names_shape, dump_bind_names_variant, dump_bind_support, expected_compress_ratio,
    glm53_layer_is_kda, host_bind_lookup, match_plans, solar_layer_is_gqa, variant_from_bind_name,
    BindError, BindName, BindNeed, BindPlan, BindSlot, HostBindLook, SupportCatalog,
    DSPARK_MARKOV_RANK, DSPARK_N_LAYER, HOST_BIND_MISS,
};
pub use engram::{EngramError, EngramHash, EngramRow, EngramShard, EDIO_ALIGN};
pub use gguf::{GgufError, GgufFile};
pub use identify::{dump_parse, identify_file, identify_gguf, Identified, IdentifyError};
pub use iquest::{IQuestCache, IQuestPlan};
pub use layout::{
    dump_expected_dspark_shape, dump_expected_layouts, dump_expected_layouts_shape,
    dump_expected_layouts_variant, dump_expected_mtp_shape, dump_expected_support,
    dump_layout_check_tapes, expected_dspark_layouts, expected_layouts, expected_layouts_v41,
    expected_mtp_layouts, validate_dspark_layouts, validate_layouts, validate_layouts_v41,
    validate_mtp_layouts, validate_support_layouts, LayoutError, LayoutSpec, TypeClass,
};
pub use ling31_vq::Feature as Ling31Feature;

pub use gemma4_vq::Gemma4VqFeature;
pub use inkling2_vq::Feature as Inkling2Feature;
pub use ling31_vq::media as ling32_media;
pub use ling3vl::{Ling3VlError, Ling3VlLayer, Ling3VlPlan, Ling3VlVisionPlan};
pub use mem::{
    snapshot_mem, MemCell as HostMemCell, MemCensus, MemObserve, MemSnap, MEMC_COUNT, MEMD_COUNT,
};
pub use mem_gov::{
    gov_compare, gov_epoch_read_begin, gov_epoch_read_verify, gov_epoch_write_begin,
    gov_epoch_write_end, gov_evaluate, gov_lease_publish, gov_mode_name, gov_mode_parse, GovClaim,
    GovCmp, GovConsumer, GovLease, GovLedger, GovMode, GovQuote, GovStatus, MemObsSource,
    MemObsStatus, MemObservation, GOVC_COUNT,
};
pub use mimo2::{
    admit_context, audio_feat_len, audio_interval, audio_pad_count, audio_plan, check_joint,
    check_span_budget, check_spans, committed_frontier, context_bytes, expand_pieces,
    format_timestamp, image_pad_count, image_plan, joint_plan, kv_rows, load_video, media_tag, nfc,
    pack_still, reuse_media, smart_resize, video_plan, visual_tokens, wav_mel, MediaPiece,
    MediaPlan, MediaSpan, Mimo2Admission, Mimo2Error, Mimo2Layer, Mimo2Plan, PackedVisual, PadKind,
    VideoPair, AUDIO_END, AUDIO_PAD, AUDIO_START, IMAGE_PAD, INDEX_LIMIT, LANGUAGE_TENSORS,
    MIXED_SHARDS, MTP_BLOCKS, QUALIFIED_CONTEXT, TRUNK_LAYERS, VIDEO_END, VIDEO_PAD, VIDEO_START,
    VISION_END, VISION_START,
};
pub use mimo2_vq::Feature as Mimo2VqFeature;
pub use minimax_vq::media as minimax_media;
pub use minimax_vq::Feature as MinimaxFeature;
pub use payload::{
    dump_cmd as payload_dump_cmd, dump_script as payload_dump_script, encode_fields, parse_prefix,
    put_u32, record_tokens, tail as payload_tail, HostPrefix, PayloadError, PayloadLayout,
    HEADER_BYTES, LAYOUT_DOTS3, LAYOUT_EXAONE, LAYOUT_MOTIF3, LAYOUT_QWEN4EXP, LAYOUT_SOLAR,
    MAGIC as PAYLOAD_MAGIC, U32_FIELDS as PAYLOAD_U32_FIELDS, VERSION as PAYLOAD_VERSION,
};
pub use ple::default_manifest as qwen_ple_manifest;
pub use progress::PrefillCheckpoint;
pub use sample::Sampler;
pub use serving::{
    caps_from_ident, caps_from_shape, host_reuse, native_ctx_default, open_draft_tokens,
    parse_disk_space, resolve_plan, serving_caps, ChunkFence, Distribution, EffectiveView,
    EngineFacts, HostNeed, IssueLevel, LaneMode, MaxSeqs, MtpMode, PlanIssue, PrefixReuse,
    QualifiedView, RequestTrace, RequestedView, ResolvedPlan, ReuseKind, ReuseMiss, ReuseTaken,
    ServingCaps, ServingQuote, ServingRequest, SpecLane, Support, DEFAULT_BANK_PERSIST,
    DEFAULT_MAX_SEQS, DEFAULT_MEM_FLOOR_GB, PREFILL_CHUNK_FENCE, VERIFIED_PREFILL_CHUNKS,
};
pub use serving_check::{
    checklist_ctx, gemma4_mtp_gate, serving_check, serving_check_v41, Checklist, MtpBlock,
    MtpReport, TargetReplay,
};
pub use serving_host::{
    attach_host_quote, fill_quote_facts, gguf_slice_span_bytes, gguf_span_bytes,
    host_available_bytes, QuoteHost, WeightSlice,
};
pub use session::{
    dump_cmd as session_dump_cmd, RewriteKind, SessionBackend, SessionLedger, SyncPlan,
};
pub use shape::{
    dump_oracle, route_architecture, select_shape_from_metadata, shape_for_variant, ArchRoute,
    DeepSeekDims, ModelFamily, Shape, Variant, SHAPE_DOTS3_NOTE_PREV, SHAPE_FLASH,
    SHAPE_GLM53_FLASH, SHAPE_K2_HORIZON_375B, SHAPE_KEXAONE_236B, SHAPE_MOTIF3, SHAPE_PRO,
    SHAPE_QWEN38_FLASH_NEXT, SHAPE_SOLAR_OPEN2_250B,
};
pub use sibling::{probe_dspark_sidecar, probe_mtp_sidecar, probe_vision_sidecar, SiblingAttach};
pub use sidecar::{
    check_base_fnv, deq_fp4x32, e8m0_to_f32, fp4_nibble_to_f32, gr_dir_fnv, AmpSidecar,
    BaseFingerprint, GrSidecar, RbSidecar, SidecarError, AMP_MAX_RANK, FNV_PRIME, FNV_SEED,
    TYPE_F16, TYPE_F32, TYPE_FP4X32,
};
pub use spec::{snapshot_spec, SpecMetrics};
pub use ssd::check_ssd_options;
pub use ssd_quote::probe_ssd_quote;
pub use step37::{Step37Error, Step37Layer, Step37Plan, Step37Sidecar, Step37SidecarPlan};
pub use tensors::{
    apply_host_dir, consume_host_dir, dump_apply_tapes, dump_consume_tapes, dump_nbytes_table,
    dump_sibling_script, model_split_sibling_path, tensor_nbytes, tensor_type_name, TensorError,
    TensorInfo, TensorInventory,
};
pub use tok::{
    dump_cmd, dump_vocab_apply_tapes, ChatThinkMode, LiteralKind, LiteralSpan, TokError, Vocab,
};
pub use v41::{
    V41Wire, V41WireError, MTP_MAX_EXPERTS, MTP_MAX_TOWERS, V41_MAX_COMPRESS_RATIO, V41_MAX_ENGRAM,
};
pub use v41_run::{
    v41_kvreuse_last_reused, v41_last_spec_stats, V41Feed, V41KvClass, V41KvDisk, V41KvHit,
    V41RunOptions, V41Sampling,
};
pub use validate::{
    dump_validate, host_compress_ratios, validate_file, validate_gguf, validate_qwen_inventory,
    ValidateError,
};
pub use vq::{
    blob_nexp, blob_ok, blob_slot, blob_ver, e4m3fn_to_f32, f16_to_f32, VqError, VqMatrix,
};
pub use zchain::{load_dirs, AmpMerge, GrMerge, V41Zchain, ZchainGeom};

use std::ffi::CString;
use std::marker::PhantomData;
use std::os::raw::c_char;
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt as _;
use std::path::Path;
use std::ptr::{self, NonNull};

use ds4_sys::{
    ds4_bridge_bind_plan, ds4_bridge_bind_plan_check, ds4_bridge_bind_slot,
    ds4_bridge_distributed_options, ds4_bridge_eval, ds4_bridge_eval_speculative_argmax,
    ds4_bridge_graph_fit_quote, ds4_bridge_inkling_audio, ds4_bridge_inkling_pixels,
    ds4_bridge_model, ds4_bridge_model_boot_prewarm, ds4_bridge_model_free, ds4_bridge_model_open,
    ds4_bridge_model_open_distributed, ds4_bridge_model_open_options, ds4_bridge_session,
    ds4_bridge_session_argmax, ds4_bridge_session_argmax_excluding, ds4_bridge_session_copy_logits,
    ds4_bridge_session_create, ds4_bridge_session_ctx, ds4_bridge_session_distributed_route_ready,
    ds4_bridge_session_eval_layer_slice, ds4_bridge_session_free, ds4_bridge_session_generation,
    ds4_bridge_session_graph_fit_quote, ds4_bridge_session_graph_pending,
    ds4_bridge_session_invalidate, ds4_bridge_session_layer_slice_reset,
    ds4_bridge_session_load_layer_payload, ds4_bridge_session_load_payload,
    ds4_bridge_session_load_payload_range, ds4_bridge_session_load_snapshot,
    ds4_bridge_session_output_head_bench, ds4_bridge_session_payload_bytes,
    ds4_bridge_session_power, ds4_bridge_session_prefill_cap, ds4_bridge_session_rewind,
    ds4_bridge_session_sample_excluding, ds4_bridge_session_save_layer_payload,
    ds4_bridge_session_save_payload, ds4_bridge_session_save_snapshot,
    ds4_bridge_session_set_power, ds4_bridge_session_set_spec_sampler, ds4_bridge_session_sync,
    ds4_bridge_session_sync_vision, ds4_bridge_session_top_logprobs, ds4_bridge_shard,
    ds4_bridge_snapshot, ds4_bridge_snapshot_create, ds4_bridge_snapshot_free,
    ds4_bridge_snapshot_len, ds4_bridge_step37_pixels, ds4_bridge_sync_inkling,
    ds4_bridge_sync_step37, ds4_bridge_token_score, ds4_bridge_vision_input, ds4_host_bind_look,
    ds4_host_bind_map, ds4_host_shape, ds4_host_str, ds4_host_tensor, ds4_host_tensor_dir,
    ds4_host_vocab, DS4_BRIDGE_BACKEND_CPU, DS4_BRIDGE_BACKEND_CUDA, DS4_BRIDGE_BACKEND_METAL,
    DS4_BRIDGE_DISTRIBUTED_COORDINATOR, DS4_BRIDGE_DISTRIBUTED_NONE, DS4_BRIDGE_DISTRIBUTED_WORKER,
    DS4_BRIDGE_MAX_DIMS, DS4_HOST_MAX_STOPS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cuda,
    Metal,
    Cpu,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ModelOpenOption {
    Quality,
    WarmWeights,
    SsdStreaming,
    SsdStreamingCold,
    SsdCacheAuto,
    SsdCacheExperts(u32),
    SsdCacheBytes(u64),
    /// Memory admission uses the intended context, banks and optional state.
    /// Required for automatic SSD cache sizing; fixed count/bytes may omit it.
    ServingBudget(ServingRequest),
    PowerPercent(u8),
    MtpDraftTokens(i32),
    MtpMargin(f32),
    SteeringFile(String),
    SteeringAttn(f32),
    SteeringFfn(f32),
    Vision(String),
    /// `--mem-floor-gb`; absent: `DS4_MEM_FLOOR_GB`, else 4.
    MemFloorGb(u64),
    /// `--mem-budget-mb`: the L1 load gate refuses a planned resident above
    /// 85% of it.
    MemBudgetMb(u64),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisionImageInfo {
    pub source_width: u32,
    pub source_height: u32,
    pub content_width: u32,
    pub content_height: u32,
    pub padded_width: u32,
    pub padded_height: u32,
    pub grid_height: u32,
    pub grid_width: u32,
    pub token_count: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct VisionInput<'a> {
    pub data: &'a [u8],
    pub token_offset: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct AudioInput<'a> {
    pub data: &'a [u8],
    pub token_offset: u32,
}

#[derive(Clone, Debug)]
struct OpenTuning {
    quality: bool,
    warm_weights: bool,
    ssd_streaming: bool,
    ssd_streaming_cold: bool,
    ssd_cache_auto: bool,
    ssd_streaming_cache_experts: u32,
    ssd_streaming_cache_bytes: u64,
    serving_budget: Option<ServingRequest>,
    power_percent: i32,
    mtp_draft_tokens: i32,
    mtp_margin: f32,
    steering_file: Option<String>,
    steering_attn: f32,
    steering_ffn: f32,
    vision_path: Option<String>,
    mem_floor_gb: Option<u64>,
    mem_budget_mb: Option<u64>,
}

impl Default for OpenTuning {
    fn default() -> Self {
        Self {
            quality: false,
            warm_weights: false,
            ssd_streaming: false,
            ssd_streaming_cold: false,
            ssd_cache_auto: false,
            ssd_streaming_cache_experts: 0,
            ssd_streaming_cache_bytes: 0,
            serving_budget: None,
            power_percent: 100,
            mtp_draft_tokens: 1,
            mtp_margin: 3.0,
            steering_file: None,
            steering_attn: 0.0,
            steering_ffn: 0.0,
            vision_path: None,
            mem_floor_gb: None,
            mem_budget_mb: None,
        }
    }
}

/// Validate common draft controls before metadata validation or GPU allocation.
/// Native L31_MTP_DRAFTS: each draft adds one 276 MiB KDA journal slot.
const LING31_MTP_DRAFTS: i32 = 3;
/// Ling-3.3's DSpark block proposes five tokens (DS4_L33_BLOCK).
const LING33_DSPARK_DRAFTS: i32 = 5;
/// Native G4_MTP_DRAFTS: the Gemma-4 drafter's four layers, up to six draft
/// steps (`G4_MTP_DRAFTS` in ds4_gemma4_plan.h; the checkpoint's
/// num_assistant_tokens is 6).
const GEMMA4_MTP_DRAFTS: i32 = 6;

/// DSpark's seven block rows each propose one token (anchor-first).
const MINIMAX_MTP_DRAFTS: i32 = 7;
// Inkling-2 DSpark: a block of eight rows, the anchor and seven proposals.
const INKLING2_MTP_DRAFTS: i32 = 7;
// GLM-5.4's reference drafts two tokens from one predictor block.
const GLM54_MTP_DRAFTS: i32 = 2;
/// Inkling-2's hidden width: one image row per placeholder.
const INKLING2_WIDTH: usize = 4608;
/// ds4_session_inkling2_sync_media: the live state kept fewer rows than
/// media_keep said, so a placeholder it prefills has no rows.
const INKLING2_NEEDS_ROWS: i32 = 2;

/// A media sync's images in prompt order: placeholder runs and pixel tags.
struct Inkling2Spans {
    starts: Vec<u32>,
    counts: Vec<u32>,
    tags: Vec<u64>,
}

/// `check_mtp_draft` for a known artifact: Hy4-flash's DFly2 has five slots
/// where Hy4.1-flash's DFly2.1 has seven, Ling-3.1 and 3.2 draft with their
/// MTP block where 3.3 has DSpark, and Agnes takes a DFlash2 file where
/// Qwen3.8 has an MTP layer.
pub fn check_draft(variant: Variant, family: ModelFamily, draft: i32) -> Result<()> {
    if variant == Variant::Hy4FlashMxq && draft > 5 {
        return Err(Error {
            code: 1,
            message: "Hy4 DFly2 provides five proposals per block".into(),
        });
    }
    if family == ModelFamily::Ling31Vq
        && variant != Variant::Ling33FlashVq
        && draft > LING31_MTP_DRAFTS
    {
        return Err(Error {
            code: 1,
            message: "Ling-3.1 and 3.2 accept at most three recursive draft tokens".into(),
        });
    }
    if variant == Variant::Agnes31ProVq && draft > agnes_vq::dflash2::DRAFTS {
        return Err(Error {
            code: 1,
            message: "Agnes DFlash2 drafts at most seven tokens per block".into(),
        });
    }
    check_mtp_draft(family, draft)
}

pub fn check_mtp_draft(family: ModelFamily, draft: i32) -> Result<()> {
    let message = if draft <= 0 {
        "MTP draft tokens must be positive"
    } else if family == ModelFamily::NemochonkVq && draft > 3 {
        "NemoChonk provides up to three recursive proposals"
    } else if family == ModelFamily::Glm54Vq && draft > GLM54_MTP_DRAFTS {
        "GLM-5.4 accepts at most two recursive draft tokens"
    } else if family == ModelFamily::Xing41Vq && draft > 1 {
        "Xing4.1 provides one embedded proposal"
    } else if family == ModelFamily::Hy4 && draft > 7 {
        "Hy4.1 DFly2.1 provides seven proposals per block"
    } else if family == ModelFamily::IQuestQ1 && draft > iquest::DRAFT_SLOTS as i32 {
        "IQuest-Q1 accepts at most seven recursive draft tokens"
    } else if matches!(family, ModelFamily::Glm53 | ModelFamily::Glm53Vq)
        && draft > glm_mtp::DRAFT_MAX
    {
        "GLM-5.3 accepts at most three recursive draft tokens"
    } else if family == ModelFamily::Ling31Vq && draft > LING33_DSPARK_DRAFTS {
        "Ling-3.3 DSpark proposes at most five tokens per block"
    } else if family == ModelFamily::Gemma4Vq && draft > GEMMA4_MTP_DRAFTS {
        "Gemma-4 accepts at most six recursive draft tokens"
    } else if family == ModelFamily::MinimaxVq && draft > MINIMAX_MTP_DRAFTS {
        "MiniMax DSpark drafts at most seven tokens per block"
    } else if family == ModelFamily::Ernie55Vq && draft > 7 {
        "ERNIE DSpark drafts at most seven tokens per block"
    } else if family == ModelFamily::Inkling2Vq && draft > INKLING2_MTP_DRAFTS {
        "Inkling-2 DSpark drafts at most seven tokens per block"
    } else {
        return Ok(());
    };
    Err(Error {
        code: 1,
        message: message.into(),
    })
}

fn inkling_open_check(
    backend: Backend,
    tuning: &OpenTuning,
    _mtp: Option<&str>,
    dspark: Option<&str>,
    distributed: Option<&DistributedConfig>,
) -> Result<()> {
    let message = if backend != Backend::Cuda || distributed.is_some() {
        "Inkling requires one full CUDA model"
    } else if tuning.steering_file.is_some()
        || tuning.steering_attn != 0.0
        || tuning.steering_ffn != 0.0
    {
        "Inkling does not support directional steering"
    } else if dspark.is_some() {
        "Inkling does not support DSpark sidecars"
    } else if tuning.vision_path.is_some() {
        "Inkling uses embedded image/audio weights"
    } else {
        return Ok(());
    };
    Err(Error {
        code: 1,
        message: message.into(),
    })
}

fn ling_open_check(
    backend: Backend,
    tuning: &OpenTuning,
    dspark: Option<&str>,
    distributed: Option<&DistributedConfig>,
) -> Result<()> {
    let message = if backend != Backend::Cuda || distributed.is_some() {
        "Ling requires one full CUDA model"
    } else if tuning.steering_file.is_some()
        || tuning.steering_attn != 0.0
        || tuning.steering_ffn != 0.0
    {
        "Ling does not support directional steering"
    } else if dspark.is_some() {
        "Ling does not support DSpark sidecars"
    } else {
        return Ok(());
    };
    Err(Error {
        code: 1,
        message: message.into(),
    })
}

fn naive_open_check(
    backend: Backend,
    tuning: &OpenTuning,
    mtp: Option<&str>,
    dspark: Option<&str>,
    distributed: Option<&DistributedConfig>,
) -> Result<()> {
    let message = if backend != Backend::Cuda || distributed.is_some() {
        "Naive requires one full CUDA model"
    } else if tuning.steering_file.is_some()
        || tuning.steering_attn != 0.0
        || tuning.steering_ffn != 0.0
    {
        "Naive does not support directional steering"
    } else if tuning.vision_path.is_some() {
        "Naive is text-only"
    } else if mtp.is_some() {
        "Naive has no embedded MTP; use its DSpark sidecar"
    } else if dspark.is_some() && tuning.mtp_draft_tokens > naive::DRAFT_PROPOSALS as i32 {
        "Naive DSpark accepts 1..6 draft tokens"
    } else {
        return Ok(());
    };
    Err(Error {
        code: 1,
        message: message.into(),
    })
}

fn open_tuning(options: &[ModelOpenOption]) -> Result<OpenTuning> {
    let mut tuning = OpenTuning::default();

    for option in options {
        match option {
            ModelOpenOption::Quality => tuning.quality = true,
            ModelOpenOption::WarmWeights => tuning.warm_weights = true,
            ModelOpenOption::SsdStreaming => tuning.ssd_streaming = true,
            ModelOpenOption::SsdStreamingCold => tuning.ssd_streaming_cold = true,
            ModelOpenOption::SsdCacheAuto => tuning.ssd_cache_auto = true,
            ModelOpenOption::ServingBudget(req) => tuning.serving_budget = Some(req.clone()),
            ModelOpenOption::MemFloorGb(gb) => tuning.mem_floor_gb = Some(*gb),
            ModelOpenOption::MemBudgetMb(mb) => tuning.mem_budget_mb = Some(*mb),
            ModelOpenOption::SsdCacheExperts(count) if *count > 0 => {
                tuning.ssd_streaming_cache_experts = *count;
            }
            ModelOpenOption::SsdCacheBytes(bytes) if *bytes > 0 => {
                tuning.ssd_streaming_cache_bytes = *bytes;
            }
            ModelOpenOption::SsdCacheExperts(_) | ModelOpenOption::SsdCacheBytes(_) => {
                return Err(Error {
                    code: 1,
                    message: "SSD expert cache must be positive".into(),
                });
            }
            ModelOpenOption::PowerPercent(percent) if (1..=100).contains(percent) => {
                tuning.power_percent = i32::from(*percent);
            }
            ModelOpenOption::PowerPercent(_) => {
                return Err(Error {
                    code: 1,
                    message: "power percent must be between 1 and 100".into(),
                });
            }
            ModelOpenOption::MtpDraftTokens(n) if *n > 0 => tuning.mtp_draft_tokens = *n,
            ModelOpenOption::MtpDraftTokens(_) => {
                return Err(Error {
                    code: 1,
                    message: "mtp draft tokens must be positive".into(),
                });
            }
            ModelOpenOption::MtpMargin(margin) if (0.0..=1000.0).contains(margin) => {
                tuning.mtp_margin = *margin;
            }
            ModelOpenOption::MtpMargin(_) => {
                return Err(Error {
                    code: 1,
                    message: "mtp margin must be between 0 and 1000".into(),
                });
            }
            ModelOpenOption::SteeringFile(path) if !path.is_empty() => {
                tuning.steering_file = Some(path.clone());
            }
            ModelOpenOption::SteeringFile(_) => {
                return Err(Error {
                    code: 1,
                    message: "directional steering needs --dir-steering-file".into(),
                });
            }
            ModelOpenOption::SteeringAttn(scale) if (-100.0..=100.0).contains(scale) => {
                tuning.steering_attn = *scale;
            }
            ModelOpenOption::SteeringAttn(_) => {
                return Err(Error {
                    code: 1,
                    message: "dir-steering-attn must be between -100 and 100".into(),
                });
            }
            ModelOpenOption::SteeringFfn(scale) if (-100.0..=100.0).contains(scale) => {
                tuning.steering_ffn = *scale;
            }
            ModelOpenOption::SteeringFfn(_) => {
                return Err(Error {
                    code: 1,
                    message: "dir-steering-ffn must be between -100 and 100".into(),
                });
            }
            ModelOpenOption::Vision(path) if !path.is_empty() => {
                tuning.vision_path = Some(path.clone());
            }
            ModelOpenOption::Vision(_) => {
                return Err(Error {
                    code: 1,
                    message: "vision path must not be empty".into(),
                });
            }
        }
    }

    if (tuning.steering_attn != 0.0 || tuning.steering_ffn != 0.0) && tuning.steering_file.is_none()
    {
        return Err(Error {
            code: 1,
            message: "directional steering needs --dir-steering-file".into(),
        });
    }

    if !tuning.ssd_streaming
        && (tuning.ssd_streaming_cold
            || tuning.ssd_cache_auto
            || tuning.ssd_streaming_cache_experts != 0
            || tuning.ssd_streaming_cache_bytes != 0)
    {
        return Err(Error {
            code: 1,
            message: "SSD cache and cold options require --ssd-streaming".into(),
        });
    }
    if tuning.ssd_streaming_cache_experts != 0 && tuning.ssd_streaming_cache_bytes != 0 {
        return Err(Error {
            code: 1,
            message: "SSD expert count and byte budgets are mutually exclusive".into(),
        });
    }
    if tuning.ssd_cache_auto
        && (tuning.ssd_streaming_cache_experts != 0 || tuning.ssd_streaming_cache_bytes != 0)
    {
        return Err(Error {
            code: 1,
            message: "SSD auto and fixed budgets are mutually exclusive".into(),
        });
    }
    Ok(tuning)
}

impl Backend {
    fn to_c(self) -> i32 {
        match self {
            Backend::Cuda => DS4_BRIDGE_BACKEND_CUDA,
            Backend::Metal => DS4_BRIDGE_BACKEND_METAL,
            Backend::Cpu => DS4_BRIDGE_BACKEND_CPU,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistributedRole {
    None,
    Coordinator,
    Worker,
}

impl DistributedRole {
    fn to_c(self) -> i32 {
        match self {
            Self::None => DS4_BRIDGE_DISTRIBUTED_NONE,
            Self::Coordinator => DS4_BRIDGE_DISTRIBUTED_COORDINATOR,
            Self::Worker => DS4_BRIDGE_DISTRIBUTED_WORKER,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistributedConfig {
    pub role: DistributedRole,
    pub layer_start: u32,
    pub layer_end: u32,
    pub has_output: bool,
    pub listen_host: Option<String>,
    pub listen_port: i32,
    pub coordinator_host: Option<String>,
    pub coordinator_port: i32,
    pub prefill_chunk: u32,
    pub prefill_window: u32,
    pub activation_bits: u32,
    pub debug: bool,
}

#[derive(Debug)]
pub struct Error {
    pub code: i32,
    pub message: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() {
            write!(f, "ds4 bridge error {}", self.code)
        } else {
            write!(f, "ds4 bridge error {}: {}", self.code, self.message)
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub struct TokenBuffer {
    tokens: Vec<i32>,
}

impl TokenBuffer {
    pub fn new() -> Self {
        Self { tokens: Vec::new() }
    }

    pub fn from_tokens(tokens: Vec<i32>) -> Self {
        Self { tokens }
    }

    pub fn as_slice(&self) -> &[i32] {
        &self.tokens
    }

    pub fn push(&mut self, token: i32) {
        self.tokens.push(token);
    }

    pub fn truncate(&mut self, len: usize) {
        self.tokens.truncate(len);
    }

    pub fn insert(&mut self, mut index: usize, tokens: &[i32]) {
        if tokens.is_empty() {
            return;
        }
        if index > self.tokens.len() {
            index = self.tokens.len();
        }
        self.tokens.splice(index..index, tokens.iter().copied());
    }

    pub fn remove(&mut self, index: usize, n: usize) {
        if n == 0 || index >= self.tokens.len() {
            return;
        }
        let end = (index + n).min(self.tokens.len());
        self.tokens.drain(index..end);
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

impl Default for TokenBuffer {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvalResult {
    pub pos: i32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenScore {
    pub id: i32,
    pub logit: f32,
    pub logprob: f32,
}

/// Host copy of `ds4_session_graph_fit_quote`. Margin, not a refuse floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphFitQuote {
    pub fits: bool,
    pub fail_open: bool,
    pub need_bytes: u64,
    pub headroom_bytes: u64,
    pub avail_bytes: u64,
    pub deficit_bytes: u64,
}

impl GraphFitQuote {
    pub fn from_bridge(raw: ds4_bridge_graph_fit_quote) -> Self {
        Self {
            fits: raw.fits != 0,
            fail_open: raw.fail_open != 0,
            need_bytes: raw.need_bytes,
            headroom_bytes: raw.headroom_bytes,
            avail_bytes: raw.avail_bytes,
            deficit_bytes: raw.deficit_bytes,
        }
    }
}

pub struct Model {
    raw: NonNull<ds4_bridge_model>,
    family: ModelFamily,
    backend: Backend,
    inventory: TensorInventory,
    bind_plan: BindPlan,
    mtp: Option<SiblingAttach>,
    dspark: Option<SiblingAttach>,
    block_drafter: Option<CString>,
    vocab: Vocab,
    chat_template: Option<chat_template::Template>,
    vision_ready: bool,
    mtp_draft_tokens: i32,
    runtime_budget: Option<ServingRequest>,
    /// `deepseek4.context_length` for a V4.1 artifact (the engine's only
    /// context source, `core_validate_v41.c:51-53`); None for every other
    /// family.  The server boots its ctx from here.
    v41_ctx: Option<u32>,
    _distributed: Option<FfiDistributed>,
    _hy4_engram: Option<Box<hy4::Engram>>,
    /// Released after the native engine is freed (fields drop after `drop`).
    _instance_lock: std::fs::File,
    _not_send: PhantomData<*const ()>,
}

struct FfiDistributed {
    _listen_host: Option<CString>,
    _coordinator_host: Option<CString>,
    raw: ds4_bridge_distributed_options,
}

fn pack_distributed(config: &DistributedConfig) -> Result<FfiDistributed> {
    let listen_host = config
        .listen_host
        .as_deref()
        .map(CString::new)
        .transpose()
        .map_err(|_| Error {
            code: 1,
            message: "distributed listen host contains NUL".into(),
        })?;
    let coordinator_host = config
        .coordinator_host
        .as_deref()
        .map(CString::new)
        .transpose()
        .map_err(|_| Error {
            code: 1,
            message: "distributed coordinator host contains NUL".into(),
        })?;
    let raw = ds4_bridge_distributed_options {
        role: config.role.to_c(),
        layer_start: config.layer_start,
        layer_end: config.layer_end,
        has_output: i32::from(config.has_output),
        listen_host: listen_host.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        listen_port: config.listen_port,
        coordinator_host: coordinator_host
            .as_ref()
            .map_or(ptr::null(), |s| s.as_ptr()),
        coordinator_port: config.coordinator_port,
        prefill_chunk: config.prefill_chunk,
        prefill_window: config.prefill_window,
        activation_bits: config.activation_bits,
        debug: i32::from(config.debug),
    };
    Ok(FfiDistributed {
        _listen_host: listen_host,
        _coordinator_host: coordinator_host,
        raw,
    })
}

struct FfiBindMap {
    _names: Vec<CString>,
    looks: Vec<ds4_host_bind_look>,
    raw: ds4_host_bind_map,
}

fn pack_host_bind_map(plan: &BindPlan) -> Result<FfiBindMap> {
    let mut names = Vec::with_capacity(plan.slots.len());
    for s in &plan.slots {
        names.push(CString::new(s.name.as_str()).map_err(|_| Error {
            code: 1,
            message: "bind slot name contains NUL".into(),
        })?);
    }
    let looks: Vec<ds4_host_bind_look> = plan
        .slots
        .iter()
        .enumerate()
        .map(|(i, s)| ds4_host_bind_look {
            name: names[i].as_ptr(),
            required: u32::from(s.need.required()),
            found: u32::from(s.tensor.is_some()),
            index: s.index.unwrap_or(u32::MAX),
        })
        .collect();
    let raw = ds4_host_bind_map {
        n: looks.len() as u32,
        v: looks.as_ptr(),
    };
    Ok(FfiBindMap {
        _names: names,
        looks,
        raw,
    })
}

impl FfiBindMap {
    fn as_c(&mut self) -> *const ds4_host_bind_map {
        self.raw.v = self.looks.as_ptr();
        &self.raw
    }
}

struct FfiBindPlan {
    _names: Vec<CString>,
    _paths: Vec<CString>,
    slots: Vec<ds4_bridge_bind_slot>,
    shards: Vec<ds4_bridge_shard>,
    plan: ds4_bridge_bind_plan,
}

fn pack_bind_plan(plan: &BindPlan, inventory: &TensorInventory) -> Result<FfiBindPlan> {
    let mut names = Vec::with_capacity(plan.slots.len());
    for s in &plan.slots {
        names.push(CString::new(s.name.as_str()).map_err(|_| Error {
            code: 1,
            message: "bind slot name contains NUL".into(),
        })?);
    }
    let mut paths = Vec::with_capacity(inventory.shards.len());
    for sh in &inventory.shards {
        paths.push(
            CString::new(sh.path.to_string_lossy().into_owned()).map_err(|_| Error {
                code: 1,
                message: "shard path contains NUL".into(),
            })?,
        );
    }
    let slots: Vec<ds4_bridge_bind_slot> = plan
        .slots
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let t = s.tensor.as_ref();
            let mut dim = [0u64; DS4_BRIDGE_MAX_DIMS];
            if let Some(t) = t {
                dim.copy_from_slice(&t.dim);
            }
            ds4_bridge_bind_slot {
                name: names[i].as_ptr(),
                required: u32::from(s.need.required()),
                ndim: t.map(|t| t.ndim).unwrap_or(0),
                dim,
                r#type: t.map(|t| t.typ).unwrap_or(0),
                rel_offset: t.map(|t| t.rel_offset).unwrap_or(0),
                abs_offset: t.map(|t| t.abs_offset).unwrap_or(0),
                bytes: t.map(|t| t.bytes).unwrap_or(0),
                shard: t.map(|t| t.shard).unwrap_or(0),
                found: u32::from(t.is_some()),
            }
        })
        .collect();
    let shards: Vec<ds4_bridge_shard> = inventory
        .shards
        .iter()
        .enumerate()
        .map(|(i, sh)| ds4_bridge_shard {
            path: paths[i].as_ptr(),
            size: sh.size,
            base: sh.base,
        })
        .collect();
    let c_plan = ds4_bridge_bind_plan {
        n_slots: slots.len() as u32,
        slots: slots.as_ptr(),
        n_shards: shards.len() as u32,
        shards: shards.as_ptr(),
        data_pos: inventory.data_pos,
        alignment: inventory.alignment,
        page: inventory.page,
    };
    Ok(FfiBindPlan {
        _names: names,
        _paths: paths,
        slots,
        shards,
        plan: c_plan,
    })
}

struct FfiTensorDir {
    _names: Vec<CString>,
    _paths: Vec<CString>,
    shards: Vec<ds4_sys::ds4_host_shard>,
    rows: Vec<ds4_host_tensor>,
    dir: ds4_host_tensor_dir,
}

enum ShardMapping {
    Legacy,
    Named,
}

/// The vision tower whose input `vit_image` packs for this family.
fn vit_tower(family: ModelFamily) -> Option<vit_image::Tower> {
    match family {
        ModelFamily::Qwen4Exp => Some(vit_image::Tower::Qwen),
        ModelFamily::Ling3Vl => Some(vit_image::Tower::Ling),
        ModelFamily::Glm53 | ModelFamily::Glm53Vq | ModelFamily::Glm54Vq => {
            Some(vit_image::Tower::Glm)
        }
        _ => None,
    }
}

/// A single-file sidecar's tensor directory, for native to map it from.
fn sidecar_dir(path: Option<&str>) -> Result<Option<FfiTensorDir>> {
    let Some(path) = path else {
        return Ok(None);
    };
    let inventory = TensorInventory::open(Path::new(path)).map_err(|e| Error {
        code: 1,
        message: format!("sidecar {path}: {}", e.token()),
    })?;
    pack_tensor_dir(&inventory, ShardMapping::Legacy).map(Some)
}

fn pack_tensor_dir(inventory: &TensorInventory, mapping: ShardMapping) -> Result<FfiTensorDir> {
    let mut names = Vec::with_capacity(inventory.tensors.len());
    for t in &inventory.tensors {
        names.push(CString::new(t.name.as_str()).map_err(|_| Error {
            code: 1,
            message: "tensor name contains NUL".into(),
        })?);
    }
    let rows: Vec<ds4_host_tensor> = inventory
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mut dim = [0u64; DS4_BRIDGE_MAX_DIMS];
            dim.copy_from_slice(&t.dim);
            ds4_host_tensor {
                name: names[i].as_ptr(),
                ndim: t.ndim,
                dim,
                r#type: t.typ,
                rel_offset: t.rel_offset,
                abs_offset: t.abs_offset,
                bytes: t.bytes,
            }
        })
        .collect();
    let paths = match mapping {
        ShardMapping::Legacy => Vec::new(),
        ShardMapping::Named => inventory
            .shards
            .iter()
            .map(|sh| {
                CString::new(sh.path.as_os_str().as_encoded_bytes()).map_err(|_| Error {
                    code: 1,
                    message: "shard path contains NUL".into(),
                })
            })
            .collect::<Result<Vec<_>>>()?,
    };
    let shards: Vec<_> = paths
        .iter()
        .zip(&inventory.shards)
        .map(|(path, sh)| ds4_sys::ds4_host_shard {
            path: path.as_ptr(),
            size: sh.size,
            base: sh.base,
        })
        .collect();
    let dir = ds4_host_tensor_dir {
        n: rows.len() as u32,
        v: rows.as_ptr(),
        data_pos: inventory.data_pos,
        alignment: inventory.alignment,
        n_shards: shards.len() as u32,
        shards: if shards.is_empty() {
            ptr::null()
        } else {
            shards.as_ptr()
        },
    };
    Ok(FfiTensorDir {
        _names: names,
        _paths: paths,
        shards,
        rows,
        dir,
    })
}

impl FfiTensorDir {
    fn as_c(&mut self) -> *const ds4_host_tensor_dir {
        self.dir.v = self.rows.as_ptr();
        if !self.shards.is_empty() {
            self.dir.shards = self.shards.as_ptr();
        }
        &self.dir
    }
}

struct FfiVocab {
    tokens: Vec<ds4_host_str>,
    merges: Vec<ds4_host_str>,
    user_defined: Vec<i32>,
    raw: ds4_host_vocab,
}

fn bools_to_u8(src: &[bool; 256]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for (i, b) in src.iter().enumerate() {
        out[i] = u8::from(*b);
    }
    out
}

/// `Vocab::is_stop` over the whole vocabulary: native ends static rows and
/// excludes EOT under an EOS policy with the host's set.
fn host_stops(v: &Vocab) -> Result<(u32, [i32; DS4_HOST_MAX_STOPS])> {
    let mut stops = [-1; DS4_HOST_MAX_STOPS];
    let mut n = 0usize;
    for token in (0..v.n_vocab()).filter(|&token| v.is_stop(token)) {
        let slot = stops.get_mut(n).ok_or_else(|| Error {
            code: 1,
            message: format!("more than {DS4_HOST_MAX_STOPS} stop tokens"),
        })?;
        *slot = token;
        n += 1;
    }
    Ok((n as u32, stops))
}

fn pack_host_vocab(v: &Vocab) -> Result<FfiVocab> {
    let tokens: Vec<ds4_host_str> = v
        .tokens()
        .iter()
        .map(|t| ds4_host_str {
            ptr: t.as_ptr() as *const c_char,
            len: t.len() as u64,
        })
        .collect();
    let merges: Vec<ds4_host_str> = v
        .merges()
        .iter()
        .map(|t| ds4_host_str {
            ptr: t.as_ptr() as *const c_char,
            len: t.len() as u64,
        })
        .collect();
    let user_defined = v.user_defined_ids();
    let (n_stop, stop) = host_stops(v)?;
    let raw = ds4_host_vocab {
        n_vocab: tokens.len() as u32,
        tokens: tokens.as_ptr(),
        n_merges: merges.len() as u32,
        merges: merges.as_ptr(),
        n_user_defined: user_defined.len() as u32,
        user_defined: user_defined.as_ptr(),
        user_defined_max_len: v.user_defined_max_len(),
        user_defined_first: bools_to_u8(v.user_defined_first()),
        motif3_added_first: bools_to_u8(v.motif3_added_first()),
        bos_id: v.bos_id,
        eos_id: v.eos_id,
        system_id: v.system_id,
        eot_id: v.eot_id,
        im_start_id: v.im_start_id,
        im_content_id: v.im_content_id,
        im_end_id: v.im_end_id,
        user_id: v.user_id,
        assistant_id: v.assistant_id,
        start_of_turn_id: v.start_of_turn_id,
        end_of_turn_id: v.end_of_turn_id,
        tool_id: v.tool_id,
        reference_id: v.reference_id,
        plan_start_id: v.plan_start_id,
        plan_end_id: v.plan_end_id,
        observation_id: v.observation_id,
        sop_id: v.sop_id,
        think_start_id: v.think_start_id,
        think_end_id: v.think_end_id,
        tool_call_start_id: v.tool_call_start_id,
        tool_call_end_id: v.tool_call_end_id,
        tool_response_start_id: v.tool_response_start_id,
        tool_response_end_id: v.tool_response_end_id,
        arg_key_start_id: v.arg_key_start_id,
        arg_key_end_id: v.arg_key_end_id,
        arg_value_start_id: v.arg_value_start_id,
        latent_start_id: v.latent_start_id,
        latent_pad_id: v.latent_pad_id,
        latent_end_id: v.latent_end_id,
        tool_schema_start_id: v.tool_schema_start_id,
        tool_schema_end_id: v.tool_schema_end_id,
        dsml_id: v.dsml_id,
        image_id: v.image_id,
        dots3_endofsystem_id: v.dots3_endofsystem_id,
        dots3_endofuser_id: v.dots3_endofuser_id,
        dots3_endoftext_id: v.dots3_endoftext_id,
        n_stop,
        stop,
    };
    Ok(FfiVocab {
        tokens,
        merges,
        user_defined,
        raw,
    })
}

impl FfiVocab {
    fn as_c(&mut self) -> *const ds4_host_vocab {
        self.raw.tokens = self.tokens.as_ptr();
        self.raw.merges = self.merges.as_ptr();
        self.raw.user_defined = self.user_defined.as_ptr();
        &self.raw
    }
}

impl FfiBindPlan {
    fn as_c(&mut self) -> *const ds4_bridge_bind_plan {
        self.plan.slots = self.slots.as_ptr();
        self.plan.shards = self.shards.as_ptr();
        &self.plan
    }
}

pub struct Session<'m> {
    raw: NonNull<ds4_bridge_session>,
    host: SessionLedger,
    shape: Shape,
    _model: PhantomData<&'m Model>,
    _not_send: PhantomData<*const ()>,
}

type SpecVerifyFn =
    unsafe extern "C" fn(*mut std::ffi::c_void, *const f32, usize, u32, *const i32, u32, *mut i32);

/// One trial's sampler, stream and draws, lent to native for the trial.
struct SpecTrial<'r> {
    sampler: Sampler,
    rng: &'r mut u64,
    target: Vec<i32>,
    drawn: usize,
}

/// A trial's sample-and-match over its verify rows ([`sample::match_rows`]).
unsafe extern "C" fn spec_verify(
    ud: *mut std::ffi::c_void,
    rows: *const f32,
    stride: usize,
    vocab: u32,
    tokens: *const i32,
    n: u32,
    target: *mut i32,
) {
    // SAFETY: eval_speculative lends its SpecTrial as `ud` for the trial;
    // native passes n tokens and targets and n live rows `stride` apart.
    let (trial, tokens, target) = unsafe {
        (
            &mut *ud.cast::<SpecTrial>(),
            std::slice::from_raw_parts(tokens, n as usize),
            std::slice::from_raw_parts_mut(target, n as usize),
        )
    };
    let row =
        |i: usize| unsafe { std::slice::from_raw_parts(rows.add(i * stride), vocab as usize) };
    trial.drawn = sample::match_rows(row, tokens, &trial.sampler, trial.rng, target);
    trial.target = target.to_vec();
}

pub struct SessionSnapshot {
    raw: NonNull<ds4_bridge_snapshot>,
    host: Option<SessionLedger>,
    _not_send: PhantomData<*const ()>,
}

impl SessionSnapshot {
    pub fn new() -> Result<Self> {
        let mut raw = ptr::null_mut();
        let mut err = [0u8; 256];
        let rc = unsafe {
            ds4_bridge_snapshot_create(&mut raw, err.as_mut_ptr() as *mut c_char, err.len())
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        let raw = NonNull::new(raw).ok_or_else(|| Error {
            code: 1,
            message: "ds4_bridge_snapshot_create returned NULL".into(),
        })?;
        Ok(Self {
            raw,
            host: None,
            _not_send: PhantomData,
        })
    }

    pub fn len(&self) -> u64 {
        if self.host.is_none() {
            0
        } else {
            unsafe { ds4_bridge_snapshot_len(self.raw.as_ptr()) }
        }
    }
}

impl Drop for SessionSnapshot {
    fn drop(&mut self) {
        unsafe { ds4_bridge_snapshot_free(self.raw.as_ptr()) }
    }
}

fn c_err(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn fail(code: i32, buf: &[u8]) -> Error {
    Error {
        code,
        message: c_err(buf),
    }
}

fn cstring_path(path: &str) -> Result<CString> {
    CString::new(path).map_err(|_| Error {
        code: 1,
        message: "model path contains NUL".into(),
    })
}

fn cstring_payload_path(path: &Path) -> Result<CString> {
    #[cfg(unix)]
    let bytes = path.as_os_str().as_bytes();
    #[cfg(not(unix))]
    let bytes = path
        .to_str()
        .ok_or_else(|| Error {
            code: 1,
            message: "payload path is not UTF-8".into(),
        })?
        .as_bytes();
    CString::new(bytes).map_err(|_| Error {
        code: 1,
        message: "payload path contains NUL".into(),
    })
}

/// Saves from `offset` on, behind a record's head, and reads the tokens back.
fn save_payload_checked(
    raw: NonNull<ds4_bridge_session>,
    path: &Path,
    offset: u64,
    expected: &[i32],
    family: ModelFamily,
    ctx: i32,
) -> Result<()> {
    let c_path = cstring_payload_path(path)?;
    let mut err = [0u8; 512];
    let rc = unsafe {
        ds4_bridge_session_save_payload(
            raw.as_ptr(),
            c_path.as_ptr(),
            offset,
            err.as_mut_ptr() as *mut c_char,
            err.len(),
        )
    };
    if rc != 0 {
        return Err(fail(rc, &err));
    }
    let mut file = std::fs::File::open(path).map_err(|e| Error {
        code: 1,
        message: format!("failed to reopen session payload: {e}"),
    })?;
    let payload_bytes = file
        .metadata()
        .map_err(|e| Error {
            code: 1,
            message: format!("failed to measure session payload: {e}"),
        })?
        .len()
        .saturating_sub(offset);
    let prefix = crate::payload::read_prefix_range(&mut file, offset, payload_bytes, family, ctx)
        .map_err(|e| Error {
        code: 1,
        message: e.to_string(),
    })?;
    let expected: Vec<u32> = expected.iter().map(|&token| token as u32).collect();
    if prefix.tokens != expected {
        return Err(Error {
            code: 1,
            message: "host/native token mismatch".into(),
        });
    }
    Ok(())
}

/// Packed sibling bind map for the bridge open call only. Host lifecycle
/// lives in [`SiblingAttach`]; this must outlive the FFI open.
struct FfiSupport {
    path: CString,
    map: FfiBindMap,
}

fn pack_sibling_ffi(attach: &SiblingAttach) -> Result<FfiSupport> {
    Ok(FfiSupport {
        path: cstring_path(attach.path())?,
        map: pack_host_bind_map(attach.bind_plan())?,
    })
}

// Phase 8.6 model-bridge inventory (todo 45). No CUDA/mmap move this slice.
// KEEP native (mmap GGUF + CUDA/VMM alloc + engine teardown):
//   ds4_bridge_model_open / open_distributed (open_impl)
//   ds4_bridge_model_free (Drop: session before model, siblings before base)
//   ds4_bridge_model_boot_prewarm (device graph/weight warm)
// MOVED (host catalog, no FFI):
//   model_id / routed_quant_bits
//   distributed worker -> ds4_dist::assemble_worker
/// The bind plan for an artifact, resolved and validated: every family goes
/// from the shape alone except V4.1, whose source-layer conditionals, engram
/// layers and tower expert form come from the `deepseek4.*` metadata wire
/// (`V41Wire::load`, `bind_names_v41`, `expected_layouts_v41`). The wire is
/// returned so `Model::open` can fill the native host-shape ABI from the
/// same load (the compress table is metadata truth for V4.1, not the V4
/// formula `host_compress_ratios` derives).
fn open_bind_plan(
    g: &GgufFile,
    shape: Shape,
    inventory: &TensorInventory,
) -> Result<(BindPlan, Option<V41Wire>)> {
    let wire = if shape.variant == Variant::DeepSeek41Flash {
        Some(V41Wire::load(g, &shape).map_err(|e| Error {
            code: 1,
            message: format!("v41 wire failed: {}", e.token()),
        })?)
    } else {
        None
    };
    let plan = match &wire {
        Some(w) => BindPlan::resolve_v41(shape, w, inventory),
        None => BindPlan::resolve(shape, inventory),
    };
    // Residual stages are optional layout entries; every present tensor binds.
    if shape.family == ModelFamily::Glm53Vq
        && plan.slots.iter().filter(|s| s.index.is_some()).count() != inventory.tensors.len()
    {
        return Err(Error {
            code: 1,
            message: "GLM VQ tensor set mismatch".into(),
        });
    }
    if let Some(name) = plan.missing_required().first() {
        return Err(Error {
            code: 1,
            message: format!("required tensor is missing: {name}"),
        });
    }
    let layout = match &wire {
        Some(w) => validate_layouts_v41(&plan, w, inventory),
        None => validate_layouts(&plan),
    };
    layout.map_err(|e| Error {
        code: 1,
        message: format!("layout failed: {}", e.token()),
    })?;
    Ok((plan, wire))
}

fn open_input_assets(path: &Path, shape: &Shape) -> Result<(GgufFile, Vocab)> {
    let (g, vocab) = if shape.family == ModelFamily::Glm53Vq {
        let g = glm_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: format!("metadata failed: {}", e.token()),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::Ling31Vq {
        let g = ling31_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: format!("metadata failed: {}", e.token()),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::BeamVq {
        let g = beam_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: format!("metadata failed: {}", e.token()),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::MinimaxVq {
        let g = minimax_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: format!("metadata failed: {}", e.token()),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::Hy4 {
        let g = hy4::metadata(path).map_err(|e| Error {
            code: 1,
            message: e.token(),
        })?;
        let vocab = Vocab::load(&g, shape.family);
        (g, vocab)
    } else if shape.family == ModelFamily::Xing41Vq {
        let g = xing41_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: e.token(),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::NemochonkVq {
        let g = nemochonk_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: e.token(),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::Glm54Vq {
        let g = glm54_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: e.token(),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::Ernie55Vq {
        let g = ernie55_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: e.token(),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::Inkling2Vq {
        let g = inkling2_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: format!("metadata failed: {}", e.token()),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::Axk2Vq {
        let g = axk2_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: format!("metadata failed: {}", e.token()),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::K2hVq {
        let g = k2h_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: format!("metadata failed: {}", e.token()),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.family == ModelFamily::Gemma4Vq {
        let g = gemma4_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: format!("metadata failed: {}", e.token()),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else if shape.variant == Variant::Mimo26FlashVq {
        let g = mimo2_vq::metadata(path).map_err(|e| Error {
            code: 1,
            message: format!("metadata failed: {}", e.token()),
        })?;
        (g, Vocab::load_path(path, shape.family))
    } else {
        let g = GgufFile::open(path).map_err(|e| Error {
            code: 1,
            message: format!("validate failed: {}", e.token()),
        })?;
        validate_file(&g, shape).map_err(|e| Error {
            code: 1,
            message: format!("validate failed: {}", e.token()),
        })?;
        let vocab = Vocab::load(&g, shape.family);
        (g, vocab)
    };
    Ok((
        g,
        vocab.map_err(|e| Error {
            code: 1,
            message: format!("vocab failed: {e}"),
        })?,
    ))
}

/// Parts an artifact probe validates. Ling-3.1's open maps its optional MTP
/// parts only when it drafts with them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeParts {
    Trunk,
    WithMtp,
}

/// Everything `Model::open` checks before it touches the device: identify,
/// family validation, vocab, chat template, tensor inventory, required
/// tensors and layouts. `--check-config` runs it so an artifact that cannot
/// load is refused before listen. Keep it in step with the open's prelude.
pub fn probe_model_artifact(path: &str, parts: ProbeParts) -> Result<()> {
    let identified = identify_gguf(std::path::Path::new(path)).map_err(|e| Error {
        code: 1,
        message: format!("identify failed: {}", e.token()),
    })?;
    let (g, _) = open_input_assets(Path::new(path), &identified.shape)?;
    chat_template::Template::load(std::path::Path::new(path), &g)?;
    let inventory = if identified.shape.family == ModelFamily::Ling31Vq {
        let feature = match parts {
            ProbeParts::Trunk => Ling31Feature::Trunk,
            ProbeParts::WithMtp => Ling31Feature::Mtp,
        };
        TensorInventory::open_ling31(Path::new(path), feature)
    } else if identified.shape.family == ModelFamily::MinimaxVq {
        let feature = match parts {
            ProbeParts::Trunk => MinimaxFeature::Trunk,
            ProbeParts::WithMtp => MinimaxFeature::Draft,
        };
        TensorInventory::open_minimax(Path::new(path), feature)
    } else if identified.shape.family == ModelFamily::Xing41Vq {
        xing41_vq::inventory(Path::new(path), matches!(parts, ProbeParts::WithMtp))
    } else if identified.shape.family == ModelFamily::NemochonkVq {
        nemochonk_vq::inventory(Path::new(path), matches!(parts, ProbeParts::WithMtp))
    } else if identified.shape.family == ModelFamily::Glm54Vq {
        glm54_vq::inventory(Path::new(path), matches!(parts, ProbeParts::WithMtp))
    } else if identified.shape.family == ModelFamily::Ernie55Vq {
        ernie55_vq::inventory(Path::new(path), matches!(parts, ProbeParts::WithMtp))
    } else if identified.shape.family == ModelFamily::Inkling2Vq {
        let feature = match parts {
            ProbeParts::Trunk => Inkling2Feature::Trunk,
            ProbeParts::WithMtp => Inkling2Feature::Draft,
        };
        TensorInventory::open_inkling2(Path::new(path), feature)
    } else if identified.shape.variant == Variant::Mimo26FlashVq {
        let feature = match parts {
            ProbeParts::Trunk => Mimo2VqFeature::Trunk,
            ProbeParts::WithMtp => Mimo2VqFeature::Mtp,
        };
        TensorInventory::open_mimo2_vq(Path::new(path), feature)
    } else if identified.shape.family == ModelFamily::Gemma4Vq {
        let feature = match parts {
            ProbeParts::Trunk => Gemma4VqFeature::Trunk,
            ProbeParts::WithMtp => Gemma4VqFeature::Mtp,
        };
        TensorInventory::open_gemma4_vq(Path::new(path), feature)
    } else {
        TensorInventory::open(std::path::Path::new(path))
    }
    .map_err(|e| Error {
        code: 1,
        message: format!("tensor inventory failed: {}", e.token()),
    })?;
    validate_qwen_inventory(&g, &inventory).map_err(|e| Error {
        code: 1,
        message: format!("validate failed: {}", e.token()),
    })?;
    if identified.shape.family == ModelFamily::NaiveN05 {
        naive::validate_inventory(&inventory).map_err(|e| Error {
            code: 1,
            message: e.to_string(),
        })?;
    }
    if identified.shape.variant == Variant::Mimo26Flash {
        Mimo2Plan::validate_inventory(&inventory).map_err(|e| Error {
            code: 1,
            message: e.to_string(),
        })?;
    }
    if identified.shape.family == ModelFamily::Step37 {
        Step37Plan::validate_inventory(&inventory).map_err(|e| Error {
            code: 1,
            message: e.to_string(),
        })?;
    }
    if identified.shape.family == ModelFamily::Ling3Vl {
        Ling3VlPlan::validate_inventory(&inventory).map_err(|e| Error {
            code: 1,
            message: e.to_string(),
        })?;
    }
    open_bind_plan(&g, identified.shape, &inventory).map(|_| ())?;
    Ok(())
}

fn glm_runtime_req(req: &ServingRequest, ctx: i32, banks: MaxSeqs) -> ServingRequest {
    let mut req = req.clone();
    req.ctx = ctx;
    req.max_seqs = banks;
    // Serial media uses snapshots; partial reuse remains the text banks'
    // policy. Validate this allocation without changing the serving request.
    if banks == MaxSeqs::Off && req.prefix_reuse == PrefixReuse::Partial {
        req.prefix_reuse = PrefixReuse::Exact;
    }
    req
}

fn apply_glm_fit(req: &ServingRequest, shape: Shape, plan: &ResolvedPlan) {
    let serial = glm_runtime_req(req, req.ctx, MaxSeqs::Off);
    let rows = plan.effective.native_chunk.unwrap_or(0);
    // Native prices this eligible window before bank allocation, then disables
    // it for multiple banks. Keep the policy available for a one-bank retry.
    let window = ssd_quote::prefill_window(
        &serial,
        plan.effective.ssd_streaming_cache_experts,
        rows,
        shape.n_expert,
    );
    ssd_quote::apply_window(window);
}

impl Model {
    pub fn open(
        path: &str,
        backend: Backend,
        n_threads: i32,
        defer_boot_prewarm: bool,
    ) -> Result<Self> {
        Self::open_configured(path, backend, n_threads, defer_boot_prewarm, None, &[])
    }

    pub fn open_configured(
        path: &str,
        backend: Backend,
        n_threads: i32,
        defer_boot_prewarm: bool,
        distributed: Option<&DistributedConfig>,
        options: &[ModelOpenOption],
    ) -> Result<Self> {
        Self::open_impl(
            path,
            backend,
            n_threads,
            defer_boot_prewarm,
            None,
            None,
            distributed,
            options,
        )
    }

    /// `mtp_path` attaches a DeepSeek, Inkling or Step sibling; `dspark_path` is
    /// DeepSeek-only. The host resolves each sibling's bind catalog and expected
    /// layouts, then native skips that sibling's name walk and layout check.
    pub fn open_with_support(
        path: &str,
        backend: Backend,
        n_threads: i32,
        defer_boot_prewarm: bool,
        mtp_path: Option<&str>,
        dspark_path: Option<&str>,
    ) -> Result<Self> {
        Self::open_with_support_options(
            path,
            backend,
            n_threads,
            defer_boot_prewarm,
            mtp_path,
            dspark_path,
            &[],
        )
    }

    pub fn open_with_support_options(
        path: &str,
        backend: Backend,
        n_threads: i32,
        defer_boot_prewarm: bool,
        mtp_path: Option<&str>,
        dspark_path: Option<&str>,
        options: &[ModelOpenOption],
    ) -> Result<Self> {
        Self::open_impl(
            path,
            backend,
            n_threads,
            defer_boot_prewarm,
            mtp_path,
            dspark_path,
            None,
            options,
        )
    }

    pub fn open_distributed(
        path: &str,
        backend: Backend,
        n_threads: i32,
        defer_boot_prewarm: bool,
        mtp_path: Option<&str>,
        dspark_path: Option<&str>,
        distributed: &DistributedConfig,
    ) -> Result<Self> {
        Self::open_distributed_options(
            path,
            backend,
            n_threads,
            defer_boot_prewarm,
            mtp_path,
            dspark_path,
            distributed,
            &[],
        )
    }

    pub fn open_distributed_options(
        path: &str,
        backend: Backend,
        n_threads: i32,
        defer_boot_prewarm: bool,
        mtp_path: Option<&str>,
        dspark_path: Option<&str>,
        distributed: &DistributedConfig,
        options: &[ModelOpenOption],
    ) -> Result<Self> {
        Self::open_impl(
            path,
            backend,
            n_threads,
            defer_boot_prewarm,
            mtp_path,
            dspark_path,
            Some(distributed),
            options,
        )
    }

    fn open_impl(
        path: &str,
        backend: Backend,
        n_threads: i32,
        defer_boot_prewarm: bool,
        mtp_path: Option<&str>,
        dspark_path: Option<&str>,
        distributed: Option<&DistributedConfig>,
        options: &[ModelOpenOption],
    ) -> Result<Self> {
        let mut tuning = open_tuning(options)?;
        let identified = identify_gguf(std::path::Path::new(path)).map_err(|e| Error {
            code: 1,
            message: format!("identify failed: {}", e.token()),
        })?;
        if identified.shape.family == ModelFamily::Glm53Vq
            && (backend != Backend::Cuda
                || distributed.is_some()
                || mtp_path.is_some()
                || dspark_path.is_some()
                || tuning.vision_path.is_some())
        {
            return Err(Error {
                code: 1,
                message: "GLM VQ requires one CUDA model with embedded MTP and vision".into(),
            });
        }
        if identified.shape.family == ModelFamily::Ling31Vq
            && (backend != Backend::Cuda
                || distributed.is_some()
                || mtp_path.is_some()
                || dspark_path.is_some()
                || tuning.vision_path.is_some())
        {
            return Err(Error {
                code: 1,
                message: "Ling-3.1 requires one CUDA model with embedded MTP and no sidecars"
                    .into(),
            });
        }
        // Beam's one sidecar is the DFlash2 drafter, passed as the MTP file.
        if identified.shape.family == ModelFamily::BeamVq
            && (backend != Backend::Cuda
                || distributed.is_some()
                || dspark_path.is_some()
                || tuning.vision_path.is_some())
        {
            return Err(Error {
                code: 1,
                message: "Beam VQ requires one CUDA model without DSpark or vision sidecars".into(),
            });
        }
        // The A.X-K2 release ships no drafter, MTP layer or vision tower.
        if identified.shape.family == ModelFamily::Axk2Vq
            && (backend != Backend::Cuda
                || distributed.is_some()
                || mtp_path.is_some()
                || dspark_path.is_some()
                || tuning.vision_path.is_some())
        {
            return Err(Error {
                code: 1,
                message: "A.X-K2 VQ requires one CUDA release directory without sidecar paths"
                    .into(),
            });
        }
        // Nor does K2-Horizon's.
        if identified.shape.family == ModelFamily::K2hVq
            && (backend != Backend::Cuda
                || distributed.is_some()
                || mtp_path.is_some()
                || dspark_path.is_some()
                || tuning.vision_path.is_some())
        {
            return Err(Error {
                code: 1,
                message: "K2-Horizon VQ requires one CUDA release directory without sidecar paths"
                    .into(),
            });
        }
        // MiniMax's drafter and vision tower are parts of its release.
        if identified.shape.family == ModelFamily::MinimaxVq
            && (backend != Backend::Cuda
                || distributed.is_some()
                || mtp_path.is_some()
                || dspark_path.is_some()
                || tuning.vision_path.is_some())
        {
            return Err(Error {
                code: 1,
                message: "MiniMax VQ requires one CUDA release directory without sidecar paths"
                    .into(),
            });
        }
        // These releases bundle their drafter parts.
        if matches!(
            identified.shape.family,
            ModelFamily::Ernie55Vq
                | ModelFamily::Inkling2Vq
                | ModelFamily::Xing41Vq
                | ModelFamily::NemochonkVq
                | ModelFamily::Glm54Vq
        ) && (backend != Backend::Cuda
            || distributed.is_some()
            || mtp_path.is_some()
            || dspark_path.is_some()
            || tuning.vision_path.is_some())
        {
            return Err(Error {
                code: 1,
                message: format!(
                    "{:?} requires one CUDA release directory without sidecar paths",
                    identified.shape.family
                ),
            });
        }
        ssd::check_tuning(&tuning, Some(identified.shape.family), backend, distributed)?;
        // Refuse impossible IQuest widths before tensor validation or native
        // open, which would otherwise hide the requested width behind a clamp.
        check_draft(
            identified.shape.variant,
            identified.shape.family,
            tuning.mtp_draft_tokens,
        )?;
        if identified.shape.family == ModelFamily::Glm53
            && (backend != Backend::Cuda
                || distributed.is_some()
                || mtp_path.is_some()
                || dspark_path.is_some())
        {
            return Err(Error {
                code: 1,
                message: "GLM-5.3 requires one full CUDA model with embedded MTP".into(),
            });
        }
        // DS4_DSPARK_MODEL names the drafter for every host. Native no longer
        // reads it for a Rust host, so the file it opens is the one validated
        // and bound here; distributed launches ignore it, as native did.
        let env_dspark = distributed
            .is_none()
            .then(|| {
                std::env::var("DS4_DSPARK_MODEL")
                    .ok()
                    .filter(|p| !p.is_empty())
            })
            .flatten();
        let dspark_path = dspark_path.or(env_dspark.as_deref());
        if identified.shape.family == ModelFamily::NaiveN05 {
            naive_open_check(backend, &tuning, mtp_path, dspark_path, distributed)?;
        }
        // MiMo's, Beam's and Agnes's MTP files are block drafters the native
        // open binds itself: no sibling bind map.
        let dflash = (identified.shape.variant == Variant::Agnes31ProVq
            || matches!(
                identified.shape.family,
                ModelFamily::Mimo2 | ModelFamily::BeamVq | ModelFamily::Hy4
            ))
            && mtp_path.is_some();
        if identified.shape.family == ModelFamily::Mimo2
            && (backend != Backend::Cuda || distributed.is_some() || dspark_path.is_some())
        {
            return Err(Error {
                code: 1,
                message: "MiMo requires one full CUDA model without a DSpark sidecar".into(),
            });
        }
        if identified.shape.variant == Variant::Mimo26FlashVq && tuning.vision_path.is_some() {
            return Err(Error {
                code: 1,
                message: "MiMo VQ maps its release's own vision and audio parts".into(),
            });
        }
        if dflash {
            let root = std::path::PathBuf::from(path);
            let path = std::path::Path::new(mtp_path.unwrap());
            if identified.shape.family == ModelFamily::Hy4 {
                hy4::sidecar::draft(path, hy4::Release::of(identified.shape.variant))?;
            } else if identified.shape.family == ModelFamily::BeamVq {
                beam_vq::dflash2::CONTRACT
                    .inspect(path)
                    .map_err(|message| Error { code: 1, message })?;
            } else if identified.shape.variant == Variant::Agnes31ProVq {
                agnes_vq::dflash2::CONTRACT
                    .inspect(path)
                    .map_err(|message| Error { code: 1, message })?;
            } else if identified.shape.variant == Variant::Mimo26FlashVq {
                // Only the release's own DFlash part, hashed with the release.
                let part = mimo2_vq::drafter_path(&root);
                if part.and_then(|p| p.canonicalize().ok()) != path.canonicalize().ok() {
                    return Err(Error {
                        code: 1,
                        message: "MiMo VQ DFlash must be the release's dflash part".into(),
                    });
                }
            } else {
                crate::mimo2::inspect_dflash(path).map_err(|error| Error {
                    code: 1,
                    message: error.to_string(),
                })?;
            }
        }
        let (g, vocab) = open_input_assets(Path::new(path), &identified.shape)?;
        if identified.shape.family == ModelFamily::Inkling {
            inkling_open_check(backend, &tuning, mtp_path, dspark_path, distributed)?;
        }
        if identified.shape.family == ModelFamily::Ling3Vl {
            ling_open_check(backend, &tuning, dspark_path, distributed)?;
        }
        let chat_template = chat_template::Template::load(std::path::Path::new(path), &g)?;
        let mut ffi_vocab = pack_host_vocab(&vocab)?;
        // Ling-3.1 maps its MTP part only when the open drafts with it;
        // MiniMax its DSpark drafter part.
        let inventory = if identified.shape.family == ModelFamily::Ling31Vq {
            TensorInventory::open_ling31(
                Path::new(path),
                ling31_vq::feature(tuning.mtp_draft_tokens),
            )
        } else if identified.shape.family == ModelFamily::MinimaxVq {
            TensorInventory::open_minimax(
                Path::new(path),
                minimax_vq::feature(tuning.mtp_draft_tokens),
            )
        } else if identified.shape.family == ModelFamily::Xing41Vq {
            xing41_vq::inventory(Path::new(path), xing41_vq::map_predictor())
        } else if identified.shape.family == ModelFamily::NemochonkVq {
            nemochonk_vq::inventory(
                Path::new(path),
                nemochonk_vq::drafting(tuning.mtp_draft_tokens),
            )
        } else if identified.shape.family == ModelFamily::Glm54Vq {
            glm54_vq::inventory(Path::new(path), glm54_vq::drafting(tuning.mtp_draft_tokens))
        } else if identified.shape.family == ModelFamily::Ernie55Vq {
            ernie55_vq::inventory(
                Path::new(path),
                ernie55_vq::drafting(tuning.mtp_draft_tokens),
            )
        } else if identified.shape.family == ModelFamily::Inkling2Vq {
            TensorInventory::open_inkling2(
                Path::new(path),
                inkling2_vq::feature(tuning.mtp_draft_tokens),
            )
        } else if identified.shape.variant == Variant::Mimo26FlashVq {
            TensorInventory::open_mimo2_vq(
                Path::new(path),
                mimo2_vq::feature(tuning.mtp_draft_tokens, dflash),
            )
        } else {
            TensorInventory::open(std::path::Path::new(path))
        }
        .map_err(|e| Error {
            code: 1,
            message: format!("tensor inventory failed: {}", e.token()),
        })?;
        validate_qwen_inventory(&g, &inventory).map_err(|e| Error {
            code: 1,
            message: format!("validate failed: {}", e.token()),
        })?;
        if identified.shape.family == ModelFamily::NaiveN05 {
            naive::validate_inventory(&inventory).map_err(|e| Error {
                code: 1,
                message: e.to_string(),
            })?;
        }
        if identified.shape.family == ModelFamily::Step37 {
            Step37Plan::validate_inventory(&inventory).map_err(|e| Error {
                code: 1,
                message: e.to_string(),
            })?;
            if let Some(path) = tuning.vision_path.as_deref() {
                Step37SidecarPlan::inspect(Path::new(path), Step37Sidecar::Vision).map_err(
                    |e| Error {
                        code: 1,
                        message: e.to_string(),
                    },
                )?;
            }
        }
        if identified.shape.family == ModelFamily::Ling3Vl {
            Ling3VlPlan::validate_inventory(&inventory).map_err(|e| Error {
                code: 1,
                message: e.to_string(),
            })?;
            if let Some(path) = tuning.vision_path.as_deref() {
                Ling3VlVisionPlan::inspect(Path::new(path)).map_err(|e| Error {
                    code: 1,
                    message: e.to_string(),
                })?;
            }
        }
        let mut runtime_budget = (identified.shape.family == ModelFamily::Glm53)
            .then(|| tuning.serving_budget.clone().unwrap_or_default());
        if let Some(req) = &mut runtime_budget {
            req.mtp_mode = glm_mtp::mode(
                tuning.mtp_draft_tokens,
                std::env::var("DS4_GLM53_MTP").ok().as_deref(),
                std::env::var("DS4_MTP_SPEC_DISABLE").ok().as_deref(),
            );
            req.native_chunk = Some(ssd_quote::prefill_rows(
                req,
                None,
                identified.shape.n_expert_used,
            )?);
        }
        ssd::resolve_budget(&mut tuning, &identified, &inventory, backend)?;
        if let Some(req) = &mut runtime_budget {
            req.ssd_streaming = tuning.ssd_streaming;
            req.ssd_streaming_cache_experts = (tuning.ssd_streaming_cache_experts != 0)
                .then_some(tuning.ssd_streaming_cache_experts);
            req.ssd_streaming_cache_bytes =
                (tuning.ssd_streaming_cache_bytes != 0).then_some(tuning.ssd_streaming_cache_bytes);
        }
        let (bind_plan, v41_wire) = open_bind_plan(&g, identified.shape, &inventory)?;
        // Host-shape ABI.  V4.1 carries its wiring over the ABI (the native
        // stores it in g_ds4_v41 and never re-reads the metadata); the
        // compress table is metadata truth for V4.1, the V4 formula
        // otherwise.  All pointers borrow locals that outlive the open call.
        let compress: Vec<u32> = match &v41_wire {
            Some(w) => w.compress_ratios.clone(),
            None => host_compress_ratios(&identified.shape),
        };
        let v41_kv_source: Vec<u8> = v41_wire
            .as_ref()
            .map(|w| w.is_kv_source.iter().map(|&b| u8::from(b)).collect())
            .unwrap_or_default();
        let v41_index_source: Vec<u8> = v41_wire
            .as_ref()
            .map(|w| w.is_index_source.iter().map(|&b| u8::from(b)).collect())
            .unwrap_or_default();
        let v41_engram_layers: Vec<i32> = v41_wire
            .as_ref()
            .map(|w| w.engram_layers.iter().map(|&v| v as i32).collect())
            .unwrap_or_default();
        // P4-3: the engram table wiring the native cannot re-read (the host
        // ABI path never touches the metadata).  The shard paths are Rust
        // Strings in the wire; the ABI carries NUL-terminated pointers that
        // borrow these CStrings through the open call.
        let v41_engram_rows: Vec<u64> = v41_wire
            .as_ref()
            .map(|w| w.engram_rows.clone())
            .unwrap_or_default();
        let v41_engram_weight_off: Vec<u64> = v41_wire
            .as_ref()
            .map(|w| w.engram_weight_off.clone())
            .unwrap_or_default();
        let v41_engram_scale_off: Vec<u64> = v41_wire
            .as_ref()
            .map(|w| w.engram_scale_off.clone())
            .unwrap_or_default();
        let v41_engram_paths: Vec<CString> = match v41_wire.as_ref() {
            Some(w) => w
                .engram_table_path
                .iter()
                .map(|p| cstring_path(p))
                .collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        let v41_engram_path_ptrs: Vec<*const c_char> =
            v41_engram_paths.iter().map(|p| p.as_ptr()).collect();
        // P5: the draft parameters arm the drafter on the native side
        // (core_validate_v41.c:91-110).  Unarmed (no towers, or an incomplete
        // parameter set) carries zeros/NULL, and the native then prints the
        // engine's warning when the towers are there.
        let v41_mtp = v41_wire.as_ref().filter(|w| w.mtp_armed());
        let v41_mtp_target: Vec<i16> = v41_mtp
            .map(|w| w.mtp_targets.iter().map(|&t| t as i16).collect())
            .unwrap_or_default();
        let ffi_shape = ds4_host_shape {
            variant: identified.shape.variant as u32,
            n_compress: compress.len() as u32,
            compress: if compress.is_empty() {
                ptr::null()
            } else {
                compress.as_ptr()
            },
            v41_kv_source: if v41_kv_source.is_empty() {
                ptr::null()
            } else {
                v41_kv_source.as_ptr()
            },
            v41_index_source: if v41_index_source.is_empty() {
                ptr::null()
            } else {
                v41_index_source.as_ptr()
            },
            v41_kv_source_of: v41_wire
                .as_ref()
                .map(|w| w.kv_source_of.as_ptr())
                .unwrap_or(ptr::null()),
            v41_index_source_of: v41_wire
                .as_ref()
                .map(|w| w.index_source_of.as_ptr())
                .unwrap_or(ptr::null()),
            v41_engram_index_of: v41_wire
                .as_ref()
                .map(|w| w.engram_index_of.as_ptr())
                .unwrap_or(ptr::null()),
            v41_n_engram: v41_wire
                .as_ref()
                .map(|w| w.engram_layers.len() as u32)
                .unwrap_or(0),
            v41_engram_layers: if v41_engram_layers.is_empty() {
                ptr::null()
            } else {
                v41_engram_layers.as_ptr()
            },
            v41_engram_max_ngram: v41_wire.as_ref().map(|w| w.engram_max_ngram).unwrap_or(0),
            v41_engram_heads: v41_wire.as_ref().map(|w| w.engram_heads).unwrap_or(0),
            v41_engram_head_dim: v41_wire.as_ref().map(|w| w.engram_head_dim).unwrap_or(0),
            v41_engram_pad: v41_wire.as_ref().map(|w| w.engram_pad).unwrap_or(0),
            v41_candidate_source_layer: v41_wire
                .as_ref()
                .map(|w| w.candidate_source_layer)
                .unwrap_or(0),
            v41_candidate_topk_blocks: v41_wire
                .as_ref()
                .map(|w| w.candidate_topk_blocks)
                .unwrap_or(0),
            v41_candidate_block_size: v41_wire
                .as_ref()
                .map(|w| w.candidate_block_size)
                .unwrap_or(0),
            v41_mtp_towers: v41_wire.as_ref().map(|w| w.mtp_towers).unwrap_or(0),
            v41_mtp_experts: v41_wire.as_ref().map(|w| w.mtp_experts).unwrap_or(0),
            v41_engram_rows: if v41_engram_rows.is_empty() {
                ptr::null()
            } else {
                v41_engram_rows.as_ptr()
            },
            v41_engram_weight_off: if v41_engram_weight_off.is_empty() {
                ptr::null()
            } else {
                v41_engram_weight_off.as_ptr()
            },
            v41_engram_scale_off: if v41_engram_scale_off.is_empty() {
                ptr::null()
            } else {
                v41_engram_scale_off.as_ptr()
            },
            v41_engram_table_path: if v41_engram_path_ptrs.is_empty() {
                ptr::null()
            } else {
                v41_engram_path_ptrs.as_ptr()
            },
            v41_mtp_block: v41_mtp.and_then(|w| w.mtp_block).unwrap_or(0),
            v41_mtp_used: v41_mtp.and_then(|w| w.mtp_used).unwrap_or(0),
            v41_mtp_noise_id: v41_mtp.and_then(|w| w.mtp_noise_id).unwrap_or(0),
            v41_mtp_markov_rank: v41_mtp.and_then(|w| w.mtp_markov_rank).unwrap_or(0),
            v41_n_mtp_target: v41_mtp_target.len() as u32,
            v41_mtp_target: if v41_mtp_target.is_empty() {
                ptr::null()
            } else {
                v41_mtp_target.as_ptr()
            },
            v41_ctx: v41_wire.as_ref().map(|w| w.ctx).unwrap_or(0),
            v41_engram_vocab: v41_wire.as_ref().map(|w| w.engram_vocab).unwrap_or(0),
            v41_engram_cvocab: v41_wire.as_ref().map(|w| w.engram_cvocab).unwrap_or(0),
        };
        let mut ffi_plan = pack_bind_plan(&bind_plan, &inventory)?;
        let mut ffi_bind = pack_host_bind_map(&bind_plan)?;
        let mapping = if Path::new(path).is_dir()
            || identified.shape.family == ModelFamily::Hy4
            || identified.shape.variant == Variant::Agnes31ProVq
        {
            ShardMapping::Named
        } else {
            ShardMapping::Legacy
        };
        let mut ffi_dir = pack_tensor_dir(&inventory, mapping)?;
        let (mtp, dspark) = sibling::attach_siblings(
            identified.shape.family,
            identified.shape,
            sibling::SiblingPaths {
                mtp: if dflash { None } else { mtp_path },
                dspark: dspark_path,
            },
        )?;
        let dflash_path = if dflash {
            Some(cstring_path(mtp_path.unwrap())?)
        } else {
            None
        };
        let mut mtp_support = mtp.as_ref().map(pack_sibling_ffi).transpose()?;
        let mut dspark_support = dspark.as_ref().map(pack_sibling_ffi).transpose()?;
        let mut err = [0u8; 512];
        let check = unsafe {
            ds4_bridge_bind_plan_check(ffi_plan.as_c(), err.as_mut_ptr() as *mut c_char, err.len())
        };
        if check != 0 {
            return Err(fail(check, &err));
        }
        let c_path = cstring_path(path)?;
        // A host-named vision sidecar gets the open's own checks first; a bad
        // file used to end the process inside the native binder.
        if let Some(vision) = tuning.vision_path.as_deref() {
            sibling::probe_vision_sidecar(identified.shape, backend, distributed, vision)?;
        }
        if identified.shape.family == ModelFamily::Hy4 && tuning.vision_path.is_none() {
            let tower = hy4::sidecar::vision_file(Path::new(path))?;
            if tower.try_exists().map_err(|e| Error {
                code: 1,
                message: e.to_string(),
            })? {
                hy4::sidecar::vision(&tower, hy4::Release::of(identified.shape.variant))?;
                tuning.vision_path = Some(tower.to_string_lossy().into_owned());
            }
        }
        // MiniMax maps its release's vision part (read only for media).
        if identified.shape.family == ModelFamily::MinimaxVq {
            tuning.vision_path =
                minimax_vq::vision_path(Path::new(path)).map(|p| p.to_string_lossy().into_owned());
        }
        // So do Ling-3.2 and 3.3 (read only while media encodes), at contexts
        // that serve media.
        let ling_media = tuning.serving_budget.as_ref().map_or(true, |req| {
            serving::serves_media(
                serving_caps(identified.shape.family, identified.shape.variant),
                req.ctx,
            )
        });
        if ling32_media::serves(identified.shape.variant as i32) && ling_media {
            tuning.vision_path = ling31_vq::vision_part(Path::new(path))
                .map_err(|e| Error {
                    code: 1,
                    message: e.to_string(),
                })?
                .map(|p| p.to_string_lossy().into_owned());
        }
        let mut expert_usage = None;
        if identified.shape.family == ModelFamily::NemochonkVq {
            tuning.vision_path = nemochonk_vq::vision_path(Path::new(path))
                .ok()
                .map(|p| p.to_string_lossy().into_owned());
        }
        if identified.shape.family == ModelFamily::Glm54Vq {
            expert_usage = glm54_vq::expert_usage(Path::new(path));
            tuning.vision_path = glm54_vq::vision_path(Path::new(path))
                .ok()
                .map(|p| p.to_string_lossy().into_owned());
        }
        // So does Inkling-2 (read only for images).
        if identified.shape.family == ModelFamily::Inkling2Vq {
            tuning.vision_path =
                inkling2_vq::vision_path(Path::new(path)).map(|p| p.to_string_lossy().into_owned());
        }
        // MiMo VQ maps its release's vision and audio parts, both hashed here
        // first.
        let mut audio_path = None;
        if identified.shape.variant == Variant::Mimo26FlashVq {
            let (vision, audio) = mimo2_vq::media_paths(Path::new(path));
            tuning.vision_path = vision
                .filter(|_| audio.is_some())
                .map(|p| p.to_string_lossy().into_owned());
            audio_path = audio
                .filter(|_| tuning.vision_path.is_some())
                .map(|p| p.to_string_lossy().into_owned());
        }
        let audio_c = audio_path.as_deref().map(cstring_path).transpose()?;
        // Native maps each sidecar from these directories instead of parsing
        // the GGUF again (tests/tensors.rs sidecar_parse_matches_c).
        let mut vision_dir = sidecar_dir(tuning.vision_path.as_deref())?;
        let mut audio_dir = sidecar_dir(audio_path.as_deref())?;
        let mut mtp_dir = sidecar_dir(mtp_path)?;
        let mut dspark_dir = sidecar_dir(dspark_path)?;
        let vision_path = tuning
            .vision_path
            .as_deref()
            .map(cstring_path)
            .transpose()?;
        let steering_file = tuning
            .steering_file
            .as_deref()
            .map(cstring_path)
            .transpose()?;
        let (mtp_path_ptr, mtp_bind_ptr) = match mtp_support.as_mut() {
            Some(s) => (s.path.as_ptr(), s.map.as_c()),
            None => (ptr::null(), ptr::null()),
        };
        let (dspark_path_ptr, dspark_bind_ptr) = match dspark_support.as_mut() {
            Some(s) => (s.path.as_ptr(), s.map.as_c()),
            None => (ptr::null(), ptr::null()),
        };
        // Qwen SSD-PLE: validated here, before the weight map; native opens
        // it on graph backends only.
        let mut ple = (identified.shape.family == ModelFamily::Qwen4Exp && backend != Backend::Cpu)
            .then(|| ple::resolve(Path::new(path)))
            .transpose()?;
        let mem_policy = mem_policy::resolve(
            identified.shape.family,
            identified.shape.variant,
            tuning.mem_floor_gb,
            tuning.mem_budget_mb,
        );
        let mut hy4_engram = if identified.shape.family == ModelFamily::Hy4 {
            if backend != Backend::Cuda || distributed.is_some() {
                return Err(Error {
                    code: 1,
                    message: "Hy4 requires one CUDA device".into(),
                });
            }
            Some(Box::new(hy4::Engram::open(Path::new(path), &g).map_err(
                |e| Error {
                    code: 1,
                    message: e.token(),
                },
            )?))
        } else {
            None
        };
        let hy4_feed = hy4_engram
            .as_deref_mut()
            .map(|reader| ds4_sys::ds4_host_hy4 {
                user: std::ptr::from_mut(reader).cast(),
                rows: Some(hy4::read_rows),
            });
        let opt = ds4_bridge_model_open_options {
            model_path: c_path.as_ptr(),
            vision_path: vision_path
                .as_ref()
                .map(|path| path.as_ptr())
                .unwrap_or(ptr::null()),
            backend: backend.to_c(),
            n_threads,
            defer_boot_prewarm: i32::from(defer_boot_prewarm),
            power_percent: tuning.power_percent,
            warm_weights: i32::from(tuning.warm_weights),
            quality: i32::from(tuning.quality),
            ssd_streaming: i32::from(tuning.ssd_streaming),
            ssd_streaming_cold: i32::from(tuning.ssd_streaming_cold),
            ssd_streaming_cache_experts: tuning.ssd_streaming_cache_experts,
            ssd_streaming_cache_bytes: tuning.ssd_streaming_cache_bytes,
            plan: ffi_plan.as_c(),
            tensors: ffi_dir.as_c(),
            shape: &ffi_shape,
            vocab: ffi_vocab.as_c(),
            bind: ffi_bind.as_c(),
            mtp_path: dflash_path
                .as_ref()
                .map(|path| path.as_ptr())
                .unwrap_or(mtp_path_ptr),
            dspark_path: dspark_path_ptr,
            mtp_bind: mtp_bind_ptr,
            dspark_bind: dspark_bind_ptr,
            mtp_draft_tokens: tuning.mtp_draft_tokens,
            mtp_margin: tuning.mtp_margin,
            directional_steering_file: steering_file
                .as_ref()
                .map(|path| path.as_ptr())
                .unwrap_or(ptr::null()),
            directional_steering_attn: tuning.steering_attn,
            directional_steering_ffn: tuning.steering_ffn,
            ple: ple.as_mut().map_or(ptr::null(), |sidecar| sidecar.ffi()),
            mem: &mem_policy,
            audio_path: audio_c.as_ref().map_or(ptr::null(), |p| p.as_ptr()),
            vision_tensors: vision_dir.as_mut().map_or(ptr::null(), |d| d.as_c()),
            audio_tensors: audio_dir.as_mut().map_or(ptr::null(), |d| d.as_c()),
            mtp_tensors: mtp_dir.as_mut().map_or(ptr::null(), |d| d.as_c()),
            dspark_tensors: dspark_dir.as_mut().map_or(ptr::null(), |d| d.as_c()),
            hy4: hy4_feed.as_ref().map_or(ptr::null(), std::ptr::from_ref),
            expert_usage: expert_usage.as_ref().map_or(ptr::null(), |u| u.as_ptr()),
        };
        let mut ffi_distributed = distributed.map(pack_distributed).transpose()?;
        // Every native draw (serial, banks, verify rows) is the Rust sampler,
        // and so is the choice of the rows that an Agnes trial verifies.
        static HOST_SAMPLER: std::sync::Once = std::sync::Once::new();
        HOST_SAMPLER.call_once(|| unsafe {
            ds4_sys::ds4_bridge_set_host_sampler(Some(sample::host_draw));
            ds4_sys::ds4_bridge_set_agnes_rows(Some(agnes_vq::dflash2::native_rows));
        });
        // Taken where native took it; a held lock returns an error.
        let instance_lock = instance_lock::acquire()?;
        let mut raw = ptr::null_mut();
        let rc = unsafe {
            match ffi_distributed.as_mut() {
                Some(distributed) => ds4_bridge_model_open_distributed(
                    &mut raw,
                    &opt,
                    &distributed.raw,
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                ),
                None => ds4_bridge_model_open(
                    &mut raw,
                    &opt,
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                ),
            }
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        let raw = NonNull::new(raw).ok_or_else(|| Error {
            code: 1,
            message: "ds4_bridge_model_open returned NULL".into(),
        })?;
        // Return the freed load buffers before the host fits banks from free
        // memory (0.75 GiB of a Ling-3.1 server's RSS stayed in glibc arenas).
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            libc::malloc_trim(0);
        }
        Ok(Self {
            raw,
            family: identified.shape.family,
            backend,
            inventory,
            bind_plan,
            mtp,
            dspark,
            block_drafter: dflash_path,
            vocab,
            chat_template,
            vision_ready: tuning.vision_path.is_some()
                || identified.shape.family == ModelFamily::Glm53Vq,
            mtp_draft_tokens: tuning.mtp_draft_tokens,
            runtime_budget,
            v41_ctx: v41_wire.as_ref().map(|w| w.ctx),
            _distributed: ffi_distributed,
            _hy4_engram: hy4_engram,
            _instance_lock: instance_lock,
            _not_send: PhantomData,
        })
    }

    pub fn family(&self) -> ModelFamily {
        self.family
    }

    /// `deepseek4.context_length` of a V4.1 artifact (None for other
    /// families): the server's ctx comes only from here (`--ctx` is refused
    /// for V4.1, core_validate_v41.c:51-53).
    pub fn v41_ctx(&self) -> Option<u32> {
        self.v41_ctx
    }

    pub fn inventory(&self) -> &TensorInventory {
        &self.inventory
    }

    pub fn bind_plan(&self) -> &BindPlan {
        &self.bind_plan
    }

    pub fn mtp(&self) -> Option<&SiblingAttach> {
        self.mtp.as_ref()
    }

    /// The external predictor bound at open, including native block drafters.
    pub fn drafter_path(&self) -> Option<&str> {
        self.mtp
            .as_ref()
            .or(self.dspark.as_ref())
            .map(SiblingAttach::path)
            .or_else(|| self.block_drafter.as_deref()?.to_str().ok())
    }

    /// Draft width requested at open. Embedded MiMo MTP runs only above 1.
    pub fn mtp_draft_tokens(&self) -> i32 {
        self.mtp_draft_tokens
    }

    pub fn dspark(&self) -> Option<&SiblingAttach> {
        self.dspark.as_ref()
    }

    /// Whether native successfully imported DSpark weight-server ranges.
    pub fn drafter_shared(&self) -> bool {
        // SAFETY: the model owns this live bridge handle for the duration.
        unsafe { ds4_sys::ds4_bridge_drafter_shared(self.raw.as_ptr()) != 0 }
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub fn has_vision(&self) -> bool {
        self.vision_ready
    }

    pub(crate) fn raw_ptr(&self) -> *mut ds4_bridge_model {
        self.raw.as_ptr()
    }

    pub fn backend(&self) -> Backend {
        self.backend
    }

    pub fn vision_probe(&self, data: &[u8]) -> Result<VisionImageInfo> {
        if self.family == ModelFamily::Step37 {
            if !self.vision_ready {
                return Err(Error {
                    code: 1,
                    message: "Step vision encoder is not loaded".into(),
                });
            }
            return step37::Step37Media::probe(data);
        }
        if self.family == ModelFamily::Inkling {
            return inkling_media::probe_image(data);
        }
        if self.family == ModelFamily::Inkling2Vq {
            if !self.vision_ready {
                return Err(Error {
                    code: 1,
                    message: "Inkling-2 vision part is not open".into(),
                });
            }
            return inkling_media::probe_image2(data);
        }
        let tower = vit_tower(self.family).ok_or_else(|| Error {
            code: 1,
            message: "this model family has no image probe".into(),
        })?;
        let plan = vit_image::probe(tower, data).map_err(|message| Error { code: 1, message })?;
        Ok(VisionImageInfo {
            source_width: plan.source_width,
            source_height: plan.source_height,
            content_width: plan.content_width,
            content_height: plan.content_height,
            padded_width: plan.padded_width,
            padded_height: plan.padded_height,
            grid_height: plan.grid_h,
            grid_width: plan.grid_w,
            token_count: plan.token_count,
        })
    }

    /// Replace one template image marker with the model's complete image span.
    pub fn vision_tokens(&self, data: &[u8]) -> Result<Vec<i32>> {
        if self.family == ModelFamily::Hy4 && self.vision_ready {
            let v = hy4_media::still(data).map_err(|message| Error { code: 1, message })?;
            return Ok(vec![hy4_media::IMAGE; v.tokens() as usize]);
        }
        if self.family == ModelFamily::Step37 && self.vision_ready {
            return step37::Step37Media::tokens(data);
        }
        if self.family == ModelFamily::Mimo2 {
            let count = crate::mimo2::image_pad_count(data).map_err(|error| Error {
                code: 1,
                message: error.to_string(),
            })?;
            return Ok(vec![crate::mimo2::IMAGE_PAD; count as usize]);
        }
        let info = self.vision_probe(data)?;
        const INKLING_IMAGE_TOKEN: i32 = 200054;
        const GLM_IMAGE_TOKEN: i32 = 154854;
        let marker = match self.family {
            ModelFamily::Inkling | ModelFamily::Inkling2Vq => INKLING_IMAGE_TOKEN,
            ModelFamily::Glm53 | ModelFamily::Glm53Vq | ModelFamily::Glm54Vq => GLM_IMAGE_TOKEN,
            ModelFamily::Ling3Vl => ling3vl::IMAGE_TOKEN as i32,
            _ => {
                return Err(Error {
                    code: 1,
                    message: "unsupported serial image format".into(),
                })
            }
        };
        Ok(vec![marker; info.token_count as usize])
    }

    pub fn audio_probe(&self, data: &[u8]) -> Result<u32> {
        if self.family == ModelFamily::Mimo2 {
            return crate::mimo2::audio_pad_count(data).map_err(|error| Error {
                code: 1,
                message: error.to_string(),
            });
        }
        if self.family != ModelFamily::Inkling {
            return Err(Error {
                code: 1,
                message: "audio input requires Inkling or MiMo".into(),
            });
        }
        inkling_audio::probe_audio(data, u32::MAX)
    }

    /// Report the cache admitted at open; Auto may change since preflight.
    pub fn ssd_quote(&self, facts: &mut EngineFacts) -> Result<()> {
        let Some(req) = &self.runtime_budget else {
            return Ok(());
        };
        if req.ssd_streaming {
            probe_ssd_quote(facts, req, self.bind_plan.shape, &self.inventory)?;
        }
        Ok(())
    }

    fn fit_glm_rows(&self, ctx_size: i32, banks: MaxSeqs) -> Result<()> {
        let Some(req) = &self.runtime_budget else {
            return Ok(());
        };
        if self.backend != Backend::Cuda {
            return Ok(());
        }
        let mut req = glm_runtime_req(req, ctx_size, banks);
        req.backend = self.backend;
        let shape = self.bind_plan.shape;
        let caps = caps_from_shape(shape);
        let mut facts = EngineFacts::default();
        if req.ssd_streaming {
            probe_ssd_quote(&mut facts, &req, shape, &self.inventory)?;
        }
        // Ownership is now known, but no bank graph has been allocated.
        // Fit rows against live memory before native can reduce bank count.
        attach_host_quote(
            &mut facts,
            &req,
            caps,
            Some(shape),
            self.inventory.shards.first().map(|s| s.path.as_path()),
            None,
            None,
            None,
            1,
            None,
            self.vision_ready,
            true,
        );
        let plan = resolve_plan(&req, Some(caps), &facts);
        if plan.has_errors() {
            return Err(Error {
                code: 1,
                message: format!("GLM runtime budget rejected: {}", plan.report()),
            });
        }
        apply_glm_fit(&req, shape, &plan);
        if let Some(rows) = plan.effective.native_chunk {
            std::env::set_var("DS4_GLM53_PREFILL_ROWS", rows.to_string());
            eprintln!("GLM Prefill rows: requested={} effective={rows} ctx={ctx_size} banks={} qualified=unverified",
                req.native_chunk.unwrap_or(0), plan.effective.max_seqs);
        }
        Ok(())
    }

    pub fn session(&self, ctx_size: i32) -> Result<Session<'_>> {
        self.fit_glm_rows(ctx_size, MaxSeqs::Off)?;
        let mut raw = ptr::null_mut();
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_bridge_session_create(
                &mut raw,
                self.raw.as_ptr(),
                ctx_size,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        let raw = NonNull::new(raw).ok_or_else(|| Error {
            code: 1,
            message: "ds4_bridge_session_create returned NULL".into(),
        })?;
        let prefill = unsafe { ds4_bridge_session_prefill_cap(raw.as_ptr()) };
        let native_ctx = unsafe { ds4_bridge_session_ctx(raw.as_ptr()) };
        let host_backend = match self.backend {
            Backend::Cpu => SessionBackend::Cpu,
            Backend::Cuda | Backend::Metal => SessionBackend::Cuda,
        };
        let mut host = SessionLedger::new(
            self.family,
            host_backend,
            ledger_ctx(ctx_size, native_ctx),
            prefill.max(0) as u32,
        );
        host.apply_shape(&self.bind_plan.shape);
        if self.family == ModelFamily::Dots3Note {
            // SAFETY: Category 8 FFI. The native session is live and owns this
            // immutable allocation choice even before its lazy graph exists.
            host.set_dots3_mtp(unsafe { ds4_sys::ds4_bridge_dots3_enabled(raw.as_ptr()) != 0 });
        }
        Ok(Session {
            raw,
            host,
            shape: self.bind_plan.shape,
            _model: PhantomData,
            _not_send: PhantomData,
        })
    }

    pub fn boot_prewarm(&self) {
        unsafe { ds4_bridge_model_boot_prewarm(self.raw.as_ptr()) }
    }

    pub fn shape(&self) -> Shape {
        self.bind_plan.shape
    }

    /// C `ds4_engine_model_id` is `DS4_MODEL_VARIANT`. Host shape is the truth.
    pub fn model_id(&self) -> i32 {
        self.bind_plan.shape.model_id()
    }

    /// C `ds4_engine_routed_quant_bits` walks base `ffn_gate_exps`.
    pub fn routed_quant_bits(&self) -> i32 {
        self.bind_plan.routed_quant_bits()
    }

    pub fn session_graph_fit_quote(&self, ctx_size: i32) -> Option<GraphFitQuote> {
        if ctx_size <= 0 {
            return None;
        }
        let mut raw = ds4_bridge_graph_fit_quote::default();
        let _fits =
            unsafe { ds4_bridge_session_graph_fit_quote(self.raw.as_ptr(), ctx_size, &mut raw) };
        Some(GraphFitQuote::from_bridge(raw))
    }

    pub fn token_eos(&self) -> i32 {
        self.vocab.engine_eos()
    }

    pub fn token_is_stop(&self, token: i32) -> bool {
        self.vocab.is_stop(token)
    }

    pub fn chat_template(&self) -> Option<&chat_template::Template> {
        self.chat_template.as_ref()
    }

    pub fn encode_messages(
        &self,
        messages: &[serde_json::Value],
        mode: ChatThinkMode,
    ) -> Result<TokenBuffer> {
        if self.family == ModelFamily::Ernie55Vq {
            let effort = match mode {
                ChatThinkMode::None => None,
                ChatThinkMode::Low => Some("low"),
                ChatThinkMode::High | ChatThinkMode::Max => Some("high"),
            };
            let prompt = ernie_chat::render(messages, &[], effort, true)
                .map_err(|message| Error { code: 1, message })?;
            return Ok(TokenBuffer::from_tokens(prompt.tokens(&self.vocab)));
        }
        if self.family == ModelFamily::NemochonkVq {
            let prompt = nemo_chat::render(messages, &[], nemo_chat::Effort::from_mode(mode), &[])
                .map_err(|message| Error { code: 1, message })?;
            return Ok(TokenBuffer::from_tokens(prompt.tokens(&self.vocab)));
        }
        if self.shape().variant == Variant::Intellect4 {
            // The CLI calls Low "high" and High "max".
            let mode = match mode {
                ChatThinkMode::None => ChatThinkMode::None,
                ChatThinkMode::Low => ChatThinkMode::High,
                ChatThinkMode::High | ChatThinkMode::Max => ChatThinkMode::Max,
            };
            let prompt = intellect4_chat::render(messages, &[], intellect4_chat::depth(mode))
                .map_err(|message| Error { code: 1, message })?;
            return Ok(TokenBuffer::from_tokens(prompt.tokens(&self.vocab)));
        }
        let template = self.chat_template().ok_or_else(|| Error {
            code: 1,
            message: "missing chat_template.jinja or tokenizer.chat_template".into(),
        })?;
        let rendered = template.render_chat(
            messages,
            &[],
            chat_template::ChatOptions::new(self.model_id(), mode),
        )?;
        Ok(TokenBuffer::from_tokens(
            self.vocab.encode_rendered_chat(&rendered),
        ))
    }

    /// CLI input uses the same artifact template as the server. DeepSeek V4
    /// retains its encoder because its source model does not publish Jinja.
    pub fn encode_chat_prompt(
        &self,
        system: Option<&str>,
        prompt: &str,
        think_mode: i32,
    ) -> Result<TokenBuffer> {
        self.encode_chat_prompt_bytes(system.map(str::as_bytes), prompt.as_bytes(), think_mode)
    }

    /// Byte-input form for C callers that read prompt files before the first
    /// NUL and do not require UTF-8.
    pub fn encode_chat_prompt_bytes(
        &self,
        system: Option<&[u8]>,
        prompt: &[u8],
        think_mode: i32,
    ) -> Result<TokenBuffer> {
        let mode = match think_mode {
            0 => ChatThinkMode::None,
            1 => ChatThinkMode::Low,
            2 => ChatThinkMode::High,
            3 => ChatThinkMode::Max,
            _ => {
                return Err(Error {
                    code: 1,
                    message: "invalid thinking mode".into(),
                })
            }
        };
        if self.chat_template.is_some()
            || self.family != ModelFamily::DeepSeek4
            || self.shape().variant == Variant::Intellect4
        {
            let text = |bytes| {
                std::str::from_utf8(bytes).map_err(|e| Error {
                    code: 1,
                    message: format!("chat template input is not UTF-8: {e}"),
                })
            };
            let mut messages = Vec::new();
            if let Some(system) = system.filter(|s| !s.is_empty()) {
                messages.push(serde_json::json!({"role":"system", "content":text(system)?}));
            }
            messages.push(serde_json::json!({"role":"user", "content":text(prompt)?}));
            return self.encode_messages(&messages, mode);
        }
        self.vocab
            .encode_deepseek_prompt(system, prompt, mode)
            .map_err(|e| Error {
                code: 1,
                message: format!("DeepSeek prompt encode failed: {e}"),
            })
    }

    pub fn tokenize_text(&self, text: &str) -> Result<TokenBuffer> {
        Ok(TokenBuffer::from_tokens(self.vocab.encode_text(text)))
    }

    pub fn tokenize_rendered_chat(&self, text: &str) -> Result<TokenBuffer> {
        Ok(TokenBuffer::from_tokens(
            self.vocab.encode_rendered_chat(text),
        ))
    }

    pub fn tokenize_chat_spans(&self, text: &[u8], spans: &[LiteralSpan]) -> Result<TokenBuffer> {
        Ok(TokenBuffer::from_tokens(
            self.vocab.encode_chat_spans(text, spans),
        ))
    }

    pub fn token_text(&self, token: i32) -> Result<Vec<u8>> {
        Ok(self.vocab.token_text(token))
    }
}

fn drop_model_native(raw: NonNull<ds4_bridge_model>) {
    // SAFETY: [Category 8 — FFI boundary]
    // `raw` is the unique owner from open, or a test dangling pointer
    // whose free is stubbed. Drop runs this once. C `ds4_engine_close`
    // closes MTP then DSpark siblings before the base GGUF; mmap and
    // CUDA teardown stay in that C path (todo 45 KEEP).
    unsafe { ds4_bridge_model_free(raw.as_ptr()) }
}

impl Drop for Model {
    fn drop(&mut self) {
        if self.shape().variant == Variant::DeepSeek41Flash {
            v41_run::clear_setup_cache();
        }
        drop_model_native(self.raw);
    }
}

const fn ledger_ctx(configured: i32, native_effective: i32) -> i32 {
    if native_effective > 0 {
        native_effective
    } else {
        configured
    }
}

impl Session<'_> {
    /// A failed native step bumps the native generation; the host ledger has
    /// to follow or a later request could reuse an invalidated checkpoint.
    fn step_failed(&mut self) {
        if !matches!(
            self.host.family,
            ModelFamily::Step37
                | ModelFamily::Qwen4Exp
                | ModelFamily::Gemma4Vq
                | ModelFamily::Hy4
                | ModelFamily::Ling3Vl
                | ModelFamily::Dots3Note
                | ModelFamily::Mimo2
                | ModelFamily::IQuestQ1
                | ModelFamily::Glm53
                | ModelFamily::Glm53Vq
                | ModelFamily::NaiveN05
                | ModelFamily::Ling31Vq
                | ModelFamily::BeamVq
                | ModelFamily::MinimaxVq
                | ModelFamily::Axk2Vq
                | ModelFamily::Inkling2Vq
                | ModelFamily::Ernie55Vq
                | ModelFamily::Xing41Vq
                | ModelFamily::NemochonkVq
                | ModelFamily::Glm54Vq
                | ModelFamily::K2hVq
        ) {
            return;
        }
        let generation = self.native_generation();
        if generation != self.host.generation {
            self.host.clear_checkpoint_keep_generation();
            self.host.generation = generation;
        }
    }

    pub fn has_dots3_mtp(&self) -> bool {
        self.host.has_dots3_mtp()
    }

    pub fn host(&self) -> &SessionLedger {
        &self.host
    }

    pub fn generation(&self) -> u64 {
        self.host.generation
    }

    pub fn last_plan(&self, tokens: &[i32]) -> SyncPlan {
        let mut plan = self.host.plan_sync(tokens);

        // A prompt that leaves the live state resumes inside it where the
        // family can (ring windows, recurrent checkpoints): only native knows
        // the newest row written and what it holds. -1: extension only.
        if self.host.valid && plan.rebuild && !plan.err {
            let n = tokens.len() as i32;
            let keep = unsafe {
                ds4_sys::ds4_bridge_session_sync_keep(self.raw.as_ptr(), tokens.as_ptr(), n)
            };
            if keep >= 0 {
                plan.start = keep;
                plan.rebuild = keep == 0;
                // Native moves the generation when it resumes below the live
                // rows, whatever the family's rebuild rule.
                plan.bump |= keep > 0;
            }
        }
        plan
    }

    fn check_sync(&self, tokens: &TokenBuffer) -> Result<SyncPlan> {
        if tokens.len() > i32::MAX as usize {
            return Err(Error {
                code: 1,
                message: "token buffer exceeds i32 length".into(),
            });
        }
        let plan = self.last_plan(tokens.as_slice());
        if plan.bounds {
            return Err(Error {
                code: 1,
                message: "prompt exceeds context".into(),
            });
        }
        if plan.fence {
            return Err(Error {
                code: 1,
                message: "whole-prompt prefill fenced".into(),
            });
        }
        Ok(plan)
    }

    pub fn sync(&mut self, tokens: &TokenBuffer) -> Result<()> {
        let plan = self.check_sync(tokens)?;
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_bridge_session_sync(
                self.raw.as_ptr(),
                tokens.as_slice().as_ptr(),
                tokens.len() as i32,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            self.step_failed();
            return Err(fail(rc, &err));
        }
        self.host.commit_sync(tokens.as_slice(), &plan);
        Ok(())
    }

    pub fn sync_mimo(
        &mut self,
        tokens: &TokenBuffer,
        images: &[VisionInput<'_>],
        audios: &[AudioInput<'_>],
        videos: &[VisionInput<'_>],
        packed: &[&[crate::mimo2::PackedVisual]],
    ) -> Result<()> {
        self.check_sync(tokens)?;
        let ids = tokens.as_slice();
        let runs = crate::mimo2::media_span_count(ids);
        crate::mimo2::check_span_budget(runs).map_err(|error| Error {
            code: 1,
            message: error.to_string(),
        })?;
        let mut spans = Vec::new();
        let mut rows = Vec::<Vec<f32>>::new();
        let mut image_at = 0usize;
        let mut audio_at = 0usize;
        let mut video_at = 0usize;
        let mut pairs: Vec<Vec<f32>> = Vec::new();
        let mut pair_at = 0usize;
        let mut audio_rows: Vec<f32> = Vec::new();
        let mut audio_used = 0u32;
        let mut index = 0usize;
        while index < ids.len() {
            let kind = match ids[index] {
                crate::mimo2::IMAGE_PAD => crate::mimo2::PadKind::Image,
                crate::mimo2::VIDEO_PAD => crate::mimo2::PadKind::Video,
                crate::mimo2::AUDIO_PAD => crate::mimo2::PadKind::Audio,
                _ => {
                    index += 1;
                    continue;
                }
            };
            let start = index as u32;
            while index < ids.len() && ids[index] == kind.token() {
                index += 1;
            }
            let count = index as u32 - start;
            let row = match kind {
                crate::mimo2::PadKind::Image => {
                    let image = images.get(image_at).ok_or_else(|| Error {
                        code: 1,
                        message: "MiMo image span has no bytes".into(),
                    })?;
                    image_at += 1;
                    let packed = crate::mimo2::pack_still(image.data).map_err(|error| Error {
                        code: 1,
                        message: error.to_string(),
                    })?;
                    if packed.tokens != count {
                        return Err(Error {
                            code: 1,
                            message: "MiMo image token count does not match the pixels".into(),
                        });
                    }
                    let rows = self.encode_mimo_vision(
                        &packed.patches,
                        packed.grid_h,
                        packed.grid_w,
                        count,
                    )?;
                    if std::env::var_os("DS4_MIMO2_VISION_TRACE").is_some() {
                        let mean = rows.iter().map(|v| v.abs()).sum::<f32>() / rows.len() as f32;
                        eprintln!(
                            "mimo-host tokens={count} mean_abs={mean:.8} first={:.8}",
                            rows[0]
                        );
                    }
                    rows
                }
                crate::mimo2::PadKind::Video => {
                    if pair_at == pairs.len() {
                        let video = videos.get(video_at).ok_or_else(|| Error {
                            code: 1,
                            message: "MiMo video span has no bytes".into(),
                        })?;
                        video_at += 1;
                        let decoded;
                        let visuals: &[crate::mimo2::PackedVisual] = if packed
                            .get(video_at - 1)
                            .is_some_and(|frames| !frames.is_empty())
                        {
                            packed[video_at - 1]
                        } else {
                            decoded = crate::mimo2::load_video(video.data)
                                .map_err(|error| Error {
                                    code: 1,
                                    message: error.to_string(),
                                })?
                                .1;
                            decoded.as_slice()
                        };
                        pairs.clear();
                        pair_at = 0;
                        for visual in visuals {
                            pairs.push(self.encode_mimo_vision(
                                &visual.patches,
                                visual.grid_h,
                                visual.grid_w,
                                visual.tokens,
                            )?);
                        }
                    }
                    let features = pairs.get(pair_at).ok_or_else(|| Error {
                        code: 1,
                        message: "MiMo video pair is missing".into(),
                    })?;
                    if features.len() != count as usize * crate::mimo2::VISION_WIDTH {
                        return Err(Error {
                            code: 1,
                            message: "MiMo video token count does not match the frames".into(),
                        });
                    }
                    pair_at += 1;
                    features.clone()
                }
                crate::mimo2::PadKind::Audio => {
                    if audio_rows.is_empty() {
                        let audio = audios.get(audio_at).ok_or_else(|| Error {
                            code: 1,
                            message: "MiMo audio span has no bytes".into(),
                        })?;
                        audio_at += 1;
                        let mel = crate::mimo2::wav_mel(audio.data).map_err(|error| Error {
                            code: 1,
                            message: error.to_string(),
                        })?;
                        audio_rows = self.encode_mimo_audio(&mel.bins, mel.frames)?;
                        audio_used = 0;
                    }
                    let width = crate::mimo2::VISION_WIDTH;
                    let end = audio_used.checked_add(count).ok_or_else(|| Error {
                        code: 1,
                        message: "MiMo audio span is too large".into(),
                    })?;
                    if end as usize * width > audio_rows.len() {
                        return Err(Error {
                            code: 1,
                            message: "MiMo audio token count does not match the waveform".into(),
                        });
                    }
                    let slice =
                        audio_rows[audio_used as usize * width..end as usize * width].to_vec();
                    audio_used = end;
                    if audio_used as usize * width == audio_rows.len() {
                        audio_rows.clear();
                        audio_used = 0;
                    }
                    slice
                }
            };
            spans.push(crate::mimo2::MediaSpan { start, count, kind });
            rows.push(row);
        }
        if image_at != images.len()
            || audio_at != audios.len()
            || video_at != videos.len()
            || pair_at != pairs.len()
            || !audio_rows.is_empty()
        {
            return Err(Error {
                code: 1,
                message: "MiMo media payloads do not match the prompt".into(),
            });
        }
        crate::mimo2::check_spans(ids, &spans).map_err(|error| Error {
            code: 1,
            message: error.to_string(),
        })?;
        let mut parts = Vec::new();
        for image in images {
            parts.push(image.data);
        }
        for audio in audios {
            parts.push(audio.data);
        }
        for video in videos {
            parts.push(video.data);
        }
        let tag = crate::mimo2::media_tag(&parts);
        let starts: Vec<u32> = spans.iter().map(|span| span.start).collect();
        let counts: Vec<u32> = spans.iter().map(|span| span.count).collect();
        let ptrs: Vec<*const f32> = rows.iter().map(|row| row.as_ptr()).collect();
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_sys::ds4_bridge_mimo2_sync_media(
                self.raw.as_ptr(),
                ids.as_ptr(),
                ids.len() as i32,
                starts.as_ptr(),
                counts.as_ptr(),
                ptrs.as_ptr(),
                spans.len() as u32,
                tag,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        self.host.invalidate();
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.replace_checkpoint(ids);
        Ok(())
    }

    /// Language rows [tokens][6144] of one MiniMax image or video.
    pub fn minimax_vision_rows(&self, visual: &minimax_media::Visual) -> Result<Vec<f32>> {
        if visual.patches.len()
            != (visual.grid_t * visual.grid_h * visual.grid_w) as usize
                * minimax_media::PATCH_VALUES
        {
            return Err(Error {
                code: 1,
                message: "MiniMax patches do not match their grid".into(),
            });
        }
        let mut out = vec![0.0f32; visual.tokens() as usize * 6144];
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_sys::ds4_bridge_minimax_encode_vision(
                self.raw.as_ptr(),
                visual.patches.as_ptr(),
                visual.grid_t,
                visual.grid_h,
                visual.grid_w,
                out.as_mut_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        Ok(out)
    }

    /// A MiniMax prompt whose image (200025) and video (200026) pad runs,
    /// in order, take the rows of `visuals` (each image one run, each video
    /// one run per frame pair), encoded by the release's vision part.
    pub fn sync_minimax_media(
        &mut self,
        tokens: &TokenBuffer,
        visuals: &[&minimax_media::Visual],
    ) -> Result<()> {
        use minimax_media::{IMAGE_PAD, VIDEO_PAD};
        self.check_sync(tokens)?;
        let ids = tokens.as_slice();
        const WIDTH: usize = 6144;
        let rows = visuals
            .iter()
            .map(|visual| self.minimax_vision_rows(visual))
            .collect::<Result<Vec<_>>>()?;
        let (mut starts, mut counts, mut ptrs) = (Vec::new(), Vec::new(), Vec::<*const f32>::new());
        let (mut visual, mut row) = (0usize, 0u32);
        let mut index = 0usize;
        while index < ids.len() {
            let pad = ids[index];
            if pad != IMAGE_PAD && pad != VIDEO_PAD {
                index += 1;
                continue;
            }
            let start = index;
            while index < ids.len() && ids[index] == pad {
                index += 1;
            }
            let count = (index - start) as u32;
            let Some(v) = visuals.get(visual) else {
                return Err(Error {
                    code: 1,
                    message: "MiniMax prompt has more media pads than inputs".into(),
                });
            };
            if count != v.pair_tokens() && count != v.tokens() || row + count > v.tokens() {
                return Err(Error {
                    code: 1,
                    message: "MiniMax media pads do not match their input".into(),
                });
            }
            starts.push(start as u32);
            counts.push(count);
            ptrs.push(rows[visual][row as usize * WIDTH..].as_ptr());
            row += count;
            if row == v.tokens() {
                visual += 1;
                row = 0;
            }
        }
        if visual != visuals.len() {
            return Err(Error {
                code: 1,
                message: "MiniMax media inputs without pads".into(),
            });
        }
        let tag = visuals
            .iter()
            .fold(0x9e37_79b9_7f4a_7c15u64, |h, v| h.rotate_left(17) ^ v.tag())
            | 1;
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_sys::ds4_bridge_minimax_sync_media(
                self.raw.as_ptr(),
                ids.as_ptr(),
                ids.len() as i32,
                starts.as_ptr(),
                counts.as_ptr(),
                ptrs.as_ptr(),
                starts.len() as u32,
                tag,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        self.host.invalidate();
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.replace_checkpoint(ids);
        Ok(())
    }

    /// Ling-3.2 media: the placeholder runs of `tokens` (a still, or one
    /// frame pair of a video) past what the live state keeps through the
    /// tower, then a prefill from there. Returns the rows it kept.
    pub fn sync_ling32_media(
        &mut self,
        tokens: &TokenBuffer,
        visuals: &[&ling32_media::Visual],
    ) -> Result<u32> {
        self.check_sync(tokens)?;
        let ids = tokens.as_slice();
        let runs =
            ling32_media::runs(ids, visuals).map_err(|message| Error { code: 1, message })?;
        let spans: Vec<_> = runs
            .iter()
            .map(|run| ds4_sys::ds4_bridge_ling32_span {
                first: run.first.as_ptr(),
                second: run.second.map_or(std::ptr::null(), <[u8]>::as_ptr),
                norm: ling32_media::norm_table(run.norm).as_ptr().cast(),
                id: run.id,
                token_offset: run.start,
                grid_h: run.grid_h,
                grid_w: run.grid_w,
            })
            .collect();
        let mut err = [0u8; 512];
        let mut kept = 0;
        // The frames stay borrowed until this synchronous encode and refill
        // returns; native keeps only the span geometry.
        let rc = unsafe {
            ds4_sys::ds4_bridge_sync_ling32(
                self.raw.as_ptr(),
                ids.as_ptr(),
                ids.len() as i32,
                spans.as_ptr(),
                spans.len() as u32,
                &mut kept,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        self.host.invalidate();
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.replace_checkpoint(ids);
        Ok(kept)
    }

    fn encode_mimo_vision(
        &self,
        patches: &[f32],
        grid_h: u32,
        grid_w: u32,
        tokens: u32,
    ) -> Result<Vec<f32>> {
        use crate::mimo2::{MERGE, PATCH, TEMPORAL, VISION_WIDTH};
        let invalid = || Error {
            code: 1,
            message: "invalid MiMo visual grid, patches or token count".into(),
        };
        let cells = grid_h.checked_mul(grid_w).ok_or_else(invalid)?;
        let patch_width = (3 * TEMPORAL * PATCH * PATCH) as usize;
        let patch_len = (cells as usize)
            .checked_mul(patch_width)
            .ok_or_else(invalid)?;
        let out_len = (tokens as usize)
            .checked_mul(VISION_WIDTH)
            .ok_or_else(invalid)?;
        if grid_h == 0
            || grid_w == 0
            || grid_h % MERGE != 0
            || grid_w % MERGE != 0
            || tokens != cells / (MERGE * MERGE)
            || patches.len() != patch_len
            || out_len > isize::MAX as usize / size_of::<f32>()
        {
            return Err(invalid());
        }
        let mut out = vec![0.0f32; out_len];
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_sys::ds4_bridge_mimo2_encode_vision(
                self.raw.as_ptr(),
                patches.as_ptr(),
                cells,
                grid_h,
                grid_w,
                out.as_mut_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        Ok(out)
    }

    fn encode_mimo_audio(&self, bins: &[f32], frames: u32) -> Result<Vec<f32>> {
        let cap = crate::mimo2::audio_feat_len(frames).max(1);
        let mut out = vec![0.0f32; cap as usize * crate::mimo2::VISION_WIDTH];
        let mut rows = 0u32;
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_sys::ds4_bridge_mimo2_encode_audio(
                self.raw.as_ptr(),
                bins.as_ptr(),
                frames,
                out.as_mut_ptr(),
                cap,
                &mut rows,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        if rows == 0 || rows > cap {
            return Err(Error {
                code: 1,
                message: "MiMo audio encoder returned no rows".into(),
            });
        }
        out.truncate(rows as usize * crate::mimo2::VISION_WIDTH);
        Ok(out)
    }

    /// Prefill a complete sequence of projected GLM input rows. Virtual IDs
    /// cannot share a prefix with any text request. Every embedding sync is cold.
    pub fn sync_glm_embeddings(&mut self, tokens: &[i32], rows: &[f32]) -> Result<()> {
        if self.host.family != ModelFamily::Glm53Vq
            || tokens.is_empty()
            || tokens.len() > i32::MAX as usize
            || tokens.len().checked_mul(4096) != Some(rows.len())
            || tokens.iter().any(|&id| id != -1)
            || rows.iter().any(|x| !x.is_finite())
        {
            return Err(Error {
                code: 1,
                message: "invalid GLM embedding rows".into(),
            });
        }
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_sys::ds4_bridge_sync_glm_embeddings(
                self.raw.as_ptr(),
                tokens.as_ptr(),
                tokens.len() as i32,
                rows.as_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        self.host.invalidate();
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.replace_checkpoint(tokens);
        Ok(())
    }

    pub fn sync_vision(&mut self, tokens: &TokenBuffer, images: &[VisionInput<'_>]) -> Result<()> {
        self.check_sync(tokens)?;
        if self.host.family == ModelFamily::Hy4 {
            let visuals = images
                .iter()
                .map(|i| {
                    hy4_media::still(i.data)
                        .map(|v| (i.token_offset, v))
                        .map_err(|message| Error { code: 1, message })
                })
                .collect::<Result<Vec<_>>>()?;
            let refs = visuals
                .iter()
                .map(|(start, v)| (*start, v))
                .collect::<Vec<_>>();
            return self.sync_hy4_media(tokens, &refs);
        }
        if self.host.family == ModelFamily::Mimo2 {
            return self.sync_mimo(tokens, images, &[], &[], &[]);
        }
        if self.host.family == ModelFamily::Step37 {
            return self.sync_step37_media(tokens, images);
        }
        if self.host.family == ModelFamily::Inkling {
            return self.sync_inkling(tokens, images, &[]);
        }
        if self.host.family == ModelFamily::Inkling2Vq {
            return self.sync_inkling2(tokens, images);
        }
        if images.is_empty() || images.len() > 4 {
            return Err(Error {
                code: 1,
                message: "vision sync requires 1 to 4 images".into(),
            });
        }
        // Decode, resize and pack here; native adds the tower's positions.
        let tower = vit_tower(self.host.family);
        if self.host.family == ModelFamily::NemochonkVq {
            nemo_media::validate(tokens.as_slice(), images)
                .map_err(|message| Error { code: 1, message })?;
        }
        let packed = images
            .iter()
            .map(|image| {
                if self.host.family == ModelFamily::NemochonkVq {
                    let visual = nemo_media::image(image.data)?;
                    return Ok((visual.rows * 2, visual.cols * 2, visual.patches()));
                }
                let tower = tower.ok_or("this model family has no vision tower input")?;
                let plan = vit_image::probe(tower, image.data)?;
                Ok((
                    plan.grid_h,
                    plan.grid_w,
                    vit_image::pack(tower, image.data, &plan)?,
                ))
            })
            .collect::<std::result::Result<Vec<_>, String>>()
            .map_err(|message| Error { code: 1, message })?;
        let images = images
            .iter()
            .zip(&packed)
            .map(|(image, (h, w, rows))| ds4_bridge_vision_input {
                data: image.data.as_ptr(),
                data_len: image.data.len(),
                token_offset: image.token_offset,
                patches: rows.as_ptr(),
                grid_h: *h,
                grid_w: *w,
            })
            .collect::<Vec<_>>();
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_bridge_session_sync_vision(
                self.raw.as_ptr(),
                tokens.as_slice().as_ptr(),
                tokens.len() as i32,
                images.as_ptr(),
                images.len() as u32,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        self.host.invalidate();
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.replace_checkpoint(tokens.as_slice());
        Ok(())
    }

    pub fn sync_media(
        &mut self,
        tokens: &TokenBuffer,
        images: &[VisionInput<'_>],
        audios: &[AudioInput<'_>],
    ) -> Result<()> {
        if audios.is_empty() {
            return self.sync_vision(tokens, images);
        }
        self.check_sync(tokens)?;
        if self.host.family == ModelFamily::Mimo2 {
            return self.sync_mimo(tokens, images, audios, &[], &[]);
        }
        if self.host.family != ModelFamily::Inkling {
            return Err(Error {
                code: 1,
                message: "audio input requires Inkling or MiMo".into(),
            });
        }
        self.sync_inkling(tokens, images, audios)
    }

    fn sync_step37_media(
        &mut self,
        tokens: &TokenBuffer,
        images: &[VisionInput<'_>],
    ) -> Result<()> {
        let prepared = step37::Step37Media::prepare(tokens.as_slice(), images)?;
        let crops: Vec<_> = prepared
            .crops
            .iter()
            .map(|crop| ds4_bridge_step37_pixels {
                pixels: crop.pixels.as_ptr(),
                pixel_count: crop.pixels.len() as u64,
                token_offset: crop.offset,
                token_count: crop.rows,
                edge: crop.edge,
            })
            .collect();
        let mut err = [0u8; 512];
        // Rust owns all CHW buffers until this synchronous encoder/refill call
        // returns. The session retains only its independent GPU feature copy.
        let rc = unsafe {
            ds4_bridge_sync_step37(
                self.raw.as_ptr(),
                tokens.as_slice().as_ptr(),
                tokens.len() as i32,
                crops.as_ptr(),
                crops.len() as u32,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        self.step_failed();
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.replace_checkpoint(tokens.as_slice());
        Ok(())
    }

    /// Inkling-2 images: each encoded by the release's vision part, its rows
    /// over its placeholder run.
    /// Each image is named by its pixels: the live state keeps the rows below
    /// the first image a prompt does not share, so only the images past them
    /// run the tower (a follow-up turn encodes its new images alone).
    fn sync_inkling2(&mut self, tokens: &TokenBuffer, images: &[VisionInput<'_>]) -> Result<()> {
        let ids = tokens.as_slice();
        let spans = Inkling2Spans {
            counts: inkling_media::image_counts2(ids, images)?,
            starts: images.iter().map(|image| image.token_offset).collect(),
            tags: images
                .iter()
                .map(|image| crate::mimo2::media_tag(&[image.data]) | 1)
                .collect(),
        };
        let keep = self.inkling2_media_keep(ids, &spans)?;
        match self.inkling2_sync_from(ids, images, &spans, keep) {
            // A restore below the promised rows failed: every image again.
            Err(e) if e.code == INKLING2_NEEDS_ROWS => {
                self.inkling2_sync_from(ids, images, &spans, 0)
            }
            done => done,
        }
    }

    fn inkling2_media_keep(&self, ids: &[i32], spans: &Inkling2Spans) -> Result<u32> {
        // SAFETY: Exclusive session; the slices outlive this pure query.
        let keep = unsafe {
            ds4_sys::ds4_bridge_inkling2_media_keep(
                self.raw.as_ptr(),
                ids.as_ptr(),
                ids.len() as i32,
                spans.starts.as_ptr(),
                spans.counts.as_ptr(),
                spans.tags.as_ptr(),
                spans.starts.len() as u32,
            )
        };
        u32::try_from(keep).map_err(|_| Error {
            code: 1,
            message: "invalid Inkling-2 image spans".into(),
        })
    }

    /// The images whose runs end past `keep` run the tower in prompt order,
    /// one image's pixels at a time; their rows wait for the prefill up to
    /// ROWS_BUDGET2 tokens, past which the prompt prefills in stages through
    /// the last image held.
    fn inkling2_sync_from(
        &mut self,
        ids: &[i32],
        images: &[VisionInput<'_>],
        spans: &Inkling2Spans,
        keep: u32,
    ) -> Result<()> {
        let mut rows: Vec<Option<Vec<f32>>> = vec![None; images.len()];
        let mut held = 0;
        for (k, input) in images.iter().enumerate() {
            let count = spans.counts[k];
            if spans.starts[k] + count <= keep {
                continue;
            }
            if held > 0 && held + count > inkling_media::ROWS_BUDGET2 {
                let stage = (spans.starts[k - 1] + spans.counts[k - 1]) as usize;
                self.inkling2_sync_rows(&ids[..stage], spans, &rows[..k])?;
                rows.iter_mut().for_each(|r| *r = None);
                held = 0;
            }
            rows[k] = Some(self.inkling2_encode(input.data, count)?);
            held += count;
        }
        self.inkling2_sync_rows(ids, spans, &rows)
    }

    fn inkling2_encode(&mut self, data: &[u8], count: u32) -> Result<Vec<f32>> {
        let image = inkling_media::prepare_image2(data, count)?;
        let mut out = vec![0.0f32; count as usize * INKLING2_WIDTH];
        let mut err = [0u8; 512];
        // SAFETY: Exclusive session; pixels and out are sized to the grid and
        // outlive this synchronous call.
        let rc = unsafe {
            ds4_sys::ds4_bridge_inkling2_encode_vision(
                self.raw.as_ptr(),
                image.pixels.as_ptr(),
                image.rows,
                image.cols,
                out.as_mut_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        Ok(out)
    }

    /// Prefill `ids` under its images (the first `rows.len()`), NULL rows for
    /// those the live state keeps.
    fn inkling2_sync_rows(
        &mut self,
        ids: &[i32],
        spans: &Inkling2Spans,
        rows: &[Option<Vec<f32>>],
    ) -> Result<()> {
        let ptrs: Vec<*const f32> = rows
            .iter()
            .map(|r| r.as_ref().map_or(std::ptr::null(), |r| r.as_ptr()))
            .collect();
        let mut err = [0u8; 512];
        // SAFETY: Rust owns the rows until this synchronous prefill returns;
        // native copies each span's rows into its forwards.
        let rc = unsafe {
            ds4_sys::ds4_bridge_inkling2_sync_media(
                self.raw.as_ptr(),
                ids.as_ptr(),
                ids.len() as i32,
                spans.starts.as_ptr(),
                spans.counts.as_ptr(),
                spans.tags.as_ptr(),
                ptrs.as_ptr(),
                rows.len() as u32,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        self.host.invalidate();
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.replace_checkpoint(ids);
        Ok(())
    }

    fn sync_inkling(
        &mut self,
        tokens: &TokenBuffer,
        images: &[VisionInput<'_>],
        audios: &[AudioInput<'_>],
    ) -> Result<()> {
        let prepared = inkling_media::prepare_media(tokens.as_slice(), images, audios)?;
        let image_inputs: Vec<_> = prepared
            .images
            .iter()
            .map(|(offset, image)| ds4_bridge_inkling_pixels {
                pixels: image.pixels.as_ptr(),
                pixel_count: image.pixels.len() as u64,
                token_offset: *offset,
                token_count: image.rows * image.cols,
            })
            .collect();
        let audio_inputs: Vec<_> = prepared
            .audios
            .iter()
            .map(|(offset, audio)| ds4_bridge_inkling_audio {
                codes: audio.codes.as_ptr(),
                code_count: audio.codes.len() as u64,
                token_offset: *offset,
                token_count: audio.frames,
            })
            .collect();
        let mut err = [0u8; 512];
        // Prepared media own disjoint input buffers until the synchronous
        // native encoder/prefill call returns. No device handles escape core.
        let rc = unsafe {
            ds4_bridge_sync_inkling(
                self.raw.as_ptr(),
                tokens.as_slice().as_ptr(),
                tokens.len() as i32,
                image_inputs.as_ptr(),
                image_inputs.len() as u32,
                audio_inputs.as_ptr(),
                audio_inputs.len() as u32,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        self.host.invalidate();
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.replace_checkpoint(tokens.as_slice());
        Ok(())
    }

    pub fn eval(&mut self, token: i32) -> Result<EvalResult> {
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_bridge_eval(
                self.raw.as_ptr(),
                token,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            self.step_failed();
            return Err(fail(rc, &err));
        }
        self.host.commit_eval(token);
        Ok(EvalResult {
            pos: self.host.pos(),
        })
    }

    /// Worker slice eval: native `ds4_session_eval_layer_slice`.
    pub fn eval_layer_slice(&mut self, req: LayerSliceEval<'_>) -> Result<()> {
        let n_tokens = u32::try_from(req.tokens.len()).map_err(|_| Error {
            code: 1,
            message: "layer slice token count exceeds u32".into(),
        })?;
        let hidden = req
            .tokens
            .len()
            .checked_mul(self.shape.n_hc as usize)
            .and_then(|n| n.checked_mul(self.shape.n_embd as usize))
            .ok_or_else(|| Error {
                code: 1,
                message: "layer slice hidden-state size overflow".into(),
            })?;
        // Native writes one logits row (the final token), even for prefill.
        for (name, len, needed) in [
            (
                "input hidden-state",
                req.input_hc.as_ref().map(|v| v.len()),
                hidden,
            ),
            (
                "output hidden-state",
                req.output_hc.as_ref().map(|v| v.len()),
                hidden,
            ),
            (
                "logits",
                req.logits.as_ref().map(|v| v.len()),
                self.shape.n_vocab as usize,
            ),
        ] {
            if len.is_some_and(|len| len < needed) {
                return Err(Error {
                    code: 1,
                    message: format!("layer slice {name} needs at least {needed} values"),
                });
            }
        }
        let mut err = [0u8; 512];
        // SAFETY: [Category 8 — FFI] `raw` is a live session from create. Token
        // and activation pointers are borrowed for the call only, with sizes
        // checked against the model shape above. Optional buffers pass NULL.
        // The bridge does not retain the pointers.
        let rc = unsafe {
            ds4_bridge_session_eval_layer_slice(
                self.raw.as_ptr(),
                req.tokens.as_ptr(),
                n_tokens,
                req.pos0,
                req.layer_start,
                req.layer_end,
                req.input_hc.map_or(ptr::null(), |values| values.as_ptr()),
                req.output_hc
                    .map_or(ptr::null_mut(), |values| values.as_mut_ptr()),
                i32::from(req.logits.is_some()),
                req.logits
                    .map_or(ptr::null_mut(), |values| values.as_mut_ptr()),
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        let prefix_len = (req.pos0 as usize).min(self.host.tokens().len());
        let mut timeline = self.host.tokens()[..prefix_len].to_vec();
        timeline.extend_from_slice(req.tokens);
        self.host.replace_checkpoint(&timeline);
        Ok(())
    }

    pub fn layer_slice_reset(&mut self) -> Result<()> {
        let mut err = [0u8; 512];
        // SAFETY: [Category 8 — FFI] `raw` is a live session from create. err is
        // a stack buffer whose length is passed to native. The bridge does not
        // retain the pointers.
        let rc = unsafe {
            ds4_bridge_session_layer_slice_reset(
                self.raw.as_ptr(),
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.invalidate();
        Ok(())
    }

    /// [`Self::eval_speculative`] with argmax targets and no host cut.
    pub fn eval_speculative_argmax(
        &mut self,
        first: i32,
        max_tokens: i32,
        eos: i32,
    ) -> Result<Vec<i32>> {
        let mut all = |prefix: &[i32]| prefix.len();
        self.eval_speculative(first, max_tokens, eos, Sampler::GREEDY, &mut 0, &mut all)
    }

    /// Commit `first` and the drafts its family's trial accepts, one step.
    /// Every family shares the rule: the target draws each verify row with
    /// `sampler` (sample-and-match, TensorRT-LLM's and llama.cpp's default;
    /// argmax at temperature 0) and a draft is kept while it equals the draw,
    /// ending after `eos`. `limit(prefix)` then cuts the prefix before commit
    /// where the host's own policy says the plain loop must decide (a forced
    /// token, a stop token). Every draw is spent from `rng`; an uncut step
    /// hands its last kept row's draw to the next ordinary [`Self::sample`]
    /// of that row with the same sampler ([`sample::pending_token`]), so a
    /// stream keeps plain sampling's distribution.
    pub fn eval_speculative(
        &mut self,
        first: i32,
        max_tokens: i32,
        eos: i32,
        sampler: Sampler,
        rng: &mut u64,
        limit: &mut dyn FnMut(&[i32]) -> usize,
    ) -> Result<Vec<i32>> {
        self.host.pending_draw = None;
        let raw = self.raw.as_ptr();
        let sampling = sampler.temperature > 0.0;
        let mut trial = SpecTrial {
            sampler,
            rng,
            target: Vec::new(),
            drawn: 0,
        };
        let verify = sampling.then_some(spec_verify as SpecVerifyFn);
        let ud = (&mut trial as *mut SpecTrial).cast();
        // SAFETY: `trial` outlives the call; the clear below drops native's
        // borrow before it goes away.
        unsafe { ds4_bridge_session_set_spec_sampler(raw, verify, ud) };
        let mut cut = false;
        let accepted = {
            let mut cutting = |prefix: &[i32]| {
                let keep = limit(prefix);
                cut |= keep < prefix.len();
                keep
            };
            self.eval_family_spec(first, max_tokens, eos, &mut cutting)
        };
        unsafe { ds4_bridge_session_set_spec_sampler(raw, None, std::ptr::null_mut()) };
        let accepted = accepted?;
        // Every verify draw is spent. An uncut step hands its last kept row's
        // draw to the next plain sample there.
        let pending =
            sample::pending_token(&trial.target, trial.drawn, accepted.len(), cut, sampling);
        self.host.pending_draw = pending.map(|token| sample::PendingDraw {
            pos: self.pos(),
            generation: self.native_generation(),
            token,
            sampler,
            rng: *trial.rng,
        });
        Ok(accepted)
    }

    fn eval_family_spec(
        &mut self,
        first: i32,
        max_tokens: i32,
        eos: i32,
        limit: &mut dyn FnMut(&[i32]) -> usize,
    ) -> Result<Vec<i32>> {
        if matches!(self.host.family, ModelFamily::Glm53 | ModelFamily::Glm53Vq) {
            return self.eval_glm_argmax(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::Inkling {
            return self.eval_inkling_argmax(first, max_tokens, eos, limit);
        }
        if matches!(
            self.host.family,
            ModelFamily::Step37 | ModelFamily::NemochonkVq
        ) {
            return self.eval_block_argmax::<4>(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::Gemma4Vq {
            return self.eval_block_argmax::<{ GEMMA4_MTP_DRAFTS as usize + 1 }>(
                first, max_tokens, eos, limit,
            );
        }
        if self.host.family == ModelFamily::Glm54Vq {
            return self.eval_block_argmax::<{ GLM54_MTP_DRAFTS as usize + 1 }>(
                first, max_tokens, eos, limit,
            );
        }
        if self.host.family == ModelFamily::Xing41Vq {
            return self.eval_block_argmax::<2>(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::Ernie55Vq {
            return self.eval_block_argmax::<8>(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::Hy4 || self.shape.variant == Variant::Agnes31ProVq {
            return self.eval_block_argmax::<8>(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::Dots3Note {
            return self.eval_dots3_argmax(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::Mimo2 {
            return self.eval_mimo2_argmax(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::IQuestQ1 {
            return self.eval_iquest_argmax(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::NaiveN05 {
            return self.eval_naive_argmax(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::BeamVq {
            return self.eval_beam_argmax(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::MinimaxVq {
            return self.eval_minimax_argmax(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::Inkling2Vq {
            return self.eval_inkling2_argmax(first, max_tokens, eos, limit);
        }
        if self.host.family == ModelFamily::Ling31Vq {
            return self.eval_ling31_argmax(first, max_tokens, eos, limit);
        }
        let mut accepted = vec![0i32; 17];
        let mut err = [0u8; 512];
        let n = unsafe {
            ds4_bridge_eval_speculative_argmax(
                self.raw.as_ptr(),
                first,
                max_tokens,
                eos,
                accepted.as_mut_ptr(),
                accepted.len() as i32,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if n < 0 {
            self.step_failed();
            return Err(fail(n, &err));
        }
        accepted.truncate(n as usize);
        for &tok in &accepted {
            self.host.commit_eval(tok);
        }
        Ok(accepted)
    }

    pub fn rewind(&mut self, pos: i32) {
        unsafe { ds4_bridge_session_rewind(self.raw.as_ptr(), pos) };
        self.host.rewind(pos);
    }

    pub fn invalidate(&mut self) {
        unsafe { ds4_bridge_session_invalidate(self.raw.as_ptr()) };
        self.host.invalidate();
    }

    pub fn rewrite_from_common(&self, prompt: &[i32], common: i32) -> RewriteKind {
        self.host.rewrite_from_common(prompt, common)
    }

    pub fn native_generation(&self) -> u64 {
        unsafe { ds4_bridge_session_generation(self.raw.as_ptr()) }
    }

    pub fn distributed_route_ready(&self) -> Result<bool> {
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_bridge_session_distributed_route_ready(
                self.raw.as_ptr(),
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        match rc {
            1 => Ok(true),
            0 => Ok(false),
            _ => Err(fail(rc, &err)),
        }
    }

    pub fn argmax(&self) -> i32 {
        unsafe { ds4_bridge_session_argmax(self.raw.as_ptr()) }
    }

    pub fn argmax_excluding(&self, excluded_id: i32) -> i32 {
        unsafe { ds4_bridge_session_argmax_excluding(self.raw.as_ptr(), excluded_id) }
    }

    /// Post-prefill distribution head, up to `k` entries (`k` clamps to the
    /// C CLI's 128). Empty when the backend keeps no logits.
    pub fn copy_logits(&self, vocab: usize) -> Result<Vec<f32>> {
        if vocab == 0 {
            return Err(Error {
                code: 1,
                message: "vocab is empty".into(),
            });
        }
        let mut out = vec![0.0f32; vocab];
        let n = unsafe {
            ds4_bridge_session_copy_logits(self.raw.as_ptr(), out.as_mut_ptr(), vocab as i32)
        };
        if n != vocab as i32 {
            return Err(Error {
                code: 1,
                message: "failed to copy session logits".into(),
            });
        }
        Ok(out)
    }

    pub fn output_head_bench(&self, iters: i32, path: Option<&str>) -> Result<()> {
        let c_path = match path {
            Some(p) => Some(cstring_path(p)?),
            None => None,
        };
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_bridge_session_output_head_bench(
                self.raw.as_ptr(),
                iters,
                c_path.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        Ok(())
    }

    pub fn top_logprobs(&self, k: usize) -> Vec<TokenScore> {
        const SCORE_CAP: usize = 128;
        let k = k.clamp(1, SCORE_CAP);
        let mut raw = vec![
            ds4_bridge_token_score {
                id: -1,
                logit: 0.0,
                logprob: 0.0,
            };
            k
        ];
        let n = unsafe {
            ds4_bridge_session_top_logprobs(self.raw.as_ptr(), raw.as_mut_ptr(), k as i32)
        };
        if n <= 0 {
            return Vec::new();
        }
        raw.truncate(n as usize);
        raw.into_iter()
            .map(|s| TokenScore {
                id: s.id,
                logit: s.logit,
                logprob: s.logprob,
            })
            .collect()
    }

    pub fn pos(&self) -> i32 {
        self.host.pos()
    }

    pub fn ctx(&self) -> i32 {
        self.host.ctx
    }

    /// C `ds4_session_graph_pending`: true while the S6 lazy graph alloc is
    /// still deferred. A pending session can be re-created at another ctx for
    /// free; a committed graph's capacity is spent.
    pub fn graph_pending(&self) -> bool {
        unsafe { ds4_bridge_session_graph_pending(self.raw.as_ptr()) != 0 }
    }

    pub fn power(&self) -> i32 {
        unsafe { ds4_bridge_session_power(self.raw.as_ptr()) }
    }

    pub fn set_power(&mut self, power_percent: i32) -> Result<()> {
        let rc = unsafe { ds4_bridge_session_set_power(self.raw.as_ptr(), power_percent) };
        if rc != 0 {
            return Err(Error {
                code: rc,
                message: "failed to set /power".into(),
            });
        }
        Ok(())
    }

    /// One draw from the committed row's logits ([`sample::draw`]): the
    /// same sampler a speculative trial verifies with. A speculative step's
    /// handed-on draw for this row is that draw. -1 without logits.
    pub fn sample(
        &mut self,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
    ) -> i32 {
        let sampler = Sampler {
            temperature,
            top_k,
            top_p,
            min_p,
        };
        if let Some(pending) = self.host.pending_draw.take() {
            if pending.here(self.pos(), self.native_generation(), &sampler, *rng) {
                return pending.token;
            }
        }
        let raw = self.raw.as_ptr();
        sample::with_row(self.shape.n_vocab as usize, |row| {
            // SAFETY: native copies at most `row.len()` floats into the row.
            let n =
                unsafe { ds4_bridge_session_copy_logits(raw, row.as_mut_ptr(), row.len() as i32) };
            if n <= 0 {
                return -1;
            }
            sample::draw(&row[..n as usize], &sampler, rng, [-1, -1])
        })
    }

    pub fn sample_excluding(
        &mut self,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        rng: &mut u64,
        excluded_id: i32,
    ) -> i32 {
        unsafe {
            ds4_bridge_session_sample_excluding(
                self.raw.as_ptr(),
                temperature,
                top_k,
                top_p,
                min_p,
                rng,
                excluded_id,
            )
        }
    }

    /// Bytes a snapshot of the current checkpoint would take, without taking it.
    pub fn payload_bytes(&self) -> u64 {
        unsafe { ds4_bridge_session_payload_bytes(self.raw.as_ptr()) }
    }

    pub fn save_snapshot(&self, snapshot: &mut SessionSnapshot) -> Result<()> {
        snapshot.host = None;
        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_bridge_session_save_snapshot(
                self.raw.as_ptr(),
                snapshot.raw.as_ptr(),
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        snapshot.host = Some(self.host.clone());
        Ok(())
    }

    pub fn load_snapshot(&mut self, snapshot: &SessionSnapshot) -> Result<()> {
        let saved = snapshot.host.as_ref().ok_or_else(|| Error {
            code: 1,
            message: "session snapshot is empty".into(),
        })?;
        if saved.family != self.host.family
            || saved.backend != self.host.backend
            || saved.ctx != self.host.ctx
            || saved.prefill_cap != self.host.prefill_cap
        {
            return Err(Error {
                code: 1,
                message: "session snapshot belongs to an incompatible session".into(),
            });
        }

        let mut err = [0u8; 512];
        let rc = unsafe {
            ds4_bridge_session_load_snapshot(
                self.raw.as_ptr(),
                snapshot.raw.as_ptr(),
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            self.host.clear_checkpoint_keep_generation();
            self.host.generation = self.native_generation();
            return Err(fail(rc, &err));
        }
        // What drafting measured belongs to the runtime, not to the restored
        // tokens.
        let gate = std::mem::take(&mut self.host.dspark_gate);
        let depth = std::mem::take(&mut self.host.draft_depth);
        self.host = saved.clone();
        self.host.dspark_gate = gate;
        self.host.draft_depth = depth;
        self.host.generation = self.native_generation();
        Ok(())
    }

    /// Native writes the full DSV4 file (header + tokens + GPU tail).
    /// Host re-reads the prefix and requires token identity to match the ledger.
    pub fn save_payload(&self, path: impl AsRef<Path>) -> Result<()> {
        self.save_payload_at(path, 0)
    }

    /// The same in place of what the file holds from `offset` on.
    pub fn save_payload_at(&self, path: impl AsRef<Path>, offset: u64) -> Result<()> {
        if !self.host.valid {
            return Err(Error {
                code: 1,
                message: "session has no valid checkpoint to save".into(),
            });
        }
        save_payload_checked(
            self.raw,
            path.as_ref(),
            offset,
            self.host.tokens(),
            self.host.family,
            self.host.ctx,
        )
    }

    /// Host validates the DSV4 prefix independently, then native restores the
    /// GPU/logits tail. Generation follows native (`ds4_session_load_payload`
    /// bumps it). Tokens come from the host-parsed prefix.
    pub fn load_payload(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let mut file = std::fs::File::open(path).map_err(|e| Error {
            code: 1,
            message: format!("failed to open session payload: {e}"),
        })?;
        let payload_bytes = file
            .metadata()
            .map_err(|e| Error {
                code: 1,
                message: format!("failed to measure session payload: {e}"),
            })?
            .len();
        let prefix = crate::payload::read_prefix_range(
            &mut file,
            0,
            payload_bytes,
            self.host.family,
            self.host.ctx,
        )
        .map_err(|e| Error {
            code: 1,
            message: e.to_string(),
        })?;
        let c_path = cstring_payload_path(path)?;
        let mut err = [0u8; 512];
        let generation_before = self.native_generation();
        let rc = unsafe {
            ds4_bridge_session_load_payload(
                self.raw.as_ptr(),
                c_path.as_ptr(),
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            let generation_after = self.native_generation();
            if generation_after != generation_before {
                self.host.clear_checkpoint_keep_generation();
            }
            self.host.generation = generation_after;
            return Err(fail(rc, &err));
        }
        self.host.apply_payload(&prefix).map_err(|e| Error {
            code: 1,
            message: e.message.to_string(),
        })?;
        self.host.generation = self.native_generation();
        Ok(())
    }

    /// Restore one DSV4 payload embedded in a larger file. Only the host
    /// prefix is read in Rust; the native loader consumes the bounded range.
    pub fn load_payload_range(
        &mut self,
        path: impl AsRef<Path>,
        offset: u64,
        length: u64,
    ) -> Result<()> {
        let path = path.as_ref();
        let mut file = std::fs::File::open(path).map_err(|e| Error {
            code: 1,
            message: format!("failed to open session payload range: {e}"),
        })?;
        let prefix = crate::payload::read_prefix_range(
            &mut file,
            offset,
            length,
            self.host.family,
            self.host.ctx,
        )
        .map_err(|e| Error {
            code: 1,
            message: e.to_string(),
        })?;
        let c_path = cstring_payload_path(path)?;
        let mut err = [0u8; 512];
        let generation_before = self.native_generation();
        let rc = unsafe {
            ds4_bridge_session_load_payload_range(
                self.raw.as_ptr(),
                c_path.as_ptr(),
                offset,
                length,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            let generation_after = self.native_generation();
            if generation_after != generation_before {
                self.host.clear_checkpoint_keep_generation();
            }
            self.host.generation = generation_after;
            return Err(fail(rc, &err));
        }
        self.host.apply_payload(&prefix).map_err(|e| Error {
            code: 1,
            message: e.message.to_string(),
        })?;
        self.host.generation = self.native_generation();
        Ok(())
    }

    /// Worker KV shard: native writes only the requested layer range.
    pub fn save_layer_payload(
        &self,
        path: impl AsRef<Path>,
        layer_start: u32,
        layer_end: u32,
    ) -> Result<()> {
        let c_path = cstring_payload_path(path.as_ref())?;
        let mut err = [0u8; 512];
        // SAFETY: [Category 8 — FFI] `raw` is a live session from create; path
        // is a NUL-terminated CString; err is a stack buffer whose length is
        // passed to native. The bridge does not retain the pointers.
        let rc = unsafe {
            ds4_bridge_session_save_layer_payload(
                self.raw.as_ptr(),
                c_path.as_ptr(),
                layer_start,
                layer_end,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        Ok(())
    }

    /// Restore one worker KV shard and replace the host token timeline.
    pub fn load_layer_payload(&mut self, req: LayerPayloadLoad<'_>) -> Result<()> {
        let n_tokens = u32::try_from(req.tokens.len()).map_err(|_| Error {
            code: 1,
            message: "layer payload token count exceeds u32".into(),
        })?;
        let c_path = cstring_payload_path(req.path)?;
        let mut err = [0u8; 512];
        // SAFETY: [Category 8 — FFI] session/path/err as in save_layer_payload.
        // `tokens` is borrowed for the call only; empty slices still yield a
        // non-null aligned pointer, matching the C `tokens != NULL` contract
        // when n_tokens == 0.
        let rc = unsafe {
            ds4_bridge_session_load_layer_payload(
                self.raw.as_ptr(),
                c_path.as_ptr(),
                req.payload_bytes,
                req.tokens.as_ptr(),
                n_tokens,
                req.layer_start,
                req.layer_end,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            return Err(fail(rc, &err));
        }
        self.host.replace_checkpoint(req.tokens);
        Ok(())
    }
}

/// Inputs for [`Session::eval_layer_slice`].
pub struct LayerSliceEval<'a> {
    pub tokens: &'a [i32],
    pub pos0: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub input_hc: Option<&'a [f32]>,
    pub output_hc: Option<&'a mut [f32]>,
    pub logits: Option<&'a mut [f32]>,
}

/// Inputs for [`Session::load_layer_payload`].
pub struct LayerPayloadLoad<'a> {
    pub path: &'a Path,
    pub payload_bytes: u64,
    pub tokens: &'a [i32],
    pub layer_start: u32,
    pub layer_end: u32,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: [Category 8 — FFI boundary]
        // `self.raw` is the unique owner from `ds4_bridge_session_create`,
        // or a test dangling pointer whose free is stubbed. Drop runs
        // once. C `ds4_session_free` is NULL-safe. `'m` forbids Model
        // Drop while this Session is live (session before model).
        unsafe { ds4_bridge_session_free(self.raw.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    #[test]
    fn named_mapping_keeps_ffi_paths() {
        let inventory = TensorInventory {
            shards: vec![
                tensors::ShardPlan {
                    path: "native.gguf".into(),
                    size: 128,
                    base: 0,
                },
                tensors::ShardPlan {
                    path: "expert.gguf".into(),
                    size: 512,
                    base: 4096,
                },
            ],
            tensors: Vec::new(),
            data_pos: 128,
            alignment: 128,
            page: 4096,
        };
        let mut legacy = pack_tensor_dir(&inventory, ShardMapping::Legacy).unwrap();
        let mut named = pack_tensor_dir(&inventory, ShardMapping::Named).unwrap();
        // Move the owner before use: the borrowed paths must remain valid for
        // the entire synchronous native open, including its map-plan walk.
        let mut moved = std::mem::replace(
            &mut named,
            pack_tensor_dir(&inventory, ShardMapping::Legacy).unwrap(),
        );
        // SAFETY: both FFI descriptors borrow allocations owned by these live
        // wrappers. Exactly n_shards entries were initialized by the packer.
        unsafe {
            assert_eq!((*legacy.as_c()).n_shards, 0);
            assert!((*legacy.as_c()).shards.is_null());
            let dir = &*moved.as_c();
            assert_eq!(dir.n_shards, 2);
            let parts = std::slice::from_raw_parts(dir.shards, dir.n_shards as usize);
            assert_eq!(
                std::ffi::CStr::from_ptr(parts[1].path).to_bytes(),
                b"expert.gguf"
            );
            assert_eq!((parts[1].size, parts[1].base), (512, 4096));
        }
    }

    #[test]
    fn glm_serial_budget_keeps_banks() {
        let req = ServingRequest {
            ctx: 8192,
            max_seqs: MaxSeqs::Fixed(2),
            prefix_reuse: PrefixReuse::Partial,
            ssd_streaming: true,
            ssd_streaming_cache_experts: Some(8230),
            native_chunk: Some(2048),
            ..ServingRequest::default()
        };
        let serial = glm_runtime_req(&req, 4096, MaxSeqs::Off);
        assert_eq!(serial.ctx, 4096);
        assert_eq!(serial.max_seqs, MaxSeqs::Off);
        assert_eq!(serial.prefix_reuse, PrefixReuse::Exact);
        assert_eq!(
            serial.ssd_streaming_cache_experts,
            req.ssd_streaming_cache_experts
        );
        assert_eq!(serial.native_chunk, req.native_chunk);

        let banked = glm_runtime_req(&req, 8192, MaxSeqs::Fixed(2));
        assert_eq!(banked.prefix_reuse, PrefixReuse::Partial);
        assert_eq!(req.prefix_reuse, PrefixReuse::Partial);
        assert_eq!(req.max_seqs, MaxSeqs::Fixed(2));
    }

    #[test]
    fn graph_fit_quote_copies_c_fields() {
        let raw = ds4_bridge_graph_fit_quote {
            fits: 1,
            fail_open: 0,
            need_bytes: 7_090_000_000,
            headroom_bytes: 256,
            avail_bytes: 5_460_000_000,
            deficit_bytes: 1_630_000_256,
        };
        let quote = GraphFitQuote::from_bridge(raw);
        assert!(quote.fits);
        assert!(!quote.fail_open);
        assert_eq!(quote.need_bytes, 7_090_000_000);
        assert_eq!(quote.headroom_bytes, 256);
        assert_eq!(quote.avail_bytes, 5_460_000_000);
        assert_eq!(quote.deficit_bytes, 1_630_000_256);
    }

    #[test]
    fn backend_codes_match_bridge_header() {
        assert_eq!(Backend::Cuda.to_c(), 0);
        assert_eq!(Backend::Metal.to_c(), 1);
        assert_eq!(Backend::Cpu.to_c(), 2);
    }

    #[test]
    fn inkling_open_contract() {
        let tuning = OpenTuning::default();
        assert!(inkling_open_check(Backend::Cuda, &tuning, None, None, None).is_ok());
        for backend in [Backend::Cpu, Backend::Metal] {
            assert!(inkling_open_check(backend, &tuning, None, None, None).is_err());
        }
        assert!(inkling_open_check(Backend::Cuda, &tuning, Some("mtp.gguf"), None, None).is_ok());
        assert!(
            inkling_open_check(Backend::Cuda, &tuning, None, Some("draft.gguf"), None).is_err()
        );
        for configured in [
            OpenTuning {
                steering_file: Some("direction.bin".into()),
                ..tuning.clone()
            },
            OpenTuning {
                steering_attn: 1.0,
                ..tuning.clone()
            },
            OpenTuning {
                steering_ffn: 1.0,
                ..tuning.clone()
            },
            OpenTuning {
                vision_path: Some("vision.gguf".into()),
                ..tuning.clone()
            },
        ] {
            assert!(inkling_open_check(Backend::Cuda, &configured, None, None, None).is_err());
        }
    }

    #[test]
    fn ling_open_contract() {
        let tuning = OpenTuning::default();
        assert!(ling_open_check(Backend::Cuda, &tuning, None, None).is_ok());
        assert!(ling_open_check(
            Backend::Cuda,
            &OpenTuning {
                vision_path: Some("vision.gguf".into()),
                ..tuning.clone()
            },
            None,
            None,
        )
        .is_ok());
        for backend in [Backend::Cpu, Backend::Metal] {
            assert!(ling_open_check(backend, &tuning, None, None).is_err());
        }
        assert!(ling_open_check(Backend::Cuda, &tuning, Some("draft.gguf"), None).is_err());
        for configured in [
            OpenTuning {
                steering_file: Some("direction.bin".into()),
                ..tuning.clone()
            },
            OpenTuning {
                steering_attn: 1.0,
                ..tuning.clone()
            },
            OpenTuning {
                steering_ffn: 1.0,
                ..tuning.clone()
            },
        ] {
            assert!(ling_open_check(Backend::Cuda, &configured, None, None).is_err());
        }
    }

    #[test]
    fn token_buffer_round_trip() {
        let mut buf = TokenBuffer::new();
        buf.push(1);
        buf.push(2);
        assert_eq!(buf.as_slice(), &[1, 2]);
        assert_eq!(buf.len(), 2);
    }

    #[test]
    fn token_buffer_insert_remove_truncate_match_c() {
        let mut buf = TokenBuffer::from_tokens(vec![1, 2, 3]);
        buf.insert(1, &[8, 9]);
        assert_eq!(buf.as_slice(), &[1, 8, 9, 2, 3]);
        buf.remove(1, 2);
        assert_eq!(buf.as_slice(), &[1, 2, 3]);
        buf.truncate(1);
        assert_eq!(buf.as_slice(), &[1]);
        buf.insert(8, &[4]);
        assert_eq!(buf.as_slice(), &[1, 4]);
        buf.remove(4, 2);
        assert_eq!(buf.as_slice(), &[1, 4]);
        buf.insert(0, &[]);
        assert_eq!(buf.as_slice(), &[1, 4]);
    }

    #[test]
    fn path_rejects_embedded_nul() {
        let err = cstring_path("a\0b").unwrap_err();
        assert_eq!(err.code, 1);
        assert!(err.message.contains("NUL"));
    }

    #[test]
    fn naive_open_contract() {
        let tuning = OpenTuning::default();
        assert!(naive_open_check(Backend::Cuda, &tuning, None, None, None).is_ok());
        for backend in [Backend::Cpu, Backend::Metal] {
            assert!(naive_open_check(backend, &tuning, None, None, None).is_err());
        }
        assert!(naive_open_check(Backend::Cuda, &tuning, Some("mtp"), None, None).is_err());
        assert!(naive_open_check(Backend::Cuda, &tuning, None, Some("draft"), None).is_ok());
        let excessive = open_tuning(&[ModelOpenOption::MtpDraftTokens(7)]).unwrap();
        assert!(naive_open_check(Backend::Cuda, &excessive, None, Some("draft"), None).is_err());
        for option in [
            ModelOpenOption::Vision("vision".into()),
            ModelOpenOption::SteeringFile("steering".into()),
        ] {
            let configured = open_tuning(&[option]).unwrap();
            assert!(naive_open_check(Backend::Cuda, &configured, None, None, None).is_err());
        }
    }

    #[test]
    fn model_open_tuning_matches_c_defaults_and_bounds() {
        let defaults = open_tuning(&[]).unwrap();
        assert!(!defaults.quality);
        assert!(!defaults.warm_weights);
        assert_eq!(defaults.power_percent, 100);

        let configured = open_tuning(&[
            ModelOpenOption::Quality,
            ModelOpenOption::WarmWeights,
            ModelOpenOption::PowerPercent(37),
            ModelOpenOption::Vision("vision.gguf".into()),
        ])
        .unwrap();
        assert!(configured.quality);
        assert!(configured.warm_weights);
        assert_eq!(configured.power_percent, 37);
        assert_eq!(configured.vision_path.as_deref(), Some("vision.gguf"));
        assert!(open_tuning(&[ModelOpenOption::PowerPercent(0)]).is_err());
        assert!(open_tuning(&[ModelOpenOption::PowerPercent(101)]).is_err());
        assert!(open_tuning(&[ModelOpenOption::Vision(String::new())]).is_err());
    }

    #[test]
    fn model_open_tuning_applies_directional_steering() {
        let defaults = open_tuning(&[]).unwrap();
        assert!(defaults.steering_file.is_none());
        assert_eq!(defaults.steering_attn, 0.0);
        assert_eq!(defaults.steering_ffn, 0.0);

        let configured = open_tuning(&[
            ModelOpenOption::SteeringFile("dirs.bin".into()),
            ModelOpenOption::SteeringAttn(0.5),
            ModelOpenOption::SteeringFfn(-1.25),
        ])
        .unwrap();
        assert_eq!(configured.steering_file.as_deref(), Some("dirs.bin"));
        assert_eq!(configured.steering_attn, 0.5);
        assert_eq!(configured.steering_ffn, -1.25);
        assert_eq!(
            open_tuning(&[ModelOpenOption::SteeringFfn(1.0)])
                .unwrap_err()
                .message,
            "directional steering needs --dir-steering-file"
        );
        assert!(open_tuning(&[ModelOpenOption::SteeringAttn(101.0)]).is_err());
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_session_ctx(s: *mut ds4_bridge_session) -> i32 {
        assert!(!s.is_null());
        4096
    }

    #[test]
    fn session_ctx_uses_host_ledger_not_native_scratch() {
        let session = std::mem::ManuallyDrop::new(Session {
            raw: NonNull::<ds4_bridge_session>::dangling(),
            shape: SHAPE_FLASH,
            host: SessionLedger::new(ModelFamily::DeepSeek4, SessionBackend::Cuda, 8192, 1),
            _model: PhantomData,
            _not_send: PhantomData,
        });

        assert_eq!(session.ctx(), 8192);
        assert_eq!(session.ctx(), session.host().ctx);
    }

    thread_local! {
        static AUDIT_SLICE_CALLS: Cell<u32> = const { Cell::new(0) };
        static AUDIT_VISION_CALLS: Cell<u32> = const { Cell::new(0) };
        static STEP_GENERATION: Cell<u64> = const { Cell::new(1) };
        static IQUEST_FAILURE: Cell<IQuestFailure> = const { Cell::new(IQuestFailure::Reject) };
        static GLM_TRIAL_CALLS: Cell<u32> = const { Cell::new(0) };
        static GLM_FIRST: Cell<i32> = const { Cell::new(0) };
        static GLM_KEEP: Cell<i32> = const { Cell::new(0) };
        static GEMMA_VERIFY: Cell<Option<(SpecVerifyFn, *mut std::ffi::c_void)>> = const { Cell::new(None) };
        static GEMMA_KEEP: Cell<i32> = const { Cell::new(0) };
        static SYNC_KEEP: Cell<i32> = const { Cell::new(-1) };
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum IQuestFailure {
        Reject,
        Trial,
        Commit,
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_session_generation(_s: *mut ds4_bridge_session) -> u64 {
        STEP_GENERATION.with(Cell::get)
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_session_sync(
        _s: *mut ds4_bridge_session,
        tokens: *const i32,
        n: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        // -1 models rejected input; -2 models failure after KV writes.
        if n > 0 && *tokens == -2 {
            STEP_GENERATION.with(|g| g.set(g.get() + 1));
        }
        1
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_gemma4_trial(
        _s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        if first < 0 {
            if first == -2 {
                STEP_GENERATION.with(|g| g.set(g.get() + 1));
            }
            return -1;
        }
        assert_eq!(first, 10);
        assert!(cap >= 3 && max >= 3);
        // The two draft tokens match their target rows.
        unsafe {
            std::ptr::copy_nonoverlapping([10, 11, 12].as_ptr(), tokens, 3);
            if let Some((verify, ud)) = GEMMA_VERIFY.with(Cell::get) {
                let mut rows = [[-80.0; 14]; 3];
                for (i, row) in rows.iter_mut().enumerate() {
                    row[11 + i] = 0.0;
                }
                verify(ud, rows[0].as_ptr(), 14, 14, tokens, 3, target);
            } else {
                std::ptr::copy_nonoverlapping([11, 12, 13].as_ptr(), target, 3);
            }
        }
        3
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_gemma4_commit(
        _s: *mut ds4_bridge_session,
        keep: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        GEMMA_KEEP.with(|value| value.set(keep));
        0
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_xing41_trial(
        _s: *mut ds4_bridge_session,
        first: i32,
        _max: i32,
        tokens: *mut i32,
        target: *mut i32,
        _cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        ds4_bridge_hy4_trial(_s, first, _max, tokens, target, _cap, _err, _errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_ernie_trial(
        _s: *mut ds4_bridge_session,
        first: i32,
        _max: i32,
        tokens: *mut i32,
        target: *mut i32,
        _cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        ds4_bridge_hy4_trial(_s, first, _max, tokens, target, _cap, _err, _errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_nemo_trial(
        _s: *mut ds4_bridge_session,
        first: i32,
        _max: i32,
        tokens: *mut i32,
        target: *mut i32,
        _cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        ds4_bridge_hy4_trial(_s, first, _max, tokens, target, _cap, _err, _errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_glm54_trial(
        _s: *mut ds4_bridge_session,
        first: i32,
        _max: i32,
        tokens: *mut i32,
        target: *mut i32,
        _cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        ds4_bridge_hy4_trial(_s, first, _max, tokens, target, _cap, _err, _errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_xing41_commit(
        _s: *mut ds4_bridge_session,
        _keep: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        ds4_bridge_hy4_commit(_s, _keep, _err, _errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_ernie_commit(
        _s: *mut ds4_bridge_session,
        _keep: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        ds4_bridge_hy4_commit(_s, _keep, _err, _errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_nemo_commit(
        _s: *mut ds4_bridge_session,
        _keep: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        ds4_bridge_hy4_commit(_s, _keep, _err, _errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_glm54_commit(
        _s: *mut ds4_bridge_session,
        _keep: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        ds4_bridge_hy4_commit(_s, _keep, _err, _errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_hy4_trial(
        _s: *mut ds4_bridge_session,
        first: i32,
        _max: i32,
        tokens: *mut i32,
        target: *mut i32,
        _cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        if first == 3 {
            // SAFETY: the tested wrapper supplies four live output slots.
            unsafe {
                *tokens = first;
                *target = 1;
            }
            return 1;
        }
        if first == -2 {
            STEP_GENERATION.with(|g| g.set(g.get() + 1));
        }
        -1
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_hy4_commit(
        _s: *mut ds4_bridge_session,
        _keep: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        STEP_GENERATION.with(|g| g.set(g.get() + 1));
        1
    }
    #[no_mangle]
    extern "C" fn ds4_bridge_step37_trial(
        _s: *mut ds4_bridge_session,
        first: i32,
        _max: i32,
        tokens: *mut i32,
        target: *mut i32,
        _cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        if first == 3 {
            // SAFETY: the tested wrapper supplies four live output slots.
            unsafe {
                *tokens = first;
                *target = 1;
            }
            return 1;
        }
        if first == -2 {
            STEP_GENERATION.with(|g| g.set(g.get() + 1));
        }
        -1
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_step37_commit(
        _s: *mut ds4_bridge_session,
        _keep: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        STEP_GENERATION.with(|g| g.set(g.get() + 1));
        1
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_iquest_trial(
        _s: *mut ds4_bridge_session,
        first: i32,
        _max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        match IQUEST_FAILURE.with(Cell::get) {
            IQuestFailure::Reject => -1,
            IQuestFailure::Trial => {
                // Native readback failure invalidates the checkpoint generation.
                STEP_GENERATION.with(|g| g.set(g.get() + 1));
                -1
            }
            IQuestFailure::Commit => {
                assert!(cap >= 1);
                // SAFETY: eval_iquest_argmax supplies live output arrays.
                unsafe {
                    *tokens = first;
                    *target = first + 1;
                }
                1
            }
        }
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_iquest_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_commit(s, keep, err, errlen)
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_glm53_trial(
        _s: *mut ds4_bridge_session,
        first: i32,
        _max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        assert_eq!(cap, 4);
        GLM_TRIAL_CALLS.with(|calls| calls.set(calls.get() + 1));
        GLM_FIRST.with(|value| value.set(first));
        if first < 0 {
            if first == -2 {
                STEP_GENERATION.with(|g| g.set(g.get() + 1));
            }
            return -1;
        }
        // SAFETY: The four-row host wrapper lends these arrays synchronously.
        unsafe {
            std::ptr::copy_nonoverlapping(
                [first, first + 1, first + 2, first + 3].as_ptr(),
                tokens,
                4,
            );
            std::ptr::copy_nonoverlapping(
                [first + 1, 99, first + 3, first + 4].as_ptr(),
                target,
                4,
            );
        }
        match first {
            3 => 1,
            30 => 5,
            _ => 4,
        }
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_glm53_commit(
        _s: *mut ds4_bridge_session,
        keep: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        GLM_KEEP.with(|value| value.set(keep));
        if GLM_FIRST.with(Cell::get) == 3 {
            STEP_GENERATION.with(|g| g.set(g.get() + 1));
            return 1;
        }
        0
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_session_set_spec_sampler(
        _s: *mut ds4_bridge_session,
        verify: Option<SpecVerifyFn>,
        ud: *mut std::ffi::c_void,
    ) -> i32 {
        GEMMA_VERIFY.with(|cb| cb.set(verify.map(|f| (f, ud))));
        0
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_ling31_trial(
        _s: *mut ds4_bridge_session,
        _first: i32,
        _max: i32,
        _tokens: *mut i32,
        _target: *mut i32,
        _cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        0
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_ling33_propose(
        _s: *mut ds4_bridge_session,
        _first: i32,
        _confidence: *mut f32,
        _cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        0
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_ling31_commit(
        _s: *mut ds4_bridge_session,
        _keep: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        1
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_eval_speculative_argmax(
        _s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        _eos: i32,
        accepted: *mut i32,
        cap: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        if first == 10 && max == 3 && cap >= 3 {
            // The combined native API commits the full matching prefix.
            unsafe { std::ptr::copy_nonoverlapping([10, 11, 12].as_ptr(), accepted, 3) };
            return 3;
        }
        -1
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_inkling_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_trial(s, first, max, tokens, target, cap, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_inkling_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_commit(s, keep, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_mimo2_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_trial(s, first, max, tokens, target, cap, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_naive_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_commit(s, keep, err, errlen)
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_naive_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_trial(s, first, max, tokens, target, cap, err, errlen)
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_agnes_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_trial(s, first, max, tokens, target, cap, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_agnes_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_commit(s, keep, err, errlen)
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_beam_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_trial(s, first, max, tokens, target, cap, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_beam_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_commit(s, keep, err, errlen)
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_minimax_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_trial(s, first, max, tokens, target, cap, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_minimax_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_commit(s, keep, err, errlen)
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_inkling2_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_trial(s, first, max, tokens, target, cap, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_inkling2_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_commit(s, keep, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_mimo2_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_commit(s, keep, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_session_sync_keep(
        _s: *mut ds4_bridge_session,
        _tokens: *const i32,
        _n_tokens: i32,
    ) -> i32 {
        SYNC_KEEP.with(Cell::get)
    }

    #[test]
    fn rewind_plan_takes_native_keep() {
        // Native counts its SWA ring from the newest row written, which an
        // earlier, longer branch may have set; the live length cannot.
        let mut session = audit_session(ModelFamily::Mimo2);
        let live: Vec<i32> = (0..2_000).collect();
        session.host.replace_checkpoint(&live);
        for keep in [0, 1_989] {
            SYNC_KEEP.with(|k| k.set(keep));
            let plan = session.last_plan(&live[..1_990]);
            assert_eq!((plan.start, plan.rebuild), (keep, keep == 0));
        }

        // An extension keeps the live rows without asking; an
        // extension-only family's rewind rebuilds.
        SYNC_KEEP.with(|k| k.set(-1));
        assert_eq!(session.last_plan(&[&live[..], &[7]].concat()).start, 2_000);
        let plan = session.last_plan(&live[..1_990]);
        assert_eq!((plan.start, plan.rebuild), (0, true));

        // Motif-3 rebuilds without a generation bump, but native bumps when
        // it resumes below the live rows: the host follows.
        let mut motif = audit_session(ModelFamily::Motif3);
        motif.host.replace_checkpoint(&live);
        for (keep, bump) in [(0, false), (1_989, true)] {
            SYNC_KEEP.with(|k| k.set(keep));
            assert_eq!(motif.last_plan(&live[..1_990]).bump, bump);
        }
        SYNC_KEEP.with(|k| k.set(-1));
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_mimo2_encode_vision(
        _s: *mut ds4_bridge_session,
        _patches: *const f32,
        _n: u32,
        _gh: u32,
        _gw: u32,
        _out: *mut f32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        AUDIT_VISION_CALLS.with(|calls| calls.set(calls.get() + 1));
        1
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_mimo2_encode_audio(
        _s: *mut ds4_bridge_session,
        _mel: *const f32,
        _frames: u32,
        _out: *mut f32,
        _cap: u32,
        _rows: *mut u32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        1
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_mimo2_sync_media(
        _s: *mut ds4_bridge_session,
        _tokens: *const i32,
        _n: i32,
        _starts: *const u32,
        _counts: *const u32,
        _rows: *const *const f32,
        _spans: u32,
        _tag: u64,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        1
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_dots3_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_trial(s, first, max, tokens, target, cap, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_dots3_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> i32 {
        ds4_bridge_step37_commit(s, keep, err, errlen)
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_eval(
        _s: *mut ds4_bridge_session,
        _token: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        1
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_session_invalidate(_s: *mut ds4_bridge_session) {
        STEP_GENERATION.with(|g| g.set(g.get() + 1));
    }

    thread_local! {
        static STEP_MEDIA_RESULT: Cell<i32> = const { Cell::new(0) };
        static STEP_MEDIA_CALLS: Cell<u32> = const { Cell::new(0) };
    }

    #[no_mangle]
    unsafe extern "C" fn ds4_bridge_sync_step37(
        _s: *mut ds4_bridge_session,
        tokens: *const i32,
        n: i32,
        crops: *const ds4_bridge_step37_pixels,
        count: u32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        STEP_MEDIA_CALLS.with(|c| c.set(c.get() + 1));
        assert_eq!(count, 1);
        assert_eq!(n, 172);
        assert_eq!(*tokens, 17);
        let crop = &*crops;
        assert_eq!(
            (crop.edge, crop.token_offset, crop.token_count),
            (728, 2, 169)
        );
        assert_eq!(crop.pixel_count, 3 * 728 * 728);
        // The synchronous borrow includes the complete CHW buffer.
        assert!((*crop.pixels.add(crop.pixel_count as usize - 1)).is_finite());
        let outcome = STEP_MEDIA_RESULT.with(Cell::get);
        if outcome != 1 {
            STEP_GENERATION.with(|g| g.set(g.get() + 1));
        }
        i32::from(outcome != 0)
    }

    #[test]
    fn step_media_reconciles_generation() {
        let mut encoded = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(3, 2, image::Rgb([90, 120, 30]))
            .write_to(&mut encoded, image::ImageFormat::Png)
            .unwrap();
        let bytes = encoded.into_inner();
        let mut ids = vec![17];
        ids.extend(step37::Step37Media::tokens(&bytes).unwrap());
        let tokens = TokenBuffer::from_tokens(ids);
        for outcome in [1, 2, 0] {
            STEP_GENERATION.with(|g| g.set(1));
            STEP_MEDIA_RESULT.with(|v| v.set(outcome));
            STEP_MEDIA_CALLS.with(|v| v.set(0));
            let mut session = std::mem::ManuallyDrop::new(Session {
                raw: NonNull::<ds4_bridge_session>::dangling(),
                shape: SHAPE_FLASH,
                host: SessionLedger::new(ModelFamily::Step37, SessionBackend::Cuda, 1024, 64),
                _model: PhantomData,
                _not_send: PhantomData,
            });
            session.host.replace_checkpoint(&[1, 2, 3]);
            assert!(session
                .sync_step37_media(
                    &tokens,
                    &[VisionInput {
                        data: &bytes,
                        token_offset: u32::MAX,
                    }]
                )
                .is_err());
            assert_eq!(STEP_MEDIA_CALLS.with(Cell::get), 0);
            assert_eq!(session.host.tokens(), &[1, 2, 3]);
            let result = session.sync_step37_media(
                &tokens,
                &[VisionInput {
                    data: &bytes,
                    token_offset: 1,
                }],
            );
            assert_eq!(result.is_ok(), outcome == 0);
            assert_eq!(STEP_MEDIA_CALLS.with(Cell::get), 1);
            assert_eq!(session.generation(), if outcome == 1 { 1 } else { 2 });
            assert_eq!(session.generation(), session.native_generation());
            assert_eq!(session.host.valid, outcome != 2);
            let expected = match outcome {
                0 => tokens.as_slice(),
                1 => &[1, 2, 3],
                _ => &[],
            };
            assert_eq!(session.host.tokens(), expected);
        }
    }

    #[test]
    fn gemma_commits_host_cut() {
        let sampled = Sampler {
            temperature: 0.8,
            top_p: 0.95,
            ..Sampler::GREEDY
        };
        for sampler in [Sampler::GREEDY, sampled] {
            let mut stream = None;
            for keep in 1..=3 {
                let mut session = std::mem::ManuallyDrop::new(Session {
                    raw: NonNull::<ds4_bridge_session>::dangling(),
                    shape: SHAPE_FLASH,
                    host: SessionLedger::new(ModelFamily::Gemma4Vq, SessionBackend::Cuda, 1024, 64),
                    _model: PhantomData,
                    _not_send: PhantomData,
                });
                session.host.replace_checkpoint(&[9]);
                let mut rng = 1;
                let accepted = session
                    .eval_speculative(10, 3, 99, sampler, &mut rng, &mut |p| {
                        assert_eq!(p, [10, 11, 12]);
                        keep
                    })
                    .unwrap();
                assert_eq!(accepted, [10, 11, 12][..keep]);
                assert_eq!(GEMMA_KEEP.with(Cell::get), keep as i32);
                assert_eq!(session.host.tokens(), &[9, 10, 11, 12][..keep + 1]);
                let pending = session.host.pending_draw.map(|draw| draw.token);
                assert_eq!(pending, (sampler == sampled && keep == 3).then_some(13));
                assert_eq!(rng != 1, sampler == sampled);
                assert_eq!(rng, *stream.get_or_insert(rng));
            }
        }
    }

    #[test]
    fn gemma_trial_error_invalidates_written_state() {
        for first in [-1, -2] {
            STEP_GENERATION.with(|g| g.set(1));
            let mut session = std::mem::ManuallyDrop::new(Session {
                raw: NonNull::<ds4_bridge_session>::dangling(),
                shape: SHAPE_FLASH,
                host: SessionLedger::new(ModelFamily::Gemma4Vq, SessionBackend::Cuda, 1024, 64),
                _model: PhantomData,
                _not_send: PhantomData,
            });
            session.host.replace_checkpoint(&[9]);
            assert!(session.eval_speculative_argmax(first, 3, 99).is_err());
            assert_eq!(session.host.valid, first == -1);
            assert_eq!(session.generation(), session.native_generation());
        }
    }

    #[test]
    fn step_mtp_errors_reconcile_generation_once() {
        for first in [-1, -2, 3] {
            STEP_GENERATION.with(|g| g.set(1));
            let mut session = std::mem::ManuallyDrop::new(Session {
                raw: NonNull::<ds4_bridge_session>::dangling(),
                shape: SHAPE_FLASH,
                host: SessionLedger::new(ModelFamily::Step37, SessionBackend::Cuda, 1024, 64),
                _model: PhantomData,
                _not_send: PhantomData,
            });
            session.host.replace_checkpoint(&[1, 2, 3]);
            assert!(session
                .eval_block_argmax::<4>(first, 4, 99, &mut |p| p.len())
                .is_err());
            assert_eq!(session.host.valid, first == -1);
            assert_eq!(session.generation(), session.native_generation());
            assert_eq!(session.generation(), if first == -1 { 1 } else { 2 });
            if first == -1 {
                assert_eq!(session.host.tokens(), &[1, 2, 3]);
            } else {
                assert!(session.host.tokens().is_empty());
            }
        }
    }

    fn iquest_error_ledger(failure: IQuestFailure) {
        STEP_GENERATION.with(|g| g.set(1));
        IQUEST_FAILURE.with(|mode| mode.set(failure));
        let mut session = std::mem::ManuallyDrop::new(Session {
            raw: NonNull::<ds4_bridge_session>::dangling(),
            shape: SHAPE_FLASH,
            host: SessionLedger::new(ModelFamily::IQuestQ1, SessionBackend::Cuda, 1024, 64),
            _model: PhantomData,
            _not_send: PhantomData,
        });
        let prefix = [1, 2, 3];
        session.host.replace_checkpoint(&prefix);
        session.host.mtp_draft_valid = true;
        assert!(session
            .eval_iquest_argmax(4, 4, 0, &mut |p| p.len())
            .is_err());
        assert_eq!(session.generation(), session.native_generation());

        if failure == IQuestFailure::Reject {
            // Rejected input before native mutation retains the reusable prefix.
            assert_eq!(session.generation(), 1);
            assert!(session.host().valid);
            assert!(session.host().mtp_draft_valid);
            assert_eq!(session.host().tokens(), &prefix);
            assert_eq!(session.last_plan(&[1, 2, 3, 4]).start, 3);
            return;
        }

        assert_eq!(session.generation(), 2);
        assert!(!session.host().valid);
        assert!(!session.host().mtp_draft_valid);
        assert!(session.host().tokens().is_empty());
        assert_eq!(session.pos(), 0);
        assert_eq!(session.host().common_prefix_with(&prefix), 0);
        let plan = session.last_plan(&[1, 2, 3, 4]);
        assert_eq!(plan.start, 0);
        assert!(plan.rebuild);

        // Invalid state cannot reach the native disk writer or survive a repeat
        // reconciliation as a reusable checkpoint from the old generation.
        let path = std::env::temp_dir().join(format!(
            "ds4-iquest-failed-save-{}-{failure:?}.kv",
            std::process::id()
        ));
        assert!(!path.exists());
        assert_eq!(
            session.save_payload(&path).unwrap_err().message,
            "session has no valid checkpoint to save"
        );
        assert!(!path.exists());
        session.step_failed();
        assert_eq!(session.generation(), 2);
        assert!(!session.host().valid);
    }

    #[test]
    fn iquest_trial_failure_ledger() {
        iquest_error_ledger(IQuestFailure::Trial);
    }

    #[test]
    fn iquest_commit_failure_ledger() {
        iquest_error_ledger(IQuestFailure::Commit);
    }

    #[test]
    fn iquest_rejected_trial_keeps() {
        iquest_error_ledger(IQuestFailure::Reject);
    }

    fn glm_mtp_ledger(family: ModelFamily) {
        for first in [10, -1, -2, 3, 30] {
            STEP_GENERATION.with(|value| value.set(1));
            GLM_TRIAL_CALLS.with(|value| value.set(0));
            GLM_KEEP.with(|value| value.set(0));
            let mut session = std::mem::ManuallyDrop::new(Session {
                raw: NonNull::<ds4_bridge_session>::dangling(),
                shape: SHAPE_FLASH,
                host: SessionLedger::new(family, SessionBackend::Cuda, 1024, 64),
                _model: PhantomData,
                _not_send: PhantomData,
            });
            session.host.replace_checkpoint(&[1, 2, 3]);
            let result = session.eval_speculative_argmax(first, 4, 99);
            assert_eq!(GLM_TRIAL_CALLS.with(Cell::get), 1);
            assert_eq!(session.generation(), session.native_generation());
            if first == 10 {
                assert_eq!(result.unwrap(), [10, 11]);
                assert_eq!(GLM_KEEP.with(Cell::get), 2);
                assert_eq!(session.host.tokens(), [1, 2, 3, 10, 11]);
                continue;
            }
            assert!(result.is_err());
            assert_eq!(session.host.valid, first == -1);
            if first == -1 {
                assert_eq!(session.host.tokens(), [1, 2, 3]);
            } else {
                assert!(session.host.tokens().is_empty());
            }
        }
    }

    #[test]
    fn glm_mtp_dispatch_ledger() {
        glm_mtp_ledger(ModelFamily::Glm53);
    }

    #[test]
    fn glm_vq_mtp_dispatch_ledger() {
        glm_mtp_ledger(ModelFamily::Glm53Vq);
    }

    #[test]
    fn glm_vq_mtp_draft_limit() {
        for draft in [1, 2, 3] {
            assert!(check_mtp_draft(ModelFamily::Glm53Vq, draft).is_ok());
        }
        for draft in [0, 4] {
            assert!(check_mtp_draft(ModelFamily::Glm53Vq, draft).is_err());
        }
    }

    #[test]
    fn dots3_mtp_errors_follow_native_generation() {
        for first in [-1, -2, 3] {
            STEP_GENERATION.with(|g| g.set(1));
            let mut session = std::mem::ManuallyDrop::new(Session {
                raw: NonNull::<ds4_bridge_session>::dangling(),
                shape: SHAPE_FLASH,
                host: SessionLedger::new(ModelFamily::Dots3Note, SessionBackend::Cuda, 1024, 64),
                _model: PhantomData,
                _not_send: PhantomData,
            });
            session.host.replace_checkpoint(&[1, 2, 3]);
            assert!(session
                .eval_dots3_argmax(first, 4, 99, &mut |p| p.len())
                .is_err());
            assert_eq!(session.host.valid, first == -1);
            assert_eq!(session.generation(), session.native_generation());
            assert_eq!(session.generation(), if first == -1 { 1 } else { 2 });
            assert_eq!(
                session.host.tokens(),
                if first == -1 { &[1, 2, 3][..] } else { &[] }
            );
        }
    }

    #[test]
    fn dots3_sync_errors_follow_native_generation() {
        STEP_GENERATION.with(|g| g.set(1));
        let mut session = std::mem::ManuallyDrop::new(Session {
            raw: NonNull::<ds4_bridge_session>::dangling(),
            shape: SHAPE_FLASH,
            host: SessionLedger::new(ModelFamily::Dots3Note, SessionBackend::Cuda, 1024, 64),
            _model: PhantomData,
            _not_send: PhantomData,
        });
        session.host.replace_checkpoint(&[1, 2, 3]);
        assert!(session.sync(&TokenBuffer::from_tokens(vec![-1])).is_err());
        assert!(session.host.valid);
        assert_eq!(session.generation(), 1);
        assert!(session.sync(&TokenBuffer::from_tokens(vec![-2])).is_err());
        assert!(!session.host.valid);
        assert!(session.host.tokens().is_empty());
        assert_eq!(session.generation(), session.native_generation());
    }

    #[test]
    fn step_sync_error_preserves_only_untouched_state() {
        STEP_GENERATION.with(|g| g.set(1));
        let mut session = std::mem::ManuallyDrop::new(Session {
            raw: NonNull::<ds4_bridge_session>::dangling(),
            shape: SHAPE_FLASH,
            host: SessionLedger::new(ModelFamily::Step37, SessionBackend::Cuda, 1024, 64),
            _model: PhantomData,
            _not_send: PhantomData,
        });
        session.host.replace_checkpoint(&[1, 2, 3]);
        assert!(session.sync(&TokenBuffer::from_tokens(vec![-1])).is_err());
        assert!(session.host.valid);
        assert_eq!(session.host.tokens(), &[1, 2, 3]);
        assert_eq!(session.generation(), 1);
        assert!(session.sync(&TokenBuffer::from_tokens(vec![-2])).is_err());
        assert!(!session.host.valid);
        assert!(session.host.tokens().is_empty());
        assert_eq!(session.generation(), 2);
    }

    #[test]
    fn ledger_ctx_adopts_native_effective_only_at_create_boundary() {
        assert_eq!(ledger_ctx(8192, 4096), 4096);
        assert_eq!(ledger_ctx(8192, 0), 8192);
        assert_eq!(ledger_ctx(8192, -1), 8192);
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_session_eval_layer_slice(
        s: *mut ds4_bridge_session,
        _tokens: *const i32,
        _n_tokens: u32,
        _pos0: u32,
        _layer_start: u32,
        _layer_end: u32,
        _input_hc: *const f32,
        _output_hc: *mut f32,
        _output_logits: i32,
        _logits: *mut f32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        AUDIT_SLICE_CALLS.with(|calls| calls.set(calls.get() + 1));
        i32::from(s.is_null())
    }

    fn audit_session(family: ModelFamily) -> std::mem::ManuallyDrop<Session<'static>> {
        std::mem::ManuallyDrop::new(Session {
            raw: NonNull::<ds4_bridge_session>::dangling(),
            shape: SHAPE_FLASH,
            host: SessionLedger::new(family, SessionBackend::Cuda, 4096, 64),
            _model: PhantomData,
            _not_send: PhantomData,
        })
    }

    #[test]
    fn audit_slice_bounds() {
        let mut session = audit_session(ModelFamily::DeepSeek4);
        for buffer in 0..3 {
            AUDIT_SLICE_CALLS.with(|calls| calls.set(0));
            let mut out = [0.0];
            let mut logits = [0.0];
            let result = session.eval_layer_slice(LayerSliceEval {
                tokens: &[1, 2],
                pos0: 0,
                layer_start: 0,
                layer_end: 42,
                input_hc: (buffer == 0).then_some(&[0.0][..]),
                output_hc: (buffer == 1).then_some(&mut out[..]),
                logits: (buffer == 2).then_some(&mut logits[..]),
            });
            assert!(result.is_err(), "buffer {buffer}");
            assert_eq!(AUDIT_SLICE_CALLS.with(Cell::get), 0);
        }
        session.shape.n_hc = u32::MAX;
        session.shape.n_embd = u32::MAX;
        assert!(session
            .eval_layer_slice(LayerSliceEval {
                tokens: &[1, 2],
                pos0: 0,
                layer_start: 0,
                layer_end: 42,
                input_hc: None,
                output_hc: None,
                logits: None,
            })
            .is_err());
        assert_eq!(AUDIT_SLICE_CALLS.with(Cell::get), 0);

        session.shape.n_hc = 2;
        session.shape.n_embd = 3;
        session.shape.n_vocab = 5;
        let mut hidden = [0.0; 12];
        let mut logits = [0.0; 5];
        session
            .eval_layer_slice(LayerSliceEval {
                tokens: &[1, 2],
                pos0: 0,
                layer_start: 0,
                layer_end: 42,
                input_hc: Some(&[0.0; 12]),
                output_hc: Some(&mut hidden),
                logits: Some(&mut logits),
            })
            .unwrap();
        assert_eq!(AUDIT_SLICE_CALLS.with(Cell::get), 1);
    }

    #[test]
    fn audit_visual_bounds() {
        let session = audit_session(ModelFamily::Mimo2);
        let patches = vec![0.0; 4 * 1536];
        for (data, h, w, tokens) in [
            (&patches[..1], 2, 2, 1),
            (&patches[..], 2, 2, 0),
            (&patches[..], 3, 2, 1),
            (&patches[..], 0, 2, 1),
            (&patches[..], u32::MAX, u32::MAX, 1),
        ] {
            AUDIT_VISION_CALLS.with(|calls| calls.set(0));
            assert!(session.encode_mimo_vision(data, h, w, tokens).is_err());
            assert_eq!(AUDIT_VISION_CALLS.with(Cell::get), 0);
        }
        AUDIT_VISION_CALLS.with(|calls| calls.set(0));
        // The stub rejects the call, but valid geometry must reach it.
        assert!(session.encode_mimo_vision(&patches, 2, 2, 1).is_err());
        assert_eq!(AUDIT_VISION_CALLS.with(Cell::get), 1);
    }

    #[test]
    fn audit_family_failure_state() {
        for family in [
            ModelFamily::NaiveN05,
            ModelFamily::Ling31Vq,
            ModelFamily::BeamVq,
            ModelFamily::MinimaxVq,
            ModelFamily::Axk2Vq,
            ModelFamily::K2hVq,
        ] {
            let mut session = audit_session(family);
            session.host.replace_checkpoint(&[1, 2]);
            STEP_GENERATION.with(|generation| generation.set(1));
            assert!(session.sync(&TokenBuffer::from_tokens(vec![-1])).is_err());
            assert!(session.host.valid);
            assert!(session.sync(&TokenBuffer::from_tokens(vec![-2])).is_err());
            assert!(!session.host.valid, "{family:?}");
            assert!(session.host.tokens().is_empty());
            assert_eq!(session.generation(), 2);
        }
    }

    #[test]
    fn eval_layer_slice_extends_host_timeline_from_pos0() {
        let mut session = std::mem::ManuallyDrop::new(Session {
            raw: NonNull::<ds4_bridge_session>::dangling(),
            shape: SHAPE_FLASH,
            host: SessionLedger::new(ModelFamily::DeepSeek4, SessionBackend::Cuda, 4096, 1),
            _model: PhantomData,
            _not_send: PhantomData,
        });
        session.host.replace_checkpoint(&[1, 2, 3]);
        session
            .eval_layer_slice(LayerSliceEval {
                tokens: &[4, 5],
                pos0: 2,
                layer_start: 20,
                layer_end: 42,
                input_hc: None,
                output_hc: None,
                logits: None,
            })
            .unwrap();
        assert_eq!(session.host().tokens(), &[1, 2, 4, 5]);
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_session_layer_slice_reset(
        s: *mut ds4_bridge_session,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        i32::from(s.is_null())
    }

    #[test]
    fn layer_slice_reset_clears_host_timeline() {
        let mut session = std::mem::ManuallyDrop::new(Session {
            raw: NonNull::<ds4_bridge_session>::dangling(),
            shape: SHAPE_FLASH,
            host: SessionLedger::new(ModelFamily::DeepSeek4, SessionBackend::Cuda, 4096, 1),
            _model: PhantomData,
            _not_send: PhantomData,
        });
        session.host.replace_checkpoint(&[1, 2, 3]);
        session.layer_slice_reset().unwrap();
        assert!(session.host().tokens().is_empty());
        assert_eq!(session.host().live_len(), 0);
    }

    #[test]
    fn load_layer_payload_replaces_host_checkpoint() {
        let mut session = std::mem::ManuallyDrop::new(Session {
            raw: NonNull::<ds4_bridge_session>::dangling(),
            shape: SHAPE_FLASH,
            host: SessionLedger::new(ModelFamily::DeepSeek4, SessionBackend::Cuda, 4096, 1),
            _model: PhantomData,
            _not_send: PhantomData,
        });
        let path = std::env::temp_dir().join(format!(
            "ds4-layer-payload-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::write(&path, b"x").unwrap();
        session
            .load_layer_payload(LayerPayloadLoad {
                path: &path,
                payload_bytes: 1,
                tokens: &[9, 8],
                layer_start: 0,
                layer_end: 1,
            })
            .unwrap();
        assert_eq!(session.host().tokens(), &[9, 8]);
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn payload_path_preserves_non_utf8_bytes() {
        use std::os::unix::ffi::OsStringExt as _;

        let raw = b"/tmp/ds4-payload-\xff".to_vec();
        let path = std::path::PathBuf::from(std::ffi::OsString::from_vec(raw.clone()));

        let c_path = cstring_payload_path(&path).unwrap();
        assert_eq!(c_path.as_bytes(), raw);
    }

    #[cfg(unix)]
    #[test]
    fn payload_path_rejects_embedded_nul_with_specific_error() {
        use std::os::unix::ffi::OsStringExt as _;

        let path = std::path::PathBuf::from(std::ffi::OsString::from_vec(
            b"/tmp/ds4-payload-\0suffix".to_vec(),
        ));

        let err = cstring_payload_path(&path).unwrap_err();
        assert_eq!(err.code, 1);
        assert_eq!(err.message, "payload path contains NUL");
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum DestroyKind {
        Session,
        SiblingMtp,
        SiblingDspark,
        Base,
    }

    fn c_destroy_order(
        has_session: bool,
        mtp_ready: bool,
        dspark_ready: bool,
    ) -> [Option<DestroyKind>; 4] {
        let mut steps = [None; 4];
        let mut i = 0usize;
        if has_session {
            steps[i] = Some(DestroyKind::Session);
            i += 1;
        }
        if mtp_ready {
            steps[i] = Some(DestroyKind::SiblingMtp);
            i += 1;
        }
        if dspark_ready {
            steps[i] = Some(DestroyKind::SiblingDspark);
            i += 1;
        }
        steps[i] = Some(DestroyKind::Base);
        steps
    }

    thread_local! {
        static SESSION_FREE: Cell<u32> = const { Cell::new(0) };
        static MODEL_FREE: Cell<u32> = const { Cell::new(0) };
        static DESTROY_LOG: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_session_free(_s: *mut ds4_bridge_session) {
        SESSION_FREE.with(|c| c.set(c.get() + 1));
        DESTROY_LOG.with(|log| log.borrow_mut().push("session"));
    }

    #[no_mangle]
    extern "C" fn ds4_bridge_model_free(_m: *mut ds4_bridge_model) {
        MODEL_FREE.with(|c| c.set(c.get() + 1));
        DESTROY_LOG.with(|log| log.borrow_mut().push("model"));
    }

    fn reset_destroy_stubs() {
        SESSION_FREE.with(|c| c.set(0));
        MODEL_FREE.with(|c| c.set(0));
        DESTROY_LOG.with(|log| log.borrow_mut().clear());
    }

    #[test]
    fn c_destroy_order_session_before_model_siblings_before_base() {
        assert_eq!(
            c_destroy_order(true, true, true),
            [
                Some(DestroyKind::Session),
                Some(DestroyKind::SiblingMtp),
                Some(DestroyKind::SiblingDspark),
                Some(DestroyKind::Base),
            ]
        );
        assert_eq!(
            c_destroy_order(true, false, false),
            [
                Some(DestroyKind::Session),
                Some(DestroyKind::Base),
                None,
                None,
            ]
        );
        assert_eq!(
            c_destroy_order(false, true, false),
            [
                Some(DestroyKind::SiblingMtp),
                Some(DestroyKind::Base),
                None,
                None,
            ]
        );
    }

    #[test]
    fn drop_order_session_before_model_via_stub_counters() {
        reset_destroy_stubs();
        let session = Session {
            raw: NonNull::<ds4_bridge_session>::dangling(),
            shape: SHAPE_FLASH,
            host: SessionLedger::new(ModelFamily::DeepSeek4, SessionBackend::Cuda, 4096, 1),
            _model: PhantomData,
            _not_send: PhantomData,
        };
        drop(session);
        drop_model_native(NonNull::<ds4_bridge_model>::dangling());
        assert_eq!(SESSION_FREE.with(Cell::get), 1);
        assert_eq!(MODEL_FREE.with(Cell::get), 1);
        DESTROY_LOG.with(|log| {
            assert_eq!(*log.borrow(), ["session", "model"]);
        });
    }
}
