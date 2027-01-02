//! The only unsafe Rust boundary onto the existing ds4 native runtime.
//!
//! Bindings cover `native/bridge/ds4_bridge.h` plus the platform libc numeric
//! parsers needed to preserve frozen C environment-variable semantics. Do not
//! bindgen `ds4.h`.

#![allow(non_camel_case_types)]

pub mod h3_device;
pub mod h3_dit;
pub mod h3_text;
pub mod h3_vision;

use std::ffi::CString;
use std::os::raw::{c_char, c_float, c_int, c_void};
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(unix)]
use std::{io, net::TcpStream, os::fd::AsRawFd};

unsafe extern "C" {
    fn atoi(value: *const c_char) -> c_int;
    fn strtoull(value: *const c_char, end: *mut *mut c_char, base: c_int) -> u64;
    fn atof(value: *const c_char) -> f64;
    #[cfg(unix)]
    fn signal(sig: c_int, handler: usize) -> usize;
    #[cfg(unix)]
    fn _exit(status: c_int) -> !;
}

#[cfg(unix)]
static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn stop_signal_handler(_signal: c_int) {
    if STOP_REQUESTED.swap(true, Ordering::Relaxed) {
        unsafe { _exit(130) }
    }
}

#[cfg(unix)]
pub fn install_stop_handlers() -> bool {
    STOP_REQUESTED.store(false, Ordering::Relaxed);
    unsafe {
        let handler = stop_signal_handler as *const () as usize;
        signal(2, handler) != usize::MAX && signal(15, handler) != usize::MAX
    }
}

#[cfg(not(unix))]
pub fn install_stop_handlers() -> bool {
    true
}

#[cfg(unix)]
pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::Relaxed)
}

#[cfg(not(unix))]
pub fn stop_requested() -> bool {
    false
}

pub fn libc_atoi(value: &[u8]) -> i32 {
    CString::new(value).map_or(0, |value| unsafe { atoi(value.as_ptr()) })
}

pub fn libc_strtoull10(value: &[u8]) -> u64 {
    CString::new(value).map_or(0, |value| unsafe {
        strtoull(value.as_ptr(), std::ptr::null_mut(), 10)
    })
}

pub fn libc_atof(value: &[u8]) -> f64 {
    CString::new(value).map_or(0.0, |value| unsafe { atof(value.as_ptr()) })
}

#[cfg(unix)]
pub fn set_socket_send_buffer(stream: &TcpStream, bytes: i32) -> io::Result<()> {
    if bytes <= 0 {
        return Ok(());
    }
    let rc = unsafe {
        libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_SNDBUF,
            (&bytes as *const i32).cast(),
            std::mem::size_of::<i32>() as libc::socklen_t,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(not(unix))]
pub fn set_socket_send_buffer(_stream: &std::net::TcpStream, _bytes: i32) -> std::io::Result<()> {
    Ok(())
}

#[repr(C)]
pub struct ds4_bridge_model {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct ds4_bridge_session {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct ds4_bridge_snapshot {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct ds4_bridge_batch_ctx {
    _opaque: [u8; 0],
}

pub type ds4_bridge_prefill_fn = Option<unsafe extern "C" fn(*mut c_void, i32, i32)>;

/* V4.1 (ds41) callbacks (native/bridge/ds4_bridge.h): the rows provider fills
 * the pinned raw rows for the exact block the forward runs (dst[k] is engram
 * layer k's buffer); emit returns nonzero to stop; progress returns nonzero
 * to abort the prefill. */
pub type ds4_bridge_v41_rows_fn =
    Option<unsafe extern "C" fn(u32, *const i32, c_int, *const *mut u8, *mut c_void) -> c_int>;
/* P2: the per-layer collect hook — the native forward calls it at each
 * engram layer (the engine's v41_ejob_wait call site, core_v41_engram.c:441)
 * and only then uploads the layer's rows; nonzero refuses the block. */
pub type ds4_bridge_v41_wait_fn = Option<unsafe extern "C" fn(c_int, *mut c_void) -> c_int>;
/* The cross-block prefetch hook: the chunk loop declares the next prefill
 * block before running the current one (ds41_forward.h's
 * ds41_engram_feed.prefetch_next); nonzero refuses the run. */
pub type ds4_bridge_v41_next_fn =
    Option<unsafe extern "C" fn(u32, *const i32, c_int, *mut c_void) -> c_int>;
/* Join/drain all provider writes before native buffers are released, even
 * after a forward error. Nonzero reports failure after writes have ended. */
pub type ds4_bridge_v41_drain_fn = Option<unsafe extern "C" fn(*mut c_void) -> c_int>;
pub type ds4_bridge_v41_emit_fn = Option<unsafe extern "C" fn(i32, *mut c_void) -> c_int>;
pub type ds4_bridge_v41_progress_fn =
    Option<unsafe extern "C" fn(*mut c_void, *const c_char, i32, i32) -> c_int>;

/* The decode-sampling face (native/bridge/ds4_bridge.h): the engine's
 * ds4_decode_sampling layout (ds4_v41_api.h:69-75).  All-zero = bare argmax;
 * a NULL pointer to the setter resets to that.  greedy_fn/greedy_ud: the
 * engine's tool-syntax greedy hook (the engine's c6e2706; the Rust host
 * answers through the ds4-server accumulator). */
pub type ds4_bridge_v41_greedy_fn =
    Option<unsafe extern "C" fn(*mut c_void, *const i32, u32) -> c_int>;
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ds4_bridge_v41_sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: c_int,
    pub seed: u64,
    pub freq_penalty: f32,
    pub presence_penalty: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: c_int,
    pub greedy_fn: ds4_bridge_v41_greedy_fn,
    pub greedy_ud: *mut c_void,
}

/* The request's images (native/bridge/ds4_bridge.h; the engine's
 * ds4_v41_images, core_v41.h:409-417).  The Rust host owns preprocessing and
 * prompt expansion; patches and row_of are borrowed for the duration of the
 * generate call only.  A text request passes a NULL pointer. */
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_v41_image {
    pub patches: *const f32,
    pub patches_len: u64,
    pub n_vit_h: u32,
    pub n_vit_w: u32,
    pub n_llm_h: u32,
    pub n_llm_w: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_v41_images {
    pub img: *const ds4_bridge_v41_image,
    pub n: c_int,
    pub row_of: *const i32,
    pub sig_of: *const u64,
    pub np: u32,
    pub n_rows: u32,
}

pub type ds4_bridge_backend = c_int;

pub const DS4_BRIDGE_BACKEND_CUDA: ds4_bridge_backend = 0;
pub const DS4_BRIDGE_BACKEND_METAL: ds4_bridge_backend = 1;
pub const DS4_BRIDGE_BACKEND_CPU: ds4_bridge_backend = 2;

pub const DS4_BRIDGE_DISTRIBUTED_NONE: c_int = 0;
pub const DS4_BRIDGE_DISTRIBUTED_COORDINATOR: c_int = 1;
pub const DS4_BRIDGE_DISTRIBUTED_WORKER: c_int = 2;

pub const DS4_BRIDGE_MAX_DIMS: usize = 8;
pub const DS4_BRIDGE_MEMC_COUNT: usize = 17;
pub const DS4_BRIDGE_MEMD_COUNT: usize = 2;

/// Which checkpoint a V4.1 disk payload carries; the native v41_kv_class
/// (ds4_ds41_kvreuse.inc), pinned by the C gate's static assert.
/// DS4_BRIDGE_V41_KV_CLASS_PROMPT is the reference's boundary checkpoint
/// (its reasons "cold" and "continued"); DS4_BRIDGE_V41_KV_CLASS_TURN is the
/// live frontier the run left, the class the reference stores under "evict"
/// and "shutdown".
pub const DS4_BRIDGE_V41_KV_CLASS_PROMPT: c_int = 0;
pub const DS4_BRIDGE_V41_KV_CLASS_TURN: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_token_score {
    pub id: i32,
    pub logit: c_float,
    pub logprob: c_float,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_distributed_options {
    pub role: i32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub has_output: i32,
    pub listen_host: *const c_char,
    pub listen_port: i32,
    pub coordinator_host: *const c_char,
    pub coordinator_port: i32,
    pub prefill_chunk: u32,
    pub prefill_window: u32,
    pub activation_bits: u32,
    pub debug: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_spec_metrics {
    pub drafts: u64,
    pub hits: u64,
    pub quench: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_mem_cell {
    pub requested: u64,
    pub committed: u64,
    pub freed_requested: u64,
    pub freed_committed: u64,
    pub alloc_calls: u64,
    pub free_calls: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_mem_census {
    pub supported: i32,
    pub faults: u64,
    pub epoch: u64,
    pub torn_fallbacks: u64,
    pub cells: [[ds4_bridge_mem_cell; DS4_BRIDGE_MEMD_COUNT]; DS4_BRIDGE_MEMC_COUNT],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_mem_observe {
    pub status: i32,
    pub source: i32,
    pub free_bytes: u64,
    pub total_bytes: u64,
    pub cuda_free_bytes: u64,
    pub meminfo_avail_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_qwen_image_input {
    pub data: *const u8,
    pub data_len: usize,
    pub token_offset: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    /// Host packer, called once native admitted the request; data unused.
    pub pack: Option<unsafe extern "C" fn(*mut c_void, *mut f32, u64) -> c_int>,
    pub pack_ud: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_vision_input {
    pub data: *const u8,
    pub data_len: usize,
    pub token_offset: u32,
    pub patches: *const f32,
    pub grid_h: u32,
    pub grid_w: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_inkling_pixels {
    pub pixels: *const f32,
    pub pixel_count: u64,
    pub token_offset: u32,
    pub token_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_step37_pixels {
    pub pixels: *const f32,
    pub pixel_count: u64,
    pub token_offset: u32,
    pub token_count: u32,
    pub edge: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_ling32_span {
    pub first: *const u8,
    pub second: *const u8,
    pub norm: *const f32,
    pub id: u64,
    pub token_offset: u32,
    pub grid_h: u32,
    pub grid_w: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_inkling_audio {
    pub codes: *const i32,
    pub code_count: u64,
    pub token_offset: u32,
    pub token_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ds4_bridge_graph_fit_quote {
    pub fits: i32,
    pub fail_open: i32,
    pub need_bytes: u64,
    pub headroom_bytes: u64,
    pub avail_bytes: u64,
    pub deficit_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_bind_slot {
    pub name: *const c_char,
    pub required: u32,
    pub ndim: u32,
    pub dim: [u64; DS4_BRIDGE_MAX_DIMS],
    pub r#type: u32,
    pub rel_offset: u64,
    pub abs_offset: u64,
    pub bytes: u64,
    pub shard: u32,
    pub found: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_shard {
    pub path: *const c_char,
    pub size: u64,
    pub base: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_bind_plan {
    pub n_slots: u32,
    pub slots: *const ds4_bridge_bind_slot,
    pub n_shards: u32,
    pub shards: *const ds4_bridge_shard,
    pub data_pos: u64,
    pub alignment: u64,
    pub page: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_model_open_options {
    pub model_path: *const c_char,
    pub vision_path: *const c_char,
    pub backend: c_int,
    pub n_threads: c_int,
    pub defer_boot_prewarm: c_int,
    pub power_percent: i32,
    pub warm_weights: i32,
    pub quality: i32,
    pub ssd_streaming: i32,
    pub ssd_streaming_cold: i32,
    pub ssd_streaming_cache_experts: u32,
    pub ssd_streaming_cache_bytes: u64,
    pub plan: *const ds4_bridge_bind_plan,
    pub tensors: *const ds4_host_tensor_dir,
    pub shape: *const ds4_host_shape,
    pub vocab: *const ds4_host_vocab,
    pub bind: *const ds4_host_bind_map,
    pub mtp_path: *const c_char,
    pub dspark_path: *const c_char,
    pub mtp_bind: *const ds4_host_bind_map,
    pub dspark_bind: *const ds4_host_bind_map,
    pub mtp_draft_tokens: i32,
    pub mtp_margin: c_float,
    pub directional_steering_file: *const c_char,
    pub directional_steering_attn: c_float,
    pub directional_steering_ffn: c_float,
    pub ple: *const ds4_host_ple,
    pub mem: *const ds4_host_mem_policy,
    pub audio_path: *const c_char,
    pub vision_tensors: *const ds4_host_tensor_dir,
    pub audio_tensors: *const ds4_host_tensor_dir,
    pub mtp_tensors: *const ds4_host_tensor_dir,
    pub dspark_tensors: *const ds4_host_tensor_dir,
    pub hy4: *const ds4_host_hy4,
    pub expert_usage: *const u64,
}

#[repr(C)]
pub struct ds4_hy4_span {
    pub start: u32,
    pub frames: u32,
    pub height: u32,
    pub width: u32,
    pub token: i32,
    pub features: *const f32,
}

#[repr(C)]
pub struct ds4_host_hy4 {
    pub user: *mut c_void,
    pub rows: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const i32,
            u32,
            *const i32,
            u32,
            u32,
            u32,
            *mut u8,
            usize,
        ) -> c_int,
    >,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_shape {
    pub variant: u32,
    pub n_compress: u32,
    pub compress: *const u32,
    /* DeepSeek V4.1 wiring; mirrors native/bridge/ds4_host_load.h.  Borrowed,
     * valid for the open call; NULL/0 for every other variant. */
    pub v41_kv_source: *const u8,
    pub v41_index_source: *const u8,
    pub v41_kv_source_of: *const i16,
    pub v41_index_source_of: *const i16,
    pub v41_engram_index_of: *const i16,
    pub v41_n_engram: u32,
    pub v41_engram_layers: *const i32,
    pub v41_engram_max_ngram: u32,
    pub v41_engram_heads: u32,
    pub v41_engram_head_dim: u32,
    pub v41_engram_pad: u32,
    pub v41_candidate_source_layer: i32,
    pub v41_candidate_topk_blocks: i32,
    pub v41_candidate_block_size: i32,
    pub v41_mtp_towers: u32,
    pub v41_mtp_experts: u32,
    /* P4-3: per-engram-layer table wiring (row count, the two plane offsets
     * in the shard, the shard path).  Borrowed for the open call. */
    pub v41_engram_rows: *const u64,
    pub v41_engram_weight_off: *const u64,
    pub v41_engram_scale_off: *const u64,
    pub v41_engram_table_path: *const *const c_char,
    /* P5: the draft parameters; block == 0 = the drafter stays unarmed and
     * the rest is ignored.  v41_mtp_target is borrowed, v41_n_mtp_target
     * entries. */
    pub v41_mtp_block: u32,
    pub v41_mtp_used: u32,
    pub v41_mtp_noise_id: u32,
    pub v41_mtp_markov_rank: u32,
    pub v41_n_mtp_target: u32,
    pub v41_mtp_target: *const i16,
    /* P5.4: context length + the engram vocab pair (deepseek4.context_length,
     * .engram.vocab_size, .engram.compressed_vocab_size; the native refuses
     * ctx == 0). */
    pub v41_ctx: u32,
    pub v41_engram_vocab: u32,
    pub v41_engram_cvocab: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_str {
    pub ptr: *const c_char,
    pub len: u64,
}

pub const DS4_HOST_MAX_STOPS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_vocab {
    pub n_vocab: u32,
    pub tokens: *const ds4_host_str,
    pub n_merges: u32,
    pub merges: *const ds4_host_str,
    pub n_user_defined: u32,
    pub user_defined: *const i32,
    pub user_defined_max_len: u32,
    pub user_defined_first: [u8; 256],
    pub motif3_added_first: [u8; 256],
    pub bos_id: i32,
    pub eos_id: i32,
    pub system_id: i32,
    pub eot_id: i32,
    pub im_start_id: i32,
    pub im_content_id: i32,
    pub im_end_id: i32,
    pub user_id: i32,
    pub assistant_id: i32,
    pub start_of_turn_id: i32,
    pub end_of_turn_id: i32,
    pub tool_id: i32,
    pub reference_id: i32,
    pub plan_start_id: i32,
    pub plan_end_id: i32,
    pub observation_id: i32,
    pub sop_id: i32,
    pub think_start_id: i32,
    pub think_end_id: i32,
    pub tool_call_start_id: i32,
    pub tool_call_end_id: i32,
    pub tool_response_start_id: i32,
    pub tool_response_end_id: i32,
    pub arg_key_start_id: i32,
    pub arg_key_end_id: i32,
    pub arg_value_start_id: i32,
    pub latent_start_id: i32,
    pub latent_pad_id: i32,
    pub latent_end_id: i32,
    pub tool_schema_start_id: i32,
    pub tool_schema_end_id: i32,
    pub dsml_id: i32,
    pub image_id: i32,
    pub dots3_endofsystem_id: i32,
    pub dots3_endofuser_id: i32,
    pub dots3_endoftext_id: i32,
    pub n_stop: u32,
    pub stop: [i32; DS4_HOST_MAX_STOPS],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_bind_look {
    pub name: *const c_char,
    pub required: u32,
    pub found: u32,
    pub index: u32,
}

/// Host memory policy values (`native/bridge/ds4_host_load.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ds4_host_mem_policy {
    pub floor_bytes: u64,
    pub budget_bytes: u64,
    pub session_graph_headroom: u64,
    pub batch_fit_headroom: u64,
    pub batch_fit_burst: u64,
    pub batch_fit_derived: u32,
    pub session_graph_fit: u32,
    pub gov_mode: [u8; 5],
    pub reserved: [u8; 3],
}

pub const DS4_HOST_PLE_NGRAM: usize = 3;
pub const DS4_HOST_PLE_HEADS: usize = 16;
pub const DS4_HOST_PLE_PARTS: usize = 128;
pub const DS4_HOST_PLE_FILES: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ds4_host_ple_part {
    pub row_start: u64,
    pub rows: u64,
    pub offset: u64,
    pub file: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_ple_file {
    pub name: *const c_char,
    pub bytes: u64,
}

/// Host-validated Qwen SSD-PLE sidecar (`native/bridge/ds4_host_load.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_ple {
    pub root: *const c_char,
    pub version: u32,
    pub row_stride: u32,
    pub usable_rows: u64,
    pub padded_rows: u64,
    pub vocab: u32,
    pub eos: u32,
    pub multipliers: [u64; DS4_HOST_PLE_NGRAM],
    pub head_vocab: [u64; DS4_HOST_PLE_HEADS],
    pub head_offset: [u64; DS4_HOST_PLE_HEADS],
    pub scale_bits: u32,
    pub workers: u32,
    pub cache_bytes: u64,
    pub parts: [ds4_host_ple_part; DS4_HOST_PLE_PARTS],
    pub files: [ds4_host_ple_file; DS4_HOST_PLE_FILES],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_bind_map {
    pub n: u32,
    pub v: *const ds4_host_bind_look,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_tensor {
    pub name: *const c_char,
    pub ndim: u32,
    pub dim: [u64; DS4_BRIDGE_MAX_DIMS],
    pub r#type: u32,
    pub rel_offset: u64,
    pub abs_offset: u64,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_shard {
    pub path: *const c_char,
    pub size: u64,
    pub base: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_host_tensor_dir {
    pub n: u32,
    pub v: *const ds4_host_tensor,
    pub data_pos: u64,
    pub alignment: u64,
    pub n_shards: u32,
    pub shards: *const ds4_host_shard,
}

extern "C" {
    pub fn ds4_bridge_bind_plan_check(
        plan: *const ds4_bridge_bind_plan,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_model_open(
        out: *mut *mut ds4_bridge_model,
        opt: *const ds4_bridge_model_open_options,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_model_open_distributed(
        out: *mut *mut ds4_bridge_model,
        opt: *const ds4_bridge_model_open_options,
        distributed: *const ds4_bridge_distributed_options,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_model_boot_prewarm(m: *mut ds4_bridge_model);

    pub fn ds4_bridge_model_free(m: *mut ds4_bridge_model);

    pub fn ds4_bridge_drafter_shared(m: *mut ds4_bridge_model) -> c_int;

    pub fn ds4_bridge_session_create(
        out: *mut *mut ds4_bridge_session,
        m: *mut ds4_bridge_model,
        ctx_size: c_int,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_free(s: *mut ds4_bridge_session);

    pub fn ds4_bridge_session_sync(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: c_int,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_sync_glm_embeddings(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: c_int,
        rows: *const f32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_sync_vision(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: c_int,
        images: *const ds4_bridge_vision_input,
        image_count: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_sync_step37(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: c_int,
        crops: *const ds4_bridge_step37_pixels,
        crop_count: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_sync_ling32(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: c_int,
        spans: *const ds4_bridge_ling32_span,
        count: u32,
        kept: *mut u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_sync_inkling(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: c_int,
        images: *const ds4_bridge_inkling_pixels,
        image_count: u32,
        audios: *const ds4_bridge_inkling_audio,
        audio_count: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_sync_cb(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: c_int,
        progress: ds4_bridge_prefill_fn,
        ud: *mut c_void,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_eval(
        s: *mut ds4_bridge_session,
        token: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_inkling_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_glm53_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_glm53_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_ling31_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_ling31_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_ling33_propose(
        s: *mut ds4_bridge_session,
        first: i32,
        confidence: *mut f32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_inkling_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_gemma4_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_gemma4_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_hy4_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_hy4_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_step37_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_step37_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_naive_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_naive_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_agnes_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_agnes_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_beam_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_beam_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_minimax_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_minimax_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_xing41_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_ernie_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_nemo_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_glm54_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_xing41_mtp_logits(
        s: *mut ds4_bridge_session,
        out: *mut f32,
        count: i32,
    ) -> i32;

    pub fn ds4_bridge_xing41_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_ernie_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_nemo_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_glm54_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_inkling2_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_inkling2_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_inkling2_encode_vision(
        s: *mut ds4_bridge_session,
        pixels: *const f32,
        rows: u32,
        cols: u32,
        out: *mut f32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_inkling2_media_keep(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: i32,
        starts: *const u32,
        counts: *const u32,
        tags: *const u64,
        nspans: u32,
    ) -> c_int;

    pub fn ds4_bridge_inkling2_sync_media(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: i32,
        starts: *const u32,
        counts: *const u32,
        tags: *const u64,
        rows: *const *const f32,
        nspans: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_iquest_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_iquest_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_mimo2_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_mimo2_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_sync_keep(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: i32,
    ) -> c_int;

    pub fn ds4_bridge_mimo2_encode_vision(
        s: *mut ds4_bridge_session,
        patches: *const f32,
        n_patches: u32,
        grid_h: u32,
        grid_w: u32,
        out: *mut f32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_mimo2_encode_audio(
        s: *mut ds4_bridge_session,
        mel: *const f32,
        frames: u32,
        out: *mut f32,
        cap: u32,
        rows: *mut u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_mimo2_sync_media(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: i32,
        starts: *const u32,
        counts: *const u32,
        rows: *const *const f32,
        nspans: u32,
        tag: u64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_minimax_encode_vision(
        s: *mut ds4_bridge_session,
        patches: *const f32,
        grid_t: u32,
        grid_h: u32,
        grid_w: u32,
        out: *mut f32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_hy4_encode_vision(
        s: *mut ds4_bridge_session,
        pixels: *const f32,
        gh: u32,
        gw: u32,
        rows: *mut f32,
        err: *mut c_char,
        len: usize,
    ) -> c_int;
    pub fn ds4_bridge_hy4_sync_media(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n: i32,
        spans: *const ds4_hy4_span,
        count: u32,
        tag: u64,
        err: *mut c_char,
        len: usize,
    ) -> c_int;
    pub fn ds4_bridge_minimax_sync_media(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: i32,
        starts: *const u32,
        counts: *const u32,
        rows: *const *const f32,
        nspans: u32,
        tag: u64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_dots3_enabled(s: *mut ds4_bridge_session) -> c_int;

    pub fn ds4_bridge_dots3_trial(
        s: *mut ds4_bridge_session,
        first: i32,
        max_tokens: i32,
        tokens: *mut i32,
        target: *mut i32,
        cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_dots3_commit(
        s: *mut ds4_bridge_session,
        keep: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_eval_speculative_argmax(
        s: *mut ds4_bridge_session,
        first_token: i32,
        max_tokens: i32,
        eos_token: i32,
        accepted: *mut i32,
        accepted_cap: i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    /* V4.1 (ds41) run surface (P5): the engine's one-shot generate with the
     * prefill-progress and emit callbacks, plus the three process switches.
     * All callbacks run on the calling thread. */
    pub fn ds4_bridge_v41_set_dspark(mode: c_int);
    pub fn ds4_bridge_v41_set_graph(on: c_int);
    pub fn ds4_bridge_v41_set_emit_trace(on: c_int);
    pub fn ds4_bridge_v41_set_prof(on: c_int);
    /* The V4.1 KV prefix reuse (U-B): --no-kv-reuse, the last run's restored
     * token count, the peek that seeds the host-side engram history, and the
     * mounted-amplifier identity the native drops the checkpoint on. */
    pub fn ds4_bridge_v41_kvreuse_set(on: c_int);
    pub fn ds4_bridge_v41_kvreuse_last_reused() -> c_int;
    pub fn ds4_bridge_v41_kvreuse_peek(prompt: *const i32, n: c_int, sig: *const u64) -> u32;
    pub fn ds4_bridge_v41_kvreuse_note_mount(has_mount: c_int, hash: u64);
    /* T's key (the prompt it was saved with, then the ids the state
     * committed after it), which is the host store's turn entry text.  Answers
     * the count, filling `out` when it covers `cap`; 0 = no turn checkpoint. */
    pub fn ds4_bridge_v41_kvreuse_turn_key(out: *mut i32, cap: u32) -> u32;
    /* The disk half (item 4): the payload export/import the Rust store
     * (crates/ds4-kv) drives; both are gated by --no-kv-reuse and the class's
     * slot being valid.  cls is DS4_BRIDGE_V41_KV_CLASS_* for the export; the
     * import takes the class from the payload's own meta. */
    pub fn ds4_bridge_v41_kvreuse_export(path: *const c_char, cls: c_int) -> c_int;
    pub fn ds4_bridge_v41_kvreuse_import(
        path: *const c_char,
        offset: u64,
        bytes: u64,
        tokens: *const i32,
        n: u32,
    ) -> c_int;
    pub fn ds4_bridge_v41_last_spec_stats(
        rounds: *mut c_int,
        offered: *mut c_int,
        accepted: *mut c_int,
    );
    /* The per-request decode-sampling face (the engine's
     * ds4_engine_set_decode_sampling, core_v41_api.c:10-13).  NULL resets to
     * the all-zero face = bare argmax. */
    pub fn ds4_bridge_v41_set_sampling(sp: *const ds4_bridge_v41_sampling);
    /* The V4.1 zchain sidecar mount (unit Z): the device side the Rust
     * reader (zchain.rs, P2/P3) drives, 1:1 with v41_amp_load's per-state
     * writes (core_v41_amp.c:227-270).  All return 1 on success, 0 on
     * refusal; rb_clear is the engine's process-wide unload first
     * (core_v41_amp.c:114). */
    pub fn ds4_bridge_v41_zchain_gr_set(
        m: *mut ds4_bridge_model,
        il: u32,
        data: *const f32,
        n_expert: u32,
        n_embd: u32,
    ) -> c_int;
    pub fn ds4_bridge_v41_zchain_rb_set(
        m: *mut ds4_bridge_model,
        il: u32,
        delta: *const f32,
        n_expert: u32,
    ) -> c_int;
    pub fn ds4_bridge_v41_zchain_rb_clear();
    /* The serving admission's byte account (server_sched_v41.c:58). */
    pub fn ds4_bridge_v41_prefill_bytes(m: *mut ds4_bridge_model, n_prompt: c_int) -> u64;
    pub fn ds4_bridge_v41_images_bytes(images: *const ds4_bridge_v41_images) -> u64;
    pub fn ds4_bridge_v41_trim_vision() -> c_int;
    /* The golden gate's tower entry (core_v41_vision_gate.c:45/80). */
    pub fn ds4_bridge_v41_has_vision(m: *mut ds4_bridge_model) -> c_int;
    pub fn ds4_bridge_v41_vision_run(
        m: *mut ds4_bridge_model,
        patches: *const f32,
        patches_len: u64,
        n_vit_h: u32,
        n_vit_w: u32,
        n_llm_h: *mut u32,
        n_llm_w: *mut u32,
    ) -> *mut f32;
    pub fn ds4_bridge_v41_vision_rows_free(rows: *mut f32);
    pub fn ds4_bridge_v41_generate(
        m: *mut ds4_bridge_model,
        prompt: *const i32,
        n_prompt: c_int,
        n_predict: c_int,
        no_engram: c_int,
        verify_k: c_int,
        images: *const ds4_bridge_v41_images,
        rows: ds4_bridge_v41_rows_fn,
        rows_ud: *mut c_void,
        wait: ds4_bridge_v41_wait_fn,
        next: ds4_bridge_v41_next_fn,
        drain: ds4_bridge_v41_drain_fn,
        emit: ds4_bridge_v41_emit_fn,
        emit_ud: *mut c_void,
        progress: ds4_bridge_v41_progress_fn,
        progress_ud: *mut c_void,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_eval_layer_slice(
        s: *mut ds4_bridge_session,
        tokens: *const i32,
        n_tokens: u32,
        pos0: u32,
        layer_start: u32,
        layer_end: u32,
        input_hc: *const f32,
        output_hc: *mut f32,
        output_logits: i32,
        logits: *mut f32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_layer_slice_reset(
        s: *mut ds4_bridge_session,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_argmax(s: *mut ds4_bridge_session) -> c_int;

    pub fn ds4_bridge_session_argmax_excluding(
        s: *mut ds4_bridge_session,
        excluded_id: i32,
    ) -> c_int;

    pub fn ds4_bridge_session_ctx(s: *mut ds4_bridge_session) -> c_int;

    pub fn ds4_bridge_session_graph_pending(s: *mut ds4_bridge_session) -> c_int;

    pub fn ds4_bridge_session_power(s: *mut ds4_bridge_session) -> c_int;

    pub fn ds4_bridge_session_set_power(s: *mut ds4_bridge_session, power_percent: c_int) -> c_int;

    pub fn ds4_bridge_session_rewind(s: *mut ds4_bridge_session, pos: c_int);

    pub fn ds4_bridge_session_invalidate(s: *mut ds4_bridge_session);

    pub fn ds4_bridge_session_generation(s: *mut ds4_bridge_session) -> u64;

    pub fn ds4_bridge_session_prefill_cap(s: *mut ds4_bridge_session) -> c_int;

    pub fn ds4_bridge_session_distributed_route_ready(
        s: *mut ds4_bridge_session,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    /// Agnes trials verify as many rows as `f` picks (process-wide).
    pub fn ds4_bridge_set_agnes_rows(f: Option<unsafe extern "C" fn(*const c_float, u32) -> u32>);

    /// Every native draw goes through `f` (process-wide).
    pub fn ds4_bridge_set_host_sampler(
        f: Option<
            unsafe extern "C" fn(
                *const c_float,
                u32,
                c_float,
                c_int,
                c_float,
                c_float,
                *mut u64,
                i32,
                i32,
            ) -> c_int,
        >,
    );

    pub fn ds4_bridge_session_set_spec_sampler(
        s: *mut ds4_bridge_session,
        verify: Option<
            unsafe extern "C" fn(
                *mut c_void,
                *const c_float,
                usize,
                u32,
                *const i32,
                u32,
                *mut i32,
            ),
        >,
        ud: *mut c_void,
    ) -> c_int;

    pub fn ds4_bridge_session_sample_excluding(
        s: *mut ds4_bridge_session,
        temperature: c_float,
        top_k: c_int,
        top_p: c_float,
        min_p: c_float,
        rng: *mut u64,
        excluded_id: c_int,
    ) -> c_int;

    pub fn ds4_bridge_session_save_payload(
        s: *mut ds4_bridge_session,
        path: *const c_char,
        offset: u64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_load_payload(
        s: *mut ds4_bridge_session,
        path: *const c_char,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_load_payload_range(
        s: *mut ds4_bridge_session,
        path: *const c_char,
        offset: u64,
        length: u64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_save_layer_payload(
        s: *mut ds4_bridge_session,
        path: *const c_char,
        layer_start: u32,
        layer_end: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_load_layer_payload(
        s: *mut ds4_bridge_session,
        path: *const c_char,
        payload_bytes: u64,
        tokens: *const i32,
        n_tokens: u32,
        layer_start: u32,
        layer_end: u32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_snapshot_create(
        out: *mut *mut ds4_bridge_snapshot,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_snapshot_free(snap: *mut ds4_bridge_snapshot);

    pub fn ds4_bridge_snapshot_len(snap: *const ds4_bridge_snapshot) -> u64;
    pub fn ds4_bridge_session_payload_bytes(s: *mut ds4_bridge_session) -> u64;

    pub fn ds4_bridge_session_save_snapshot(
        s: *mut ds4_bridge_session,
        snap: *mut ds4_bridge_snapshot,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_load_snapshot(
        s: *mut ds4_bridge_session,
        snap: *const ds4_bridge_snapshot,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_graph_fit_quote(
        m: *mut ds4_bridge_model,
        ctx_size: c_int,
        q: *mut ds4_bridge_graph_fit_quote,
    ) -> c_int;

    pub fn ds4_bridge_session_copy_logits(
        s: *mut ds4_bridge_session,
        out: *mut c_float,
        cap: c_int,
    ) -> c_int;

    pub fn ds4_bridge_session_output_head_bench(
        s: *mut ds4_bridge_session,
        iters: c_int,
        path: *const c_char,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_session_top_logprobs(
        s: *mut ds4_bridge_session,
        out: *mut ds4_bridge_token_score,
        k: c_int,
    ) -> c_int;

    pub fn ds4_bridge_mem_census_snap(out: *mut ds4_bridge_mem_census) -> c_int;

    pub fn ds4_bridge_spec_snapshot(out: *mut ds4_bridge_spec_metrics);

    pub fn ds4_bridge_mem_observe_snap(out: *mut ds4_bridge_mem_observe) -> c_int;

    pub fn ds4_bridge_mem_substrate_outstanding() -> u64;

    pub fn ds4_bridge_batch_ctx_create_fit(
        m: *mut ds4_bridge_model,
        ctx_size: c_int,
        max_seq: c_int,
        max_total_tokens: c_int,
        out: *mut *mut ds4_bridge_batch_ctx,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_batch_ctx_destroy(c: *mut ds4_bridge_batch_ctx);

    pub fn ds4_bridge_batch_ctx_max_seq(c: *mut ds4_bridge_batch_ctx) -> c_int;

    pub fn ds4_bridge_batch_ctx_raw_cap(c: *mut ds4_bridge_batch_ctx) -> c_int;

    pub fn ds4_bridge_batch_ctx_seq_cap(c: *mut ds4_bridge_batch_ctx) -> c_int;

    pub fn ds4_bridge_batch_ctx_supports_partial_reuse(c: *mut ds4_bridge_batch_ctx) -> c_int;

    pub fn ds4_bridge_batch_ctx_partial_keep(
        c: *mut ds4_bridge_batch_ctx,
        bank: c_int,
        cut: c_int,
        prompt: c_int,
    ) -> c_int;

    pub fn ds4_bridge_batch_ctx_trim_free(c: *mut ds4_bridge_batch_ctx, want_bytes: u64) -> u64;

    pub fn ds4_bridge_batch_ctx_generate_static(
        c: *mut ds4_bridge_batch_ctx,
        prompt_tokens: *const *const i32,
        prompt_lengths: *const i32,
        max_new_tokens: *const i32,
        eos_ids: *const i32,
        n: i32,
        out_tokens: *mut i32,
        out_tokens_cap: i32,
        out_lengths: *mut i32,
        out_finish: *mut i32,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_batch_ctx_bank_snapshot(
        c: *mut ds4_bridge_batch_ctx,
        bank: i32,
        tokens: *mut i32,
        cap: i32,
        n_tokens: *mut i32,
        generation: *mut u64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_batch_ctx_bank_save_payload(
        c: *mut ds4_bridge_batch_ctx,
        bank: i32,
        path: *const c_char,
        offset: u64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_batch_ctx_bank_load_payload_range(
        c: *mut ds4_bridge_batch_ctx,
        bank: i32,
        path: *const c_char,
        offset: u64,
        length: u64,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;

    pub fn ds4_bridge_continuous_generate(
        c: *mut ds4_bridge_batch_ctx,
        admit: Option<unsafe extern "C" fn(*mut c_void, *mut ds4_bridge_cont_request) -> c_int>,
        on_token: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, i32) -> c_int>,
        on_done: Option<
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const i32,
                i32,
                i32,
                *const ds4_bridge_cont_stats,
            ),
        >,
        ud: *mut c_void,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ds4_bridge_cont_stats {
    pub decode_ms: f64,
    pub decode_tokens: u32,
    pub decode_steps: u32,
    /// Draft rows this sequence ran; 0 is ordinary decode.
    pub spec_drafts: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ds4_bridge_cont_request {
    pub tokens: *const i32,
    pub n: i32,
    pub images: [ds4_bridge_qwen_image_input; 4],
    pub image_count: u32,
    pub max_new: i32,
    pub eos: i32,
    pub user: *mut c_void,
    pub temperature: c_float,
    pub top_k: i32,
    pub top_p: c_float,
    pub min_p: c_float,
    pub seed: u64,
    pub sample_override: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
    pub sample_exclude: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
    pub step_accept: Option<unsafe extern "C" fn(*const i32, *const i32, c_int, c_int) -> c_int>,
    pub alive: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
    pub on_admitted:
        Option<unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, c_int, c_int) -> c_int>,
    pub place_bank: i32,
    pub n_cached: i32,
    pub bank_used: *mut i32,
    pub fork_bank: i32,
    pub checkpoint_at: i32,
    pub on_checkpoint: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, c_int)>,
}

#[cfg(all(test, unix))]
mod socket_tests {
    use super::set_socket_send_buffer;
    use std::net::{TcpListener, TcpStream};
    use std::os::fd::AsRawFd;

    #[test]
    fn send_buffer_adapter_accepts_a_connected_socket() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();

        set_socket_send_buffer(&server, 32 * 1024).unwrap();
        let mut actual = 0i32;
        let mut len = std::mem::size_of::<i32>() as libc::socklen_t;
        let rc = unsafe {
            libc::getsockopt(
                server.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_SNDBUF,
                (&mut actual as *mut i32).cast(),
                &mut len,
            )
        };
        assert_eq!(rc, 0);
        assert!(actual >= 32 * 1024, "SO_SNDBUF={actual}");
        drop(client);
    }
}
