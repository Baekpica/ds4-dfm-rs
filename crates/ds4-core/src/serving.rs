//! Common serving contract: requested / effective / qualified.
//!
//! Names are shared. Implementation cost and verification stay per family.
//! Forced options that a family cannot run become errors, not silent fallback.

use crate::identify::Identified;
use crate::shape::{ModelFamily, Shape, Variant, SHAPE_INKLING_SMALL, SHAPE_QWEN38_FLASH_NEXT};
use crate::Backend;
use serde_json::{json, Value};
use std::ffi::OsStr;
use std::fmt::{self, Write as _};

pub const DEFAULT_MEM_FLOOR_GB: u64 = 4;
pub const DEFAULT_MAX_SEQS: u32 = 2;
pub const DEFAULT_CTX: i32 = 8192;
pub const DEFAULT_SCHED_CHUNK: u32 = 4096;
/// C `bg_prefill_chunk_tokens` caps the boot chunk here unless
/// `DS4_CONT_PREFILL_NOFENCE=1`. The plan resolves the same cap so it cannot
/// advertise a yield the scheduler will not use.
pub const PREFILL_CHUNK_FENCE: u32 = 8192;
/// Scheduler yields the fence allows. Not native workspace/graph capacity.
/// 0 is the C one-shot / interleave-off sentinel, not a member of this set.
pub const VERIFIED_PREFILL_CHUNKS: [u32; 6] = [256, 512, 1024, 2048, 4096, 8192];
const GLM_CTX_MAX: u32 = 1_048_576;
/// Ling-3.1's max_position_embeddings (rope_scaling null), the default.
/// Larger contexts select YaRN factor 4 (official SGLang recipe) up to 1M.
pub(crate) const LING31_NATIVE_CTX: u32 = 262_144;
const LING31_CTX_MAX: u32 = 4 * LING31_NATIVE_CTX;
/// Ling-3.3's max_position_embeddings (rope_scaling null).
const LING33_CTX_MAX: u32 = 1_048_576;
const QUOTE_OVERFLOW: &str = "quote_overflow";
/// DSpark's block: five proposals after the anchor.
const LING33_DRAFTS: i32 = 5;
/// Beam's max_position_embeddings: NoPE full layers, no RoPE scaling.
const BEAM_CTX_MAX: u32 = 1_048_576;
/// MiniMax-M3.1's max_position_embeddings (rope_scaling null).
const MINIMAX_CTX_MAX: u32 = 1_048_576;
const INKLING2_CTX_MAX: u32 = 1_048_576;
/// A.X-K2's max_position_embeddings (YaRN x 2 over 131,072).
const AXK2_CTX_MAX: u32 = 262_144;
/// INTELLECT-4's max_position_embeddings (YaRN x 16 over 65,536).
const INTELLECT4_CTX_MAX: u32 = 1_048_576;
/// K2-Horizon's max_position_embeddings (no RoPE scaling).
const K2H_CTX_MAX: u32 = 524_288;
const XING41_CHECK_CTX: u32 = 256;
const XING41_HTTP_CTX: u32 = 4096;
const ERNIE55_QUALIFIED_CHUNK: u32 = 2048;
const GLM_QUALIFIED_CTX: u32 = 2048;
const GLM_PREFILL_MAX: u32 = 2048;
const GIB: u64 = 1 << 30;
const DOTS3_MAX_DRAFT: i32 = 3;
/// C `QWEN4EXP_YARN_MAX_FACTOR`: how far Qwen's RoPE context may stretch
/// before `ds4_session_create` refuses the context outright.
pub const QWEN_YARN_MAX_FACTOR: u32 = 4;
pub const DEFAULT_SCHED_LIVE: u32 = 512;
/// C `DS4_SERVER_PERSIST_MIN_TOKENS`: how much a continuous bank must hold
/// before retirement persists it. Not the disk store's record minimum.
pub const DEFAULT_BANK_PERSIST: i32 = 8192;

/// User-facing reuse policy. `Auto` is the best qualified path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixReuse {
    Off,
    Exact,
    Partial,
    Auto,
}

/// Sidecar/activation policy. Weights, enablement, and draft length stay separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpMode {
    Off,
    Auto,
    On,
}

/// What the native open and session creation require of the host. `Graph`
/// families refuse CPU but run on Metal; `Cuda` families refuse both, and
/// also refuse a distributed slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostNeed {
    Any,
    Graph,
    Cuda,
}

/// Whether the continuous lane may serve requests at all. `Serial` is the
/// legacy `DS4_SERVER_CONTINUOUS=0` switch: banks may still exist for the
/// static lane, but no request enters the bank driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneMode {
    Auto,
    Serial,
}

/// Whether this process is one full model or a distributed slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Distribution {
    Single,
    Sliced,
}

/// Whether the native prefill fence applies. `DS4_CONT_PREFILL_NOFENCE=1`
/// lifts it, so the plan must read the same switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkFence {
    On,
    Off,
}

/// Concurrent banks/sequences, not context length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaxSeqs {
    Auto,
    /// Legacy `--cont-width 0` / `DS4_SERVER_COALESCE_MAX=0`: serial, no banks.
    Off,
    Fixed(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IssueLevel {
    Error,
    Warn,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanIssue {
    pub level: IssueLevel,
    pub code: &'static str,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    None,
    Present,
    Qualified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankLane {
    Serial,
    OptIn,
    Persistent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpKind {
    None,
    Embedded,
    Sidecar,
    /// Separate DSpark model; the target has no embedded predictor.
    External,
    BoundOnly,
    DeepSeek,
}

/// Where speculative decode executes for a family. `Serial` families also
/// speculate on `NativeDecode`; `Bank` families only speculate inside the
/// continuous driver, so a disabled lane removes the feature entirely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecLane {
    None,
    Serial,
    Bank,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReuseKind {
    None,
    Exact,
    Partial,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServingCaps {
    pub family: ModelFamily,
    pub variant: Variant,
    pub banks: BankLane,
    pub bank_support: Support,
    pub reuse: ReuseKind,
    pub reuse_support: Support,
    pub disk: Support,
    pub snapshot: Support,
    pub mtp: MtpKind,
    pub mtp_support: Support,
    pub spec_lane: SpecLane,
    /// Draft width below which the engine allocates no speculative runtime.
    pub spec_draft_min: i32,
    /// The host `model_open` and `ds4_session_create` insist on.
    pub host: HostNeed,
    /// Hard runtime maximum from `ds4_session_create`, not a qualification
    /// bound: above it the session cannot be created at all.
    pub ctx_max: Option<u32>,
    pub qualified_ctx: Option<u32>,
    pub qualified_banks: Option<u32>,
    pub qualified_prompt: Option<u32>,
    pub media_serial: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServingRequest {
    pub prefix_reuse: PrefixReuse,
    pub mtp_mode: MtpMode,
    pub max_seqs: MaxSeqs,
    pub ctx: i32,
    pub ssd_streaming: bool,
    pub ssd_streaming_cold: bool,
    pub ssd_streaming_cache_experts: Option<u32>,
    pub ssd_streaming_cache_bytes: Option<u64>,
    pub mem_floor_gb: u64,
    pub kv_disk_dir: Option<String>,
    pub kv_disk_space_mb: Option<u64>,
    /// Disk store record minimum (`--kv-cache-min-tokens`).
    pub kv_min_tokens: Option<i32>,
    /// Continuous-bank persistence threshold (`DS4_SERVER_PERSIST_MIN_TOKENS`).
    pub bank_persist_min: Option<i32>,
    pub mtp_path: Option<String>,
    pub mtp_draft: Option<i32>,
    pub sched_chunk: Option<u32>,
    pub sched_chunk_live: Option<u32>,
    pub native_chunk: Option<u32>,
    pub print_plan: bool,
    pub check_config: bool,
    pub backend: Backend,
    pub chunk_fence: ChunkFence,
    pub distribution: Distribution,
    pub lane: LaneMode,
}

/// Facts known only after identify or engine open.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EngineFacts {
    pub mtp_loaded: bool,
    pub vision_loaded: bool,
    pub banks_fitted: Option<u32>,
    pub seq_cap: Option<u32>,
    pub disk_ready: Option<bool>,
    pub mtp_path_ok: Option<bool>,
    /// `Some(false)` when the named `--vision` artifact cannot attach.
    pub vision_path_ok: Option<bool>,
    /// `Some(false)` when the base artifact cannot load at all.
    pub artifact_ok: Option<bool>,
    pub artifact_qualified: Option<bool>,
    /// `Some(false)` when a DSpark drafter cannot attach to this family.
    pub dspark_ok: Option<bool>,
    /// An IPC-dependent quote awaits successful native import during open.
    pub ipc_pending: bool,
    /// Actual native drafter import result after open; overrides manifest intent.
    pub drafter_shared: Option<bool>,
    /// `Some(false)` when the host quote or the native fit rules out the continuous lane.
    pub cont_lane: Option<bool>,
    /// `Some(false)` when the opened runtime has no partial checkpoint store.
    pub partial_reuse: Option<bool>,
    /// Native workspace/graph max. Distinct from scheduler yield.
    pub native_chunk: Option<u32>,
    /// Rows an attention layer keeps on the device where the fit had to
    /// shorten Ling-3.3's ring.
    pub ring_rows: Option<u32>,
    pub shared_weights_bytes: Option<u64>,
    pub ssd_mandatory_bytes: Option<u64>,
    pub ssd_cache_experts: Option<u32>,
    pub ssd_cache_bytes: Option<u64>,
    pub ssd_staging_bytes: Option<u64>,
    pub ssd_metadata_bytes: Option<u64>,
    /// Gemma-4's routing-driven slot pool (DS4_GEMMA4_MOE_CACHE_MIB): device
    /// VRAM the native open allocates before any session exists
    /// (gemma4_stream_alloc). Charged through the quote's expert_cache term.
    pub gemma4_pool_bytes: Option<u64>,
    pub per_bank_bytes: Option<u64>,
    pub mtp_state_bytes: Option<u64>,
    pub scratch_bytes: Option<u64>,
    pub checkpoint_pool_bytes: Option<u64>,
    pub ple_bytes: Option<u64>,
    pub media_reserve_bytes: Option<u64>,
    /// Lazy media retained by each bank beyond the first; never resident credit.
    pub media_per_extra_bank_bytes: Option<u64>,
    /// Native fit reserve, including its floor and transient burst allowance.
    pub fit_headroom_bytes: Option<u64>,
    /// When set, `max-seqs=auto` must fit the named budgets under this ceiling.
    pub host_available_bytes: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestedView {
    pub lane: LaneMode,
    pub prefix_reuse: PrefixReuse,
    pub mtp_mode: MtpMode,
    pub max_seqs: MaxSeqs,
    pub ctx: i32,
    pub native_chunk: Option<u32>,
    pub ssd_streaming: bool,
    pub ssd_streaming_cold: bool,
    pub ssd_streaming_cache_experts: Option<u32>,
    pub ssd_streaming_cache_bytes: Option<u64>,
    pub mem_floor_gb: u64,
    pub disk_dir: bool,
    pub mtp_path: bool,
    pub backend: Backend,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectiveView {
    pub prefix_reuse: ReuseKind,
    pub mtp_mode: MtpMode,
    pub mtp_weights: bool,
    pub mtp_draft: Option<i32>,
    pub max_seqs: u32,
    pub ctx: i32,
    pub ssd_streaming: bool,
    pub ssd_streaming_cold: bool,
    pub ssd_streaming_cache_experts: Option<u32>,
    pub ssd_streaming_cache_bytes: Option<u64>,
    pub mem_floor_gb: u64,
    pub disk: bool,
    pub banks_opt_in: bool,
    pub sched_chunk: u32,
    pub sched_chunk_live: u32,
    pub bank_persist_min: i32,
    pub disk_min_tokens: Option<i32>,
    pub native_chunk: Option<u32>,
    pub ring_rows: Option<u32>,
    pub prefill_window: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QualifiedView {
    pub prefix_reuse: Support,
    pub disk: Support,
    pub ssd_streaming: Support,
    pub mtp: Support,
    pub banks: Support,
    pub ctx: Option<u32>,
    pub banks_n: Option<u32>,
    pub prompt: Option<u32>,
    pub native_chunk: Option<u32>,
    pub ssd_streaming_cache_experts: Option<u32>,
    pub note: &'static str,
}

/// Memory the auto width has to host. Unit tests feed synthetic engine facts
/// so the arithmetic does not open a GGUF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServingQuote {
    pub shared_weights: u64,
    pub expert_cache: u64,
    pub expert_staging: u64,
    pub expert_metadata: u64,
    pub per_bank: u64,
    pub mtp_state: u64,
    pub scratch: u64,
    pub checkpoint_pool: u64,
    pub ple: u64,
    pub media_reserve: u64,
    pub floor: u64,
    pub available: u64,
    pub banks: u32,
    pub total: u64,
}

impl ServingQuote {
    fn cost(self, banks: u32) -> u64 {
        self.shared_weights
            .saturating_add(self.expert_cache)
            .saturating_add(self.expert_staging)
            .saturating_add(self.expert_metadata)
            .saturating_add(self.per_bank.saturating_mul(u64::from(banks)))
            .saturating_add(self.mtp_state)
            .saturating_add(self.scratch)
            .saturating_add(self.checkpoint_pool)
            .saturating_add(self.ple)
            .saturating_add(self.media_reserve)
            .saturating_add(self.floor)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedPlan {
    pub family: Option<ModelFamily>,
    pub variant: Option<Variant>,
    pub family_name: &'static str,
    pub caps: Option<ServingCaps>,
    pub requested: RequestedView,
    pub effective: EffectiveView,
    pub qualified: QualifiedView,
    pub quote: Option<ServingQuote>,
    pub issues: Vec<PlanIssue>,
}

/// Host reuse decision after token LCP. Family restore is separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReusePath {
    Cold,
    Exact,
    Partial { ckpt: u32, replay: u32 },
}

pub fn host_reuse(lcp: u32, source_end: u32, ckpt: Option<u32>) -> ReusePath {
    if lcp == 0 {
        return ReusePath::Cold;
    }
    if lcp == source_end {
        return ReusePath::Exact;
    }
    match ckpt {
        Some(pos) if pos > 0 && pos <= lcp => ReusePath::Partial {
            ckpt: pos,
            replay: lcp - pos,
        },
        _ => ReusePath::Cold,
    }
}

/// What the host actually did to reuse KV, recorded where the decision is
/// made. Counters cannot tell these apart: an exact-frontier append also
/// prefills the new turn, and a fork looks like any other prefix hit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReuseTaken {
    /// Nothing reused.
    #[default]
    Cold,
    /// Reused a state ending at this prompt's common prefix; only the
    /// appended suffix is prefilled.
    Exact,
    /// Restored a checkpoint below the common prefix and replayed the gap.
    Partial,
    /// Copied another bank's state, preserving the source.
    Fork,
}

/// Why a stored or live candidate was refused. Recorded at the decision, so
/// an operator reads "the template dropped a block" instead of assuming the
/// disk store is broken. The strings are the contract's miss reasons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReuseMiss {
    #[default]
    None,
    NoCheckpoint,
    RenderedPrefix,
    BelowThreshold,
    PayloadMismatch,
    StateReplay,
}

impl ReuseMiss {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::NoCheckpoint => "no checkpoint at or below LCP",
            Self::RenderedPrefix => "rendered prefix changed",
            Self::BelowThreshold => "below minimum token threshold",
            Self::PayloadMismatch => "payload family/layout mismatch",
            Self::StateReplay => "session state requires prefix replay",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestTrace {
    pub effective_lane: &'static str,
    pub reuse_kind: ReuseTaken,
    pub reuse_miss: ReuseMiss,
    pub speculation_active: bool,
    pub fallback_reason: Option<String>,
}

impl Default for ServingRequest {
    fn default() -> Self {
        Self {
            prefix_reuse: PrefixReuse::Auto,
            mtp_mode: MtpMode::Auto,
            max_seqs: MaxSeqs::Auto,
            ctx: DEFAULT_CTX,
            ssd_streaming: false,
            ssd_streaming_cold: false,
            ssd_streaming_cache_experts: None,
            ssd_streaming_cache_bytes: None,
            mem_floor_gb: DEFAULT_MEM_FLOOR_GB,
            kv_disk_dir: None,
            kv_disk_space_mb: None,
            kv_min_tokens: None,
            bank_persist_min: None,
            mtp_path: None,
            mtp_draft: None,
            sched_chunk: None,
            sched_chunk_live: None,
            native_chunk: None,
            print_plan: false,
            check_config: false,
            backend: Backend::Cuda,
            chunk_fence: ChunkFence::On,
            distribution: Distribution::Single,
            lane: LaneMode::Auto,
        }
    }
}

impl PrefixReuse {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "off" => Ok(Self::Off),
            "exact" => Ok(Self::Exact),
            "partial" => Ok(Self::Partial),
            "auto" => Ok(Self::Auto),
            _ => Err(format!(
                "ds4-server-rs: --prefix-reuse wants off|exact|partial|auto (got '{raw}')"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Exact => "exact",
            Self::Partial => "partial",
            Self::Auto => "auto",
        }
    }
}

impl MtpMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            _ => Err(format!(
                "ds4-server-rs: --mtp-mode wants off|auto|on (got '{raw}')"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::On => "on",
        }
    }
}

impl MaxSeqs {
    pub fn parse(raw: &str) -> Result<Self, String> {
        if raw == "auto" {
            return Ok(Self::Auto);
        }
        raw.parse::<u32>()
            .ok()
            .filter(|n| (1..=64).contains(n))
            .map(Self::Fixed)
            .ok_or_else(|| format!("ds4-server-rs: --max-seqs wants N|auto (got '{raw}')"))
    }

    pub fn parse_coalesce(raw: &str) -> Result<Self, String> {
        if raw == "0" {
            return Ok(Self::Off);
        }
        Self::parse(raw)
    }

    pub fn as_str(self) -> String {
        match self {
            Self::Auto => "auto".into(),
            Self::Off => "off".into(),
            Self::Fixed(n) => n.to_string(),
        }
    }
}

impl ReuseKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "off",
            Self::Exact => "exact",
            Self::Partial => "partial",
        }
    }
}

impl Support {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Present => "unverified",
            Self::Qualified => "qualified",
        }
    }
}

impl ServingRequest {
    /// Compatible aliases: `DS4_SERVER_COALESCE_MAX`, `DS4_SERVER_CONTINUOUS`,
    /// `DS4_MEM_FLOOR_GB`, `DS4_SERVER_FORK`, `DS4_SERVER_FORK_PARTIAL`,
    /// `DS4_SERVER_PERSIST_MIN_TOKENS`, chunk env vars.
    pub fn from_env() -> Self {
        let mut req = Self::default();
        if let Ok(raw) = std::env::var("DS4_SERVER_COALESCE_MAX") {
            if let Ok(parsed) = MaxSeqs::parse_coalesce(&raw) {
                req.max_seqs = parsed;
            }
        }
        // README: `DS4_SERVER_CONTINUOUS=0` forces the static/serial route.
        // It disables the continuous *lane*, not the batch context — the
        // static lane still coalesces over those banks — so it narrows the
        // driver rather than the width.
        if std::env::var_os("DS4_SERVER_CONTINUOUS").as_deref() == Some(OsStr::new("0")) {
            req.lane = LaneMode::Serial;
        }
        if let Ok(raw) = std::env::var("DS4_MEM_FLOOR_GB") {
            if let Some(gb) = parse_u64_atoi(&raw) {
                req.mem_floor_gb = gb;
            }
        }
        if std::env::var_os("DS4_CONT_PREFILL_NOFENCE").as_deref() == Some(OsStr::new("1")) {
            req.chunk_fence = ChunkFence::Off;
        }
        req.prefix_reuse = reuse_from_env();
        if std::env::var_os("DS4_MTP_SPEC_DISABLE").is_some() {
            req.mtp_mode = MtpMode::Off;
        }
        if let Ok(raw) = std::env::var("DS4_SERVER_PERSIST_MIN_TOKENS") {
            // The lane reads this through `env_i32_bound`, which clamps a
            // negative to zero and disables persistence; report that, not
            // the default this parse would otherwise fall back to.
            req.bank_persist_min = Some(
                i32::try_from(ds4_sys::libc_atoi(raw.as_bytes()))
                    .unwrap_or(i32::MAX)
                    .max(0),
            );
        }
        if let Ok(raw) = std::env::var("DS4_CONT_PREFILL_CHUNK") {
            if let Some(n) = parse_u32_atoi(&raw) {
                req.sched_chunk = Some(n);
            }
        }
        if let Ok(raw) = std::env::var("DS4_CONT_PREFILL_CHUNK_LIVE") {
            if let Some(n) = parse_u32_atoi(&raw) {
                req.sched_chunk_live = Some(n);
            }
        }
        if let Ok(raw) = std::env::var("DS4_NATIVE_PREFILL_CHUNK") {
            if let Some(n) = parse_u32_atoi(&raw) {
                req.native_chunk = Some(n);
            }
        }
        req
    }
}

pub fn parse_disk_space(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    let bytes = trimmed.as_bytes();
    let (num, unit) =
        split_space(bytes).ok_or_else(|| format!("ds4-server-rs: invalid disk space '{raw}'"))?;
    let n: u64 = num
        .parse()
        .map_err(|_| format!("ds4-server-rs: invalid disk space '{raw}'"))?;
    if n == 0 {
        return Err(format!("ds4-server-rs: invalid disk space '{raw}'"));
    }
    let mb = match unit.as_str() {
        "" | "m" | "mb" | "mi" | "mib" => n,
        "g" | "gb" | "gi" | "gib" => n.saturating_mul(1024),
        "t" | "tb" | "ti" | "tib" => n.saturating_mul(1024 * 1024),
        "k" | "kb" | "ki" | "kib" => n.saturating_add(1023) / 1024,
        _ => return Err(format!("ds4-server-rs: invalid disk space unit in '{raw}'")),
    };
    // The `--kv-disk-space-mb` form is an i32. The alias must not accept a
    // budget that form rejects, and the store turns MiB into bytes.
    if mb > i32::MAX as u64 {
        return Err(format!(
            "ds4-server-rs: disk space '{raw}' exceeds {} MiB",
            i32::MAX
        ));
    }
    Ok(mb)
}

/// Context for a run that gives none: the native maximum where the family's
/// contract defaults to it (GLM VQ follows max_position_embeddings); None
/// keeps the host default.
pub fn native_ctx_default(caps: ServingCaps) -> Option<u32> {
    match caps.family {
        ModelFamily::Ling31Vq if caps.variant == Variant::Ling33FlashVq => caps.ctx_max,
        // YaRN rotates every cached key differently: opt in with --ctx.
        ModelFamily::Ling31Vq => Some(LING31_NATIVE_CTX),
        ModelFamily::Glm53Vq
        | ModelFamily::BeamVq
        | ModelFamily::MinimaxVq
        | ModelFamily::Axk2Vq
        | ModelFamily::Gemma4Vq
        | ModelFamily::Hy4
        | ModelFamily::Inkling2Vq
        | ModelFamily::Ernie55Vq
        | ModelFamily::Xing41Vq
        | ModelFamily::NemochonkVq
        | ModelFamily::Glm54Vq
        | ModelFamily::K2hVq => caps.ctx_max,
        ModelFamily::Mimo2 if caps.variant == Variant::Mimo26FlashVq => caps.ctx_max,
        ModelFamily::DeepSeek4 if caps.variant == Variant::Intellect4 => caps.ctx_max,
        // Agnes applies its YaRN at every length, so cached keys never change.
        ModelFamily::Qwen4Exp if caps.variant == Variant::Agnes31ProVq => caps.ctx_max,
        _ => None,
    }
}

/// Whether a boot at `ctx` encodes media. A serial media graph keeps its own
/// full-context bank beside the text lane's, so above the native context such
/// a family serves text only (Ling-3.2 at 1,048,576: another 5.9 GiB bank and
/// the 2 GiB tower workspace exceed one 128 GB host).
pub(crate) fn serves_media(caps: ServingCaps, ctx: i32) -> bool {
    !caps.media_serial || native_ctx_default(caps).map_or(true, |native| ctx <= native as i32)
}

pub fn serving_caps(family: ModelFamily, variant: Variant) -> ServingCaps {
    // V4.1 has no ds4_session, but its native prompt-end checkpoint provides
    // exact prefix reuse and KVC disk restoration. Common off|exact|auto
    // controls select that checkpoint; partial forks, banks and session
    // snapshots remain unavailable. `--serving-check` qualifies reuse and disk.
    // Embedded speculation retains its recorded greedy qualification; the
    // context comes from model metadata, and --ctx is refused.
    if variant == Variant::DeepSeek41Flash {
        return ServingCaps {
            family,
            variant,
            banks: BankLane::Serial,
            bank_support: Support::None,
            reuse: ReuseKind::Exact,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::None,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            // No session cap exists; the runtime context IS the model
            // metadata (deepseek4.context_length), never a --ctx constant.
            ctx_max: None,
            qualified_ctx: None,
            qualified_banks: Some(1),
            qualified_prompt: None,
            media_serial: false,
        };
    }
    if variant == Variant::K2Horizon375B {
        return ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::None,
            mtp_support: Support::None,
            spec_lane: SpecLane::None,
            spec_draft_min: 1,
            host: HostNeed::Graph,
            ctx_max: None,
            qualified_ctx: Some(32768),
            qualified_banks: Some(1),
            qualified_prompt: None,
            media_serial: false,
        };
    }
    // Qwen3.8's lanes; its DFlash2 drafter (`--mtp`) drafts for a lone bank too.
    if variant == Variant::Agnes31ProVq {
        return ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Sidecar,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Both,
            // A one-token draft is the open's default with MTP off (MiMo's rule).
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(crate::agnes_vq::CONTEXT as u32),
            qualified_ctx: Some(crate::agnes_vq::CONTEXT as u32),
            qualified_banks: Some(2),
            qualified_prompt: None,
            media_serial: false,
        };
    }
    // DeepSeek V4 Flash's lanes without a drafter; its experts decode on CUDA.
    if variant == Variant::Intellect4 {
        return ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::None,
            mtp_support: Support::None,
            spec_lane: SpecLane::None,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(INTELLECT4_CTX_MAX),
            qualified_ctx: None,
            qualified_banks: Some(2),
            qualified_prompt: None,
            media_serial: false,
        };
    }
    match family {
        ModelFamily::Hy4 => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Sidecar,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Both,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(crate::hy4::CONTEXT),
            qualified_ctx: Some(8192),
            qualified_banks: Some(2),
            qualified_prompt: Some(1439),
            media_serial: true,
        },
        // Short two-bank HTTP gates qualify partial reuse and disk restore
        // (docs/benchmarks/glm53-vq-serving-reuse-2026-10-19).
        ModelFamily::Glm53Vq => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Both,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(GLM_CTX_MAX),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            // The named vision part shares the base mapping; images use the serial session.
            media_serial: true,
        },
        ModelFamily::IQuestQ1 => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Both,
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(crate::iquest::CONTEXT),
            // The passed short HTTP profile requires thinking and a fixed
            // MTP margin; this plan cannot express those qualification limits.
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
        // One session on one host: the native path refuses banks, speculation,
        // snapshots and the disk store by name, so a request for them is
        // reported as unsupported instead of silently ignored. Prefix reuse is
        // the prefill checkpoint the native session keeps when the prompt
        // starts with it.  Either backend hosts the session -- the CUDA graph
        // or the CPU reference trunk -- so the host is not restricted.
        ModelFamily::Qwen35 => ServingCaps {
            family,
            variant,
            banks: BankLane::Serial,
            bank_support: Support::None,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Present,
            disk: Support::None,
            snapshot: Support::None,
            mtp: MtpKind::None,
            mtp_support: Support::None,
            spec_lane: SpecLane::None,
            spec_draft_min: 1,
            host: HostNeed::Any,
            ctx_max: Some(crate::qwen35::CTX_MAX),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
        ModelFamily::NaiveN05 => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::External,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Both,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(crate::naive::CONTEXT_MAX),
            qualified_ctx: Some(crate::naive::QUALIFIED_CTX),
            qualified_banks: Some(crate::naive::QUALIFIED_BANKS),
            qualified_prompt: Some(crate::naive::QUALIFIED_PROMPT),
            media_serial: false,
        },
        // The VQ release runs the same lanes under its own gates: two-bank
        // HTTP reuse and disk restore, and two embedded drafts on the serial
        // lane (docs/benchmarks/mimo2-vq-serving-2026-10-30). Auto drafts
        // there, so the default 1M plan is one serial sequence.
        ModelFamily::Mimo2 if variant == Variant::Mimo26FlashVq => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(crate::mimo2::INDEX_LIMIT),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: true,
        },
        // Target banks run without MTP; media and speculation use serial.
        ModelFamily::Mimo2 => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(crate::mimo2::INDEX_LIMIT),
            qualified_ctx: Some(crate::mimo2::QUALIFIED_LONG),
            qualified_banks: Some(1),
            qualified_prompt: None,
            media_serial: true,
        },
        ModelFamily::Qwen4Exp => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Bank,
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(SHAPE_QWEN38_FLASH_NEXT.rope_orig_ctx as u32 * QWEN_YARN_MAX_FACTOR),
            qualified_ctx: Some(262144),
            qualified_banks: Some(2),
            qualified_prompt: None,
            media_serial: false,
        },
        ModelFamily::Step37 => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Sidecar,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Both,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(262144),
            qualified_ctx: Some(65536),
            qualified_banks: Some(2),
            qualified_prompt: Some(6300),
            media_serial: true,
        },
        // Ling-3.3's native 1M context leaves room for one session, so text,
        // media and DSpark share the serial lane; banks are opt-in.
        ModelFamily::Ling31Vq if variant == Variant::Ling33FlashVq => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Serial,
            // A one-token draft is the open's default with MTP off.
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(LING33_CTX_MAX),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: true,
        },
        // GLM VQ's surface: banks own KDA state and latent rows over shared
        // scratch; free memory beside the 108 GiB trunk bounds their count.
        ModelFamily::Ling31Vq => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Both,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(LING31_CTX_MAX),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            // Ling-3.2 media runs on the serial graph beside text banks.
            media_serial: variant == Variant::Ling32FlashVq,
        },
        // Banks own their KV rows (FP8 full-layer rows, sliding rings) over
        // graph 0's scratch; partial reuse checkpoints the rings' windows.
        // The DFlash2 drafter (`--mtp`) drafts on the serial lane only.
        ModelFamily::BeamVq => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Sidecar,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Serial,
            // A one-token draft is the open's default with MTP off (MiMo's rule).
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(BEAM_CTX_MAX),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
        // Banks own their FP8 latent and index-key rows over graph 0's
        // scratch; every prefix is exact, so partial reuse forks without
        // checkpoint slots. The release ships no drafter.
        ModelFamily::Axk2Vq => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::None,
            mtp_support: Support::None,
            spec_lane: SpecLane::None,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(AXK2_CTX_MAX),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
        ModelFamily::Xing41Vq => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(1_048_576),
            qualified_ctx: Some(XING41_CHECK_CTX),
            qualified_banks: Some(2),
            qualified_prompt: Some(22),
            media_serial: false,
        },
        ModelFamily::Ernie55Vq => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(1_048_576),
            qualified_ctx: Some(4096),
            qualified_banks: Some(2),
            qualified_prompt: Some(2750),
            media_serial: false,
        },
        ModelFamily::NemochonkVq => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(1_048_576),
            qualified_ctx: Some(2048),
            qualified_banks: Some(2),
            qualified_prompt: Some(686),
            media_serial: true,
        },
        ModelFamily::Glm54Vq => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(1_048_576),
            qualified_ctx: Some(12_288),
            qualified_banks: Some(2),
            qualified_prompt: Some(8292),
            media_serial: true,
        },
        // K2-Horizon keeps position-indexed full GQA pages in every layer.
        ModelFamily::K2hVq => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::None,
            mtp_support: Support::None,
            spec_lane: SpecLane::None,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(K2H_CTX_MAX),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
        // gemma4_vq serves both lanes. The serial session runs one row per
        // forward with a kept prefix checkpoint; the banked lane owns each
        // bank's KV caches of both layouts over graph 0's scratch
        // (ds4_gemma4_batch.inc). Every cache row is position-indexed, so any
        // prefix of a bank is exact and partial reuse needs no checkpoint
        // slots; the session payload carries both layouts and restores
        // exactly, and a bank serializes through it. Its MTP drafter is a
        // second checkpoint, hence Sidecar.
        ModelFamily::Gemma4Vq => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            // The session payload carries both KV layouts (the sliding ring
            // and the full context) and restores exactly.
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            // The drafter is the family's own `mtp` part (`--mtp`), and it
            // executes on the serial lane only: the bank driver has no
            // draft/verify round for this family. Present, not qualified:
            // tests/gemma4_mtp_gate holds the token stream, but draft 6
            // loses to plain decode at 13K (docs/models/gemma4-vq.md), so drafting
            // stays opt-in with `--mtp-mode on`.
            mtp: MtpKind::Sidecar,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(262_144),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
        // Banks own their MSA index keys and NVFP4 K/V over graph 0's
        // scratch; the native 1M context leaves room for one. The release's
        // DSpark part (mapped only when drafting, as Ling-3.1's MTP part)
        // drafts in the serial session (Beam's rule).
        ModelFamily::MinimaxVq => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Serial,
            // A one-token draft is the open's default with MTP off.
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(MINIMAX_CTX_MAX),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            // Images and videos sync on the serial lane (the release's vision part).
            media_serial: true,
        },
        // The native 1M context, DSpark (block of 8) and images run on the
        // serial lane by default. Banks are opt-in (--max-seqs 2 or more):
        // each owns its full-layer blocks (and SSD tier), sliding rings and
        // convolution histories over graph 0's scratch, and a fork below the
        // frontier restores a checkpoint slot.
        ModelFamily::Inkling2Vq => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Serial,
            // A one-token draft is the open's default with MTP off.
            spec_draft_min: 2,
            host: HostNeed::Cuda,
            ctx_max: Some(INKLING2_CTX_MAX),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: true,
        },
        // Ling matches the Qwen text-bank surface: two persistent banks,
        // partial reuse and disk KV. Images stay serial beside those banks
        // (Step), not on Qwen's bank-image path. No MTP predictor.
        ModelFamily::Ling3Vl => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::None,
            mtp_support: Support::None,
            spec_lane: SpecLane::None,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(crate::ling3vl::YARN_CONTEXT),
            qualified_ctx: Some(65536),
            qualified_banks: Some(2),
            qualified_prompt: None,
            media_serial: true,
        },
        ModelFamily::SolarOpen2 => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::None,
            mtp_support: Support::None,
            spec_lane: SpecLane::None,
            spec_draft_min: 1,
            host: HostNeed::Graph,
            ctx_max: None,
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
        ModelFamily::Motif3 => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::None,
            mtp_support: Support::None,
            spec_lane: SpecLane::None,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(262144),
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
        ModelFamily::ExaoneMoe => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::None,
            mtp_support: Support::None,
            spec_lane: SpecLane::None,
            spec_draft_min: 1,
            host: HostNeed::Graph,
            ctx_max: None,
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
        ModelFamily::Dots3Note => ServingCaps {
            family,
            variant,
            banks: BankLane::OptIn,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(524288),
            qualified_ctx: None,
            qualified_banks: Some(1),
            qualified_prompt: None,
            media_serial: false,
        },
        ModelFamily::Inkling => ServingCaps {
            family,
            variant,
            banks: BankLane::Serial,
            bank_support: Support::None,
            reuse: ReuseKind::Exact,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::Sidecar,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Serial,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(SHAPE_INKLING_SMALL.rope_orig_ctx as u32),
            qualified_ctx: Some(1024),
            qualified_banks: Some(1),
            qualified_prompt: None,
            media_serial: false,
        },
        ModelFamily::Glm53 => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Present,
            reuse: ReuseKind::Partial,
            reuse_support: Support::Present,
            disk: Support::Present,
            snapshot: Support::Present,
            mtp: MtpKind::Embedded,
            mtp_support: Support::Present,
            spec_lane: SpecLane::Both,
            spec_draft_min: 1,
            host: HostNeed::Cuda,
            ctx_max: Some(GLM_CTX_MAX),
            qualified_ctx: Some(GLM_QUALIFIED_CTX),
            qualified_banks: Some(1),
            qualified_prompt: None,
            media_serial: true,
        },
        ModelFamily::DeepSeek4 => ServingCaps {
            family,
            variant,
            banks: BankLane::Persistent,
            bank_support: Support::Qualified,
            reuse: ReuseKind::Exact,
            reuse_support: Support::Qualified,
            disk: Support::Qualified,
            snapshot: Support::Qualified,
            mtp: MtpKind::DeepSeek,
            mtp_support: Support::Qualified,
            spec_lane: SpecLane::Bank,
            spec_draft_min: 1,
            host: HostNeed::Any,
            ctx_max: None,
            qualified_ctx: None,
            qualified_banks: None,
            qualified_prompt: None,
            media_serial: false,
        },
    }
}

/// The switch a family's native reads before it builds banks; None where
/// banks need no opt-in.
pub(crate) fn bank_opt_in_env(family: ModelFamily) -> Option<&'static str> {
    match family {
        ModelFamily::Dots3Note => Some("DS4_DOTS3_BATCH"),
        ModelFamily::Step37 => Some("DS4_STEP37_BATCH"),
        ModelFamily::Qwen4Exp => Some("DS4_QWEN_BATCH"),
        ModelFamily::Inkling2Vq => Some("DS4_INKLING2_BATCH"),
        ModelFamily::Xing41Vq => Some("DS4_XING41_BATCH"),
        ModelFamily::NemochonkVq => Some("DS4_NEMOCHONK_BATCH"),
        ModelFamily::Glm54Vq => Some("DS4_GLM54_BATCH"),
        ModelFamily::Ernie55Vq => Some("DS4_ERNIE55_BATCH"),
        _ => None,
    }
}

pub fn caps_from_shape(shape: Shape) -> ServingCaps {
    serving_caps(shape.family, shape.variant)
}

pub fn caps_from_ident(id: &Identified) -> ServingCaps {
    caps_from_shape(id.shape)
}

pub fn resolve_plan(
    req: &ServingRequest,
    caps: Option<ServingCaps>,
    facts: &EngineFacts,
) -> ResolvedPlan {
    let mut issues = Vec::new();
    let requested = RequestedView {
        lane: req.lane,
        prefix_reuse: req.prefix_reuse,
        mtp_mode: req.mtp_mode,
        max_seqs: req.max_seqs,
        ctx: req.ctx,
        native_chunk: req.native_chunk,
        ssd_streaming: req.ssd_streaming,
        ssd_streaming_cold: req.ssd_streaming_cold,
        ssd_streaming_cache_experts: req.ssd_streaming_cache_experts,
        ssd_streaming_cache_bytes: req.ssd_streaming_cache_bytes,
        mem_floor_gb: req.mem_floor_gb,
        disk_dir: req.kv_disk_dir.is_some(),
        mtp_path: req.mtp_path.is_some(),
        backend: req.backend,
    };

    let Some(caps) = caps else {
        return ResolvedPlan {
            family: None,
            variant: None,
            family_name: "unknown",
            caps: None,
            requested,
            effective: default_effective(req),
            qualified: QualifiedView {
                prefix_reuse: Support::None,
                disk: Support::None,
                ssd_streaming: Support::None,
                mtp: Support::None,
                banks: Support::None,
                ctx: None,
                banks_n: None,
                prompt: None,
                native_chunk: None,
                ssd_streaming_cache_experts: None,
                note: "no model identified; family limits unknown",
            },
            issues: vec![if req.check_config {
                error(
                    "family_unknown",
                    "--check-config requires an identified GGUF",
                )
            } else {
                warn(
                    "family_unknown",
                    "no GGUF identified; capability checks skipped",
                )
            }],
            quote: None,
        };
    };
    // Beam cannot open banks beside DFlash2. On Gemma, an explicit draft
    // request takes the serial lane when the operator left bank width on auto.
    let serial_sidecar = match caps.family {
        ModelFamily::BeamVq => req.mtp_path.is_some(),
        ModelFamily::Gemma4Vq => req.max_seqs == MaxSeqs::Auto && req.mtp_mode == MtpMode::On,
        _ => false,
    };
    let caps = if serial_sidecar {
        ServingCaps {
            banks: BankLane::Serial,
            bank_support: Support::None,
            ..caps
        }
    } else {
        caps
    };

    // Gemma-4's discrete stream is opt-in and its cache is native-owned
    // (ssd.rs resolve_budget returns early); GLM-5.3 keeps the full quote.
    let ssd_supported = matches!(caps.family, ModelFamily::Glm53 | ModelFamily::Gemma4Vq)
        && req.backend == Backend::Cuda
        && req.distribution == Distribution::Single;
    let unqualified_artifact =
        caps.family == ModelFamily::Glm53 && facts.artifact_qualified == Some(false);
    if unqualified_artifact {
        issues.push(warn(
            "artifact_unqualified",
            "current GLM artifact has no workload qualification; family evidence is historical",
        ));
    }
    if (!req.ssd_streaming
        && (req.ssd_streaming_cold
            || req.ssd_streaming_cache_experts.is_some()
            || req.ssd_streaming_cache_bytes.is_some()))
        || (req.ssd_streaming_cache_experts.is_some() && req.ssd_streaming_cache_bytes.is_some())
    {
        issues.push(error(
            "ssd_options",
            "SSD cold/cache options require streaming and one exclusive count or byte budget",
        ));
    }
    if req.ssd_streaming {
        if !ssd_supported {
            issues.push(error(
                "ssd_unsupported",
                "SSD streaming requires one CUDA model of a supported family (GLM-5.3 or Gemma-4)",
            ));
        }
        if facts.ssd_cache_experts.is_none() {
            issues.push(error(
                "ssd_quote_missing",
                "SSD streaming requires a validated tensor/cache quote",
            ));
        }
        issues.push(warn(
            "ssd_unqualified",
            "SSD expert streaming awaits artifact and workload qualification",
        ));
    }
    let (mut max_seqs, mut banks_opt_in) =
        resolve_seqs(req.max_seqs, caps, facts, req.backend, &mut issues);
    let quote = apply_quote(
        req,
        caps,
        facts,
        req.max_seqs,
        &mut max_seqs,
        &mut banks_opt_in,
        &mut issues,
    );
    let driver = bank_driver(req, caps, max_seqs, facts);
    let reuse = resolve_reuse(req, caps, driver, facts, &mut issues);
    let (mtp_mode, mtp_weights) = resolve_mtp(req, caps, facts, driver, &mut issues);
    // A draft below the family minimum allocates no speculative runtime, so
    // the plan would claim a feature that runs ordinary decode.
    let draft = req.mtp_draft.unwrap_or(caps.default_draft());
    if matches!(
        caps.family,
        ModelFamily::Glm53
            | ModelFamily::Glm53Vq
            | ModelFamily::Gemma4Vq
            | ModelFamily::Ling31Vq
            | ModelFamily::Hy4
            | ModelFamily::Xing41Vq
            | ModelFamily::NemochonkVq
            | ModelFamily::Glm54Vq
            | ModelFamily::Ernie55Vq
    ) || caps.variant == Variant::Agnes31ProVq
    {
        if let Err(failure) = crate::check_draft(caps.variant, caps.family, draft as i32) {
            issues.push(error("mtp_draft", failure.message));
        }
    }
    let (mtp_mode, mtp_draft) = match mtp_mode {
        mode if caps.variant == Variant::DeepSeek41Flash => {
            // Towers draft the artifact's fixed block; the native scheduler
            // chooses verification width per round, not a common draft count.
            if req.mtp_draft.is_some() {
                issues.push(error(
                    "mtp_draft_unsupported",
                    "V4.1 --mtp-draft cannot change the artifact's draft block; use --dspark-verify to pin verification",
                ));
            }
            (mode, None)
        }
        MtpMode::Off => (MtpMode::Off, None),
        _ if caps.family == ModelFamily::IQuestQ1 && draft > crate::iquest::DRAFT_SLOTS as i32 => {
            issues.push(error(
                "mtp_draft",
                "IQuest-Q1 accepts at most seven recursive draft tokens",
            ));
            (MtpMode::Off, None)
        }
        _ if caps.family == ModelFamily::NaiveN05
            && draft > crate::naive::DRAFT_PROPOSALS as i32 =>
        {
            issues.push(error(
                "mtp_draft",
                "Naive DSpark accepts at most six draft tokens",
            ));
            (MtpMode::Off, None)
        }
        _ if caps.family == ModelFamily::Dots3Note && draft > DOTS3_MAX_DRAFT => {
            issues.push(error(
                "mtp_draft",
                "dots3 MTP draft exceeds the three-token trial limit",
            ));
            (MtpMode::Off, None)
        }
        mode if draft >= caps.spec_draft_min => (mode, Some(draft)),
        mode => {
            let message = format!(
                "{} speculation needs --mtp-draft of at least {}",
                caps.variant_name(),
                caps.spec_draft_min
            );
            issues.push(if mode == MtpMode::On {
                error("mtp_draft", message)
            } else {
                warn("mtp_draft", message)
            });
            (MtpMode::Off, None)
        }
    };
    let disk = resolve_disk(req, caps, facts, &mut issues);
    let (qualified_ctx, qualified_prompt) =
        measured_limits(caps, req, facts, max_seqs, driver, mtp_draft);

    // The native open and session creation refuse these hosts outright, so
    // the check cannot approve the one it was pointed at.
    // No family but DeepSeek implements a distributed session, and the
    // backend each one accepts differs.
    let sliced = req.distribution == Distribution::Sliced;
    let host_refused = match caps.host {
        HostNeed::Any => false,
        HostNeed::Graph => req.backend == Backend::Cpu || sliced,
        HostNeed::Cuda => req.backend != Backend::Cuda || sliced,
    };
    if host_refused {
        issues.push(error(
            "family_host",
            match (caps.host, sliced) {
                (_, true) => format!(
                    "{} does not implement distributed layer sessions",
                    caps.variant_name()
                ),
                (HostNeed::Graph, _) => {
                    format!("{} sessions need a graph backend", caps.variant_name())
                }
                _ => format!("{} sessions need the CUDA backend", caps.variant_name()),
            },
        ));
    }

    // Both the batch context and the serial session refuse a nonpositive
    // context, so an approved plan has to have one.
    if req.ctx <= 0 {
        issues.push(error(
            "ctx_invalid",
            format!("ctx {} cannot create a session", req.ctx),
        ));
    } else if caps.ctx_max.is_some_and(|max| req.ctx as u32 > max) {
        // A hard session maximum, not a qualification bound: the server
        // would listen and then fail the first request.
        issues.push(error(
            "ctx_unavailable",
            format!(
                "{} sessions cap ctx at {}",
                caps.variant_name(),
                caps.ctx_max.unwrap_or_default()
            ),
        ));
    } else if let Some(qctx) = qualified_ctx {
        if req.ctx as u32 > qctx {
            issues.push(warn(
                "ctx_unqualified",
                format!("configured ctx {} exceeds qualified ctx {qctx}", req.ctx),
            ));
        }
    }
    if qualified_prompt.is_some() {
        issues.push(warn(
            "prompt_bound",
            "configured ctx is not a full-length request proof",
        ));
    }
    if caps.media_serial && max_seqs > 1 {
        issues.push(warn(
            "media_serial",
            "image requests use the serial lane beside text banks",
        ));
    }
    if !serves_media(caps, req.ctx) {
        issues.push(warn(
            "media_text_only",
            format!("ctx {} above the native context serves text only", req.ctx),
        ));
    }

    if facts.ipc_pending && req.check_config {
        issues.push(error(
            "ipc_unverified",
            "check-config cannot verify IPC owner/import availability without opening the model",
        ));
    }
    if facts.artifact_ok == Some(false) {
        issues.push(error(
            "artifact_invalid",
            format!("{} artifact cannot load", caps.variant_name()),
        ));
    }
    if facts.dspark_ok == Some(false) {
        issues.push(error(
            "dspark_artifact",
            format!("{} cannot attach the DSpark drafter", caps.variant_name()),
        ));
    }
    if facts.vision_path_ok == Some(false) {
        issues.push(error(
            "vision_artifact",
            format!("{} cannot open the --vision artifact", caps.variant_name()),
        ));
    }

    if caps.family == ModelFamily::IQuestQ1
        && req
            .native_chunk
            .is_some_and(|chunk| !(1..=crate::iquest::PREFILL_MAX).contains(&chunk))
    {
        issues.push(error(
            "native_chunk",
            format!(
                "IQuest-Q1 native prefill chunk must be 1..={}",
                crate::iquest::PREFILL_MAX
            ),
        ));
    }
    let native = facts.native_chunk.or(req.native_chunk);
    if caps.family == ModelFamily::Glm53
        && req
            .native_chunk
            .is_some_and(|n| !(1..=GLM_PREFILL_MAX).contains(&n))
    {
        issues.push(error(
            "native_chunk",
            "GLM native prefill rows must be 1..2048",
        ));
    }
    let prefill_window = if caps.family == ModelFamily::Glm53 && max_seqs == 1 {
        crate::ssd_quote::prefill_window(
            req,
            facts.ssd_cache_experts,
            native.unwrap_or(0),
            crate::SHAPE_GLM53_FLASH.n_expert,
        )
    } else {
        None
    };
    let sched_cap = prefill_window.or(native);
    let requested_boot = req
        .sched_chunk
        .unwrap_or(prefill_window.unwrap_or(caps.cold_chunk()));
    if req.chunk_fence == ChunkFence::On && requested_boot > PREFILL_CHUNK_FENCE {
        issues.push(warn(
            "chunk_fenced",
            format!("prefill chunk {requested_boot} is capped at {PREFILL_CHUNK_FENCE}"),
        ));
    }
    let requested_live = req.sched_chunk_live.unwrap_or(DEFAULT_SCHED_LIVE);
    if let Some(native) = sched_cap {
        if req.sched_chunk.is_some() && requested_boot > native {
            issues.push(error(
                "chunk_past_native",
                format!("prefill chunk {requested_boot} exceeds native capacity {native}"),
            ));
        }
        if req.sched_chunk_live.is_some() && requested_live > native {
            issues.push(error(
                "chunk_past_native",
                format!("live prefill chunk {requested_live} exceeds native capacity {native}"),
            ));
        }
    }
    if chunk_unverified(requested_boot, sched_cap, req.chunk_fence) {
        issues.push(error(
            "chunk_unverified",
            format!("prefill chunk {requested_boot} is below the verified set"),
        ));
    }
    if chunk_unverified(requested_live, sched_cap, req.chunk_fence) {
        issues.push(error(
            "chunk_unverified",
            format!("live prefill chunk {requested_live} is below the verified set"),
        ));
    }
    let sched_chunk = snap_verified_chunk(requested_boot, sched_cap, req.chunk_fence);
    let mut sched_live = snap_verified_chunk(requested_live, sched_cap, req.chunk_fence);
    if sched_live > sched_chunk {
        sched_live = sched_chunk;
    }

    let qualified = QualifiedView {
        // Old qualification covers the recorded width only; wider workspace
        // support and a successful boot cannot extend that evidence.
        native_chunk: match caps.family {
            ModelFamily::Glm53 if !req.ssd_streaming && !unqualified_artifact => Some(128),
            ModelFamily::Xing41Vq => qualified_ctx,
            ModelFamily::Ernie55Vq => qualified_ctx.map(|_| ERNIE55_QUALIFIED_CHUNK),
            _ => None,
        },
        ssd_streaming_cache_experts: None,
        // Resolution never returns a reuse stronger than the family's, and
        // exact-frontier reuse is a subset of a qualified partial path, so a
        // downgraded plan keeps the family's verification level.
        prefix_reuse: if reuse == ReuseKind::None {
            Support::None
        } else {
            caps.reuse_support
        },
        disk: if disk { caps.disk } else { Support::None },
        ssd_streaming: if req.ssd_streaming && ssd_supported {
            Support::Present
        } else {
            Support::None
        },
        mtp: if !mtp_weights {
            Support::None
        } else if (caps.family == ModelFamily::Ernie55Vq && mtp_draft.is_some_and(|n| n > 3))
            || (caps.family == ModelFamily::Xing41Vq && qualified_ctx.is_none())
        {
            Support::Present
        } else {
            caps.mtp_support
        },
        banks: if unqualified_artifact {
            Support::Present
        } else if max_seqs > 1 {
            caps.bank_support
        } else {
            Support::Qualified
        },
        ctx: if req.ssd_streaming || unqualified_artifact {
            None
        } else {
            qualified_ctx
        },
        banks_n: if unqualified_artifact {
            None
        } else if matches!(caps.family, ModelFamily::Ernie55Vq | ModelFamily::Xing41Vq) {
            qualified_ctx.map(|_| max_seqs)
        } else {
            caps.qualified_banks
        },
        prompt: if req.ssd_streaming || unqualified_artifact {
            None
        } else {
            qualified_prompt
        },
        note: if unqualified_artifact {
            "current GLM artifact has no workload qualification; family 2K evidence is historical"
        } else if req.ssd_streaming {
            "SSD expert streaming is unverified"
        } else {
            qualified_note(caps)
        },
    };

    ResolvedPlan {
        family: Some(caps.family),
        variant: Some(caps.variant),
        family_name: caps.variant_name(),
        caps: Some(caps),
        requested,
        effective: EffectiveView {
            prefix_reuse: reuse,
            mtp_mode,
            mtp_weights,
            mtp_draft,
            max_seqs,
            ctx: req.ctx,
            ssd_streaming: req.ssd_streaming && ssd_supported && facts.ssd_cache_experts.is_some(),
            ssd_streaming_cold: req.ssd_streaming && req.ssd_streaming_cold,
            ssd_streaming_cache_experts: facts.ssd_cache_experts,
            ssd_streaming_cache_bytes: facts.ssd_cache_bytes,
            mem_floor_gb: req.mem_floor_gb,
            disk,
            banks_opt_in,
            sched_chunk,
            sched_chunk_live: sched_live,
            bank_persist_min: req.bank_persist_min.unwrap_or(DEFAULT_BANK_PERSIST),
            disk_min_tokens: req.kv_min_tokens,
            native_chunk: native,
            ring_rows: facts.ring_rows,
            prefill_window,
        },
        qualified,
        quote,
        issues,
    }
}

impl ServingCaps {
    /// Rows a prompt prefills at a time while nothing decodes. Agnes reads its
    /// experts once a pass: 8,192 rows run a tenth faster than twice 4,096.
    fn cold_chunk(self) -> u32 {
        if self.variant == Variant::Agnes31ProVq {
            return PREFILL_CHUNK_FENCE;
        }
        DEFAULT_SCHED_CHUNK
    }

    /// Drafts a boot runs without `--mtp-draft`: the family's fewest, or
    /// Ling-3.3's and Agnes's whole block, of which each pass verifies the
    /// proposals their confidence is worth ([`crate::ling31_mtp`]).
    pub(crate) fn default_draft(self) -> i32 {
        match self.variant {
            Variant::Ling33FlashVq => LING33_DRAFTS,
            Variant::Agnes31ProVq => crate::agnes_vq::dflash2::DRAFTS,
            _ => self.spec_draft_min,
        }
    }

    fn variant_name(self) -> &'static str {
        match self.variant {
            Variant::Flash => "deepseek4-flash",
            Variant::Intellect4 => "intellect4",
            Variant::Pro => "deepseek4-pro",
            Variant::SolarOpen2_250B => "solar-open2",
            Variant::Motif3 => "motif3",
            Variant::Kexaone236B => "k-exaone",
            Variant::Dots3NotePrev => "dots3-note",
            Variant::Qwen38FlashNext => "qwen4exp",
            Variant::Agnes31ProVq => "agnes_vq",
            Variant::Glm53Flash => "glm5-next",
            Variant::Glm53FlashVq => "GLM-5.3-Flash-VQ",
            Variant::Ling31FlashVq => "ling31_vq",
            Variant::Ling32FlashVq => "ling32_vq",
            Variant::Ling33FlashVq => "ling33_vq",
            Variant::BeamVq => "beam_vq",
            Variant::MinimaxVq => "minimax_m3_vq",
            Variant::Xing41PreviewVq => "xing41_vq",
            Variant::NemochonkFlashVq => "nemochonk_vq",
            Variant::Glm54Vq => "glm54_vq",
            Variant::Ernie55FlashPreviewVq => "ernie55_vq",
            Variant::Axk2Vq => "axk2_vq",
            Variant::Gemma4A4bVq => "gemma4_vq",
            Variant::Inkling2SmallVq => "inkling2_vq",
            Variant::K2HorizonVq => "k2_horizon_vq",
            Variant::Hy4FlashMxq => "hy_v4_flash",
            Variant::Hy41FlashVq => "hy41_vq",
            Variant::K2Horizon375B => "k2-horizon",
            Variant::InklingSmall => "inkling",
            Variant::Step37Flash => "step35",
            Variant::Ling30FlashVl => "bailingmoe3",
            Variant::Mimo26Flash => "mimo2",
            Variant::Mimo26FlashVq => "mimo2_vq",
            Variant::Qwen35_27B => "qwen35",
            Variant::NaiveN05Flash => "naive_n05_flash",
            Variant::IQuestQ1 => "iquest_q1",
            Variant::DeepSeek41Flash => "deepseek4-v41-flash",
        }
    }
}

impl ResolvedPlan {
    /// The memory quote cannot host this plan even at one bank.
    pub fn over_quote(&self) -> bool {
        self.issues.iter().any(|issue| issue.code == QUOTE_OVERFLOW)
    }

    pub fn has_errors(&self) -> bool {
        self.issues.iter().any(|i| i.level == IssueLevel::Error)
    }

    /// Listen and model-open share this gate so an impossible mix never binds.
    pub fn may_listen(&self) -> bool {
        !self.has_errors()
    }

    /// Serial-only speculation must bypass native bank fitting and routing.
    pub fn uses_serial_mtp(&self) -> bool {
        self.effective.mtp_mode != MtpMode::Off
            && self
                .caps
                .is_some_and(|caps| caps.spec_lane == SpecLane::Serial)
    }

    /// The operator asked for the bank lane by naming a width, unless the
    /// resolved MTP mode requires a serial session. Hosts must
    /// adopt this, not only the published env — a config captured before
    /// resolution keeps its own legacy `DS4_SERVER_CONTINUOUS`. `auto`
    /// expresses no preference, so it leaves that switch alone: the README
    /// promises `DS4_SERVER_CONTINUOUS=0` forces the static/serial route.
    pub fn wants_bank_lane(&self) -> bool {
        // The legacy switch and the width are orthogonal: `--max-seqs N`
        // sizes the banks the static lane coalesces over, it does not ask
        // for continuous routing the switch turned off.
        if self.uses_serial_mtp()
            || self.requested.lane == LaneMode::Serial
            || self.requested.backend != Backend::Cuda
            || self.requested.max_seqs == MaxSeqs::Off
        {
            return false;
        }
        matches!(self.requested.max_seqs, MaxSeqs::Fixed(_))
    }

    pub fn env_overrides(&self) -> Vec<(String, String)> {
        // The legacy alias round-trips: a forced-serial `0` must not come
        // back as width 1, or a re-read would re-enable the bank lane.
        let coalesce_max = match self.requested.max_seqs {
            MaxSeqs::Off => "0".to_string(),
            _ => self.effective.max_seqs.to_string(),
        };
        let mut out = vec![("DS4_SERVER_COALESCE_MAX".into(), coalesce_max)];
        match self.effective.prefix_reuse {
            ReuseKind::None => {
                out.push(("DS4_SERVER_FORK".into(), "0".into()));
                out.push(("DS4_SERVER_FORK_PARTIAL".into(), "0".into()));
            }
            ReuseKind::Exact => {
                out.push(("DS4_SERVER_FORK".into(), "1".into()));
                out.push(("DS4_SERVER_FORK_PARTIAL".into(), "0".into()));
            }
            ReuseKind::Partial => {
                out.push(("DS4_SERVER_FORK".into(), "1".into()));
                out.push(("DS4_SERVER_FORK_PARTIAL".into(), "1".into()));
            }
        }
        if self.uses_serial_mtp() {
            out.push(("DS4_SERVER_CONTINUOUS".into(), "0".into()));
        } else if self.wants_bank_lane() {
            out.push(("DS4_SERVER_CONTINUOUS".into(), "1".into()));
        }
        // 0/1 so a later fitted-down plan can retract. Step width 1 is
        // serial MTP, Inkling-2's the serial session; Qwen width 1 is still a
        // bank.
        if let Some(key) = self
            .family
            .filter(|f| {
                matches!(
                    f,
                    ModelFamily::Step37
                        | ModelFamily::Dots3Note
                        | ModelFamily::Inkling2Vq
                        | ModelFamily::Xing41Vq
                        | ModelFamily::NemochonkVq
                        | ModelFamily::Glm54Vq
                        | ModelFamily::Ernie55Vq
                )
            })
            .and_then(bank_opt_in_env)
        {
            out.push((
                key.into(),
                if self.effective.max_seqs > 1 {
                    "1".into()
                } else {
                    "0".into()
                },
            ));
        }
        if let Some(key) = self
            .family
            .filter(|f| *f == ModelFamily::Qwen4Exp)
            .and_then(bank_opt_in_env)
        {
            out.push((
                key.into(),
                if self.requested.backend == Backend::Cuda
                    && self.effective.max_seqs >= 1
                    && self.requested.max_seqs != MaxSeqs::Off
                {
                    "1".into()
                } else {
                    "0".into()
                },
            ));
        }
        if self.effective.mtp_mode == MtpMode::Off {
            out.push(("DS4_MTP_SPEC_DISABLE".into(), "1".into()));
        }
        if self.family == Some(ModelFamily::Dots3Note) {
            out.push((
                "DS4_DOTS3_MTP".into(),
                if self.effective.mtp_mode == MtpMode::On {
                    "1"
                } else {
                    "0"
                }
                .into(),
            ));
        }
        if matches!(
            self.family,
            Some(ModelFamily::Glm53 | ModelFamily::Glm53Vq | ModelFamily::Ling31Vq)
        ) {
            let name = match self.family {
                Some(ModelFamily::Glm53Vq) => "DS4_GLMVQ_MTP",
                Some(ModelFamily::Ling31Vq) => "DS4_LING31_MTP",
                _ => "DS4_GLM53_MTP",
            };
            out.push((
                name.into(),
                if self.effective.mtp_mode == MtpMode::On {
                    "1"
                } else {
                    "0"
                }
                .into(),
            ));
        }
        if self.family == Some(ModelFamily::Glm53) {
            // Serial media graphs share this policy with continuous banks.
            out.push((
                "DS4_GLM53_PREFILL_WINDOW".into(),
                self.effective.prefill_window.unwrap_or(0).to_string(),
            ));
        }
        // Never publish a yield past the allocated native workspace.
        let cap = self
            .effective
            .prefill_window
            .or(self.effective.native_chunk);
        let boot = published_chunk(self.effective.sched_chunk, cap);
        let live = published_chunk(self.effective.sched_chunk_live, cap);
        out.push(("DS4_CONT_PREFILL_CHUNK".into(), boot.to_string()));
        out.push(("DS4_CONT_PREFILL_CHUNK_LIVE".into(), live.to_string()));
        // C family allocators read DS4_*_PREFILL_CHUNK, not --native-chunk.
        if let Some(native) = self.effective.native_chunk {
            if let Some(key) = self.native_prefill_env() {
                let value = native;
                out.push((key.into(), value.to_string()));
            }
        }
        if let Some(rows) = self.effective.ring_rows {
            out.push((
                crate::serving_host::LING33_RING_ENV.into(),
                rows.to_string(),
            ));
        }
        out
    }

    fn native_prefill_env(&self) -> Option<&'static str> {
        // V4.1 has no settable prefill chunk in the port yet (the engine's
        // --v41-chunk is a recorded gap); the DeepSeek4 family default
        // (DS4_METAL_PREFILL_CHUNK) would mislead.
        if self.variant == Some(Variant::DeepSeek41Flash) {
            return None;
        }
        match self.family {
            Some(ModelFamily::Qwen4Exp) => Some("DS4_QWEN_PREFILL_CHUNK"),
            Some(ModelFamily::Step37) => Some("DS4_STEP37_PREFILL_CHUNK"),
            Some(ModelFamily::Ling3Vl) => Some("DS4_LING3VL_PREFILL_CHUNK"),
            Some(ModelFamily::Inkling) => Some("DS4_INKLING_PREFILL_CHUNK"),
            Some(ModelFamily::ExaoneMoe) => Some("DS4_EXAONE_PREFILL_CHUNK"),
            Some(ModelFamily::Motif3) => Some("DS4_MOTIF3_PREFILL_CHUNK"),
            Some(ModelFamily::SolarOpen2 | ModelFamily::DeepSeek4) => {
                Some("DS4_METAL_PREFILL_CHUNK")
            }
            Some(ModelFamily::Dots3Note) => Some("DS4_DOTS3_PREFILL_CHUNK"),
            Some(ModelFamily::Mimo2) => Some("DS4_MIMO2_PREFILL_CHUNK"),
            Some(ModelFamily::IQuestQ1) => Some("DS4_IQUEST_PREFILL_CHUNK"),
            Some(ModelFamily::NaiveN05) => Some("DS4_NAIVE_PREFILL_CHUNK"),
            Some(ModelFamily::Glm53) => Some("DS4_GLM53_PREFILL_ROWS"),
            Some(ModelFamily::Glm53Vq) => Some("DS4_GLMVQ_PREFILL_ROWS"),
            Some(ModelFamily::Ling31Vq) => Some("DS4_LING31_PREFILL_CHUNK"),
            Some(ModelFamily::Hy4) => Some("DS4_HY4_PREFILL_CHUNK"),
            Some(ModelFamily::BeamVq) => Some("DS4_BEAM_PREFILL_CHUNK"),
            Some(ModelFamily::MinimaxVq) => Some("DS4_MINIMAX_PREFILL_CHUNK"),
            Some(ModelFamily::Axk2Vq) => Some("DS4_AXK2_PREFILL_CHUNK"),
            Some(ModelFamily::Gemma4Vq) => Some("DS4_GEMMA4_PREFILL_CHUNK"),
            Some(ModelFamily::Inkling2Vq) => Some("DS4_INKLING2_PREFILL_CHUNK"),
            Some(ModelFamily::Xing41Vq) => Some("DS4_XING41_PREFILL_CHUNK"),
            Some(ModelFamily::NemochonkVq) => Some("DS4_NEMOCHONK_PREFILL_CHUNK"),
            Some(ModelFamily::Glm54Vq) => Some("DS4_GLM54_PREFILL_CHUNK"),
            Some(ModelFamily::Ernie55Vq) => Some("DS4_ERNIE55_PREFILL_CHUNK"),
            Some(ModelFamily::K2hVq) => Some("DS4_K2H_PREFILL_CHUNK"),
            _ => None,
        }
    }

    fn controls_json(&self) -> Value {
        // Proposals use the same allocator mapping and capability table as
        // admission. An unidentified model or workspace offers no chunk choices.
        let scheduler_chunks: Vec<_> = self
            .caps
            .and(
                self.effective
                    .prefill_window
                    .or(self.effective.native_chunk),
            )
            .map(|cap| {
                if self.family == Some(ModelFamily::Glm53)
                    && cap > 0
                    && cap < VERIFIED_PREFILL_CHUNKS[0]
                {
                    return vec![cap];
                }
                VERIFIED_PREFILL_CHUNKS
                    .iter()
                    .copied()
                    .filter(|n| *n <= cap)
                    .collect()
            })
            .unwrap_or_default();
        json!({
            "native_prefill_env": self.caps.and_then(|_| self.native_prefill_env()),
            "scheduler_chunks": scheduler_chunks,
            "prefix_reuse": self.caps.map(|caps| match caps.reuse {
                ReuseKind::None => "none",
                ReuseKind::Exact => "exact",
                ReuseKind::Partial => "partial",
            }),
            "banks": self.caps.map(|caps| match caps.banks {
                BankLane::Serial => "serial",
                BankLane::OptIn => "opt_in",
                BankLane::Persistent => "persistent",
            }),
            "mtp": self.caps.map(|caps| caps.mtp_support.as_str()),
            "disk": self.caps.map(|caps| caps.disk.as_str()),
        })
    }

    /// Pass the quoted workspace to native allocators that consume this argument.
    pub fn batch_max_total_tokens(&self, ctx: i32, width: i32) -> i32 {
        match self.family {
            Some(ModelFamily::DeepSeek4) => {
                self.effective
                    .native_chunk
                    .unwrap_or(DEFAULT_SCHED_CHUNK.min(ctx.max(1) as u32)) as i32
            }
            Some(ModelFamily::SolarOpen2) => {
                self.effective.native_chunk.map(|n| n as i32).unwrap_or(0)
            }
            _ => ctx.saturating_mul(width),
        }
    }

    pub fn apply_env(&self) {
        if self.effective.mtp_mode != MtpMode::Off {
            std::env::remove_var("DS4_MTP_SPEC_DISABLE");
        }
        for (key, value) in self.env_overrides() {
            if key == crate::ssd_quote::PREFILL_WINDOW_ENV {
                crate::ssd_quote::apply_window(self.effective.prefill_window);
                continue;
            }
            std::env::set_var(key, value);
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "family": self.family_name,
            "controls": self.controls_json(),
            "requested": {
                "prefix_reuse": self.requested.prefix_reuse.as_str(),
                "mtp_mode": self.requested.mtp_mode.as_str(),
                "max_seqs": self.requested.max_seqs.as_str(),
                "lane": match self.requested.lane {
                    LaneMode::Auto => "auto",
                    LaneMode::Serial => "serial",
                },
                "ctx": self.requested.ctx,
                "native_chunk": self.requested.native_chunk,
                "ssd_streaming_cache_policy": if self.requested.ssd_streaming {
                    Some(if self.requested.ssd_streaming_cache_experts.is_none()
                        && self.requested.ssd_streaming_cache_bytes.is_none() { "auto" } else { "fixed" })
                } else { None },
                "ssd_streaming": self.requested.ssd_streaming,
                "ssd_streaming_cold": self.requested.ssd_streaming_cold,
                "ssd_streaming_cache_experts": self.requested.ssd_streaming_cache_experts,
                "ssd_streaming_cache_bytes": self.requested.ssd_streaming_cache_bytes,
                "mem_floor_gb": self.requested.mem_floor_gb,
                "disk": self.requested.disk_dir,
                "mtp_path": self.requested.mtp_path,
                "backend": backend_name(self.requested.backend)
            },
            "effective": {
                "prefix_reuse": self.effective.prefix_reuse.as_str(),
                "mtp_mode": self.effective.mtp_mode.as_str(),
                "mtp_weights": self.effective.mtp_weights,
                "mtp_draft": self.effective.mtp_draft,
                "max_seqs": self.effective.max_seqs,
                "ctx": self.effective.ctx,
                "ssd_streaming": self.effective.ssd_streaming,
                "ssd_streaming_cold": self.effective.ssd_streaming_cold,
                "ssd_streaming_cache_experts": self.effective.ssd_streaming_cache_experts,
                "ssd_streaming_cache_bytes": self.effective.ssd_streaming_cache_bytes,
                "mem_floor_gb": self.effective.mem_floor_gb,
                "disk": self.effective.disk,
                "banks_opt_in": self.effective.banks_opt_in,
                "sched_chunk": self.effective.sched_chunk,
                "sched_chunk_live": self.effective.sched_chunk_live,
                "native_chunk": self.effective.native_chunk,
                "ring_rows": self.effective.ring_rows,
                "prefill_window": self.effective.prefill_window,
                "bank_persist_min_tokens": self.effective.bank_persist_min,
                "disk_min_tokens": self.effective.disk_min_tokens,
                "disk_is_offload": false
            },
            "quote": self.quote.map(|q| json!({
                "shared_weights": q.shared_weights,
                "expert_cache": q.expert_cache,
                "expert_staging": q.expert_staging,
                "expert_metadata": q.expert_metadata,
                "per_bank": q.per_bank,
                "mtp_state": q.mtp_state,
                "scratch": q.scratch,
                "checkpoint_pool": q.checkpoint_pool,
                "ple": q.ple,
                "media_reserve": q.media_reserve,
                "floor": q.floor,
                "available": q.available,
                "banks": q.banks,
                "total": q.total
            })),
            "qualified": {
                "prefix_reuse": self.qualified.prefix_reuse.as_str(),
                "disk": self.qualified.disk.as_str(),
                "ssd_streaming": self.qualified.ssd_streaming.as_str(),
                "mtp": self.qualified.mtp.as_str(),
                "banks": self.qualified.banks.as_str(),
                "ctx": self.qualified.ctx,
                "banks_n": self.qualified.banks_n,
                "prompt": self.qualified.prompt,
                "native_chunk": self.qualified.native_chunk,
                "ssd_streaming_cache_experts": self.qualified.ssd_streaming_cache_experts,
                "note": self.qualified.note
            },
            "issues": self.issues.iter().map(|i| json!({
                "level": match i.level {
                    IssueLevel::Error => "error",
                    IssueLevel::Warn => "warn",
                },
                "code": i.code,
                "message": i.message
            })).collect::<Vec<_>>()
        })
    }

    pub fn report(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "family: {}", self.family_name);
        let _ = writeln!(
            s,
            "requested: reuse={} max_seqs={} mtp={} ctx={} floor={}G disk={}",
            self.requested.prefix_reuse.as_str(),
            self.requested.max_seqs.as_str(),
            self.requested.mtp_mode.as_str(),
            self.requested.ctx,
            self.requested.mem_floor_gb,
            self.requested.disk_dir
        );
        let _ = writeln!(
            s,
            "effective: reuse={} max_seqs={} mtp={} weights={} ctx={} floor={}G disk={}",
            self.effective.prefix_reuse.as_str(),
            self.effective.max_seqs,
            self.effective.mtp_mode.as_str(),
            self.effective.mtp_weights,
            self.effective.ctx,
            self.effective.mem_floor_gb,
            self.effective.disk
        );
        if self.requested.ssd_streaming {
            let _ = writeln!(
                s,
                "requested SSD: cache_experts={:?} cache_bytes={:?} cold={}",
                self.requested.ssd_streaming_cache_experts,
                self.requested.ssd_streaming_cache_bytes,
                self.requested.ssd_streaming_cold
            );
            let _ = writeln!(
                s,
                "effective SSD: cache_experts={:?} cache_bytes={:?} cold={} qualified={}",
                self.effective.ssd_streaming_cache_experts,
                self.effective.ssd_streaming_cache_bytes,
                self.effective.ssd_streaming_cold,
                self.qualified.ssd_streaming.as_str()
            );
            if let Some(quote) = self.quote {
                let _ = writeln!(
                    s,
                    "SSD bytes: mandatory={} cache={} staging={} metadata={}",
                    quote.shared_weights,
                    quote.expert_cache,
                    quote.expert_staging,
                    quote.expert_metadata
                );
            }
        }
        let _ = writeln!(
            s,
            "qualified: reuse={} disk={} mtp={} banks={} ctx={:?} prompt={:?}",
            self.qualified.prefix_reuse.as_str(),
            self.qualified.disk.as_str(),
            self.qualified.mtp.as_str(),
            self.qualified.banks.as_str(),
            self.qualified.ctx,
            self.qualified.prompt
        );
        if !self.qualified.note.is_empty() {
            let _ = writeln!(s, "note: {}", self.qualified.note);
        }
        for issue in &self.issues {
            let _ = writeln!(
                s,
                "{}: {} ({})",
                issue_tag(issue.level),
                issue.message,
                issue.code
            );
        }
        s
    }
}

impl ReuseTaken {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Exact => "exact",
            Self::Partial => "partial",
            Self::Fork => "fork",
        }
    }
}

impl RequestTrace {
    pub fn to_json(&self) -> Value {
        let mut trace = json!({
            "effective_lane": self.effective_lane,
            "reuse_kind": self.reuse_kind.as_str(),
            "speculation_active": self.speculation_active,
            "fallback_reason": self.fallback_reason
        });
        // Absent when nothing was refused, as the contract says. A null
        // member would read as "there is a miss, and it has no reason",
        // and a client testing for the key would believe it.
        if self.reuse_miss != ReuseMiss::None {
            trace["reuse_miss"] = json!(self.reuse_miss.as_str());
        }
        trace
    }
}

fn default_effective(req: &ServingRequest) -> EffectiveView {
    EffectiveView {
        prefix_reuse: ReuseKind::None,
        mtp_mode: req.mtp_mode,
        mtp_weights: req.mtp_path.is_some(),
        mtp_draft: None,
        max_seqs: match req.max_seqs {
            MaxSeqs::Auto | MaxSeqs::Off => 1,
            MaxSeqs::Fixed(n) => n,
        },
        ctx: req.ctx,
        ssd_streaming: false,
        ssd_streaming_cold: false,
        ssd_streaming_cache_experts: None,
        ssd_streaming_cache_bytes: None,
        mem_floor_gb: req.mem_floor_gb,
        disk: req.kv_disk_dir.is_some(),
        banks_opt_in: false,
        sched_chunk: req.sched_chunk.unwrap_or(DEFAULT_SCHED_CHUNK),
        sched_chunk_live: req.sched_chunk_live.unwrap_or(DEFAULT_SCHED_LIVE),
        bank_persist_min: req.bank_persist_min.unwrap_or(DEFAULT_BANK_PERSIST),
        disk_min_tokens: req.kv_min_tokens,
        native_chunk: req.native_chunk,
        ring_rows: None,
        prefill_window: None,
    }
}

fn resolve_reuse(
    req: &ServingRequest,
    caps: ServingCaps,
    driver: BankDriver,
    facts: &EngineFacts,
    issues: &mut Vec<PlanIssue>,
) -> ReuseKind {
    match req.prefix_reuse {
        PrefixReuse::Off => ReuseKind::None,
        PrefixReuse::Exact => {
            if caps.reuse == ReuseKind::None {
                issues.push(error(
                    "reuse_unsupported",
                    format!("{} has no prefix reuse", caps.variant_name()),
                ));
                ReuseKind::None
            } else {
                ReuseKind::Exact
            }
        }
        PrefixReuse::Partial => {
            if caps.reuse != ReuseKind::Partial {
                issues.push(error(
                    "partial_unsupported",
                    format!(
                        "{} does not provide partial reuse (best qualified: {})",
                        caps.variant_name(),
                        caps.reuse.as_str()
                    ),
                ));
                return caps.reuse;
            }
            match partial_block(caps.family, driver, facts) {
                Some(block) => {
                    issues.push(error(block.code(), block.message(caps)));
                    ReuseKind::Exact
                }
                None => ReuseKind::Partial,
            }
        }
        PrefixReuse::Auto => {
            if caps.reuse != ReuseKind::Partial {
                return caps.reuse;
            }
            if caps.reuse_support != Support::Qualified {
                issues.push(warn(
                    "partial_unqualified",
                    format!(
                        "{} partial reuse is implemented but not qualified",
                        caps.variant_name()
                    ),
                ));
                return ReuseKind::Exact;
            }
            match partial_block(caps.family, driver, facts) {
                Some(block) => {
                    issues.push(warn(block.code(), block.message(caps)));
                    ReuseKind::Exact
                }
                None => ReuseKind::Partial,
            }
        }
    }
}

/// Why partial reuse cannot run in this process. Checkpoint forks live in
/// the bank driver and need the runtime's checkpoint store; the serial
/// path resumes only inside its own live state.
#[derive(Clone, Copy)]
enum PartialBlock {
    Lane,
    Runtime,
}

impl PartialBlock {
    fn code(self) -> &'static str {
        match self {
            Self::Lane => "partial_lane",
            Self::Runtime => "partial_runtime",
        }
    }

    fn message(self, caps: ServingCaps) -> String {
        match self {
            Self::Lane => format!(
                "{} partial reuse runs in the bank lane; this plan has none",
                caps.variant_name()
            ),
            Self::Runtime => format!(
                "{} runtime opened without a partial checkpoint store",
                caps.variant_name()
            ),
        }
    }
}

fn partial_block(
    family: ModelFamily,
    driver: BankDriver,
    facts: &EngineFacts,
) -> Option<PartialBlock> {
    if driver == BankDriver::Absent {
        // These serial graphs restore their retained window at a common prefix.
        return (!matches!(
            family,
            ModelFamily::Ernie55Vq
                | ModelFamily::Ling31Vq
                | ModelFamily::Xing41Vq
                | ModelFamily::NemochonkVq
                | ModelFamily::Glm54Vq
                | ModelFamily::Gemma4Vq
        ))
        .then_some(PartialBlock::Lane);
    }
    (facts.partial_reuse == Some(false)).then_some(PartialBlock::Runtime)
}

fn chunk_cap(want: u32, native: Option<u32>, fence: ChunkFence) -> u32 {
    let mut cap = want;
    if fence == ChunkFence::On {
        cap = cap.min(PREFILL_CHUNK_FENCE);
    }
    if let Some(native) = native {
        cap = cap.min(native);
    }
    cap
}

fn chunk_unverified(want: u32, native: Option<u32>, fence: ChunkFence) -> bool {
    if want == 0 || fence == ChunkFence::Off {
        return false;
    }
    let cap = chunk_cap(want, native, fence);
    // A native cap below the verified scheduler widths is a short tail.
    // An explicitly smaller yield still needs the normal verification fence.
    if native == Some(cap) && cap > 0 && cap < VERIFIED_PREFILL_CHUNKS[0] {
        return false;
    }
    !VERIFIED_PREFILL_CHUNKS.iter().any(|n| *n <= cap)
}

fn snap_verified_chunk(want: u32, native: Option<u32>, fence: ChunkFence) -> u32 {
    if want == 0 {
        return 0;
    }
    let cap = chunk_cap(want, native, fence);
    if fence == ChunkFence::Off
        || (native == Some(cap) && cap > 0 && cap < VERIFIED_PREFILL_CHUNKS[0])
    {
        return cap;
    }
    VERIFIED_PREFILL_CHUNKS
        .iter()
        .rev()
        .copied()
        .find(|n| *n <= cap)
        .unwrap_or(VERIFIED_PREFILL_CHUNKS[0])
}

fn published_chunk(n: u32, native: Option<u32>) -> u32 {
    native.map_or(n, |cap| n.min(cap))
}

fn apply_quote(
    req: &ServingRequest,
    caps: ServingCaps,
    facts: &EngineFacts,
    requested: MaxSeqs,
    max_seqs: &mut u32,
    banks_opt_in: &mut bool,
    issues: &mut Vec<PlanIssue>,
) -> Option<ServingQuote> {
    facts.host_available_bytes?;
    match quoted_width(*max_seqs, req, facts) {
        Some(n) if n < *max_seqs => {
            if matches!(requested, MaxSeqs::Fixed(_)) {
                issues.push(error(
                    "banks_not_quoted",
                    format!(
                        "requested {} banks but the memory quote fits {n}",
                        *max_seqs
                    ),
                ));
            }
            *max_seqs = n;
            *banks_opt_in = n > 1 && caps.banks == BankLane::OptIn;
        }
        None => {
            issues.push(error(
                QUOTE_OVERFLOW,
                "memory quote cannot host the mix at one bank",
            ));
            *max_seqs = 1;
            *banks_opt_in = false;
        }
        Some(_) => {}
    }
    serving_quote(req, facts, *max_seqs)
}

fn serving_quote(req: &ServingRequest, facts: &EngineFacts, banks: u32) -> Option<ServingQuote> {
    let available = facts.host_available_bytes?;
    let mut quote = ServingQuote {
        shared_weights: facts.shared_weights_bytes.unwrap_or(0),
        expert_cache: facts
            .ssd_cache_bytes
            .unwrap_or(0)
            .saturating_add(facts.gemma4_pool_bytes.unwrap_or(0)),
        expert_staging: facts.ssd_staging_bytes.unwrap_or(0),
        expert_metadata: facts.ssd_metadata_bytes.unwrap_or(0),
        per_bank: facts.per_bank_bytes.unwrap_or(0),
        mtp_state: facts.mtp_state_bytes.unwrap_or(0),
        scratch: facts.scratch_bytes.unwrap_or(0),
        checkpoint_pool: facts.checkpoint_pool_bytes.unwrap_or(0),
        ple: facts.ple_bytes.unwrap_or(0),
        media_reserve: facts.media_reserve_bytes.unwrap_or(0).saturating_add(
            facts
                .media_per_extra_bank_bytes
                .unwrap_or(0)
                .saturating_mul(u64::from(banks.saturating_sub(1))),
        ),
        floor: req
            .mem_floor_gb
            .saturating_mul(GIB)
            .max(facts.fit_headroom_bytes.unwrap_or(0)),
        available,
        banks,
        total: 0,
    };
    quote.total = quote.cost(banks);
    Some(quote)
}

fn quoted_width(want: u32, req: &ServingRequest, facts: &EngineFacts) -> Option<u32> {
    let mut n = want.max(1);
    while n >= 1 {
        // Reprice lazy per-bank reserves for each candidate, including width 1.
        let quote = serving_quote(req, facts, n)?;
        if quote.total <= quote.available {
            return Some(n);
        }
        if n == 1 {
            break;
        }
        n -= 1;
    }
    None
}

fn resolve_seqs(
    requested: MaxSeqs,
    caps: ServingCaps,
    facts: &EngineFacts,
    backend: Backend,
    issues: &mut Vec<PlanIssue>,
) -> (u32, bool) {
    // Auto: serial/Step stay 1 so `-m` boots. Persistent uses qualified
    // banks. Only explicit `--max-seqs N>1` errors on serial.
    let mut want = match requested {
        MaxSeqs::Off => 1,
        MaxSeqs::Auto => match caps.banks {
            BankLane::Serial | BankLane::OptIn => 1,
            BankLane::Persistent => caps.qualified_banks.unwrap_or(DEFAULT_MAX_SEQS),
        },
        MaxSeqs::Fixed(n) => n,
    };
    // Two text banks that 503 every image request are not a mixed-modal
    // default. A quoted serial-media reserve can still admit more than one.
    if requested == MaxSeqs::Auto && caps.media_serial && facts.media_reserve_bytes.is_none() {
        want = want.min(1);
    }
    if requested == MaxSeqs::Off {
        return (1, false);
    }
    // Continuous banks are CUDA-only. CPU/Metal Auto is width 1.
    if backend != Backend::Cuda {
        if let MaxSeqs::Fixed(n) = requested {
            if n > 1 {
                issues.push(error(
                    "banks_cuda",
                    format!(
                        "{} banks need CUDA; --backend {} cannot run --max-seqs {n}",
                        caps.variant_name(),
                        backend_name(backend)
                    ),
                ));
            }
        }
        return (1, false);
    }
    if let MaxSeqs::Fixed(n) = requested {
        if n > 1 && caps.banks == BankLane::Serial {
            issues.push(error(
                "banks_unsupported",
                format!(
                    "{} live serving is serial; --max-seqs {n} is not available",
                    caps.variant_name()
                ),
            ));
            return (1, false);
        }
    }
    let fitted = facts.banks_fitted.unwrap_or(want);
    let n = fitted.min(want);
    // A forced width that the fit reduces is a silently narrower deployment.
    // Auto may shrink; `--max-seqs N` may not.
    if matches!(requested, MaxSeqs::Fixed(_)) && n < want {
        issues.push(error(
            "banks_not_fitted",
            format!("requested {want} banks but native fitted {n}"),
        ));
    }
    if let Some(qb) = caps.qualified_banks {
        if n > qb {
            issues.push(warn(
                "banks_unqualified",
                format!("max_seqs {n} exceeds qualified banks {qb}"),
            ));
        }
    }
    let opt_in = n > 1 && caps.banks == BankLane::OptIn;
    (n, opt_in)
}

fn resolve_mtp(
    req: &ServingRequest,
    caps: ServingCaps,
    facts: &EngineFacts,
    driver: BankDriver,
    issues: &mut Vec<PlanIssue>,
) -> (MtpMode, bool) {
    let has_path = req.mtp_path.is_some();
    let mimo_dflash = caps.family == ModelFamily::Mimo2 && has_path;
    let can = match caps.mtp {
        MtpKind::None | MtpKind::BoundOnly => false,
        MtpKind::Embedded | MtpKind::Sidecar | MtpKind::External | MtpKind::DeepSeek => true,
    };
    if req.backend != Backend::Cuda && facts.mtp_path_ok != Some(false) {
        if req.mtp_mode == MtpMode::On {
            issues.push(error(
                "mtp_cuda",
                format!(
                    "{} MTP needs CUDA; --backend {} cannot enable it",
                    caps.variant_name(),
                    backend_name(req.backend)
                ),
            ));
        }
        return (MtpMode::Off, false);
    }
    // Embedded predictors use the main artifact; only sidecar families
    // take a separate path.
    if has_path && !mimo_dflash && !matches!(caps.mtp, MtpKind::Sidecar | MtpKind::DeepSeek) {
        issues.push(error(
            "mtp_contract",
            format!(
                "{} does not take an MTP sidecar; drop --mtp",
                caps.variant_name()
            ),
        ));
        return (MtpMode::Off, false);
    }
    // A named artifact the host cannot attach breaks every mode: it still
    // goes to `Model::open_*`, so `off` and `auto` fail at boot too.
    if has_path && facts.mtp_path_ok == Some(false) {
        issues.push(error(
            "mtp_sidecar",
            format!(
                "{} MTP sidecar is missing, is not a GGUF, or does not attach",
                caps.variant_name()
            ),
        ));
        return (MtpMode::Off, false);
    }
    if caps.mtp == MtpKind::External && req.mtp_mode == MtpMode::On && facts.dspark_ok != Some(true)
    {
        issues.push(error(
            "mtp_sidecar",
            "Naive speculation requires its DS4_DSPARK_MODEL",
        ));
        return (MtpMode::Off, false);
    }
    // Qwen/DeepSeek speculation lives in the bank driver. The legacy zero
    // alias (or a refused fit) routes every request through NativeDecode,
    // which only speculates for Inkling and Step, so MTP would never run.
    if caps.spec_lane == SpecLane::Bank && driver == BankDriver::Absent {
        if req.mtp_mode == MtpMode::On {
            issues.push(error(
                "mtp_lane",
                format!(
                    "{} MTP runs on the continuous lane; serial serving cannot enable it",
                    caps.variant_name()
                ),
            ));
        }
        return (MtpMode::Off, false);
    }
    if caps.spec_lane == SpecLane::Serial && driver == BankDriver::Present {
        if req.mtp_mode == MtpMode::On {
            issues.push(error(
                "mtp_lane",
                format!("{} MTP runs only on the serial lane", caps.variant_name()),
            ));
        }
        return (MtpMode::Off, false);
    }
    if req.mtp_mode == MtpMode::On && caps.mtp == MtpKind::BoundOnly {
        issues.push(error(
            "mtp_unexecuted",
            format!(
                "{} binds MTP weights but does not execute them",
                caps.variant_name()
            ),
        ));
        return (MtpMode::Off, false);
    }
    if req.mtp_mode == MtpMode::On && !can && !facts.mtp_loaded && !has_path {
        issues.push(error(
            "mtp_unsupported",
            format!("{} cannot run native MTP", caps.variant_name()),
        ));
        return (MtpMode::Off, false);
    }
    if req.mtp_mode == MtpMode::On
        && matches!(caps.mtp, MtpKind::Sidecar | MtpKind::DeepSeek)
        && !has_path
        && !facts.mtp_loaded
    {
        issues.push(error(
            "mtp_sidecar",
            format!("{} MTP on requires --mtp PATH", caps.variant_name()),
        ));
        return (MtpMode::Off, false);
    }
    let weights = match caps.mtp {
        MtpKind::Embedded => {
            req.mtp_mode != MtpMode::Off
                && (mimo_dflash
                    || req.mtp_mode == MtpMode::On
                    || (req.mtp_mode == MtpMode::Auto && caps.mtp_support == Support::Qualified))
        }
        MtpKind::Sidecar | MtpKind::DeepSeek => has_path || facts.mtp_loaded,
        MtpKind::External => facts.dspark_ok == Some(true),
        MtpKind::BoundOnly | MtpKind::None => false,
    };
    let mode = match req.mtp_mode {
        MtpMode::Off => MtpMode::Off,
        MtpMode::On if weights => MtpMode::On,
        MtpMode::On => MtpMode::Off,
        MtpMode::Auto if caps.mtp_support != Support::Qualified => MtpMode::Off,
        MtpMode::Auto if weights => MtpMode::Auto,
        MtpMode::Auto => MtpMode::Off,
    };
    if mode == MtpMode::On && caps.mtp_support == Support::Present {
        issues.push(warn(
            "mtp_unverified",
            "MTP execution is present but not qualified",
        ));
    }
    (mode, weights)
}

/// Whether this plan will have a bank driver at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BankDriver {
    Present,
    Absent,
}

/// Absent when the operator forced serial through either legacy switch, the
/// backend has no lane, the native fit refused it, the family serves
/// serially, or an opt-in family stayed at width one without a bank.
///
/// This mirrors the native admission gate: Inkling refuses banks
/// outright; Qwen, Step, dots3 and Inkling-2 require their batch environment
/// switch to be `1` (which `env_overrides` publishes from the resolved
/// width), and the remaining families are persistent.
fn bank_driver(
    req: &ServingRequest,
    caps: ServingCaps,
    width: u32,
    facts: &EngineFacts,
) -> BankDriver {
    // Naive needs a bank even at explicit width one to restore partial KV.
    let single_naive = caps.family == ModelFamily::NaiveN05 && req.max_seqs == MaxSeqs::Fixed(1);
    let absent = req.max_seqs == MaxSeqs::Off
        || req.lane == LaneMode::Serial
        || req.backend != Backend::Cuda
        || facts.cont_lane == Some(false)
        || caps.banks == BankLane::Serial
        || (caps.banks == BankLane::OptIn && width < 2 && !single_naive);
    if absent {
        BankDriver::Absent
    } else {
        BankDriver::Present
    }
}

fn resolve_disk(
    req: &ServingRequest,
    caps: ServingCaps,
    facts: &EngineFacts,
    issues: &mut Vec<PlanIssue>,
) -> bool {
    let want = req.kv_disk_dir.is_some();
    if !want {
        return false;
    }
    if caps.variant == Variant::DeepSeek41Flash && req.prefix_reuse == PrefixReuse::Off {
        // Disk and live reuse consume the same native prefix checkpoint.
        return false;
    }
    // The V4.1 disk is the native KV prefix checkpoint (item 4), not a
    // session snapshot: the snapshot column stays none for it by design.
    let snapshot_ok = caps.snapshot != Support::None || caps.variant == Variant::DeepSeek41Flash;
    if caps.disk == Support::None || !snapshot_ok {
        issues.push(error(
            "disk_unsupported",
            format!("{} session snapshots are unsupported", caps.variant_name()),
        ));
        return false;
    }
    if facts.disk_ready == Some(false) {
        issues.push(error("disk_open", "KV disk store could not be opened"));
        return false;
    }
    if caps.disk == Support::Present {
        issues.push(warn(
            "disk_unverified",
            format!(
                "{} disk KV is present but not qualified",
                caps.variant_name()
            ),
        ));
    }
    true
}

fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Cuda => "cuda",
        Backend::Cpu => "cpu",
        Backend::Metal => "metal",
    }
}

/// 512k text was measured without the projector and without DFlash.
/// The two together were measured at 262144, so that plan must not
/// publish 524288 as the qualified context.
/// `--mtp-mode off` must not open a draft width. MiMo speculation turns on
/// from that width alone, so a leftover `--mtp-draft` would ignore the mode.
pub fn open_draft_tokens(
    mode: MtpMode,
    requested: Option<i32>,
    planned: Option<i32>,
) -> Option<i32> {
    if mode == MtpMode::Off {
        return None;
    }
    requested.filter(|n| *n > 0).or(planned.filter(|n| *n > 0))
}

fn measured_limits(
    caps: ServingCaps,
    req: &ServingRequest,
    facts: &EngineFacts,
    width: u32,
    driver: BankDriver,
    mtp_draft: Option<i32>,
) -> (Option<u32>, Option<u32>) {
    if caps.family == ModelFamily::Xing41Vq {
        let Some(chunk) = facts.native_chunk.or(req.native_chunk) else {
            return (None, None);
        };
        // Both artifacts ran the 256-row checklist and a one-bank, 4K HTTP tool turn.
        if req.backend != Backend::Cuda
            || req.distribution != Distribution::Single
            || req.ssd_streaming
            || req.mtp_path.is_some()
            || u32::try_from(req.ctx) != Ok(chunk)
            || !matches!(req.prefix_reuse, PrefixReuse::Auto | PrefixReuse::Partial)
            || req.sched_chunk.is_some_and(|n| n != chunk)
            || req
                .sched_chunk_live
                .is_some_and(|n| n != chunk.min(DEFAULT_SCHED_LIVE))
        {
            return (None, None);
        }
        let prompt = match (chunk, driver, width, mtp_draft) {
            (XING41_CHECK_CTX, BankDriver::Absent, 1, None | Some(1))
            | (XING41_CHECK_CTX, BankDriver::Present, 2, None) => caps.qualified_prompt,
            (XING41_HTTP_CTX, BankDriver::Absent, 1, Some(1)) if req.kv_disk_dir.is_none() => {
                Some(220)
            }
            _ => None,
        };
        return (prompt.map(|_| chunk), prompt);
    }
    if caps.family == ModelFamily::Ernie55Vq {
        let chunk = ERNIE55_QUALIFIED_CHUNK;
        if req.backend != Backend::Cuda
            || req.distribution != Distribution::Single
            || req.mtp_path.is_some()
            || req.ssd_streaming
            || facts.native_chunk.or(req.native_chunk) != Some(chunk)
            || req.sched_chunk.is_some_and(|n| n != chunk)
            || req.sched_chunk_live.is_some_and(|n| n != chunk)
        {
            return (None, None);
        }
        // The 4K checklist used a longer prompt than the native-context disk turns.
        let native_disk =
            req.ctx > 4096 && matches!(req.prefix_reuse, PrefixReuse::Auto | PrefixReuse::Partial);
        return match (driver, width, mtp_draft, req.kv_disk_dir.is_some()) {
            (BankDriver::Absent, 1, Some(2), false) => (caps.ctx_max, Some(1_048_512)),
            (BankDriver::Absent, 1, None, false) => (caps.ctx_max, Some(65_536)),
            (BankDriver::Absent, 1, Some(3), true) if native_disk => (caps.ctx_max, Some(359)),
            (BankDriver::Present, 2, None, true) if native_disk => (caps.ctx_max, Some(391)),
            (BankDriver::Absent, 1, None | Some(2 | 3), _) | (BankDriver::Present, 2, None, _) => {
                (caps.qualified_ctx, caps.qualified_prompt)
            }
            _ => (None, None),
        };
    }
    // Near-capacity Naive gates used main-only banks and chunk 2048.
    // Loading DSpark, even with trials off, needs its own memory proof.
    if caps.family == ModelFamily::NaiveN05
        && driver == BankDriver::Present
        && req.mtp_path.is_none()
        && !facts.mtp_loaded
        && facts.dspark_ok != Some(true)
        && req.mtp_mode != MtpMode::On
        && facts.native_chunk.or(req.native_chunk) == Some(crate::naive::PREFILL_CAP)
        && req.sched_chunk == Some(crate::naive::PREFILL_CAP)
        && req.sched_chunk_live == Some(crate::naive::PREFILL_CAP)
    {
        let bounds = match width {
            1 => Some((524288, 523441)),
            2 => Some((262144, 262011)),
            _ => None,
        };
        if let Some((ctx, prompt)) = bounds {
            return (Some(ctx), Some(prompt));
        }
    }
    if caps.family == ModelFamily::Mimo2
        && req.mtp_path.is_some()
        && (facts.vision_loaded || facts.vision_path_ok == Some(true))
    {
        return (Some(crate::mimo2::QUALIFIED_CONTEXT), caps.qualified_prompt);
    }
    (caps.qualified_ctx, caps.qualified_prompt)
}

fn qualified_note(caps: ServingCaps) -> &'static str {
    match caps.variant {
        Variant::Xing41PreviewVq => "Q8_0 and Q4_K passed the 256-position checklist with two target banks and one serial proposal at 22 input tokens. Q8_0 also passed at 93. One-bank HTTP tool turns reached 220 input tokens at 4K with one proposal and partial reuse. A separate target-only Q4_K request processed 1,048,480 cold tokens and returned the source sentence containing the code. The code-only check failed",
        Variant::Ernie55FlashPreviewVq => "at native 1M and 2,048-row chunks, cold serial HTTP retrieval passed at 1,048,512 tokens with two DSpark proposals and 65,536 with the target alone. Disk-backed turns reached 391 tokens with two target banks and 359 with three serial proposals. The 4K checklist covers a 2,750-token prompt and width-matched greedy and sampled trials at depths two and three. The earlier 512-row build also measured depths four through seven on the 2K story",
        Variant::Hy41FlashVq => {
            "1M serial with Q8_0 DFly2.1 at depth 2 and disk KV returned a planted reference from a 1,048,147-token HTTP request without the aligned Q8 copies. 8K with two text banks passed HTTP reuse, serial image/video and tool turns. The 4K checklist covers snapshot, disk, fork and the drafter's target rows"
        }
        Variant::Hy4FlashMxq => {
            "8K with two text banks and Q8_0 DFly2 at depth 2 passed HTTP reuse, serial image/video and tool turns. The 4K checklist covers snapshot, disk and fork. The source context is 1M"
        }
        Variant::DeepSeek41Flash => {
            "recorded Spark gates cover greedy single-request embedded speculation with decode graphs (56-token and 1,100-token byte-identical runs and matching engine traces); the sampling profile is not qualified; the artifact fixes the draft block and verification width is scheduled per round (--mtp-draft is unsupported; --dspark-verify pins verification); native prompt-end exact prefix reuse and its KVC disk checkpoint are qualified; --prefix-reuse off|exact|auto controls live and disk reuse (--no-kv-reuse aliases off); partial reuse, banks and session snapshots are unavailable; context comes from model metadata, --ctx is rejected"
        }
        Variant::NaiveN05Flash => {
            "main-only chunk-2048 buffered retrieval and disk continuation: 256K/two banks, 512K/one bank; draft-loaded and other shapes retain the bounded 8K gate; DSpark acceleration unqualified"
        }
        Variant::Step37Flash => {
            "text banks are opt-in; Chat restart hits need history-stable identity; images serial"
        }
        Variant::K2Horizon375B => {
            "32K one-bank serving and disk KV are qualified; external owner import is not"
        }
        Variant::Glm53Flash => "compact banks, partial reuse, snapshots and embedded MTP are present; 1M structural capacity and historical 2K qualification are separate",
        Variant::Glm53FlashVq => "Eager CUDA sparse graph follows the native 1,048,576 context; short two-bank gates qualify partial reuse and disk KV; MTP and serving workload limits remain unqualified",
        Variant::Dots3NotePrev => {
            "serial MTP is present but unqualified"
        }
        Variant::InklingSmall => "serial text snapshots qualified; media snapshots unsupported",
        Variant::Kexaone236B => {
            "LLLG ring rewind and partial checkpoints qualified"
        }
        Variant::Qwen38FlashNext => {
            "common UX baseline; configured values and verified combinations differ"
        }
        Variant::IQuestQ1 => "8K/two-bank thinking HTTP passed at chunk 128 with short prompts and MTP off/on (draft 3, margin 0); plan bounds stay unqualified because reasoning and margin are not represented; no-thinking output, other shapes and 512K remain unqualified",
        Variant::Mimo26Flash => {
            "512K serial text and 256K serial media/DFlash are prior gates. With MTP off, 256K two-bank text plus serial media passed bounded checks at chunk 2048 with Q8 repack off, including live partial reuse and restart disk continuation. 1M one-bank text passed a bounded 1,040,506-token prompt; two banks did not fit. 512K two-bank media exceeds Spark memory"
        }
        _ => "",
    }
}

fn reuse_from_env() -> PrefixReuse {
    let fork = std::env::var("DS4_SERVER_FORK").ok();
    let partial = std::env::var("DS4_SERVER_FORK_PARTIAL").ok();
    if fork.as_deref() == Some("0") {
        return PrefixReuse::Off;
    }
    if partial.as_deref() == Some("0") {
        return PrefixReuse::Exact;
    }
    if partial.as_deref() == Some("1") {
        return PrefixReuse::Partial;
    }
    PrefixReuse::Auto
}

fn split_space(raw: &[u8]) -> Option<(String, String)> {
    let mut end = raw.len();
    while end > 0 && raw[end - 1].is_ascii_alphabetic() {
        end -= 1;
    }
    if end == 0 {
        return None;
    }
    let num = std::str::from_utf8(&raw[..end]).ok()?.trim();
    let unit = std::str::from_utf8(&raw[end..])
        .ok()?
        .trim()
        .to_ascii_lowercase();
    Some((num.to_string(), unit))
}

fn parse_u64_atoi(raw: &str) -> Option<u64> {
    let v = ds4_sys::libc_atoi(raw.as_bytes());
    if v < 0 {
        None
    } else {
        Some(v as u64)
    }
}

fn parse_u32_atoi(raw: &str) -> Option<u32> {
    parse_u64_atoi(raw).and_then(|n| u32::try_from(n).ok())
}

fn error(code: &'static str, message: impl Into<String>) -> PlanIssue {
    PlanIssue {
        level: IssueLevel::Error,
        code,
        message: message.into(),
    }
}

fn warn(code: &'static str, message: impl Into<String>) -> PlanIssue {
    PlanIssue {
        level: IssueLevel::Warn,
        code,
        message: message.into(),
    }
}

fn issue_tag(level: IssueLevel) -> &'static str {
    match level {
        IssueLevel::Error => "error",
        IssueLevel::Warn => "warn",
    }
}

impl fmt::Display for ResolvedPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.report())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clean_trace_omits_the_miss() {
        let mut trace = RequestTrace {
            effective_lane: "serial",
            reuse_kind: ReuseTaken::Exact,
            reuse_miss: ReuseMiss::None,
            speculation_active: false,
            fallback_reason: None,
        };
        let json = trace.to_json();
        assert!(json.get("reuse_miss").is_none(), "{json}");
        assert_eq!(json["reuse_kind"], "exact");

        trace.reuse_miss = ReuseMiss::BelowThreshold;
        assert_eq!(
            trace.to_json()["reuse_miss"],
            "below minimum token threshold"
        );
    }

    fn caps(family: ModelFamily, variant: Variant) -> ServingCaps {
        serving_caps(family, variant)
    }

    fn plan(req: ServingRequest, family: ModelFamily, variant: Variant) -> ResolvedPlan {
        resolve_plan(&req, Some(caps(family, variant)), &EngineFacts::default())
    }

    #[test]
    fn check_requires_identified_model() {
        let req = ServingRequest {
            check_config: true,
            ..ServingRequest::default()
        };
        let p = resolve_plan(&req, None, &EngineFacts::default());
        assert!(p.has_errors());
    }

    #[test]
    fn vq_baseline_limits() {
        let family = ModelFamily::Glm53Vq;
        let variant = Variant::Glm53FlashVq;
        let caps = caps(family, variant);
        assert_eq!(caps.ctx_max, Some(GLM_CTX_MAX));
        assert_eq!(caps.qualified_ctx, None);
        assert_eq!(caps.qualified_prompt, None);
        let request = ServingRequest {
            backend: Backend::Cuda,
            ctx: 2048,
            native_chunk: Some(512),
            ..ServingRequest::default()
        };
        let p = plan(request.clone(), family, variant);
        assert!(p
            .env_overrides()
            .iter()
            .any(|(name, value)| { name == "DS4_GLMVQ_PREFILL_ROWS" && value == "512" }));
        for ctx in [2049, 8192, 65_664] {
            let p = plan(
                ServingRequest {
                    ctx,
                    ..request.clone()
                },
                family,
                variant,
            );
            assert!(!p.issues.iter().any(|issue| issue.code == "ctx_unavailable"));
            assert_eq!(p.qualified.ctx, None);
        }
        let p = plan(
            ServingRequest {
                ctx: (GLM_CTX_MAX + 1) as i32,
                ..request
            },
            family,
            variant,
        );
        assert!(p.issues.iter().any(|issue| issue.code == "ctx_unavailable"));
    }

    #[test]
    fn vq_state_caps() {
        let caps = caps(ModelFamily::Glm53Vq, Variant::Glm53FlashVq);
        assert_eq!(caps.banks, BankLane::Persistent);
        assert_eq!(caps.bank_support, Support::Qualified);
        assert_eq!(caps.reuse, ReuseKind::Partial);
        assert_eq!(caps.reuse_support, Support::Qualified);
        assert_eq!(caps.disk, Support::Qualified);
        assert_eq!(caps.snapshot, Support::Qualified);
        assert_eq!(caps.mtp_support, Support::Present);
        assert_eq!(caps.qualified_ctx, None);
        assert_eq!(caps.qualified_banks, None);
    }

    #[test]
    fn vq_auto_reuse_and_disk() {
        // A default launch with a disk directory gets the qualified paths.
        let req = ServingRequest {
            backend: Backend::Cuda,
            ctx: 8192,
            kv_disk_dir: Some("/tmp/kv".into()),
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Glm53Vq, Variant::Glm53FlashVq);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
        assert_eq!(p.qualified.prefix_reuse, Support::Qualified);
        assert!(p.effective.disk);
        assert_eq!(p.qualified.disk, Support::Qualified);
        assert!(!p
            .issues
            .iter()
            .any(|i| matches!(i.code, "partial_unqualified" | "disk_unverified")));
    }

    #[test]
    fn ssd_request_admission() {
        for req in [
            ServingRequest {
                ssd_streaming_cold: true,
                ..ServingRequest::default()
            },
            ServingRequest {
                ssd_streaming_cache_experts: Some(8),
                ..ServingRequest::default()
            },
            ServingRequest {
                ssd_streaming: true,
                ssd_streaming_cache_experts: Some(8),
                ssd_streaming_cache_bytes: Some(GIB),
                ..ServingRequest::default()
            },
        ] {
            let p = plan(req, ModelFamily::Glm53, Variant::Glm53Flash);
            assert!(p.issues.iter().any(|i| i.code == "ssd_options"));
        }
        let facts = EngineFacts {
            ssd_cache_experts: Some(8),
            ..EngineFacts::default()
        };
        let req = ServingRequest {
            ssd_streaming: true,
            backend: Backend::Cpu,
            ..ServingRequest::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Glm53, Variant::Glm53Flash)),
            &facts,
        );
        assert!(!p.effective.ssd_streaming);
    }

    #[test]
    fn controls_follow_family_caps() {
        let req = ServingRequest {
            native_chunk: Some(1280),
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::ExaoneMoe, Variant::K2Horizon375B);
        let controls = p.to_json()["controls"].clone();
        assert_eq!(controls["native_prefill_env"], "DS4_EXAONE_PREFILL_CHUNK");
        assert_eq!(controls["scheduler_chunks"], json!([256, 512, 1024]));
        assert_eq!(controls["prefix_reuse"], "partial");
        assert_eq!(controls["banks"], "persistent");
        assert_eq!(controls["mtp"], "none");
        assert_eq!(controls["disk"], "qualified");
        assert!(p.env_overrides().iter().any(|(key, value)| {
            key == controls["native_prefill_env"].as_str().unwrap() && value == "1280"
        }));

        let hy4 = plan(
            ServingRequest {
                native_chunk: Some(256),
                ..ServingRequest::default()
            },
            ModelFamily::Hy4,
            Variant::Hy4FlashMxq,
        );
        assert!(hy4
            .env_overrides()
            .iter()
            .any(|(key, value)| key == "DS4_HY4_PREFILL_CHUNK" && value == "256"));

        let req = ServingRequest {
            ctx: 2048,
            ..ServingRequest::default()
        };
        let glm = plan(req, ModelFamily::Glm53, Variant::Glm53Flash).to_json();
        assert_eq!(
            glm["controls"]["native_prefill_env"],
            "DS4_GLM53_PREFILL_ROWS"
        );
        assert_eq!(glm["controls"]["prefix_reuse"], "partial");
        assert_eq!(glm["controls"]["banks"], "persistent");
        assert_eq!(glm["controls"]["disk"], "unverified");
    }

    #[test]
    fn controls_need_known_capacity() {
        let p = plan(
            ServingRequest::default(),
            ModelFamily::ExaoneMoe,
            Variant::K2Horizon375B,
        );
        assert_eq!(p.to_json()["controls"]["scheduler_chunks"], json!([]));
        let unknown = resolve_plan(
            &ServingRequest {
                native_chunk: Some(2048),
                ..ServingRequest::default()
            },
            None,
            &EngineFacts::default(),
        );
        let controls = unknown.to_json()["controls"].clone();
        assert_eq!(controls["scheduler_chunks"], json!([]));
        for key in ["native_prefill_env", "prefix_reuse", "banks", "mtp", "disk"] {
            assert!(controls[key].is_null(), "{key}: {controls}");
        }
    }

    #[test]
    fn glm_review_controls() {
        let caps = caps(ModelFamily::Glm53, Variant::Glm53Flash);
        let window_slots = 2 * crate::SHAPE_GLM53_FLASH.n_expert;
        for (rows, slots, expected) in [
            (Some(128), None, vec![128]),
            (None, None, vec![256, 512, 1024, 2048]),
            (
                Some(2048),
                Some(window_slots),
                vec![256, 512, 1024, 2048, 4096],
            ),
        ] {
            let req = ServingRequest {
                ctx: 8192,
                max_seqs: MaxSeqs::Fixed(1),
                native_chunk: rows,
                ssd_streaming: slots.is_some(),
                ssd_streaming_cache_experts: slots,
                ..ServingRequest::default()
            };
            let facts = EngineFacts {
                native_chunk: Some(rows.unwrap_or(GLM_PREFILL_MAX)),
                ssd_cache_experts: slots,
                ..EngineFacts::default()
            };
            let p = resolve_plan(&req, Some(caps), &facts);
            let widths = p.to_json()["controls"]["scheduler_chunks"].clone();
            assert_eq!(widths, json!(expected));

            // Every advertised proposal must survive the same admission fence.
            for width in expected {
                let proposed = ServingRequest {
                    sched_chunk: Some(width),
                    sched_chunk_live: Some(width),
                    ..req.clone()
                };
                let p = resolve_plan(&proposed, Some(caps), &facts);
                assert!(!p.has_errors(), "{}", p.report());
                assert_eq!(p.effective.sched_chunk, width);
                assert_eq!(p.effective.sched_chunk_live, width);
            }
        }
    }

    #[test]
    fn off_mode_drops_a_requested_draft_width() {
        assert_eq!(open_draft_tokens(MtpMode::Off, Some(8), Some(2)), None);
        assert_eq!(open_draft_tokens(MtpMode::On, Some(8), Some(2)), Some(8));
        assert_eq!(open_draft_tokens(MtpMode::Auto, None, Some(2)), Some(2));
    }

    #[test]
    fn mtp_on_does_not_publish_disable() {
        // Qwen's MTP is embedded; a sidecar path would be a contract error.
        let req = ServingRequest {
            mtp_mode: MtpMode::On,
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(!p.has_errors());
        assert_eq!(p.effective.mtp_mode, MtpMode::On);
        assert!(!p
            .env_overrides()
            .iter()
            .any(|(key, _)| key == "DS4_MTP_SPEC_DISABLE"));
    }

    #[test]
    fn an_embedded_mtp_family_takes_no_sidecar() {
        let mut req = ServingRequest::default();
        req.mtp_path = Some("mtp.gguf".into());
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "mtp_contract"));
    }

    #[test]
    fn mtp_off_disables_embedded() {
        let req = ServingRequest {
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p
            .env_overrides()
            .iter()
            .any(|(key, value)| key == "DS4_MTP_SPEC_DISABLE" && value == "1"));
    }

    #[test]
    fn forced_banks_below_the_fit_are_an_error() {
        let req = ServingRequest {
            max_seqs: MaxSeqs::Fixed(2),
            ..ServingRequest::default()
        };
        let facts = EngineFacts {
            banks_fitted: Some(1),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Step37, Variant::Step37Flash)),
            &facts,
        );
        assert_eq!(p.requested.max_seqs, MaxSeqs::Fixed(2));
        assert_eq!(p.effective.max_seqs, 1);
        assert!(p.has_errors());
        assert!(p
            .issues
            .iter()
            .any(|issue| issue.code == "banks_not_fitted"));
        assert!(p
            .env_overrides()
            .iter()
            .any(|(key, value)| key == "DS4_STEP37_BATCH" && value == "0"));
    }

    #[test]
    fn auto_banks_below_the_fit_stay_a_warning() {
        let facts = EngineFacts {
            banks_fitted: Some(1),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &ServingRequest::default(),
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert_eq!(p.effective.max_seqs, 1);
        assert!(!p.has_errors());
    }

    #[test]
    fn an_oversized_chunk_resolves_to_the_fence() {
        let mut req = ServingRequest::default();
        req.sched_chunk = Some(16384);
        req.sched_chunk_live = Some(16384);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert_eq!(p.effective.sched_chunk, PREFILL_CHUNK_FENCE);
        assert_eq!(p.effective.sched_chunk_live, PREFILL_CHUNK_FENCE);
        assert!(p.issues.iter().any(|i| i.code == "chunk_fenced"));
        assert!(!p.has_errors());
        assert!(p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_CONT_PREFILL_CHUNK" && v == "8192"));

        // The documented escape lifts the same cap for the plan.
        let mut req = ServingRequest::default();
        req.sched_chunk = Some(16384);
        req.chunk_fence = ChunkFence::Off;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert_eq!(p.effective.sched_chunk, 16384);
        assert!(!p.issues.iter().any(|i| i.code == "chunk_fenced"));
    }

    #[test]
    fn a_refused_dspark_drafter_is_an_error() {
        let facts = EngineFacts {
            dspark_ok: Some(false),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &ServingRequest::default(),
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "dspark_artifact"));
    }

    #[test]
    fn an_unloadable_artifact_is_an_error() {
        let facts = EngineFacts {
            artifact_ok: Some(false),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &ServingRequest::default(),
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "artifact_invalid"));
    }

    #[test]
    fn a_refused_vision_artifact_is_an_error() {
        let facts = EngineFacts {
            vision_path_ok: Some(false),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &ServingRequest::default(),
            Some(caps(ModelFamily::Inkling, Variant::InklingSmall)),
            &facts,
        );
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "vision_artifact"));
    }

    #[test]
    fn the_draft_length_is_reported_only_when_mtp_runs() {
        let mut req = ServingRequest::default();
        req.mtp_draft = Some(3);
        req.mtp_path = Some("mtp.gguf".into());
        let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
        assert_eq!(p.effective.mtp_draft, Some(3));
        assert_eq!(p.to_json()["effective"]["mtp_draft"], 3);

        let mut req = ServingRequest::default();
        req.mtp_draft = Some(3);
        req.mtp_mode = MtpMode::Off;
        let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
        assert_eq!(p.effective.mtp_draft, None);
        assert!(p.to_json()["effective"]["mtp_draft"].is_null());
    }

    #[test]
    fn the_two_persistence_thresholds_stay_apart() {
        let mut req = ServingRequest::default();
        req.kv_min_tokens = Some(512);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        // The disk store's record minimum is not the bank threshold.
        assert_eq!(p.effective.disk_min_tokens, Some(512));
        assert_eq!(p.effective.bank_persist_min, DEFAULT_BANK_PERSIST);
        assert_eq!(p.to_json()["effective"]["bank_persist_min_tokens"], 8192);
        assert_eq!(p.to_json()["effective"]["disk_min_tokens"], 512);

        let mut req = ServingRequest::default();
        req.bank_persist_min = Some(4096);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert_eq!(p.effective.bank_persist_min, 4096);
    }

    #[test]
    fn a_negative_persist_threshold_resolves_to_zero() {
        // `env_i32_bound` clamps it to zero at runtime, which disables
        // persistence; the plan must not report 8,192 instead.
        let mut req = ServingRequest::default();
        req.bank_persist_min = Some(0);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert_eq!(p.effective.bank_persist_min, 0);
        assert_eq!(p.to_json()["effective"]["bank_persist_min_tokens"], 0);
    }

    #[test]
    fn an_empty_sidecar_path_is_not_weights() {
        let mut req = ServingRequest::default();
        req.mtp_mode = MtpMode::On;
        req.mtp_path = Some(String::new());
        let facts = EngineFacts {
            mtp_path_ok: Some(false),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Step37, Variant::Step37Flash)),
            &facts,
        );
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "mtp_sidecar"));
        assert!(!p.effective.mtp_weights);
    }

    #[test]
    fn the_legacy_switch_keeps_banks_but_drops_the_driver() {
        // It forces the static/serial route, so the banks the static lane
        // coalesces over stay, while nothing enters the bank driver.
        let mut req = ServingRequest::default();
        req.lane = LaneMode::Serial;
        req.mtp_mode = MtpMode::On;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert_eq!(p.effective.max_seqs, 2);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "mtp_lane"));

        let mut req = ServingRequest::default();
        req.lane = LaneMode::Serial;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
        assert!(!p.has_errors());
    }

    #[test]
    fn the_legacy_switch_outranks_a_named_width() {
        // The switch disables continuous routing; the width only sizes the
        // banks the static lane coalesces over.
        let mut req = ServingRequest::default();
        req.lane = LaneMode::Serial;
        req.max_seqs = MaxSeqs::Fixed(2);
        req.mtp_mode = MtpMode::On;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(!p.wants_bank_lane());
        assert_eq!(p.effective.max_seqs, 2);
        assert!(p.issues.iter().any(|i| i.code == "mtp_lane"));
        assert!(!p
            .env_overrides()
            .iter()
            .any(|(k, _)| k == "DS4_SERVER_CONTINUOUS"));
    }

    #[test]
    fn auto_leaves_the_legacy_lane_switch_alone() {
        // README: DS4_SERVER_CONTINUOUS=0 forces the static/serial route.
        // Only a named width overrides it.
        let p = plan(
            ServingRequest::default(),
            ModelFamily::Qwen4Exp,
            Variant::Qwen38FlashNext,
        );
        assert_eq!(p.effective.max_seqs, 2);
        assert!(!p.wants_bank_lane());
        assert!(!p
            .env_overrides()
            .iter()
            .any(|(k, _)| k == "DS4_SERVER_CONTINUOUS"));
    }

    #[test]
    fn a_graph_family_cannot_serve_a_slice() {
        let mut req = ServingRequest::default();
        req.distribution = Distribution::Sliced;
        let p = plan(req, ModelFamily::SolarOpen2, Variant::SolarOpen2_250B);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "family_host"));
    }

    #[test]
    fn a_draft_below_the_family_minimum_cannot_speculate() {
        // Qwen allocates no speculative runtime at draft 1.
        let mut req = ServingRequest::default();
        req.mtp_mode = MtpMode::On;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(!p.has_errors());
        assert_eq!(p.effective.mtp_draft, Some(2));

        let mut req = ServingRequest::default();
        req.mtp_mode = MtpMode::On;
        req.mtp_draft = Some(1);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "mtp_draft"));
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);

        // Auto downgrades instead of failing.
        let mut req = ServingRequest::default();
        req.mtp_draft = Some(1);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(!p.has_errors());
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
        assert!(p.issues.iter().any(|i| i.code == "mtp_draft"));
    }

    #[test]
    fn a_graph_family_rejects_cpu_but_keeps_metal() {
        for family in [
            (ModelFamily::SolarOpen2, Variant::SolarOpen2_250B),
            (ModelFamily::ExaoneMoe, Variant::Kexaone236B),
            (ModelFamily::ExaoneMoe, Variant::K2Horizon375B),
        ] {
            let mut req = ServingRequest::default();
            req.backend = crate::Backend::Cpu;
            let p = plan(req, family.0, family.1);
            assert!(p.has_errors(), "{:?}", family.1);
            assert!(p.issues.iter().any(|i| i.code == "family_host"));

            let mut req = ServingRequest::default();
            req.backend = crate::Backend::Metal;
            let p = plan(req, family.0, family.1);
            assert!(!p.issues.iter().any(|i| i.code == "family_host"));
        }
    }

    #[test]
    fn the_qwen_yarn_cap_is_not_the_qualified_ctx() {
        let mut req = ServingRequest::default();
        req.ctx = 262_144 * QWEN_YARN_MAX_FACTOR as i32;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(!p.issues.iter().any(|i| i.code == "ctx_unavailable"));

        let mut req = ServingRequest::default();
        req.ctx = 262_144 * QWEN_YARN_MAX_FACTOR as i32 + 1;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "ctx_unavailable"));
    }

    #[test]
    fn ling_yarn_two_bank_plan() {
        for ctx in [131_072, 131_073, 262_144] {
            let req = ServingRequest {
                ctx,
                max_seqs: MaxSeqs::Fixed(2),
                backend: Backend::Cuda,
                ..ServingRequest::default()
            };
            let p = plan(req, ModelFamily::Ling3Vl, Variant::Ling30FlashVl);
            assert!(!p.has_errors(), "ctx={ctx}: {:?}", p.issues);
            assert_eq!(p.effective.max_seqs, 2);
            // A larger runtime cap does not extend measured qualification.
            assert_eq!(p.qualified.ctx, Some(65536));
        }

        let req = ServingRequest {
            ctx: 262_145,
            backend: Backend::Cuda,
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Ling3Vl, Variant::Ling30FlashVl);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "ctx_unavailable"));
    }

    #[test]
    fn a_cuda_only_family_rejects_another_host() {
        for family in [
            (ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext),
            (ModelFamily::Inkling, Variant::InklingSmall),
            (ModelFamily::Step37, Variant::Step37Flash),
        ] {
            let mut req = ServingRequest::default();
            req.backend = crate::Backend::Cpu;
            let p = plan(req, family.0, family.1);
            assert!(p.has_errors());
            assert!(p.issues.iter().any(|i| i.code == "family_host"));

            let mut req = ServingRequest::default();
            req.distribution = Distribution::Sliced;
            let p = plan(req, family.0, family.1);
            assert!(p.issues.iter().any(|i| i.code == "family_host"));
        }
        // Families the open accepts elsewhere are untouched.
        let mut req = ServingRequest::default();
        req.distribution = Distribution::Sliced;
        let p = plan(req, ModelFamily::DeepSeek4, Variant::Flash);
        assert!(!p.issues.iter().any(|i| i.code == "family_host"));
    }

    #[test]
    fn a_ctx_above_the_session_cap_is_an_error() {
        // Structural capacity and the historical qualification are separate.
        let p = plan(
            ServingRequest::default(),
            ModelFamily::Glm53,
            Variant::Glm53Flash,
        );
        assert!(!p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "ctx_unqualified"));

        let mut req = ServingRequest::default();
        req.ctx = 1_048_577;
        let p = plan(req, ModelFamily::Glm53, Variant::Glm53Flash);
        assert!(p.issues.iter().any(|i| i.code == "ctx_unavailable"));
    }

    #[test]
    fn a_nonpositive_ctx_is_an_error() {
        for ctx in [0, -1] {
            let mut req = ServingRequest::default();
            req.ctx = ctx;
            let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
            assert!(p.has_errors(), "ctx {ctx}");
            assert!(p.issues.iter().any(|i| i.code == "ctx_invalid"));
        }
    }

    #[test]
    fn glm_exact_context_boundary() {
        for ctx in [1, 2048, 2049, 1_048_576, 1_048_577, i32::MAX] {
            let req = ServingRequest {
                ctx,
                ..ServingRequest::default()
            };
            let p = plan(req, ModelFamily::Glm53, Variant::Glm53Flash);
            assert_eq!(p.has_errors(), ctx > 1_048_576, "ctx={ctx}: {:?}", p.issues);
            assert_eq!(
                p.issues.iter().any(|i| i.code == "ctx_unavailable"),
                ctx > 1_048_576
            );
            assert_eq!(p.qualified.ctx, Some(2048));
        }
    }

    #[test]
    fn glm_rows_follow_allocator() {
        for rows in [1, 128, 256, 129, 2048, 2049] {
            let p = plan(
                ServingRequest {
                    ctx: 2048,
                    native_chunk: Some(rows),
                    ..ServingRequest::default()
                },
                ModelFamily::Glm53,
                Variant::Glm53Flash,
            );
            assert_eq!(
                p.issues.iter().any(|i| i.code == "native_chunk"),
                !(1..=GLM_PREFILL_MAX).contains(&rows)
            );
            if (1..=GLM_PREFILL_MAX).contains(&rows) {
                assert!(p
                    .env_overrides()
                    .iter()
                    .any(|(key, value)| key == "DS4_GLM53_PREFILL_ROWS"
                        && value == &rows.to_string()));
            }
        }
    }

    #[test]
    fn glm_window_controls() {
        let mut p = plan(
            ServingRequest {
                ctx: 8192,
                max_seqs: MaxSeqs::Fixed(2),
                ..ServingRequest::default()
            },
            ModelFamily::Glm53,
            Variant::Glm53Flash,
        );
        assert_eq!(p.effective.max_seqs, 2);
        assert_eq!(p.effective.prefill_window, None);
        let has_window = |p: &ResolvedPlan, value: &str| {
            p.env_overrides()
                .iter()
                .any(|(key, actual)| key == "DS4_GLM53_PREFILL_WINDOW" && actual == value)
        };
        // Retract inherited windows for serial media sessions too; their
        // allocator cannot infer the model's continuous-bank count.
        assert!(has_window(&p, "0"));
        p.effective.max_seqs = 1;
        p.effective.prefill_window = Some(4096);
        assert!(has_window(&p, "4096"));
    }

    #[test]
    fn glm_mtp_is_opt_in() {
        let mut req = ServingRequest {
            ctx: 2048,
            mtp_mode: MtpMode::On,
            ..ServingRequest::default()
        };
        let p = plan(req.clone(), ModelFamily::Glm53, Variant::Glm53Flash);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.mtp_mode, MtpMode::On);
        assert_eq!(p.qualified.mtp, Support::Present);
        assert!(p.issues.iter().any(|i| i.code == "mtp_unverified"));
        assert!(!p.uses_serial_mtp());
        assert!(p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_GLM53_MTP" && v == "1"));
        req.mtp_mode = MtpMode::Auto;
        let auto = plan(req.clone(), ModelFamily::Glm53, Variant::Glm53Flash);
        assert_eq!(auto.effective.mtp_mode, MtpMode::Off);
        assert!(auto
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_GLM53_MTP" && v == "0"));
        req.mtp_mode = MtpMode::On;
        req.mtp_draft = Some(4);
        assert!(plan(req.clone(), ModelFamily::Glm53, Variant::Glm53Flash)
            .issues
            .iter()
            .any(|i| i.code == "mtp_draft"));
        req.mtp_draft = Some(3);
        req.mtp_path = Some("mtp.gguf".into());
        assert!(plan(req, ModelFamily::Glm53, Variant::Glm53Flash)
            .issues
            .iter()
            .any(|i| i.code == "mtp_contract"));
    }

    #[test]
    fn glm_vq_context_defaults_to_native() {
        let vq = serving_caps(ModelFamily::Glm53Vq, Variant::Glm53FlashVq);
        assert_eq!(native_ctx_default(vq), Some(1_048_576));
        let source = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        assert_eq!(native_ctx_default(source), None);
    }

    #[test]
    fn mimo_vq_context_defaults_to_native() {
        let vq = serving_caps(ModelFamily::Mimo2, Variant::Mimo26FlashVq);
        assert_eq!(native_ctx_default(vq), Some(1_048_576));
        let mixed = serving_caps(ModelFamily::Mimo2, Variant::Mimo26Flash);
        assert_eq!(native_ctx_default(mixed), None);
    }

    #[test]
    fn inkling2_serial_by_default_banks_when_named() {
        let (family, variant) = (ModelFamily::Inkling2Vq, Variant::Inkling2SmallVq);
        // The native 1M context and DSpark take the serial lane by default.
        let mut req = ServingRequest {
            mtp_mode: MtpMode::On,
            mtp_draft: Some(2),
            ..ServingRequest::default()
        };
        let p = plan(req.clone(), family, variant);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.max_seqs, 1);
        assert_eq!(p.effective.mtp_mode, MtpMode::On);
        assert!(!p.wants_bank_lane());
        // Named banks drop drafting (it runs on the serial lane only).
        req.max_seqs = MaxSeqs::Fixed(2);
        req.mtp_mode = MtpMode::Off;
        let p = plan(req.clone(), family, variant);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.max_seqs, 2);
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
        assert!(p.wants_bank_lane());
        req.mtp_mode = MtpMode::On;
        assert!(plan(req, family, variant)
            .issues
            .iter()
            .any(|i| i.code == "mtp_lane"));
    }

    // Native builds Inkling-2 banks only behind its switch: a width-one
    // server keeps the serial session, whose sync resumes at the common
    // prefix (an identical resend, a re-rendered answer).
    #[test]
    fn inkling2_banks_need_the_switch() {
        let (family, variant) = (ModelFamily::Inkling2Vq, Variant::Inkling2SmallVq);
        let switch = |p: &ResolvedPlan| {
            p.env_overrides()
                .into_iter()
                .find(|(k, _)| k == "DS4_INKLING2_BATCH")
                .map(|(_, v)| v)
        };
        let p = plan(ServingRequest::default(), family, variant);
        assert_eq!(p.effective.max_seqs, 1);
        assert_eq!(switch(&p).as_deref(), Some("0"));
        let req = ServingRequest {
            max_seqs: MaxSeqs::Fixed(2),
            ..ServingRequest::default()
        };
        assert_eq!(switch(&plan(req, family, variant)).as_deref(), Some("1"));
    }

    #[test]
    fn gemma4_context_defaults_to_native() {
        let caps = serving_caps(ModelFamily::Gemma4Vq, Variant::Gemma4A4bVq);
        assert_eq!(native_ctx_default(caps), Some(262_144));
    }

    #[test]
    fn gemma4_draft_selects_serial() {
        let mut req = ServingRequest {
            backend: Backend::Cuda,
            ctx: 8192,
            mtp_mode: MtpMode::On,
            mtp_path: Some("assistant.gguf".into()),
            mtp_draft: Some(2),
            prefix_reuse: PrefixReuse::Partial,
            ..ServingRequest::default()
        };
        let resolve = |r| plan(r, ModelFamily::Gemma4Vq, Variant::Gemma4A4bVq);
        let auto = resolve(req.clone());
        assert!(auto.may_listen(), "{:?}", auto.issues);
        assert!(auto.uses_serial_mtp());
        assert_eq!(auto.effective.prefix_reuse, ReuseKind::Partial);
        assert_eq!(auto.effective.max_seqs, 1);

        req.mtp_draft = Some(crate::GEMMA4_MTP_DRAFTS + 1);
        assert!(resolve(req.clone())
            .issues
            .iter()
            .any(|i| i.code == "mtp_draft"));
        req.mtp_draft = Some(crate::GEMMA4_MTP_DRAFTS);
        for n in [1, 2] {
            req.max_seqs = MaxSeqs::Fixed(n);
            assert!(resolve(req.clone())
                .issues
                .iter()
                .any(|i| i.code == "mtp_lane"));
        }
        req.max_seqs = MaxSeqs::Auto;
        req.mtp_mode = MtpMode::Auto;
        let banks = resolve(req);
        assert!(banks.may_listen());
        assert_eq!(banks.effective.mtp_mode, MtpMode::Off);
        assert!(banks.effective.max_seqs > 1);
    }

    #[test]
    fn glm_vq_mtp_contract() {
        let family = ModelFamily::Glm53Vq;
        let variant = Variant::Glm53FlashVq;
        let mut req = ServingRequest {
            ctx: 8192,
            mtp_mode: MtpMode::On,
            mtp_draft: Some(3),
            ..ServingRequest::default()
        };
        let p = plan(req.clone(), family, variant);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.mtp_mode, MtpMode::On);
        assert_eq!(p.qualified.mtp, Support::Present);
        assert!(p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_GLMVQ_MTP" && v == "1"));
        req.mtp_mode = MtpMode::Auto;
        assert_eq!(
            plan(req.clone(), family, variant).effective.mtp_mode,
            MtpMode::Off
        );
        req.mtp_mode = MtpMode::On;
        req.mtp_draft = Some(4);
        assert!(plan(req.clone(), family, variant)
            .issues
            .iter()
            .any(|i| i.code == "mtp_draft"));
        req.mtp_draft = Some(3);
        req.mtp_path = Some("mtp.gguf".into());
        assert!(plan(req, family, variant)
            .issues
            .iter()
            .any(|i| i.code == "mtp_contract"));
    }

    #[test]
    fn glm_artifact_unqualified() {
        let facts = EngineFacts {
            artifact_qualified: Some(false),
            ..EngineFacts::default()
        };
        let req = ServingRequest {
            ctx: 2048,
            ..ServingRequest::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Glm53, Variant::Glm53Flash)),
            &facts,
        );
        assert!(!p.has_errors());
        assert_eq!(p.qualified.ctx, None);
        assert_eq!(p.qualified.prompt, None);
        assert_eq!(p.qualified.banks_n, None);
        assert_ne!(p.qualified.banks, Support::Qualified);
        assert!(p.issues.iter().any(|i| i.code == "artifact_unqualified"));
        let qwen = resolve_plan(
            &req,
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert_eq!(
            qwen.qualified.ctx,
            plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)
                .qualified
                .ctx
        );
    }

    #[test]
    fn native_capacity_is_not_yield() {
        let req = ServingRequest {
            sched_chunk: Some(512),
            native_chunk: Some(2048),
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
        assert_eq!(p.to_json()["effective"]["native_chunk"], 2048);
        assert_eq!(p.effective.sched_chunk, 512);
        let p = plan(
            ServingRequest::default(),
            ModelFamily::Step37,
            Variant::Step37Flash,
        );
        assert!(p.to_json()["effective"]["native_chunk"].is_null());
    }

    #[test]
    fn deepseek_batch_uses_native_cap() {
        for variant in [Variant::Flash, Variant::Pro] {
            let req = ServingRequest {
                native_chunk: Some(256),
                ctx: 8192,
                ..ServingRequest::default()
            };
            let p = plan(req, ModelFamily::DeepSeek4, variant);
            assert_eq!(p.batch_max_total_tokens(8192, 2), 256);
            assert!(p
                .env_overrides()
                .contains(&("DS4_METAL_PREFILL_CHUNK".into(), "256".into())));
        }
    }

    #[test]
    fn solar_batch_tokens_use_native_cap() {
        let mut req = ServingRequest::default();
        req.native_chunk = Some(256);
        req.ctx = 8192;
        let p = plan(req, ModelFamily::SolarOpen2, Variant::SolarOpen2_250B);
        assert!(
            p.env_overrides()
                .iter()
                .any(|(k, v)| k == "DS4_METAL_PREFILL_CHUNK" && v == "256"),
            "{:?}",
            p.env_overrides()
        );
        let width = p.effective.max_seqs as i32;
        let arg = p.batch_max_total_tokens(p.effective.ctx, width);
        assert_eq!(arg, 256);
        assert_ne!(arg, p.effective.ctx.saturating_mul(width));
    }

    #[test]
    fn naive_single_bank_reuses() {
        let req = ServingRequest {
            ctx: 8192,
            max_seqs: MaxSeqs::Fixed(1),
            prefix_reuse: PrefixReuse::Partial,
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let caps = caps(ModelFamily::NaiveN05, Variant::NaiveN05Flash);
        for facts in [
            EngineFacts::default(),
            EngineFacts {
                banks_fitted: Some(1),
                cont_lane: Some(true),
                partial_reuse: Some(true),
                ..EngineFacts::default()
            },
        ] {
            let p = resolve_plan(&req, Some(caps), &facts);
            assert!(!p.has_errors(), "{:?}", p.issues);
            assert_eq!(p.effective.max_seqs, 1);
            assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
            assert!(p.wants_bank_lane());
        }
        let mut serial = req;
        serial.lane = LaneMode::Serial;
        let p = resolve_plan(&serial, Some(caps), &EngineFacts::default());
        assert!(p.issues.iter().any(|i| i.code == "partial_lane"));
    }

    #[test]
    fn iquest_bounds_keep_scope() {
        const CHUNK: u32 = 128;
        const BANKS: u32 = 2;
        let caps = caps(ModelFamily::IQuestQ1, Variant::IQuestQ1);
        assert_eq!(caps.ctx_max, Some(524_288));

        for mtp_mode in [MtpMode::Off, MtpMode::On] {
            let req = ServingRequest {
                backend: Backend::Cuda,
                ctx: 8192,
                max_seqs: MaxSeqs::Fixed(BANKS),
                prefix_reuse: PrefixReuse::Partial,
                mtp_mode,
                mtp_draft: Some(3),
                native_chunk: Some(CHUNK),
                sched_chunk: Some(CHUNK),
                sched_chunk_live: Some(CHUNK),
                ..ServingRequest::default()
            };
            let facts = EngineFacts {
                mtp_loaded: true,
                banks_fitted: Some(BANKS),
                cont_lane: Some(true),
                partial_reuse: Some(true),
                native_chunk: Some(CHUNK),
                ..EngineFacts::default()
            };
            let p = resolve_plan(&req, Some(caps), &facts);
            assert!(!p.has_errors(), "{:?}", p.issues);
            assert_eq!(p.effective.ctx, req.ctx);
            assert_eq!(p.effective.max_seqs, BANKS);
            assert_eq!(p.effective.mtp_mode, mtp_mode);
            assert_eq!(p.qualified.ctx, None);
            assert_eq!(p.qualified.banks_n, None);
            assert_eq!(p.qualified.prompt, None);
            assert_eq!(p.qualified.banks, Support::Qualified);
            assert_eq!(p.qualified.prefix_reuse, Support::Qualified);
            assert_eq!(
                p.qualified.mtp,
                if mtp_mode == MtpMode::On {
                    Support::Present
                } else {
                    Support::None
                }
            );
        }
    }

    #[test]
    fn naive_http_scope_is_bounded() {
        let caps = caps(ModelFamily::NaiveN05, Variant::NaiveN05Flash);
        assert_eq!(caps.bank_support, Support::Qualified);
        assert_eq!(caps.reuse_support, Support::Qualified);
        assert_eq!(caps.disk, Support::Qualified);
        assert_eq!(caps.snapshot, Support::Qualified);
        assert_eq!(caps.qualified_ctx, Some(8192));
        assert_eq!(caps.qualified_banks, Some(2));
        assert_eq!(caps.qualified_prompt, Some(702));

        // Correct explicit speculation is not evidence of acceleration.
        let req = ServingRequest {
            ctx: 8193,
            max_seqs: MaxSeqs::Fixed(3),
            ..ServingRequest::default()
        };
        let facts = EngineFacts {
            dspark_ok: Some(true),
            ..EngineFacts::default()
        };
        let p = resolve_plan(&req, Some(caps), &facts);
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
        assert_eq!(p.qualified.mtp, Support::Present);
        assert!(p.issues.iter().any(|i| i.code == "ctx_unqualified"));
        assert!(p.issues.iter().any(|i| i.code == "banks_unqualified"));
        assert!(p.issues.iter().any(|i| i.code == "prompt_bound"));
    }

    #[test]
    fn agnes_prefills_as_wide_as_its_graph() {
        let caps = caps(ModelFamily::Qwen4Exp, Variant::Agnes31ProVq);
        for native in [8192, 2048] {
            let facts = EngineFacts {
                native_chunk: Some(native),
                ..EngineFacts::default()
            };
            let p = resolve_plan(&ServingRequest::default(), Some(caps), &facts);
            assert_eq!(p.effective.sched_chunk, native);
            assert_eq!(p.effective.sched_chunk_live, DEFAULT_SCHED_LIVE);
        }
    }

    #[test]
    fn naive_long_scope_by_width() {
        for (width, ctx, prompt) in [(1, 524288, 523441), (2, 262144, 262011)] {
            let req = ServingRequest {
                ctx,
                max_seqs: MaxSeqs::Fixed(width),
                native_chunk: Some(2048),
                sched_chunk: Some(2048),
                sched_chunk_live: Some(2048),
                mtp_mode: MtpMode::Off,
                ..ServingRequest::default()
            };
            let caps = caps(ModelFamily::NaiveN05, Variant::NaiveN05Flash);
            let p = resolve_plan(&req, Some(caps), &EngineFacts::default());
            assert!(!p.has_errors(), "{:?}", p.issues);
            assert_eq!(p.qualified.ctx, Some(ctx as u32));
            assert_eq!(p.qualified.prompt, Some(prompt));
            assert!(!p.issues.iter().any(|i| i.code == "ctx_unqualified"));

            for changed in [
                ServingRequest {
                    lane: LaneMode::Serial,
                    ..req.clone()
                },
                ServingRequest {
                    native_chunk: Some(1024),
                    ..req.clone()
                },
                ServingRequest {
                    sched_chunk_live: Some(1024),
                    ..req.clone()
                },
                ServingRequest {
                    mtp_path: Some("draft.gguf".into()),
                    ..req.clone()
                },
            ] {
                let p = resolve_plan(&changed, Some(caps), &EngineFacts::default());
                assert_eq!(p.qualified.ctx, Some(8192));
                assert_eq!(p.qualified.prompt, Some(702));
            }
            let facts = EngineFacts {
                mtp_loaded: true,
                ..EngineFacts::default()
            };
            let p = resolve_plan(&req, Some(caps), &facts);
            assert_eq!(p.qualified.ctx, Some(8192));
        }
    }

    #[test]
    fn naive_draft_scope_is_bounded() {
        let caps = caps(ModelFamily::NaiveN05, Variant::NaiveN05Flash);
        for (width, ctx) in [(1, 524288), (2, 262144)] {
            for mode in [MtpMode::Off, MtpMode::Auto, MtpMode::On] {
                let req = ServingRequest {
                    ctx,
                    max_seqs: MaxSeqs::Fixed(width),
                    native_chunk: Some(crate::naive::PREFILL_CAP),
                    sched_chunk: Some(crate::naive::PREFILL_CAP),
                    sched_chunk_live: Some(crate::naive::PREFILL_CAP),
                    mtp_mode: mode,
                    ..ServingRequest::default()
                };
                // DSpark attachment survives Off/Auto, before and after open.
                let facts = EngineFacts {
                    dspark_ok: Some(true),
                    ..EngineFacts::default()
                };
                for facts in [
                    facts.clone(),
                    EngineFacts {
                        banks_fitted: Some(width),
                        cont_lane: Some(true),
                        native_chunk: req.native_chunk,
                        ..facts
                    },
                ] {
                    let p = resolve_plan(&req, Some(caps), &facts);
                    assert!(!p.has_errors(), "{:?}", p.issues);
                    assert_eq!(p.qualified.ctx, Some(8192), "{width}/{mode:?}");
                    assert_eq!(p.qualified.prompt, Some(702));
                    assert!(p.issues.iter().any(|i| i.code == "ctx_unqualified"));
                    assert_eq!(p.effective.ctx, ctx);
                    assert!(p.effective.mtp_weights);
                    if mode != MtpMode::On {
                        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
                    }
                }
            }
        }
    }

    #[test]
    fn qwen_auto_uses_qualified_partial() {
        let p = plan(
            ServingRequest::default(),
            ModelFamily::Qwen4Exp,
            Variant::Qwen38FlashNext,
        );
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
        assert_eq!(p.qualified.prefix_reuse, Support::Qualified);
        assert!(!p.has_errors());
    }

    #[test]
    fn present_partial_is_opt_in() {
        let mut req = ServingRequest {
            ctx: 2048,
            prefix_reuse: PrefixReuse::Partial,
            ..ServingRequest::default()
        };
        let p = plan(req.clone(), ModelFamily::Glm53, Variant::Glm53Flash);
        assert!(!p.has_errors());
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
        assert_eq!(p.qualified.prefix_reuse, Support::Present);

        req.prefix_reuse = PrefixReuse::Auto;
        let p = plan(req, ModelFamily::Glm53, Variant::Glm53Flash);
        assert!(!p.has_errors());
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);
        assert!(p.issues.iter().any(|i| i.code == "partial_unqualified"));
    }

    #[test]
    fn forced_partial_without_a_checkpoint_store_errors() {
        let mut req = ServingRequest::default();
        req.prefix_reuse = PrefixReuse::Partial;
        let facts = EngineFacts {
            partial_reuse: Some(false),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "partial_runtime"));
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);
    }

    #[test]
    fn a_downgraded_reuse_keeps_the_family_verification() {
        let facts = EngineFacts {
            partial_reuse: Some(false),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &ServingRequest::default(),
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);
        assert_eq!(p.qualified.prefix_reuse, Support::Qualified);
    }

    #[test]
    fn auto_partial_without_a_checkpoint_store_warns() {
        let facts = EngineFacts {
            partial_reuse: Some(false),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &ServingRequest::default(),
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert!(!p.has_errors());
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);
        assert!(p.issues.iter().any(|i| i.code == "partial_runtime"));
    }

    #[test]
    fn opt_in_banks_at_width_one_have_no_partial_lane() {
        // Step publishes DS4_STEP37_BATCH=0 there, so --check-config has to
        // predict the same refusal the refit would raise.
        for width in [MaxSeqs::Auto, MaxSeqs::Fixed(1)] {
            let mut req = ServingRequest::default();
            req.prefix_reuse = PrefixReuse::Partial;
            req.max_seqs = width;
            let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
            assert!(p.has_errors(), "{}", width.as_str());
            assert!(p.issues.iter().any(|i| i.code == "partial_lane"));
            assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);
        }
        let mut req = ServingRequest::default();
        req.prefix_reuse = PrefixReuse::Partial;
        req.max_seqs = MaxSeqs::Fixed(2);
        let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
        assert!(!p.has_errors());
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
    }

    #[test]
    fn nemochonk_lanes() {
        for (width, mode, draft, valid) in [
            (1, MtpMode::On, 1, false),
            (1, MtpMode::On, 2, true),
            (1, MtpMode::On, 3, true),
            (1, MtpMode::On, 4, false),
            (2, MtpMode::On, 2, false),
            (2, MtpMode::Off, 2, true),
        ] {
            let req = ServingRequest {
                max_seqs: MaxSeqs::Fixed(width),
                prefix_reuse: PrefixReuse::Partial,
                mtp_mode: mode,
                mtp_draft: Some(draft),
                ..Default::default()
            };
            let p = plan(req, ModelFamily::NemochonkVq, Variant::NemochonkFlashVq);
            assert_eq!(!p.has_errors(), valid, "{width}/{draft} {:?}", p.issues);
            if !valid {
                continue;
            }
            assert_eq!(p.effective.mtp_mode, mode);
            assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
            let batch = if width == 1 { "0" } else { "1" };
            assert!(p
                .env_overrides()
                .contains(&("DS4_NEMOCHONK_BATCH".into(), batch.into())));
        }
    }

    #[test]
    fn xing41_bank_and_serial_plans() {
        for (width, mode) in [(1, MtpMode::On), (2, MtpMode::Off)] {
            let p = plan(
                ServingRequest {
                    max_seqs: MaxSeqs::Fixed(width),
                    mtp_mode: mode,
                    mtp_draft: Some(1),
                    prefix_reuse: PrefixReuse::Partial,
                    ..Default::default()
                },
                ModelFamily::Xing41Vq,
                Variant::Xing41PreviewVq,
            );
            assert!(!p.has_errors(), "{:?}", p.issues);
            assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
            assert_eq!(p.effective.mtp_mode, mode);
            let banks = if width > 1 { "1" } else { "0" };
            assert!(p
                .env_overrides()
                .contains(&("DS4_XING41_BATCH".into(), banks.into())));
        }
    }

    #[test]
    fn xing41_measured_limits() {
        for (ctx, chunk, banks, mode, disk, prompt) in [
            (256, 256, 1, MtpMode::On, true, Some(22)),
            (256, 256, 2, MtpMode::Off, true, Some(22)),
            (4096, 4096, 1, MtpMode::Auto, false, Some(220)),
            (4096, 4096, 1, MtpMode::Off, false, None),
            (4096, 4096, 1, MtpMode::On, true, None),
            (4096, 4096, 2, MtpMode::Off, false, None),
            (4096, 512, 1, MtpMode::On, false, None),
            (1_048_576, 4096, 1, MtpMode::On, false, None),
        ] {
            let p = plan(
                ServingRequest {
                    ctx,
                    native_chunk: Some(chunk),
                    max_seqs: MaxSeqs::Fixed(banks),
                    mtp_mode: mode,
                    kv_disk_dir: disk.then(|| "kv".into()),
                    ..Default::default()
                },
                ModelFamily::Xing41Vq,
                Variant::Xing41PreviewVq,
            );
            assert!(!p.has_errors(), "{:?}", p.issues);
            assert_eq!(p.qualified.prompt, prompt);
            assert_eq!(p.qualified.ctx, prompt.map(|_| ctx as u32));
            assert_eq!(p.qualified.banks_n, prompt.map(|_| banks));
            assert_eq!(p.qualified.native_chunk, prompt.map(|_| chunk));
            if p.effective.mtp_weights {
                let expected = if prompt.is_some() {
                    Support::Qualified
                } else {
                    Support::Present
                };
                assert_eq!(p.qualified.mtp, expected);
            }
        }
    }

    #[test]
    fn ernie_measured_serving_limits() {
        let family = ModelFamily::Ernie55Vq;
        let variant = Variant::Ernie55FlashPreviewVq;
        let base = ServingRequest {
            ctx: 1_048_576,
            native_chunk: Some(ERNIE55_QUALIFIED_CHUNK),
            ..Default::default()
        };
        for (banks, mode, draft, disk, expected) in [
            (
                1,
                MtpMode::Auto,
                None,
                false,
                (Some(1_048_576), Some(1_048_512)),
            ),
            (1, MtpMode::On, Some(2), true, (Some(4096), Some(2750))),
            (
                1,
                MtpMode::Off,
                None,
                false,
                (Some(1_048_576), Some(65_536)),
            ),
            (2, MtpMode::Auto, None, true, (Some(1_048_576), Some(391))),
            (1, MtpMode::On, Some(3), true, (Some(1_048_576), Some(359))),
            (1, MtpMode::On, Some(3), false, (Some(4096), Some(2750))),
            (1, MtpMode::On, Some(7), false, (None, None)),
            (3, MtpMode::Off, None, true, (None, None)),
        ] {
            let req = ServingRequest {
                max_seqs: MaxSeqs::Fixed(banks),
                mtp_mode: mode,
                mtp_draft: draft,
                kv_disk_dir: disk.then(|| "kv".into()),
                ..base.clone()
            };
            let p = plan(req, family, variant);
            assert_eq!((p.qualified.ctx, p.qualified.prompt), expected);
            assert_eq!(p.qualified.banks_n, expected.0.map(|_| banks));
            assert_eq!(
                p.qualified.native_chunk,
                expected.0.map(|_| ERNIE55_QUALIFIED_CHUNK)
            );
            if draft == Some(7) {
                assert_eq!(p.qualified.mtp, Support::Present);
            }
        }
        let p = plan(
            ServingRequest {
                native_chunk: Some(256),
                ..base
            },
            family,
            variant,
        );
        assert_eq!((p.qualified.ctx, p.qualified.prompt), (None, None));
    }

    #[test]
    fn ernie_plan_rejects_more_proposals_than_the_release_provides() {
        for (depth, valid) in [(1, false), (2, true), (7, true), (8, false)] {
            let req = ServingRequest {
                max_seqs: MaxSeqs::Fixed(1),
                mtp_mode: MtpMode::On,
                mtp_draft: Some(depth),
                ..Default::default()
            };
            let p = plan(req, ModelFamily::Ernie55Vq, Variant::Ernie55FlashPreviewVq);
            assert_eq!(!p.has_errors(), valid, "depth {depth}");
        }
    }

    #[test]
    fn ernie_serial_draft_can_resume_a_partial_prefix() {
        for reuse in [PrefixReuse::Auto, PrefixReuse::Partial] {
            let req = ServingRequest {
                max_seqs: MaxSeqs::Fixed(1),
                prefix_reuse: reuse,
                mtp_mode: MtpMode::On,
                mtp_draft: Some(3),
                ..Default::default()
            };
            let plan = plan(req, ModelFamily::Ernie55Vq, Variant::Ernie55FlashPreviewVq);
            assert!(!plan.has_errors(), "{:?}", plan.issues);
            assert_eq!(plan.effective.prefix_reuse, ReuseKind::Partial);
            assert!(plan.uses_serial_mtp());
        }
    }

    #[test]
    fn serial_alias_rejects_forced_partial() {
        let mut req = ServingRequest::default();
        req.prefix_reuse = PrefixReuse::Partial;
        req.max_seqs = MaxSeqs::Off;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "partial_lane"));
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);
        assert!(p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_SERVER_FORK_PARTIAL" && v == "0"));
    }

    #[test]
    fn exaone_auto_uses_partial() {
        let p = plan(
            ServingRequest::default(),
            ModelFamily::ExaoneMoe,
            Variant::Kexaone236B,
        );
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
        assert!(!p.has_errors());
    }

    #[test]
    fn glm_bank_disk_and_mtp() {
        let req = ServingRequest {
            ctx: 8192,
            max_seqs: MaxSeqs::Fixed(2),
            prefix_reuse: PrefixReuse::Partial,
            kv_disk_dir: Some("/tmp/kv".into()),
            mtp_mode: MtpMode::On,
            mtp_draft: Some(3),
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Glm53, Variant::Glm53Flash);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.max_seqs, 2);
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
        assert!(p.effective.disk);
        assert_eq!(p.effective.mtp_mode, MtpMode::On);
        assert!(p.wants_bank_lane());
        assert!(!p.uses_serial_mtp());
        assert_eq!(p.qualified.banks, Support::Present);
        assert_eq!(p.qualified.disk, Support::Present);
        assert!(p.issues.iter().any(|i| i.code == "disk_unverified"));
        assert_eq!(p.caps.unwrap().snapshot, Support::Present);
        assert!(p.issues.iter().any(|i| i.code == "media_serial"));
    }

    #[test]
    fn ling32_yarn_serves_text_only() {
        let at = |ctx| {
            let req = ServingRequest {
                ctx,
                ..ServingRequest::default()
            };
            plan(req, ModelFamily::Ling31Vq, Variant::Ling32FlashVq)
                .issues
                .iter()
                .any(|i| i.code == "media_text_only")
        };
        assert!(!at(262_144));
        assert!(at(1_048_576));
    }

    #[test]
    fn k2_mtp_on_is_an_error() {
        let mut req = ServingRequest::default();
        req.mtp_mode = MtpMode::On;
        let p = plan(req, ModelFamily::ExaoneMoe, Variant::K2Horizon375B);
        assert!(p.has_errors());
        assert!(!p.effective.mtp_weights);
    }

    #[test]
    fn k2_disk_is_qualified() {
        let mut req = ServingRequest::default();
        req.kv_disk_dir = Some("/tmp/kv".into());
        let p = plan(req, ModelFamily::ExaoneMoe, Variant::K2Horizon375B);
        assert!(!p.has_errors());
        assert!(p.effective.disk);
        assert_eq!(p.qualified.disk, Support::Qualified);
        assert!(!p.issues.iter().any(|i| i.code == "disk_unverified"));
    }

    #[test]
    fn v41_serving_contract_refuses_what_it_lacks() {
        // The native prompt-end checkpoint is exact reuse; it provides no
        // continuous banks, partial checkpoint forks or session snapshots.
        let p = plan(
            ServingRequest::default(),
            ModelFamily::DeepSeek4,
            Variant::DeepSeek41Flash,
        );
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.max_seqs, 1);
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);

        // Forced unsupported settings are refused by name, never silently
        // ignored (the AGENTS.md serving contract).
        let p = plan(
            ServingRequest {
                max_seqs: MaxSeqs::Fixed(2),
                ..ServingRequest::default()
            },
            ModelFamily::DeepSeek4,
            Variant::DeepSeek41Flash,
        );
        assert!(p.issues.iter().any(|i| i.code == "banks_unsupported"));
        let p = plan(
            ServingRequest {
                prefix_reuse: PrefixReuse::Partial,
                ..ServingRequest::default()
            },
            ModelFamily::DeepSeek4,
            Variant::DeepSeek41Flash,
        );
        assert!(p.issues.iter().any(|i| i.code == "partial_unsupported"));

        // The caps row itself, requested/effective/qualified in one place.
        let caps = serving_caps(ModelFamily::DeepSeek4, Variant::DeepSeek41Flash);
        assert_eq!(caps.banks, BankLane::Serial);
        assert_eq!(caps.bank_support, Support::None);
        assert_eq!(caps.reuse, ReuseKind::Exact);
        assert_eq!(caps.reuse_support, Support::Qualified);
        assert_eq!(caps.disk, Support::Qualified);
        assert_eq!(caps.snapshot, Support::None);
        assert_eq!(caps.mtp, MtpKind::Embedded);
        assert_eq!(caps.mtp_support, Support::Qualified);
        assert_eq!(caps.spec_lane, SpecLane::Serial);
        assert_eq!(caps.ctx_max, None);
        assert_eq!(caps.qualified_banks, Some(1));

        // Item 4: the V4.1 disk half is the native KV prefix checkpoint, not
        // a session snapshot -- --kv-disk-dir resolves (qualified), and a
        // request without it stays off.
        let p = plan(
            ServingRequest {
                kv_disk_dir: Some("/tmp/v41-kv".into()),
                ..ServingRequest::default()
            },
            ModelFamily::DeepSeek4,
            Variant::DeepSeek41Flash,
        );
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert!(p.effective.disk);
        assert_eq!(p.qualified.disk, Support::Qualified);
    }

    #[test]
    fn v41_draft_scheduler_no_width() {
        let p = plan(
            ServingRequest::default(),
            ModelFamily::DeepSeek4,
            Variant::DeepSeek41Flash,
        );
        assert!(!p.has_errors());
        assert_eq!(p.effective.mtp_mode, MtpMode::Auto);
        assert_eq!(p.effective.mtp_draft, None);
        assert_eq!(
            p.to_json()["effective"]["mtp_draft"],
            serde_json::Value::Null
        );
    }

    #[test]
    fn v41_draft_request_is_refused() {
        for mode in [MtpMode::Off, MtpMode::Auto, MtpMode::On] {
            let p = plan(
                ServingRequest {
                    mtp_mode: mode,
                    mtp_draft: Some(2),
                    ..ServingRequest::default()
                },
                ModelFamily::DeepSeek4,
                Variant::DeepSeek41Flash,
            );
            assert!(p.has_errors());
            assert!(p
                .issues
                .iter()
                .any(|issue| issue.code == "mtp_draft_unsupported"));
            assert_eq!(p.effective.mtp_draft, None);
        }
    }

    #[test]
    fn v41_prefix_controls() {
        for (request, effective, qualified, fork) in [
            (PrefixReuse::Auto, ReuseKind::Exact, Support::Qualified, "1"),
            (
                PrefixReuse::Exact,
                ReuseKind::Exact,
                Support::Qualified,
                "1",
            ),
            (PrefixReuse::Off, ReuseKind::None, Support::None, "0"),
        ] {
            let p = plan(
                ServingRequest {
                    prefix_reuse: request,
                    kv_disk_dir: Some("/tmp/v41-kv".into()),
                    ..ServingRequest::default()
                },
                ModelFamily::DeepSeek4,
                Variant::DeepSeek41Flash,
            );
            assert!(!p.has_errors(), "{:?}", p.issues);
            assert_eq!(p.requested.prefix_reuse, request);
            assert_eq!(p.effective.prefix_reuse, effective);
            assert_eq!(p.qualified.prefix_reuse, qualified);
            assert_eq!(p.effective.disk, request != PrefixReuse::Off);
            assert_eq!(p.qualified.disk, qualified);
            assert!(p
                .env_overrides()
                .iter()
                .any(|(key, value)| { key == "DS4_SERVER_FORK" && value == fork }));
            assert!(p
                .env_overrides()
                .iter()
                .any(|(key, value)| { key == "DS4_SERVER_FORK_PARTIAL" && value == "0" }));
        }
    }

    #[test]
    fn serial_default_auto_is_width_one() {
        // These families retain one lane when no bank width is requested.
        let families = [
            (ModelFamily::Inkling, Variant::InklingSmall, 1024),
            (ModelFamily::Dots3Note, Variant::Dots3NotePrev, DEFAULT_CTX),
        ];
        for (family, variant, ctx) in families {
            for req in [
                ServingRequest {
                    ctx,
                    ..ServingRequest::default()
                },
                ServingRequest {
                    ctx,
                    max_seqs: MaxSeqs::Auto,
                    ..ServingRequest::default()
                },
            ] {
                let p = plan(req, family, variant);
                assert!(
                    !p.has_errors(),
                    "{:?} default/auto must boot: {:?}",
                    family,
                    p.issues
                );
                assert!(
                    p.issues.iter().all(|i| i.code != "banks_unsupported"),
                    "{:?} default/auto must not be banks_unsupported",
                    family
                );
                assert_eq!(p.effective.max_seqs, 1);
            }
        }
    }

    #[test]
    fn step_default_auto_stays_serial() {
        for req in [
            ServingRequest::default(),
            ServingRequest {
                max_seqs: MaxSeqs::Auto,
                ..ServingRequest::default()
            },
        ] {
            let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
            assert!(!p.has_errors());
            assert_eq!(p.effective.max_seqs, 1);
            assert!(!p.effective.banks_opt_in);
            assert!(
                !p.env_overrides()
                    .iter()
                    .any(|(k, v)| k == "DS4_STEP37_BATCH" && v == "1"),
                "Step default/auto must not publish DS4_STEP37_BATCH=1"
            );
        }
    }

    #[test]
    fn step_max_seqs_enables_opt_in_banks() {
        let mut req = ServingRequest::default();
        req.max_seqs = MaxSeqs::Fixed(2);
        req.ctx = 65536;
        let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
        assert!(p.effective.banks_opt_in);
        assert_eq!(p.effective.max_seqs, 2);
        let env = p.env_overrides();
        assert!(env.iter().any(|(k, v)| k == "DS4_STEP37_BATCH" && v == "1"));
        assert!(p.issues.iter().any(|i| i.code == "prompt_bound"));
    }

    #[test]
    fn qwen_max_seqs_publishes_batch_env() {
        let p = plan(
            ServingRequest::default(),
            ModelFamily::Qwen4Exp,
            Variant::Qwen38FlashNext,
        );
        assert!(p
            .env_overrides()
            .iter()
            .any(|(key, value)| key == "DS4_QWEN_BATCH" && value == "1"));

        let mut req = ServingRequest::default();
        req.max_seqs = MaxSeqs::Fixed(1);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p
            .env_overrides()
            .iter()
            .any(|(key, value)| key == "DS4_QWEN_BATCH" && value == "1"));
    }

    #[test]
    fn mimo_media_banks_partial_disk_plan() {
        let req = ServingRequest {
            ctx: 524288,
            max_seqs: MaxSeqs::Fixed(2),
            prefix_reuse: PrefixReuse::Partial,
            kv_disk_dir: Some("/tmp/mimo-kv".into()),
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let facts = EngineFacts {
            vision_loaded: true,
            banks_fitted: Some(2),
            cont_lane: Some(true),
            partial_reuse: Some(true),
            disk_ready: Some(true),
            ..EngineFacts::default()
        };
        let caps = serving_caps(ModelFamily::Mimo2, Variant::Mimo26Flash);
        let plan = resolve_plan(&req, Some(caps), &facts);

        assert!(!plan.has_errors(), "{:?}", plan.issues);
        assert_eq!(plan.effective.max_seqs, 2);
        assert_eq!(plan.effective.prefix_reuse, ReuseKind::Partial);
        assert!(plan.effective.disk);
        assert!(plan.wants_bank_lane());
    }

    #[test]
    fn dots3_banks_are_qualified() {
        let req = ServingRequest {
            max_seqs: MaxSeqs::Fixed(2),
            prefix_reuse: PrefixReuse::Partial,
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Dots3Note, Variant::Dots3NotePrev);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.max_seqs, 2);
        assert_eq!(p.qualified.banks, Support::Qualified);
        assert_eq!(p.qualified.prefix_reuse, Support::Qualified);
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
        assert!(p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_DOTS3_BATCH" && v == "1"));
    }

    #[test]
    fn dots3_mtp_is_serial_opt_in() {
        let req = ServingRequest {
            mtp_mode: MtpMode::On,
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Dots3Note, Variant::Dots3NotePrev);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.mtp_mode, MtpMode::On);
        assert_eq!(p.qualified.mtp, Support::Present);
        assert!(p.issues.iter().any(|i| i.code == "mtp_unverified"));
        assert!(p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_DOTS3_MTP" && v == "1"));

        let p = plan(
            ServingRequest::default(),
            ModelFamily::Dots3Note,
            Variant::Dots3NotePrev,
        );
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
        assert!(p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_DOTS3_MTP" && v == "0"));
    }

    #[test]
    fn dots3_mtp_routes_serial() {
        for max_seqs in [MaxSeqs::Auto, MaxSeqs::Fixed(1)] {
            let req = ServingRequest {
                max_seqs,
                mtp_mode: MtpMode::On,
                ..ServingRequest::default()
            };
            let p = plan(req, ModelFamily::Dots3Note, Variant::Dots3NotePrev);
            assert!(!p.has_errors(), "{:?}", p.issues);
            assert_eq!(p.effective.mtp_mode, MtpMode::On);
            assert_eq!(p.effective.max_seqs, 1);
            assert!(p.uses_serial_mtp());
            assert!(!p.wants_bank_lane(), "{max_seqs:?}");
            let env = p.env_overrides();
            assert!(env.iter().any(|(k, v)| k == "DS4_DOTS3_BATCH" && v == "0"));
            assert!(
                env.iter()
                    .any(|(k, v)| k == "DS4_SERVER_CONTINUOUS" && v == "0"),
                "serial MTP must disable inherited continuous routing: {max_seqs:?}"
            );
        }
    }

    #[test]
    fn bank_mtp_keeps_routing() {
        for (family, variant, width, sidecar) in [
            (ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext, 1, None),
            (ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext, 2, None),
            (
                ModelFamily::Step37,
                Variant::Step37Flash,
                2,
                Some("step-mtp.gguf"),
            ),
        ] {
            let req = ServingRequest {
                max_seqs: MaxSeqs::Fixed(width),
                mtp_mode: MtpMode::On,
                mtp_path: sidecar.map(str::to_owned),
                ..ServingRequest::default()
            };
            let p = plan(req, family, variant);
            assert!(!p.has_errors(), "{:?}", p.issues);
            assert_eq!(p.effective.mtp_mode, MtpMode::On);
            assert!(!p.uses_serial_mtp());
            assert!(p.wants_bank_lane());
            assert!(p
                .env_overrides()
                .iter()
                .any(|(k, v)| k == "DS4_SERVER_CONTINUOUS" && v == "1"));
        }
    }

    #[test]
    fn hy4_plan_checks_the_five_draft_slots() {
        for depth in [5, 6] {
            let req = ServingRequest {
                mtp_mode: MtpMode::On,
                mtp_path: Some("dfly2-q8_0.gguf".into()),
                mtp_draft: Some(depth),
                ..ServingRequest::default()
            };
            let p = plan(req, ModelFamily::Hy4, Variant::Hy4FlashMxq);
            assert_eq!(p.issues.iter().any(|i| i.code == "mtp_draft"), depth > 5);
        }
    }

    #[test]
    fn dots3_mtp_refuses_bank_lane() {
        let req = ServingRequest {
            max_seqs: MaxSeqs::Fixed(2),
            mtp_mode: MtpMode::On,
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Dots3Note, Variant::Dots3NotePrev);
        assert!(p.issues.iter().any(|i| i.code == "mtp_lane"));
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
        assert!(p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_DOTS3_MTP" && v == "0"));
    }

    #[test]
    fn dots3_mtp_refuses_long_draft() {
        let req = ServingRequest {
            mtp_mode: MtpMode::On,
            mtp_draft: Some(4),
            ..ServingRequest::default()
        };
        let p = plan(req, ModelFamily::Dots3Note, Variant::Dots3NotePrev);
        assert!(p.issues.iter().any(|i| i.code == "mtp_draft"));
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
    }

    #[test]
    fn dots3_partial_needs_bank_lane() {
        let mut req = ServingRequest::default();
        req.prefix_reuse = PrefixReuse::Partial;
        let p = plan(req, ModelFamily::Dots3Note, Variant::Dots3NotePrev);
        assert!(p.issues.iter().any(|i| i.code == "partial_lane"));
        let p = plan(
            ServingRequest::default(),
            ModelFamily::Dots3Note,
            Variant::Dots3NotePrev,
        );
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.max_seqs, 1);
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);
    }

    #[test]
    fn inkling_disk_is_qualified() {
        let mut req = ServingRequest::default();
        req.ctx = 1024;
        req.kv_disk_dir = Some("/tmp/kv".into());
        let p = plan(req, ModelFamily::Inkling, Variant::InklingSmall);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert!(p.effective.disk);
        assert_eq!(p.qualified.disk, Support::Qualified);
        assert!(!p.issues.iter().any(|i| i.code == "disk_unverified"));
    }

    #[test]
    fn mem_floor_is_one_value() {
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 12;
        let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
        assert_eq!(p.requested.mem_floor_gb, 12);
        assert_eq!(p.effective.mem_floor_gb, 12);
        // The floor reaches native as an open option, not through the env.
        assert!(p
            .env_overrides()
            .iter()
            .all(|(k, _)| k != "DS4_MEM_FLOOR_GB"));
    }

    #[test]
    fn parse_space_alias_and_max_seqs() {
        assert_eq!(parse_disk_space("32G").unwrap(), 32 * 1024);
        assert_eq!(parse_disk_space("32768").unwrap(), 32768);
        assert_eq!(parse_disk_space("8TiB").unwrap(), 8 * 1024 * 1024);
        // The alias must refuse what `--kv-disk-space-mb` refuses; the store
        // turns MiB into bytes.
        assert!(parse_disk_space("4096TiB").is_err());
        assert!(parse_disk_space("0").is_err());
        assert_eq!(MaxSeqs::parse("auto").unwrap(), MaxSeqs::Auto);
        assert_eq!(MaxSeqs::parse("2").unwrap(), MaxSeqs::Fixed(2));
        assert!(PrefixReuse::parse("maybe").is_err());
    }

    #[test]
    fn requested_effective_qualified_are_distinct() {
        let mut req = ServingRequest::default();
        req.prefix_reuse = PrefixReuse::Auto;
        req.mtp_mode = MtpMode::On;
        req.mtp_path = Some("mtp.gguf".into());
        req.ctx = 65536;
        req.max_seqs = MaxSeqs::Fixed(2);
        let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
        assert_eq!(p.requested.prefix_reuse, PrefixReuse::Auto);
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Partial);
        assert_eq!(p.qualified.prompt, Some(6300));
        assert_ne!(p.effective.ctx as u32, p.qualified.prompt.unwrap());
        assert!(p.effective.mtp_weights);
        let text = p.to_json().to_string();
        assert!(text.contains("\"requested\""));
        assert!(text.contains("\"effective\""));
        assert!(text.contains("\"qualified\""));
    }

    #[test]
    fn glm_exact_reuse_present() {
        let mut req = ServingRequest::default();
        req.prefix_reuse = PrefixReuse::Exact;
        let p = plan(req, ModelFamily::Glm53, Variant::Glm53Flash);
        assert!(!p.has_errors(), "{:?}", p.issues);
        assert_eq!(p.effective.prefix_reuse, ReuseKind::Exact);
    }

    #[test]
    fn deepseek_mtp_on_without_path_errors() {
        let mut req = ServingRequest::default();
        req.mtp_mode = MtpMode::On;
        let p = plan(req, ModelFamily::DeepSeek4, Variant::Flash);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "mtp_sidecar"));
        assert!(!p.effective.mtp_weights);
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
    }

    #[test]
    fn max_seqs_zero_is_invalid() {
        assert!(MaxSeqs::parse("0").is_err());
        assert!(MaxSeqs::parse("65").is_err());
        assert_eq!(MaxSeqs::parse("1").unwrap(), MaxSeqs::Fixed(1));
        assert_eq!(MaxSeqs::parse_coalesce("0").unwrap(), MaxSeqs::Off);
    }

    #[test]
    fn coalesce_zero_keeps_serial() {
        let mut req = ServingRequest::default();
        req.max_seqs = MaxSeqs::Off;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(!p.has_errors());
        assert_eq!(p.effective.max_seqs, 1);
        assert!(!p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_QWEN_BATCH" && v == "1"));
        // Re-reading the published alias must not resurrect the lane.
        let published = p
            .env_overrides()
            .into_iter()
            .find(|(k, _)| k == "DS4_SERVER_COALESCE_MAX")
            .map(|(_, v)| v)
            .unwrap();
        assert_eq!(MaxSeqs::parse_coalesce(&published).unwrap(), MaxSeqs::Off);
    }

    #[test]
    fn serial_alias_rejects_forced_bank_mtp() {
        let mut req = ServingRequest::default();
        req.max_seqs = MaxSeqs::Off;
        req.mtp_mode = MtpMode::On;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "mtp_lane"));
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
        assert!(!p.effective.mtp_weights);
    }

    #[test]
    fn serial_alias_keeps_step_mtp() {
        let mut req = ServingRequest::default();
        req.max_seqs = MaxSeqs::Off;
        req.mtp_mode = MtpMode::On;
        req.mtp_path = Some("step-mtp.gguf".into());
        let p = plan(req, ModelFamily::Step37, Variant::Step37Flash);
        assert!(!p.has_errors());
        assert_eq!(p.effective.mtp_mode, MtpMode::On);
    }

    #[test]
    fn a_refused_lane_disables_bank_mtp() {
        let facts = EngineFacts {
            cont_lane: Some(false),
            banks_fitted: Some(1),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &ServingRequest::default(),
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert!(!p.has_errors());
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
        assert!(p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_MTP_SPEC_DISABLE" && v == "1"));
    }

    #[test]
    fn missing_mtp_path_is_an_error() {
        // The host opens the named artifact whatever the mode asks for.
        for mode in [MtpMode::On, MtpMode::Auto, MtpMode::Off] {
            let mut req = ServingRequest::default();
            req.mtp_mode = mode;
            req.mtp_path = Some("missing.gguf".into());
            let facts = EngineFacts {
                mtp_path_ok: Some(false),
                ..EngineFacts::default()
            };
            let p = resolve_plan(
                &req,
                Some(caps(ModelFamily::DeepSeek4, Variant::Flash)),
                &facts,
            );
            assert!(p.has_errors(), "{}", mode.as_str());
            assert!(p.issues.iter().any(|i| i.code == "mtp_sidecar"));
            assert!(!p.effective.mtp_weights);
        }
    }

    #[test]
    fn a_broken_mtp_path_outranks_the_backend_note() {
        let mut req = ServingRequest::default();
        req.backend = crate::Backend::Cpu;
        req.mtp_mode = MtpMode::Auto;
        req.mtp_path = Some("missing.gguf".into());
        let facts = EngineFacts {
            mtp_path_ok: Some(false),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Step37, Variant::Step37Flash)),
            &facts,
        );
        assert!(p.issues.iter().any(|i| i.code == "mtp_sidecar"));
    }

    #[test]
    fn an_explicit_width_wants_the_lane() {
        for width in [1, 2] {
            let mut req = ServingRequest::default();
            req.max_seqs = MaxSeqs::Fixed(width);
            let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
            assert!(p.wants_bank_lane(), "width {width}");
            assert!(p
                .env_overrides()
                .iter()
                .any(|(k, v)| k == "DS4_SERVER_CONTINUOUS" && v == "1"));
        }
        let mut req = ServingRequest::default();
        req.max_seqs = MaxSeqs::Off;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(!p.wants_bank_lane());
        // Auto on a serial family expresses no preference.
        let p = plan(
            ServingRequest::default(),
            ModelFamily::Step37,
            Variant::Step37Flash,
        );
        assert!(!p.wants_bank_lane());
        let mut req = ServingRequest::default();
        req.backend = crate::Backend::Cpu;
        req.max_seqs = MaxSeqs::Fixed(1);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(!p.wants_bank_lane());
    }

    #[test]
    fn cpu_backend_rejects_forced_cuda_banks() {
        let mut req = ServingRequest::default();
        req.backend = crate::Backend::Cpu;
        req.max_seqs = MaxSeqs::Fixed(2);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "banks_cuda"));
        assert_eq!(p.effective.max_seqs, 1);
    }

    #[test]
    fn cpu_backend_auto_stays_serial() {
        // DeepSeek is the one family the native CPU session accepts.
        let mut req = ServingRequest::default();
        req.backend = crate::Backend::Cpu;
        let p = plan(req, ModelFamily::DeepSeek4, Variant::Flash);
        assert!(!p.has_errors());
        assert_eq!(p.effective.max_seqs, 1);
        assert_eq!(p.effective.mtp_mode, MtpMode::Off);
        assert!(!p
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_SERVER_CONTINUOUS" && v == "1"));
    }

    #[test]
    fn metal_mtp_on_errors() {
        let mut req = ServingRequest::default();
        req.backend = crate::Backend::Metal;
        req.mtp_mode = MtpMode::On;
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "mtp_cuda"));
        assert!(!p.effective.mtp_weights);
    }

    #[test]
    fn disk_open_failed_is_an_error() {
        let mut req = ServingRequest::default();
        req.kv_disk_dir = Some("/tmp/kv".into());
        let facts = EngineFacts {
            disk_ready: Some(false),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "disk_open"));
        assert!(!p.effective.disk);
    }

    #[test]
    fn a_chunk_outside_the_set_is_not_yield() {
        let mut req = ServingRequest::default();
        req.sched_chunk = Some(3000);
        req.sched_chunk_live = Some(700);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert_eq!(p.effective.sched_chunk, 2048);
        assert_eq!(p.effective.sched_chunk_live, 512);
        assert!(VERIFIED_PREFILL_CHUNKS.contains(&p.effective.sched_chunk));
        assert!(VERIFIED_PREFILL_CHUNKS.contains(&p.effective.sched_chunk_live));
        assert_ne!(p.effective.sched_chunk, 3000);
        assert!(!p.has_errors());
    }

    #[test]
    fn published_chunk_never_exceeds_native() {
        let mut req = ServingRequest::default();
        req.sched_chunk = Some(8192);
        req.sched_chunk_live = Some(8192);
        req.native_chunk = Some(1024);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert_eq!(p.effective.native_chunk, Some(1024));
        assert_eq!(p.effective.sched_chunk, 1024);
        assert_eq!(p.effective.sched_chunk_live, 1024);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "chunk_past_native"));
        assert!(!p.may_listen());
        let env = p.env_overrides();
        assert!(env
            .iter()
            .any(|(k, v)| k == "DS4_CONT_PREFILL_CHUNK" && v == "1024"));
        assert!(env
            .iter()
            .any(|(k, v)| k == "DS4_CONT_PREFILL_CHUNK_LIVE" && v == "1024"));
        assert!(p.effective.sched_chunk <= 1024);
        assert!(p.effective.sched_chunk_live <= 1024);
    }

    #[test]
    fn explicit_live_past_native_errors() {
        // Boot yield sits at native; only the live flag is the oversize yield.
        let mut req = ServingRequest::default();
        req.sched_chunk = Some(1024);
        req.sched_chunk_live = Some(8192);
        req.native_chunk = Some(1024);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "chunk_past_native"));
        assert!(!p.may_listen());
        assert!(p.effective.sched_chunk_live <= 1024);
        let env = p.env_overrides();
        assert!(env.iter().any(|(k, v)| {
            k == "DS4_CONT_PREFILL_CHUNK_LIVE" && v.parse::<u32>().unwrap() <= 1024
        }));
        assert!(!env.iter().any(|(k, v)| {
            k == "DS4_CONT_PREFILL_CHUNK_LIVE" && v.parse::<u32>().unwrap() > 1024
        }));
    }

    #[test]
    fn short_native_tail_is_valid() {
        for cap in [64, 128, 255] {
            let req = ServingRequest {
                ctx: cap as i32,
                native_chunk: Some(cap),
                ..ServingRequest::default()
            };
            let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
            assert!(p.may_listen(), "{:?}", p.issues);
            assert_eq!(p.effective.sched_chunk, cap);
            assert_eq!(p.effective.sched_chunk_live, cap);
        }
    }

    #[test]
    fn a_chunk_below_the_set_is_an_error() {
        let mut req = ServingRequest::default();
        req.sched_chunk = Some(128);
        req.native_chunk = Some(1024);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "chunk_unverified"));
        assert!(!p.may_listen());
        assert_ne!(p.effective.sched_chunk, 128);
        assert_eq!(p.effective.sched_chunk, VERIFIED_PREFILL_CHUNKS[0]);
        let env = p.env_overrides();
        assert!(!env
            .iter()
            .any(|(k, v)| k == "DS4_CONT_PREFILL_CHUNK" && v == "128"));
        assert!(env.iter().any(|(k, v)| {
            k == "DS4_CONT_PREFILL_CHUNK"
                && v.parse::<u32>().ok() == Some(VERIFIED_PREFILL_CHUNKS[0])
        }));
    }

    #[test]
    fn a_live_chunk_below_the_set_is_an_error() {
        let mut req = ServingRequest::default();
        req.sched_chunk = Some(1024);
        req.sched_chunk_live = Some(128);
        req.native_chunk = Some(1024);
        let p = plan(req, ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "chunk_unverified"));
        assert!(!p.may_listen());
        assert_ne!(p.effective.sched_chunk_live, 128);
        assert_eq!(p.effective.sched_chunk_live, VERIFIED_PREFILL_CHUNKS[0]);
        let env = p.env_overrides();
        assert!(!env
            .iter()
            .any(|(k, v)| k == "DS4_CONT_PREFILL_CHUNK_LIVE" && v == "128"));
        assert!(env.iter().any(|(k, v)| {
            k == "DS4_CONT_PREFILL_CHUNK_LIVE"
                && v.parse::<u32>().ok() == Some(VERIFIED_PREFILL_CHUNKS[0])
        }));
    }

    #[test]
    fn auto_quote_covers_each_budget() {
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 4;
        let facts = EngineFacts {
            host_available_bytes: Some(100 * GIB),
            shared_weights_bytes: Some(10 * GIB),
            per_bank_bytes: Some(8 * GIB),
            mtp_state_bytes: Some(2 * GIB),
            scratch_bytes: Some(1 * GIB),
            checkpoint_pool_bytes: Some(1 * GIB),
            ple_bytes: Some(1 * GIB),
            media_reserve_bytes: Some(4 * GIB),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        let q = p.quote.expect("quote");
        assert_eq!(q.shared_weights, 10 * GIB);
        assert_eq!(q.per_bank, 8 * GIB);
        assert_eq!(q.mtp_state, 2 * GIB);
        assert_eq!(q.scratch, 1 * GIB);
        assert_eq!(q.checkpoint_pool, 1 * GIB);
        assert_eq!(q.ple, 1 * GIB);
        assert_eq!(q.media_reserve, 4 * GIB);
        assert_eq!(q.floor, 4 * GIB);
        assert_eq!(q.available, 100 * GIB);
        assert_eq!(p.effective.max_seqs, 2);
        assert_eq!(q.banks, 2);
        assert_eq!(q.total, q.cost(2));
        assert!(q.total <= q.available);
        let json = p.to_json();
        assert_eq!(json["quote"]["shared_weights"], 10 * GIB);
        assert_eq!(json["quote"]["per_bank"], 8 * GIB);
        assert_eq!(json["quote"]["mtp_state"], 2 * GIB);
        assert_eq!(json["quote"]["scratch"], 1 * GIB);
        assert_eq!(json["quote"]["checkpoint_pool"], 1 * GIB);
        assert_eq!(json["quote"]["ple"], 1 * GIB);
        assert_eq!(json["quote"]["media_reserve"], 4 * GIB);
        assert_eq!(json["quote"]["floor"], 4 * GIB);
        assert!(!p.has_errors());
    }

    #[test]
    fn media_serial_auto_is_not_two_text_banks() {
        let mut caps = caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        caps.media_serial = true;
        let p = resolve_plan(
            &ServingRequest::default(),
            Some(caps),
            &EngineFacts::default(),
        );
        assert_eq!(p.effective.max_seqs, 1);
        assert!(!p.has_errors());
    }

    #[test]
    fn auto_quote_keeps_the_media_reserve() {
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 0;
        let facts = EngineFacts {
            host_available_bytes: Some(40 * GIB),
            shared_weights_bytes: Some(10 * GIB),
            per_bank_bytes: Some(10 * GIB),
            media_reserve_bytes: Some(20 * GIB),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert_eq!(p.effective.max_seqs, 1);
        let q = p.quote.expect("quote");
        assert_eq!(q.media_reserve, 20 * GIB);
        assert_eq!(q.banks, 1);
        assert!(!p.has_errors());
    }

    #[test]
    fn auto_quote_that_cannot_host_is_an_error() {
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 4;
        let facts = EngineFacts {
            host_available_bytes: Some(10 * GIB),
            shared_weights_bytes: Some(8 * GIB),
            per_bank_bytes: Some(8 * GIB),
            ..EngineFacts::default()
        };
        let p = resolve_plan(
            &req,
            Some(caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext)),
            &facts,
        );
        assert!(p.has_errors());
        assert!(p.issues.iter().any(|i| i.code == "quote_overflow"));
        assert!(!p.may_listen());
        assert_eq!(p.effective.max_seqs, 1);
    }
}
