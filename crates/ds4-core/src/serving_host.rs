//! Host adapter that fills serving-plan quote facts without opening an engine.
//!
//! Weights are the mapped GGUF span. Per-bank / scratch / checkpoint / PLE /
//! media are shape quotes. Available memory is the live host observation.

use std::path::{Path, PathBuf};

use crate::gguf::GgufFile;
use crate::ling3vl;
use crate::serving::{
    BankLane, EngineFacts, LaneMode, MaxSeqs, MtpKind, MtpMode, PrefixReuse, ReuseKind,
    ServingCaps, ServingRequest, Support, DEFAULT_MAX_SEQS, DEFAULT_SCHED_CHUNK,
};
use crate::shape::{ModelFamily, Shape, Variant};
use crate::tensors::{model_split_sibling_path, TensorInventory};
use crate::Backend;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
const MIMO_CHECKPOINT_SLOTS: u64 = 8;
/// INTELLECT-4's Q8_0 weights in the attention and the shared expert, whose
/// blocks the engine replaces by a byte a weight.
const INTELLECT4_RECODED: u64 = 43 * 4096 * (1024 + 512 + 3 * 8192 + 3 * 2048);
/// Its F16 compressors, for K/V and index in 21 sparse layers and for K/V in
/// 20 dense ones, and the sparse layers' index query: a byte a weight as well.
const INTELLECT4_HALVED: u64 = 4096 * 2 * (21 * (1024 + 256) + 20 * 512) + 21 * 1024 * 8192;
/// Those in the head, which only gets an aligned copy.
const INTELLECT4_COPIED: u64 = 4096 * 129_280;
/// Weights and bytes of a Q8_0 block.
const Q8_0_WEIGHTS: u64 = 32;
const Q8_0_BYTES: u64 = 34;
// The tensors a sliced model map retains, mirroring native
// `model_map_span_vec_include_layer` / `_include_output`. Every other group
// the artifact carries — vision, MTP, drafter — stays off a sliced map.
const LAYER_TENSOR_PREFIX: &str = "blk.";
const EMBED_TENSOR: &str = "token_embd.weight";
const OUTPUT_TENSORS: [&str; 8] = [
    "output.weight",
    "output_norm.weight",
    "output_hc_base.weight",
    "output_hc_fn.weight",
    "output_hc_scale.weight",
    "hc_input.norm.weight",
    "hc_input.mix_down.weight",
    "hc_input.mix_up.weight",
];
const DEFAULT_PLE_CACHE_MB: u64 = 2048;
const CPU_MAX_THREADS: u64 = 32;
const CPU_FFN_BATCH_MAX: u64 = 4095;
const PLE_CACHE_MB_ENV: &str = "DS4_QWEN_PLE_CACHE_MB";
const PLE_CACHE_MB_512: u64 = 512;
const PLE_CACHE_MB_1024: u64 = 1024;
const QWEN_PREFILL_CHUNK_ENV: &str = "DS4_QWEN_PREFILL_CHUNK";
// Agnes-3.1-Pro on the Qwen graph: E4M3 K/V bytes with one exponent per row,
// head and side (F32 when the switch is 0), block scores held for one slice
// of the chunk, and S8 expert rows with a byte of scale for 16 channels.
const AGNES_FP8_KV_ENV: &str = "DS4_AGNES_FP8_KV";
const AGNES_KV_EXPONENTS: u64 = 4;
const AGNES_BLOCK_SCORE_BYTES: u64 = 128 << 20;
const AGNES_ROW_SCALE_CHANNELS: u64 = 16;
const AGNES_GRAPH_ENV: &str = "DS4_AGNES_GRAPH";
const AGNES_VISION_ENV: &str = "DS4_AGNES_VISION";
// An S8 input stage of the dense products: 64 columns of 256 tokens and 128 scales.
const AGNES_CODE_COLUMNS: u64 = 64;
const AGNES_CODE_TOKENS: u64 = 256;
const AGNES_CODE_STAGE: u64 = AGNES_CODE_COLUMNS * AGNES_CODE_TOKENS + 128 * SIZEOF_F32;
// Its own graph (ds4_agnes.h): streams laid out by 512 rows, the n-gram block's
// slice, and the tensors that share a buffer, a row of them and their padding.
const AGNES_STREAM_ROWS: u64 = 512;
const AGNES_NGRAM_ROWS: u64 = 256;
const AGNES_ROOM_ROW: u64 = 37_008;
const AGNES_ROOM_PAD: u64 = 7 * 256;
const STEP_PREFILL_CHUNK_ENV: &str = "DS4_STEP37_PREFILL_CHUNK";
const INKLING_PREFILL_CHUNK_ENV: &str = "DS4_INKLING_PREFILL_CHUNK";
const LING_PREFILL_CHUNK_ENV: &str = "DS4_LING3VL_PREFILL_CHUNK";
const QWEN_NATIVE_DEFAULT: u32 = 256;
// Agnes's own graph (AGNES_PREFILL_ROWS, ds4.c).
const AGNES_NATIVE_DEFAULT: u32 = 8192;
const QWEN_NATIVE_MAX: u32 = 16384;
// Bonsai's native chunk knob: DS4_QWEN35_PREFILL_CHUNK, 512 by default and
// capped at 1024 by the native prefill arena.
const QWEN35_PREFILL_CHUNK_ENV: &str = "DS4_QWEN35_PREFILL_CHUNK";
const QWEN35_NATIVE_DEFAULT: u32 = 512;
const QWEN35_NATIVE_MAX: u32 = 1024;
const QWEN_IMAGE_MAX_PIXELS: u64 = 16_777_216;
const QWEN_IMAGE_MAX_COUNT: u64 = 4;
const QWEN_IMAGE_FACTOR: u64 = 32;
const QWEN_IMAGE_MAX_AXIS: u64 = 65536;
const QWEN_VISION_PATCH: u64 = 3 * 2 * 16 * 16;
const QWEN_VISION_HIDDEN: u64 = 1152;
const QWEN_VISION_FF: u64 = 4304;
const LING_NATIVE_DEFAULT: u32 = 2048;
const LING_NATIVE_MAX: u32 = 4096;
const STEP_NATIVE_DEFAULT: u32 = 4096;
const STEP_NATIVE_MAX: u32 = 4096;
const INKLING_NATIVE_DEFAULT: u32 = 2048;
const INKLING_NATIVE_MAX: u32 = 8192;
const INKLING_REL_DIM: u64 = 16;
const INKLING_GLOBAL_ROWS: u64 = 1024;
const INKLING_DRAFT_GLOBALS: u64 = 2;
const INKLING_MEDIA_ROWS: u64 = 8192;
const INKLING_MEDIA_INPUTS: u64 = 4;
const INKLING_IMAGE_VALUES: u64 = 2 * 40 * 40 * 3;
const INKLING_DECODE_LIMIT: u64 = 128 * MIB;
const STEP_VISION_EDGE: u64 = 728;
const STEP_VISION_PATCH: u64 = 14;
const STEP_VISION_DIM: u64 = 1536;
const STEP_VISION_FFN: u64 = 8960;
const STEP_MEDIA_ROWS: u64 = 8192;
const STEP_RGB_LIMIT: u64 = 128 * MIB;
const STEP_SOURCE_EDGE: u64 = 3024;
const STEP_PIXELS_PER_TOKEN: u64 = 56 * 56 * 3;
const GLM_NATIVE_DEFAULT: u32 = 2048;
const GLM_NATIVE_MAX: u32 = 2048;
// GLM53_VQ_PREFILL_MAX: VQ rereads every routed expert once per chunk.
const GLMVQ_NATIVE_DEFAULT: u32 = 4096;
const GLMVQ_NATIVE_MAX: u32 = 4096;
// Rows halve to fit the native context beside the image reserve; below
// 1,024 the routed experts' weight stream dominates a chunk.
const GLMVQ_NATIVE_MIN: u32 = 1024;
const LING31_PREFILL_CHUNK_ENV: &str = "DS4_LING31_PREFILL_CHUNK";
const LING31_LATENT_ENV: &str = "DS4_LING31_LATENT";
const LING31_FLASH_ENV: &str = "DS4_LING31_FLASH";
const GLMVQ_KDA_MMA_ENV: &str = "DS4_GLMVQ_KDA_MMA";
// FP8 latent caches round their per-row exponents up to 32 rows.
const LING31_EXP_ALIGN: u64 = 32;
// With FP8 latent rows one 262,144-token bank and a 2,048-row workspace
// fit beside either release (7.7 GiB with the floor against 8.0 left by v1).
// The chunk is part of the disk-KV identity, so it does not follow the
// context; live-memory halving covers MTP, extra banks and BF16 latents.
const LING31_NATIVE_DEFAULT: u32 = 4096;
const LING31_NATIVE_MAX: u32 = 4096;
// Halving floor when the quote does not fit: 512 rows keep 0.35 GiB of
// workspace, most of it fixed; 1,024 rows prefill 9% below 2,048.
const LING31_NATIVE_MIN: u32 = 512;
// ds4_ling31_bind.inc / ds4_ling31_gpu.cuh terms on the Ling-3.1 shape.
// l31_decode_plan: decode and verify items, mid and partial rows, the verify
// plan, then 69 MoE layers' 3 x 512 device routing tables.
const LING31_DECODE_BYTES: u64 = 1_188_864;
const LING31_MLA_EXPAND_MIN: u64 = 64;
const LING31_MTP_DRAFTS: u64 = 3;
const LING31_MTP_ROWS: u64 = LING31_MTP_DRAFTS + 1;
const LING31_ALIGN: u64 = 256;
// FP8 MMA activation scales cover 128 inputs; glmvq_mma_item is five words.
const LING31_SCALE_BLOCK: u64 = 128;
const LING31_MMA_ITEM_BYTES: u64 = 20;
// beam_w items: 128-token runs of one expert matrix, 32 bytes each.
const LING31_WS_TOKENS: u64 = 128;
const LING31_WS_ITEM_BYTES: u64 = 32;
// ds4_ling33.h: a CSA layer's index key per four rows, and the F32 operands
// (128 raw, 128 gate) of its 16 newest rows in the session state.
const LING33_POOL: u64 = 4;
const LING33_KEY_BYTES: u64 = 128 * SIZEOF_U16;
const LING33_RECENT_BYTES: u64 = 16 * 256 * SIZEOF_F32;
// C ling33_ring_rows and ling31_kv_bytes: resident rows per layer of a longer
// context, rows a file write takes, and the mapping granularity.
pub(crate) const LING33_RING_ENV: &str = "DS4_LING33_RING_ROWS";
const LING33_RING_ROWS_DEFAULT: u64 = 262_144;
/// The shortest ring a fit picks by itself.
const LING33_RING_ROWS_FITTED: u64 = 65_536;
const LING33_FILE_ROWS: u64 = 4096;
const LING33_VMM_PAGE: u64 = 2 * MIB;
// DSpark: tapped layers and drafter blocks (three each), tapped rows, context
// ring rows, verify rows, and the union expert pass's scratch (0.9 MiB).
const LING33_DRAFT_LAYERS: u64 = 3;
const LING33_TAP_ROWS: u64 = 2048;
const LING33_RING_ROWS: u64 = 2064;
const LING33_VERIFY_ROWS: u64 = 6;
const LING33_UNION_BYTES: u64 = MIB;
// Beam's 1M bank fits beside the 91.6 GiB trunk at 2,048-row chunks
// (BEAM_PREFILL_DEFAULT, ds4_beam_bind.inc); 4,096 rows need ~1.4 GiB more.
const BEAM_PREFILL_CHUNK_ENV: &str = "DS4_BEAM_PREFILL_CHUNK";
const BEAM_NATIVE_DEFAULT: u32 = 2048;
const BEAM_NATIVE_MAX: u32 = 4096;
// C beam_decode_plan: decode/verify items, mid and partial rows, the verify
// plan and 49 layers' 3 x 256 expert tables (256-byte aligned regions).
const BEAM_DECODE_BYTES: u64 = 1_183_744;
// sizeof(glmvq_mma_item): three matrix indices, a start and a count.
const BEAM_MMA_ITEM_BYTES: u64 = 20;
// MiniMax's chunk (MINIMAX_PREFILL_DEFAULT, ds4_minimax_bind.inc).
const MINIMAX_PREFILL_CHUNK_ENV: &str = "DS4_MINIMAX_PREFILL_CHUNK";
const MINIMAX_NATIVE_DEFAULT: u32 = 4096;
const MINIMAX_NATIVE_MAX: u32 = 4096;
const INKLING2_PREFILL_CHUNK_ENV: &str = "DS4_INKLING2_PREFILL_CHUNK";
// C INKLING2_PREFILL_DEFAULT (ds4_inkling2_bind.inc): every chunk streams
// each routed expert once, so rows halve only to INKLING2_NATIVE_MIN.
const INKLING2_NATIVE_DEFAULT: u32 = 4096;
const INKLING2_NATIVE_MAX: u32 = 4096;
const INKLING2_NATIVE_MIN: u32 = 2048;
// C ERNIE_PREFILL / ERNIE_MAX_ROWS (ds4_ernie55.h).
const ERNIE55_PREFILL_CHUNK_ENV: &str = "DS4_ERNIE55_PREFILL_CHUNK";
const GLM54_CHUNK_ENV: &str = "DS4_GLM54_PREFILL_CHUNK";
const GLM54_DEFAULT_CHUNK: u32 = 16_384;
const GLM54_NATIVE_MAX: u32 = 32_768;
// Row and scratch sizes in ds4_glm54.h and ds4_glm54_gpu.cuh.
const GLM54_LATENT_ROW: u64 = 656;
const GLM54_KEY_ROW: u64 = 132;
const GLM54_INDEXERS: u64 = 21;
const GLM54_MARK_ROWS: u64 = 4096;
const GLM54_MARK: u64 = 28 * 128 * GLM54_LATENT_ROW;
const GLM54_RING: u64 = 28 * 8192 * GLM54_LATENT_ROW;
const GLM54_WORK_FIXED: u64 = 998_997_248;
const GLM54_WORK_ROW: u64 = 100_420;
const GLM54_WORK_ATT_ROW: u64 = 477_824;
const GLM54_ATT_ROWS: u64 = 2048;
// The expert pool's floor. It fills whatever else the plan leaves.
const GLM54_POOL_MIN: u64 = 16 << 30;
const XING41_CHUNK_ENV: &str = "DS4_XING41_PREFILL_CHUNK";
const XING41_DEFAULT_CHUNK: u32 = 4096;
const XING41_NATIVE_MAX: u32 = 8192;
const NEMOCHONK_CHUNK_ENV: &str = "DS4_NEMOCHONK_PREFILL_CHUNK";
const NEMOCHONK_DEFAULT_CHUNK: u32 = 4096;
const NEMOCHONK_NATIVE_MAX: u32 = 4096;
// Cache and scratch layout in ds4_nemochonk.h.
const NEMOCHONK_DSA_LAYERS: u64 = 12;
const NEMOCHONK_INDEX_ROW: u64 = 132;
const NEMOCHONK_KV_ROW: u64 = 528;
// C nemo_hot_rows: newest K/V rows a sparse layer keeps in memory.
const NEMOCHONK_KV_RESIDENT_ENV: &str = "DS4_NEMOCHONK_KV_RESIDENT_ROWS";
const NEMOCHONK_KV_RESIDENT_ROWS: u32 = 524_288;
const NEMOCHONK_GDP_LAYERS: u64 = 40;
const NEMOCHONK_GDP_STATE: u64 = (40 * 64 * 128 + 3 * 28_160) * SIZEOF_F32;
const NEMOCHONK_WORK_ROW: u64 = 526_128;
const NEMOCHONK_TOPK: u64 = 2048;
const ERNIE55_NATIVE_DEFAULT: u32 = 2048;
const ERNIE55_NATIVE_MAX: u32 = 2048;
// C inkling2_resident_ctx: the largest context whose full-layer K/V stays
// resident.
const INKLING2_RESIDENT_CTX_ENV: &str = "DS4_INKLING2_KV_RESIDENT_CTX";
const INKLING2_RESIDENT_CTX: u32 = 262_144;
// C ink2_decode_plan: decode/verify items, mid and partial rows, the verify
// plan and 48 layers' 3 x 384 expert tables (256-byte aligned regions).
const INKLING2_DECODE_BYTES: u64 = 1_152_000;
// C mm_decode_plan: decode items, mid and partial rows, then 57 layers'
// 3 x 128 expert tables (256-byte aligned regions).
const MINIMAX_DECODE_BYTES: u64 = 211_456;
// C MINIMAX_SCORE_BUDGET: indexer block scores per pass.
const MINIMAX_SCORE_BUDGET: u64 = 64 * MIB;
// C minimax_resident_ctx: the largest context whose K/V pages stay resident.
const MINIMAX_RESIDENT_CTX_ENV: &str = "DS4_MINIMAX_KV_RESIDENT_CTX";
const MINIMAX_RESIDENT_CTX: u32 = 131_072;
// A.X-K2's 262K bank fits beside the 98 GiB trunk at 2,048-row chunks
// (AXK2_PREFILL_DEFAULT, ds4_axk2_bind.inc).
const AXK2_PREFILL_CHUNK_ENV: &str = "DS4_AXK2_PREFILL_CHUNK";
const AXK2_NATIVE_DEFAULT: u32 = 2048;
const AXK2_NATIVE_MAX: u32 = 4096;
// Halving floor when the quote does not fit (Ling-3.1's rule): the 262K
// plan keeps ~0.2-0.6 GiB beside the 2,048-row workspace, 1,024 rows free
// ~0.9 GiB more. Snapshots are position-indexed, so the chunk is not part
// of their identity.
const AXK2_NATIVE_MIN: u32 = 512;
// C ax_decode_plan: decode items, mid and partial rows, then 60 layers'
// 3 x 256 expert tables (256-byte aligned regions).
const AXK2_DECODE_BYTES: u64 = 448_256;
// C l31_fa_scratch_bytes: 48 splits x 64 heads x (512 + 2) F32 partials.
const AXK2_FLASH_BYTES: u64 = 48 * 64 * 514 * SIZEOF_F32;
// C AXK2_SCORE_BUDGET: indexer scores of one row slice.
const AXK2_SCORE_BUDGET: u64 = 128 * MIB;
// K2-Horizon's chunk (K2H_PREFILL_DEFAULT, ds4_k2h_bind.inc) halves down to
// A.X-K2's floor when the quote does not fit; K/V rows are
// position-indexed, so the chunk is not part of a snapshot's identity.
const K2H_PREFILL_CHUNK_ENV: &str = "DS4_K2H_PREFILL_CHUNK";
const K2H_NATIVE_DEFAULT: u32 = 4096;
const K2H_NATIVE_MAX: u32 = 4096;
const K2H_NATIVE_MIN: u32 = 512;
// C K2H_ROW_BUFFERS (ds4_k2h_bind.inc) per chunk row: F32 columns (seven
// 6,144 wide, k and v, the router, eight routes and weights, 64 RoPE
// values) and the row's Q8_0 embedding.
const K2H_ROW_BYTES: u64 =
    SIZEOF_F32 * (7 * 6144 + 2 * 1024 + 192 + 2 * 8 + 64) + K2H_EMBED_ROW_BYTES;
const K2H_EMBED_ROW_BYTES: u64 = 6528;
// C k2h_decode_plan (ds4_k2h_gpu.cuh): expert decode/verify scratch and the
// 58 layers' device tables.
const K2H_DECODE_BYTES: u64 = 1_269_248;
// C ds4_gpu_k2h_attn_bytes: four split rows x 48 heads x 64 partials of 132.
const K2H_ATTN_BYTES: u64 = 4 * 48 * 64 * 132 * SIZEOF_F32;
// ds4_glmvq_gpu.cuh workspace terms on the GLM shape.
const GLMVQ_CUBLAS_WORKSPACE: u64 = 32 * MIB;
const GLMVQ_MMA_TOKENS: u64 = 32;
// (hidden + ffn) x (F32 + BF16) + glmvq_mma_item + index, per routed pair.
const GLMVQ_MMA_PAIR_BYTES: u64 = (4096 + 2048) * 6 + 20 + 4;
// gvq_decode_bytes: decode items, rows and tables, then verify items, plan,
// mid and partial rows (the native decode log prints the same total).
const GLMVQ_DECODE_BYTES: u64 = 985_344;
const GLMVQ_VERIFY_ROWS: u64 = 4;
const GLMVQ_FLASH_SPLITS: u64 = 48;
const GLMVQ_FLASH_ALIGN: u64 = 256;
// glmvq_kda_local record per (64-token chunk, head).
const GLMVQ_KDA_RECORD_BYTES: u64 = 4 * 64 * 128 * 2 + 64 * 64 * 2 + 128 * 4;
const GLM_MTP_ROWS: u64 = 4;
const GLM_ATTENTION_PERIOD: u32 = 4;
const GLM_POOL_SIZE: u64 = 4;
const GLM_MTP_SAVES: u64 = 5;
const GLM_CHECKPOINT_SLOTS: u64 = 8;
// Match the reference host's existing admission/watchdog reserve.
const GLM_SSD_RESERVE_BYTES: u64 = 12 * GIB;
/// Gemma-4's native default bounded cache (ds4_gemma4_stream.inc).
const G4_SSD_DEFAULT_BYTES: u64 = 4 * GIB;
/// One record plus its residual plane is under 1 MiB; keep a rounded host
/// staging term rather than the GLM 2 MiB/4 MiB contract.
const G4_SSD_STAGING_BYTES: u64 = 1 << 20;
const G4_SSD_METADATA_BYTES: u64 = 1 << 20;
const CGROUP_ROOT: &str = "/sys/fs/cgroup";
const CGROUP_MEMBERSHIP: &str = "/proc/self/cgroup";
const CGROUP_CURRENT: &str = "memory.current";
const CGROUP_LIMITS: [&str; 2] = ["memory.high", "memory.max"];
// GB10's queried CUDA minimum mapping page. Native reserve/capture checks
// the device's actual granularity; this quote is scoped to Spark admission.
const GLM_CHECKPOINT_PAGE: u64 = 2 * MIB;
const GLM_DSA_DIAG_ENV: &str = "DS4_GLM53_DSA_EXPANDED";
const EXAONE_PREFILL_CHUNK_ENV: &str = "DS4_EXAONE_PREFILL_CHUNK";
const EXAONE_NATIVE_DEFAULT: u32 = 512;
const K2_NATIVE_DEFAULT: u32 = 1024;
const MOTIF_PREFILL_CHUNK_ENV: &str = "DS4_MOTIF3_PREFILL_CHUNK";
const MOTIF_NATIVE_DEFAULT: u32 = 4096;
const MOTIF_NATIVE_MAX: u32 = 8192;
const SOLAR_PREFILL_CHUNK_ENV: &str = "DS4_METAL_PREFILL_CHUNK";
const SOLAR_NATIVE_DEFAULT: u32 = 2048;
const SOLAR_KV_FORMAT_ENV: &str = "DS4_SOLAR_KV_FORMAT";
const FIT_HEADROOM_ENV: &str = "DS4_BATCH_FIT_HEADROOM_MB";
const FIT_DERIVED_ENV: &str = "DS4_BATCH_FIT_HEADROOM_DERIVED";
const FIT_BURST_ENV: &str = "DS4_BATCH_FIT_BURST_MB";
const FIT_STATIC_MB: u64 = 6144;
const FIT_BURST_MB: u64 = 2048;
// Ling-3.1 preallocates its graphs; first requests grew it 0.41-0.48 GiB
// (cuBLASLt and MMQ kernel images the driver loads on first use).
const LING31_FIT_BURST_MB: u64 = 640;
// Ling-3.2's first 1M serial request grew 0.92 GiB past its graph.
const LING32_FIT_BURST_MB: u64 = 1024;
const SESSION_FIT_ENV: &str = "DS4_SESSION_GRAPH_FIT";
const SESSION_HEADROOM_ENV: &str = "DS4_SESSION_GRAPH_HEADROOM_MB";
const SESSION_HEADROOM_MB: u64 = 1024;
const DOTS3_PREFILL_CHUNK_ENV: &str = "DS4_DOTS3_PREFILL_CHUNK";
const DOTS3_NATIVE_DEFAULT: u32 = 4096;
const DOTS3_NATIVE_MAX: u32 = 8192;
const MIMO_PREFILL_CHUNK_ENV: &str = "DS4_MIMO2_PREFILL_CHUNK";
const MIMO_NATIVE_DEFAULT: u32 = crate::mimo2::PREFILL_CAP;
const MIMO_NATIVE_MAX: u32 = crate::mimo2::PREFILL_MAX;
// ds4_gemma4_plan.h: the engine's own prefill bound and its KV layout.
// The default is the native bind's own (gemma4_prefill_cap: min(ctx, 512)),
// the same shape the sibling VQ families serve: one chunk per forward, the
// grouped projections and expert routes over all its rows. A one-row default
// here made an 8.5K-token prompt 8,500 serial forwards and no chunk reached
// the client inside the 600 s idle timeout (Spark, 2026-11-04: chunk 1,
// 295 tokens 13.03 s; chunk 512, 295 tokens 0.447 s, 2,115 tokens 3.57 s).
const GEMMA4_PREFILL_CHUNK_ENV: &str = "DS4_GEMMA4_PREFILL_CHUNK";
/// The placement switches the native engine reads (ds4_gemma4.h).
const GEMMA4_CPU_MOE_ENV: &str = "DS4_GEMMA4_CPU_MOE";
const GEMMA4_CPU_LAYERS_ENV: &str = "DS4_GEMMA4_MOE_CPU_LAYERS";
const GEMMA4_CACHE_MIB_ENV: &str = "DS4_GEMMA4_MOE_CACHE_MIB";
const GEMMA4_NATIVE_DEFAULT: u32 = 512;
const GEMMA4_NATIVE_MAX: u32 = 8192;
const GEMMA4_LAYERS: u32 = 30;
const GEMMA4_WINDOW: u64 = 1024;
/// `G4_MTP_DRAFTS` (ds4_gemma4_plan.h): one verify block is drafts + 1 rows,
/// and the sliding ring must be that much wider than the window.
const GEMMA4_MTP_DRAFTS: u32 = 6;
const GEMMA4_HEAD_ROWS: u32 = 8;
const GEMMA4_MTP_EMBED: u64 = 1024;
const GEMMA4_MTP_FFN: u64 = 8192;
const GEMMA4_SLIDING_KV_HEADS: u64 = 8;
const GEMMA4_SLIDING_HEAD_DIM: u64 = 256;
const GEMMA4_FULL_KV_HEADS: u64 = 2;
const GEMMA4_FULL_HEAD_DIM: u64 = 512;
// The session graph's other half: the activation set (ds4_gemma4_plan.h
// gemma4_activation_bytes), the linear workspace and the routed-expert
// scratch (ds4_gemma4_bind.inc:283-290 gemma4_session_memory). The quote
// priced the KV rows and left these at zero, which is how a chunk-4096 arm
// with a 6,144 MiB pool passed --check-config and then failed the first
// forward by 66,816 B with 31.75 MiB free (measured 2026-11-05).
const GEMMA4_EMBED: u64 = 2816;
const GEMMA4_VOCAB: u64 = 262_144;
const GEMMA4_DENSE: u64 = 2112;
const GEMMA4_HEADS: u64 = 16;
const GEMMA4_EXPERTS: u64 = 128;
const GEMMA4_USED: u64 = 8;
const GEMMA4_FF: u64 = 704;
/// `GVQ_CUBLAS_WORKSPACE` (ds4_glmvq_gpu.cuh:22) and `GVQ_USED`
/// (ds4_glmvq_gpu.cuh:21): the linear workspace is the cuBLAS scratch plus
/// one u32 per (row, expert-use) pair.
const GVQ_CUBLAS_WORKSPACE: u64 = 32 << 20;
const GVQ_USED: u64 = 8;
/// `sizeof(glmvq_matrix)` on a 64-bit host (cuda/glm_vq.cuh:18): four
/// pointers, two u32, the padded precision enum and two residual pointers.
const GLMVQ_MATRIX_BYTES: u64 = 64;
const DOTS3_INDEX_ROWS: u64 = 128;
const DOTS3_PARTIAL_ROWS: u64 = 2;
const DOTS3_PARTIAL_SPLITS: u64 = 16;
const DOTS3_TRIAL_ROWS: u64 = 4;
const FAMILY_NATIVE_MAX: u32 = 16384;
const QWEN_QSA_NO_FUSED_ENV: &str = "DS4_QWEN_QSA_NO_FUSED";
const WEIGHT_IPC_MANIFEST_ENV: &str = "DS4_CUDA_WEIGHT_IPC_MANIFEST";
const WEIGHT_IPC_SCOPE_ENV: &str = "DS4_CUDA_WEIGHT_IPC_SCOPE";
const QWEN_GRAPH_LOWRANK: u64 = 320;
const QWEN_GRAPH_RATIO: u64 = 4;
const QWEN_GRAPH_SELECTED_BLOCKS_MAX: u64 = 512;
const QWEN_GDN_KEY_HEADS: u64 = 16;
const QWEN_GDN_VALUE_HEADS: u64 = 48;
const QWEN_GDN_HEAD: u64 = 128;
const QWEN_QSA_SCORE_ROWS: u32 = 8;
const QWEN_PLE_HOST_ID_LANES: u64 = 16;
const QWEN_PLE_CONV_TAPS: u64 = 9;
const CHECKPOINT_SLOTS: u64 = 32;
// C LING3VL_MEDIA_ROWS, and L3V_VIT_MAX_PATCHES = 4 * ROWS / INPUTS = the same
// number for four inputs.
const LING_MEDIA_ROWS: u32 = 16_384;
const SIZEOF_F32: u64 = 4;
const SIZEOF_I32: u64 = 4;
const SIZEOF_U16: u64 = 2;
const SIZEOF_U32: u64 = 4;
const SIZEOF_U64: u64 = 8;

/// What the host can gather before `Model::open`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuoteHost {
    pub weights_bytes: u64,
    pub mtp_bytes: u64,
    pub available_bytes: u64,
    pub native_chunk: Option<u32>,
    pub vision: bool,
}

/// Map the named P2 budgets onto `EngineFacts` so `resolve_plan` can quote.
pub fn fill_quote_facts(
    facts: &mut EngineFacts,
    req: &ServingRequest,
    caps: ServingCaps,
    shape: Option<Shape>,
    host: QuoteHost,
) {
    quote_native_rows(facts, req, caps, shape, host);
    // Text banks retain their graph while images use a second one. Auto
    // can serve both modalities on one serial graph if even one bank is too large.
    if matches!(caps.family, ModelFamily::Glm53Vq | ModelFamily::Hy4)
        && req.backend == Backend::Cuda
        && req.max_seqs == MaxSeqs::Auto
        && req.prefix_reuse != PrefixReuse::Partial
        && facts.cont_lane.is_none()
        && crate::resolve_plan(req, Some(caps), facts)
            .quote
            .is_some_and(|q| q.total > q.available)
    {
        facts.cont_lane = Some(false);
        facts.banks_fitted = Some(1);
        quote_native_rows(facts, req, caps, shape, host);
    }
}

fn quote_native_rows(
    facts: &mut EngineFacts,
    req: &ServingRequest,
    caps: ServingCaps,
    shape: Option<Shape>,
    host: QuoteHost,
) {
    // The resolved CLI cap is published to the allocator's family env.
    // Defaults and existing env apply only when no explicit CLI cap is set.
    let ctx_tokens = req.ctx.max(1) as u32;
    let runtime = family_native_chunk(caps, ctx_tokens);
    let mut native = match req.native_chunk {
        Some(n) => n.min(family_native_limit(caps)).min(ctx_tokens),
        None => host.native_chunk.unwrap_or(runtime).min(runtime),
    }
    .max(1);
    // Step/Inkling create predictor state whenever the sidecar is loaded, even
    // with speculation disabled. Its verify workspace needs draft layers + 1.
    let sidecar_loaded = req.mtp_path.is_some() || facts.mtp_loaded;
    let step_mtp = caps.family == ModelFamily::Step37 && sidecar_loaded;
    if sidecar_loaded && matches!(caps.family, ModelFamily::Step37 | ModelFamily::Inkling) {
        if let Some(s) = shape {
            native = native.max(ctx_tokens.min(s.n_nextn_predict + 1));
        }
    }
    if caps.family == ModelFamily::Glm53 {
        let slots = if req.ssd_streaming {
            facts.ssd_cache_experts
        } else {
            None
        };
        native =
            crate::ssd_quote::prefill_rows(req, slots, shape.map(|s| s.n_expert_used).unwrap_or(8))
                .unwrap_or(0);
    }
    if caps.family == ModelFamily::Gemma4Vq && req.ssd_streaming {
        // Native owns the bounded cache; this mirrors its default and the
        // R13+8 record size so the host quote charges the same order. A plain
        // 13-bit artifact has no residual plane, so the estimate is
        // conservative there, never an undercount.
        let bytes = req
            .ssd_streaming_cache_bytes
            .unwrap_or(G4_SSD_DEFAULT_BYTES);
        facts.ssd_cache_bytes = Some(bytes);
        facts.ssd_staging_bytes = Some(G4_SSD_STAGING_BYTES);
        facts.ssd_metadata_bytes = Some(G4_SSD_METADATA_BYTES);
        if let Some(s) = shape {
            let elements = u64::from(s.n_embd).saturating_mul(u64::from(s.n_ff_exp));
            let record = 128u64
                .saturating_add(u64::from(s.n_ff_exp) * 2)
                .saturating_add(elements.saturating_mul(3) / 16)
                .saturating_add(elements / 64);
            let residual = 128u64.saturating_add(elements / 8);
            let per_expert = 3u64.saturating_mul(record.saturating_add(residual));
            if req.ssd_streaming_cache_experts.is_none() {
                facts.ssd_cache_experts = Some(
                    (bytes / per_expert.max(1))
                        .min(u64::from(s.n_layer).saturating_mul(u64::from(s.n_expert)))
                        as u32,
                );
            } else {
                facts.ssd_cache_experts = req.ssd_streaming_cache_experts;
                if req.ssd_streaming_cache_bytes.is_none() {
                    facts.ssd_cache_bytes =
                        Some(per_expert.saturating_mul(u64::from(
                            req.ssd_streaming_cache_experts.unwrap_or(0),
                        )));
                }
            }
        } else if req.ssd_streaming_cache_experts.is_some() {
            facts.ssd_cache_experts = req.ssd_streaming_cache_experts;
        }
    }
    let ctx = u64::from(ctx_tokens);
    let kv = shape.map(|s| bank_kv_bytes(s, ctx, native)).unwrap_or(0);
    // Other families gate speculative allocations on execution settings.
    // Without a bank driver the host does not publish an auto Qwen draft.
    // Explicit drafts still reach native open; its default is one.
    let default_draft = if caps.mtp == MtpKind::Embedded && !quote_bank_lane(req, caps, facts) {
        1
    } else {
        caps.spec_draft_min
    };
    let draft = req.mtp_draft.unwrap_or(default_draft);
    let mtp_on = match caps.mtp {
        MtpKind::Embedded => req.mtp_mode != MtpMode::Off && draft >= caps.spec_draft_min,
        MtpKind::Sidecar | MtpKind::DeepSeek => {
            req.mtp_mode != MtpMode::Off
                && (req.mtp_path.is_some() || facts.mtp_loaded)
                && draft >= caps.spec_draft_min
        }
        MtpKind::External => req.mtp_mode != MtpMode::Off && facts.dspark_ok == Some(true),
        MtpKind::BoundOnly | MtpKind::None => false,
    };
    // Native skips the slab when DS4_SERVER_FORK_PARTIAL=0.
    let partial = quote_partial(req, caps, facts);
    // Qwen/Step allocate a complete graph per bank. Shared scratch would
    // let auto approve two banks when only one graph fits.
    // Example: Qwen MTP enable is another QSA+hidden per graph, not one
    // shared draft row.
    let (per_bank, scratch, mtp_state, checkpoint) = match (caps.family, shape) {
        (ModelFamily::Qwen4Exp, Some(s)) => {
            let graph = qwen_graph_bytes(s, ctx_tokens, native);
            // Agnes' graph prices its K/V, which 14 of 56 blocks keep.
            let kv = if s.variant == Variant::Agnes31ProVq {
                0
            } else {
                kv
            };
            let mtp = if mtp_on && s.variant == Variant::Agnes31ProVq {
                agnes_draft_bytes(s, u64::from(native))
            } else if mtp_on {
                qwen_mtp_enable_bytes(s, ctx_tokens, native)
            } else {
                0
            };
            let pool = if partial {
                qwen_checkpoint_pool_bytes(s)
            } else {
                0
            };
            (kv.saturating_add(graph).saturating_add(mtp), 0, 0, pool)
        }
        (ModelFamily::Step37, Some(s)) => {
            let graph = step_graph_bytes(s, native);
            let spec = if step_mtp {
                step_spec_bytes(s, ctx, native)
            } else {
                0
            };
            let pool = if partial {
                step_checkpoint_pool_bytes(s, step_mtp)
            } else {
                0
            };
            let logits = u64::from(s.n_vocab) * SIZEOF_F32;
            (
                kv.saturating_add(graph)
                    .saturating_add(spec)
                    .saturating_add(logits),
                0,
                0,
                pool,
            )
        }
        (ModelFamily::SolarOpen2, Some(s)) => {
            let scratch = solar_graph_bytes(s, ctx, native, req.backend);
            let pool = if partial {
                solar_checkpoint_pool_bytes(s)
            } else {
                0
            };
            let bank_decode = if quote_batch_alloc(req, caps, facts) {
                u64::from(s.n_vocab) * SIZEOF_F32
                    + solar_split_bytes(s, ctx, req.backend)
                    + 2 * SIZEOF_U32
            } else {
                0
            };
            (kv + bank_decode, scratch, 0, pool)
        }
        (ModelFamily::Motif3, Some(s)) => {
            let scratch = motif_graph_bytes(s, native);
            let pool = if partial {
                motif_checkpoint_pool_bytes(s)
            } else {
                0
            };
            let bank_outputs = (u64::from(s.n_embd) + u64::from(s.n_vocab)) * SIZEOF_F32;
            (kv.saturating_add(bank_outputs), scratch, 0, pool)
        }
        (ModelFamily::Ling3Vl, Some(s)) => {
            let pool = if partial {
                ling_checkpoint_pool_bytes(s)
            } else {
                0
            };
            let bank = ling_latent_bytes(s, ctx)
                .saturating_add(ling_state_bytes(s))
                .saturating_add(ling_graph_bytes(s, native));
            (bank, 0, 0, pool)
        }
        (ModelFamily::Ling31Vq, Some(s)) => {
            // Graph 0 owns scratch, controls and the MTP journal/verify rows;
            // each bank adds its state pool, latent rows, logits and history.
            let dspark = s.variant == Variant::Ling33FlashVq;
            let drafts = if req.mtp_mode == MtpMode::On && !dspark {
                u64::from(draft.clamp(1, LING31_MTP_DRAFTS as i32) as u32)
            } else {
                0
            };
            let state = ling31_state_bytes(s);
            let mla = u64::from(s.n_full_attn_count) + u64::from(drafts > 0);
            let logits = u64::from(s.n_vocab) * SIZEOF_F32;
            let rows = match ling33_ring_rows(s, ctx, facts.ring_rows) {
                Some(ring) => ling33_tier_bytes(s, ctx, ring),
                None => mla * ling31_latent_bytes(s, ctx),
            };
            let bank = state + rows + logits + ctx * SIZEOF_I32;
            // The 1019 recipe gathers BF16 embedding rows on the host and
            // widens them to the F32 residual. Reserve this bounded staging
            // for this family; older device-embedding recipes leave it unused.
            let staging = u64::from(native) * u64::from(s.n_embd) * SIZEOF_F32;
            let scratch =
                ling31_workspace_bytes(s, u64::from(native)) + ling31_control_bytes(s) + staging;
            let mtp = if dspark && quote_serial_draft(req, caps, facts) {
                ling33_draft_bytes(s, u64::from(native))
            } else if drafts > 0 {
                drafts * state
                    + (LING31_MTP_ROWS + 2) * u64::from(s.n_embd) * SIZEOF_F32
                    + LING31_MTP_ROWS * logits
            } else {
                0
            };
            // Checkpoint slots (276 MiB each) take what the native fit leaves
            // after the banks, at most eight, funded at capture as V4.1 funds
            // its prefix checkpoint per request: eight rarely fit beside the
            // 108 GiB trunk.
            (bank, scratch, mtp, 0)
        }
        // Each bank owns its KV rows, host logits and history; graph 0 owns
        // the row workspace and the host embedding staging. Checkpoint slots
        // take what the native fit leaves (Ling-3.1).
        // The DFlash2 drafter's rings and rows belong to the serial session;
        // an MTP-off open leaves the file bound but allocates none.
        (ModelFamily::BeamVq, Some(s)) => (
            beam_kv_bytes(ctx, native) + u64::from(s.n_vocab) * SIZEOF_F32 + ctx * SIZEOF_I32,
            beam_workspace_bytes(u64::from(native))
                + u64::from(native) * u64::from(s.n_embd) * SIZEOF_U16,
            if sidecar_loaded && req.mtp_mode != MtpMode::Off {
                beam_draft_bytes(u64::from(native))
            } else {
                0
            },
            0,
        ),
        // Each bank owns its index keys, K/V pages (or SSD-tier pool), host
        // logits and history; graph 0 owns the row workspace and the host
        // embedding and block-selection staging. DSpark's taps, context
        // rows and rings belong to the serial session when drafting.
        (ModelFamily::MinimaxVq, Some(s)) => (
            minimax_kv_bytes(ctx) + u64::from(s.n_vocab) * SIZEOF_F32 + ctx * SIZEOF_I32,
            minimax_workspace_bytes(ctx, u64::from(native))
                + u64::from(native) * (u64::from(s.n_embd) * SIZEOF_U16 + 64 * SIZEOF_I32),
            if req.mtp_mode == MtpMode::On {
                minimax_draft_bytes(u64::from(native))
            } else {
                0
            },
            0,
        ),
        // Each bank owns its K/V (or SSD tier) and histories, host logits
        // and history; graph 0 owns the row workspace and the host embedding
        // staging. The drafter's runtime belongs to the serial session.
        (ModelFamily::Inkling2Vq, Some(s)) => (
            inkling2_kv_bytes(ctx, native) + u64::from(s.n_vocab) * SIZEOF_F32 + ctx * SIZEOF_I32,
            inkling2_workspace_bytes(u64::from(native))
                + u64::from(native) * u64::from(s.n_embd) * SIZEOF_U16,
            if req.mtp_mode == MtpMode::On {
                inkling2_draft_bytes(ctx, u64::from(native))
            } else {
                0
            },
            0,
        ),
        (ModelFamily::Hy4, Some(s)) => {
            let release = crate::hy4::Release::of(caps.variant);
            let (kv, scratch) = crate::hy4::serving_bytes(ctx, native, release);
            // Each speculating bank retains the block's target logits until commit.
            let logits_rows = if mtp_on {
                1 + u64::from(release.draft_block())
            } else {
                1
            };
            let bank = kv + logits_rows * u64::from(s.n_vocab) * SIZEOF_F32 + ctx * SIZEOF_I32;
            (bank, scratch, 0, 0)
        }
        // Each bank owns its latent, rope and index-key rows, host logits
        // and history; graph 0 owns the row workspace and host embedding staging.
        (ModelFamily::Xing41Vq, Some(s)) => {
            // Each layer retains every index key and a bounded tail of packed latent rows.
            let verify_mtp = u64::from(quote_serial_draft(req, caps, facts));
            let layers = u64::from(s.n_layer) + verify_mtp * u64::from(s.n_nextn_predict);
            let cache = layers * (ctx * 132 + ctx.min(196_608) * 656);
            let vocab = u64::from(s.n_vocab) * SIZEOF_F32;
            // Per-bank hot/cold transfer buffer, token history and current logits.
            let bank = cache + ctx * SIZEOF_I32 + vocab + 2048 * (656 + SIZEOF_I32);
            let cap = u64::from(native).min(ctx);
            // xing_work, index scores and XING_BATCH_FLOATS plus the host's BF16 embedding rows.
            let rows = if cap > 1 {
                // The MLA weight restore borrows the dense FFN up buffer.
                let tail = if cap >= 2 {
                    (32 * MIB).saturating_sub(cap * 18432 * SIZEOF_F32)
                } else {
                    0
                };
                cap * (166_464 * SIZEOF_F32 + 8192) + tail
            } else {
                0
            };
            let scratch = 8 * MIB + ctx * SIZEOF_F32 + rows;
            let predictor = verify_mtp * (4 * vocab + 4 * 4096 * SIZEOF_F32 + 16);
            (bank, scratch, predictor, 0)
        }
        // A full context's rows. The expert pool holds their memory until they
        // are written.
        (ModelFamily::Glm54Vq, Some(s)) => {
            let draft = u64::from(quote_serial_draft(req, caps, facts));
            let logits = u64::from(s.n_vocab) * SIZEOF_F32;
            let row = u64::from(s.n_layer) * GLM54_LATENT_ROW + GLM54_INDEXERS * GLM54_KEY_ROW;
            let bank =
                ctx * (row + SIZEOF_I32) + ctx / GLM54_MARK_ROWS * GLM54_MARK + GLM54_RING + logits;
            let cap = u64::from(native).min(ctx);
            let scratch = GLM54_WORK_FIXED
                + cap * GLM54_WORK_ROW
                + cap.min(GLM54_ATT_ROWS) * GLM54_WORK_ATT_ROW
                + GLM54_POOL_MIN;
            (
                bank,
                scratch,
                draft * ctx * (GLM54_LATENT_ROW + GLM54_KEY_ROW),
                0,
            )
        }
        (ModelFamily::NemochonkVq, Some(s)) => {
            let resident = u64::from(env_u32(
                NEMOCHONK_KV_RESIDENT_ENV,
                NEMOCHONK_KV_RESIDENT_ROWS,
                NEMOCHONK_NATIVE_MAX,
                1 << 20,
            ));
            let kv = NEMOCHONK_DSA_LAYERS
                * (ctx * NEMOCHONK_INDEX_ROW + ctx.min(resident) * NEMOCHONK_KV_ROW);
            let state = NEMOCHONK_GDP_LAYERS * NEMOCHONK_GDP_STATE;
            // Two GDP checkpoints per lane. Only the forward workspace is shared.
            let bank = kv + 3 * state + u64::from(s.n_vocab) * SIZEOF_F32 + ctx * SIZEOF_I32;
            let cap = u64::from(native).min(ctx);
            let tile = cap.min(64) * NEMOCHONK_TOPK;
            // A spill stages one layer's spilled rows, at least a tile of them.
            let spill = ctx.saturating_sub(resident);
            let cold = spill.max(tile * u64::from(spill > 0)) * NEMOCHONK_KV_ROW;
            let scratch = cap * (NEMOCHONK_WORK_ROW + u64::from(s.n_embd) * SIZEOF_U16)
                + 21 * 64
                + tile * (2 * 256 * SIZEOF_U16 + 32 * 6)
                + cold
                + (64 << 20)
                + 2 * (512 + cap * 10 / 64 + 1) * 48
                + 64
                // One output row and one per serial rewind slot.
                + 3 * u64::from(s.n_vocab) * SIZEOF_F32;
            let draft = u64::from(quote_serial_draft(req, caps, facts));
            let hidden = u64::from(s.n_embd) * SIZEOF_F32;
            let cuts = 3 * (state + hidden + u64::from(s.n_vocab) * SIZEOF_F32);
            let mtp = draft * (ctx * (NEMOCHONK_INDEX_ROW + 1024) + 3 * hidden + cuts);
            (bank, scratch, mtp, 0)
        }
        (ModelFamily::Ernie55Vq, Some(s)) => {
            // ds4_ernie55.h sizes every layer's ring for a whole append.
            let cap = u64::from(native).min(ctx);
            let ring = ctx.min(127 + cap.max(8));
            let vocab = u64::from(s.n_vocab) * SIZEOF_F32;
            let bank = 37 * ((1024 + 4096) * ring + 1024 * (ctx / 128))
                + 6 * (656 + 132) * ctx
                + vocab
                + ctx * SIZEOF_I32;
            let score_rows = cap.min((8 * 1024 * 1024) / ctx.max(1));
            let scratch =
                cap * (253_740 * SIZEOF_F32 + 2 * 8192) + score_rows * ctx * SIZEOF_F32 + vocab;
            let draft = if quote_serial_draft(req, caps, facts) {
                3 * 1024 * ring + 7 * vocab
            } else {
                0
            };
            (bank, scratch, draft, 0)
        }
        (ModelFamily::Axk2Vq, Some(s)) => (
            axk2_kv_bytes(ctx) + u64::from(s.n_vocab) * SIZEOF_F32 + ctx * SIZEOF_I32,
            axk2_workspace_bytes(ctx, u64::from(native))
                + u64::from(native) * u64::from(s.n_embd) * SIZEOF_U16,
            0,
            0,
        ),
        // Each bank owns its NVFP4 K/V pages, host logits and history; graph
        // 0 owns the row workspace and the host embedding rows.
        (ModelFamily::K2hVq, Some(s)) => (
            k2h_kv_bytes(ctx) + u64::from(s.n_vocab) * SIZEOF_F32 + ctx * SIZEOF_I32,
            k2h_workspace_bytes(u64::from(native)) + u64::from(native) * K2H_EMBED_ROW_BYTES,
            0,
            0,
        ),
        (ModelFamily::Inkling, Some(s)) => {
            let (base, with_mtp) = inkling_runtime_bytes(s, ctx, native);
            (if sidecar_loaded { with_mtp } else { base }, 0, 0, 0)
        }
        (ModelFamily::Dots3Note, Some(s)) => {
            let logits = if quote_batch_alloc(req, caps, facts) {
                u64::from(s.n_vocab) * SIZEOF_F32
            } else {
                0
            };
            (
                dots3_graph_bytes(s, ctx, native) + logits,
                0,
                if req.mtp_mode == MtpMode::On && !quote_bank_lane(req, caps, facts) {
                    dots3_mtp_bytes(s, ctx, native)
                } else {
                    0
                },
                if partial {
                    dots3_checkpoint_bytes(s, ctx)
                } else {
                    0
                },
            )
        }
        (ModelFamily::Glm53 | ModelFamily::Glm53Vq, Some(s)) => {
            let kind = GlmGraph::of(caps.family);
            let graph = if kind == GlmGraph::Vq {
                glm_graph_bytes(s, ctx, u64::from(native), kind)
            } else {
                glm_graph_bytes(s, ctx, u64::from(native), kind).saturating_add(
                    crate::ssd_quote::window_bytes(req, s, native, facts.ssd_cache_experts),
                )
            };
            let mtp = req.mtp_mode == MtpMode::On;
            if quote_batch_alloc(req, caps, facts) && graph != u64::MAX {
                let logits = u64::from(s.n_vocab) * SIZEOF_F32;
                let private = glm_state_bytes(s) + glm_history_bytes(s, ctx) + logits;
                // Native clones only state/history/logits. Controls, row
                // workspace and the five rollback journals stay shared.
                let bank = private + logits + ctx * SIZEOF_I32;
                let predictor = if mtp {
                    ctx * u64::from(s.n_kv_lora) * SIZEOF_U16 + GLM_MTP_SAVES * logits
                } else {
                    0
                };
                let shared = if mtp {
                    2 * u64::from(s.n_embd) * SIZEOF_F32
                        + GLM_MTP_SAVES * glm_state_bytes(s)
                        + glm_mtp_verify_bytes(s, kind)
                } else {
                    0
                };
                (
                    bank + predictor,
                    graph - private,
                    shared,
                    if partial {
                        glm_checkpoint_bytes(s, mtp)
                    } else {
                        0
                    },
                )
            } else {
                (
                    graph,
                    0,
                    if mtp { glm_mtp_bytes(s, ctx, kind) } else { 0 },
                    0,
                )
            }
        }
        (ModelFamily::IQuestQ1, Some(_)) => {
            let cap = native.min(ctx_tokens).max(1);
            let bank = crate::iquest::bank_bytes(ctx_tokens, cap).unwrap_or(0);
            let total = crate::iquest::session_bytes(ctx_tokens, cap).unwrap_or(0);
            let pool = if partial && quote_batch_alloc(req, caps, facts) {
                crate::iquest::checkpoint_bytes()
            } else {
                0
            };
            (bank, total.saturating_sub(bank), 0, pool)
        }
        (ModelFamily::NaiveN05, Some(_)) => {
            let cap = native.min(ctx_tokens).max(1);
            let memory = crate::naive::memory_plan(ctx_tokens, cap);
            memory.map_or((0, 0, 0, 0), |m| {
                let (draft_scratch, draft_cache) = if facts.dspark_ok == Some(true) {
                    crate::naive::draft_bytes()
                } else {
                    (0, 0)
                };
                let pool = if partial && quote_batch_alloc(req, caps, facts) {
                    (crate::naive::swa_ckpt_bytes()
                        + if facts.dspark_ok == Some(true) {
                            crate::naive::draft_ckpt_bytes()
                        } else {
                            0
                        })
                        * crate::naive::CHECKPOINTS
                } else {
                    0
                };
                (
                    m.cache_bytes() + draft_cache,
                    m.scratch_bytes() + draft_scratch,
                    0,
                    pool,
                )
            })
        }
        (ModelFamily::Mimo2, Some(_)) => {
            let cap = native.min(ctx_tokens).max(1);
            let bytes = mimo_context_bytes(caps.variant, ctx_tokens, cap);
            if quote_batch_alloc(req, caps, facts) {
                let kv = if caps.variant == Variant::Mimo26FlashVq {
                    crate::mimo2::vq_kv_bytes(ctx_tokens, cap)
                } else {
                    crate::mimo2::kv_bytes(ctx_tokens, cap)
                }
                .unwrap_or(0);
                let draft = u64::from((crate::mimo2::SWA_WINDOW + cap - 1).min(ctx_tokens))
                    * u64::from(crate::mimo2::MTP_BLOCKS)
                    * 8
                    * (192 + 128)
                    * 2;
                let pool = if partial {
                    mimo_checkpoint_pool_bytes()
                } else {
                    0
                };
                (kv, bytes.saturating_sub(kv).saturating_add(draft), 0, pool)
            } else {
                (bytes, 0, 0, 0)
            }
        }
        (ModelFamily::DeepSeek4, Some(s)) if req.backend == Backend::Cpu => {
            let (cache, scratch) = deepseek_cpu_bytes(s, ctx);
            (cache, scratch + deepseek_cpu_prefill(s, ctx, scratch), 0, 0)
        }
        // V4.1 allocates generation state and its prefix checkpoint on actual
        // requests, not V4 session banks at the metadata context. This boot
        // quote covers mapped weights and headroom; request-state fit remains
        // separate. Prefix reuse support must not select a different allocator.
        (ModelFamily::DeepSeek4, Some(_)) if caps.variant == Variant::DeepSeek41Flash => {
            (0, 0, 0, 0)
        }
        (ModelFamily::DeepSeek4, Some(s)) => {
            // The shared graph owns its own caches before bank slabs are fitted.
            let mut scratch = deepseek_graph_bytes(s, ctx, native);
            let banked = quote_batch_alloc(req, caps, facts);
            if banked && deepseek_unmapped(s, "DS4_BATCH_VMM_COMP") {
                scratch -= deepseek_cache_bytes(s, ctx, native).0;
            }
            let mut bank = deepseek_bank_bytes(s, ctx, native);
            let wanted = match req.max_seqs {
                MaxSeqs::Fixed(n) => n,
                _ => caps.qualified_banks.unwrap_or(DEFAULT_MAX_SEQS),
            };
            let banks = u64::from(facts.banks_fitted.unwrap_or(wanted).min(wanted).max(1));
            bank += deepseek_page_extra(s, ctx, banks).div_ceil(banks);
            let mtp = if sidecar_loaded {
                bank += deepseek_mtp_bank_bytes(s, ctx, native);
                deepseek_mtp_bytes(s, ctx, native)
            } else {
                0
            };
            // The successful sidecar probe is preserved across engine open.
            // Loading allocates DSpark state even with DS4_CONT_DSPARK=0.
            if facts.dspark_ok == Some(true) {
                let (shared, per_bank) = deepseek_dspark_bytes(s, ctx, native);
                scratch += shared;
                bank += per_bank;
            }
            if !banked {
                bank = 0;
            }
            // The slab price already includes every rollback checkpoint depth.
            (bank, scratch, mtp, 0)
        }
        (ModelFamily::Qwen35, Some(s)) => (
            qwen35_bank_bytes(s, ctx_tokens, native.min(ctx_tokens), req.backend),
            0,
            0,
            0,
        ),
        (ModelFamily::ExaoneMoe, Some(s)) => {
            let row = plain_graph_row_elems(s) * SIZEOF_F32;
            let logits = u64::from(s.n_vocab) * SIZEOF_F32;
            let batch_logits = if quote_batch_alloc(req, caps, facts) {
                logits
            } else {
                0
            };
            (
                kv + row + logits + batch_logits,
                u64::from(native) * row,
                0,
                if partial {
                    exaone_checkpoint_bytes(s, ctx)
                } else {
                    0
                },
            )
        }
        (ModelFamily::Gemma4Vq, _) => {
            // Each bank owns KV. The graph owns the projection and expert
            // workspace, and split attention shares one process buffer.
            let cap = native.min(ctx_tokens).max(1);
            let pool_mib = gemma4_env_count(GEMMA4_CACHE_MIB_ENV);
            if !req.ssd_streaming && pool_mib > 0 {
                // The slot pool's device slots (gemma4_stream_alloc,
                // ds4_gemma4_stream.inc:383-396): capacity * per, rounded
                // down to whole experts, so the knob is the ceiling. Its
                // pinned staging ring is host memory and is not charged here,
                // because on a discrete card `available` is VRAM.
                facts.gemma4_pool_bytes = Some(u64::from(pool_mib) << 20);
            }
            let drafts = if mtp_on {
                draft.clamp(1, GEMMA4_MTP_DRAFTS as i32) as u32
            } else {
                0
            };
            let mtp = if mtp_on {
                let promoted = if matches!(
                    std::env::var("DS4_GEMMA4_DRAFTER_DEVICE").as_deref(),
                    Ok("1" | "true" | "on")
                ) {
                    // A private session copy still exists when weight IPC credits the mapping.
                    if host.mtp_bytes == 0 {
                        artifact_span_bytes(req.mtp_path.as_deref().map(Path::new))
                    } else {
                        host.mtp_bytes
                    }
                } else {
                    0
                };
                gemma4_mtp_bytes().saturating_add(promoted)
            } else {
                0
            };
            (
                kv,
                gemma4_workspace_bytes(cap) + gemma4_split_peak(ctx_tokens, cap, drafts),
                mtp,
                0,
            )
        }
        _ => (kv, 0, 0, 0),
    };
    let mut media_extra = 0;
    let media = if caps.family == ModelFamily::Qwen4Exp {
        let (reserve, extra) = shape.map(|s| qwen_media_bytes(s, req)).unwrap_or((GIB, 0));
        media_extra = extra;
        reserve
    } else if caps.family == ModelFamily::Inkling {
        if req.backend == Backend::Cuda {
            shape.map(|s| inkling_media_bytes(s, ctx)).unwrap_or(GIB)
        } else {
            0
        }
    } else if caps.family == ModelFamily::Step37 {
        if host.vision || facts.vision_loaded {
            shape.map(|s| step_media_bytes(s, ctx)).unwrap_or(GIB)
        } else {
            0
        }
    } else if caps.family == ModelFamily::Ling3Vl {
        if host.vision || facts.vision_loaded {
            shape
                .map(|s| {
                    let vision = ling_media_bytes(s, ctx);
                    // Persistent banks keep their graphs. The first image
                    // still calls ling3vl_graph_alloc (C ling3vl_session_bytes).
                    if quote_bank_lane(req, caps, facts)
                        && !matches!(req.max_seqs, MaxSeqs::Off | MaxSeqs::Fixed(1))
                    {
                        vision
                            + ling_latent_bytes(s, ctx)
                            + ling_state_bytes(s)
                            + ling_graph_bytes(s, native)
                    } else {
                        vision
                    }
                })
                .unwrap_or(GIB)
        } else {
            0
        }
    } else if caps.family == ModelFamily::Mimo2 {
        if host.vision || facts.vision_loaded {
            // The VQ release prices its largest image's media buffers; the
            // mixed artifact keeps its recorded 1 GiB.
            let media_work = if caps.variant == Variant::Mimo26FlashVq {
                crate::mimo2::media_workspace_bytes()
            } else {
                GIB
            };
            let serial = if quote_bank_lane(req, caps, facts) {
                let cap = native.min(ctx_tokens).max(1);
                mimo_context_bytes(caps.variant, ctx_tokens, cap)
            } else {
                0
            };
            media_work + serial
        } else {
            0
        }
    } else if matches!(caps.family, ModelFamily::Glm53 | ModelFamily::Glm53Vq) {
        if caps.family == ModelFamily::Glm53Vq || host.vision || facts.vision_loaded {
            let graph = GlmGraph::of(caps.family);
            // Images use a separate lazy serial graph while text banks
            // retain their private histories and shared workspace.
            let serial = if quote_batch_alloc(req, caps, facts) {
                shape
                    .map(|s| {
                        glm_graph_bytes(s, ctx, u64::from(native), graph).saturating_add(
                            if req.mtp_mode == MtpMode::On {
                                glm_mtp_bytes(s, ctx, graph)
                            } else {
                                0
                            },
                        )
                    })
                    .unwrap_or(0)
            } else {
                0
            };
            // Rust packs the whole request before encoding its images in order.
            let other_host_patches = if caps.family == ModelFamily::Glm53Vq {
                3 * 8000 * 4 * 1176 * SIZEOF_F32
            } else {
                0
            };
            glm_media_bytes()
                .saturating_add(other_host_patches)
                .saturating_add(serial)
        } else {
            0
        }
    } else if caps.family == ModelFamily::Hy4 {
        // Hy4.1 media runs after the text banks drain and borrows their scratch.
        if (host.vision || facts.vision_loaded) && quote_batch_alloc(req, caps, facts) {
            if caps.variant == Variant::Hy41FlashVq {
                per_bank
            } else {
                let release = crate::hy4::Release::of(caps.variant);
                let (kv, scratch) = crate::hy4::serving_bytes(ctx, native, release);
                kv + scratch
            }
        } else {
            0
        }
    } else if caps.family == ModelFamily::Inkling2Vq {
        if host.vision || facts.vision_loaded {
            crate::inkling2_vq::media_bytes()
        } else {
            0
        }
    } else if crate::ling32_media::serves(caps.variant as i32) {
        if host.vision || facts.vision_loaded {
            // Beside a live bank lane the serial graph borrows graph 0's
            // workspace and adds one bank (ds4_ling31_batch.inc).
            let serial = if facts.cont_lane == Some(true) {
                per_bank
            } else {
                0
            };
            shape.map_or(0, |s| ling32_media_bytes(s, ctx, native)) + serial
        } else {
            0
        }
    } else if caps.media_serial || host.vision {
        shape
            .map(|s| u64::from(s.n_embd).saturating_mul(8192).saturating_mul(2))
            .unwrap_or(GIB)
    } else {
        0
    };

    facts.shared_weights_bytes = Some(host.weights_bytes.saturating_add(host.mtp_bytes));
    facts.per_bank_bytes = Some(per_bank);
    facts.mtp_state_bytes = Some(mtp_state);
    facts.scratch_bytes = Some(scratch);
    facts.checkpoint_pool_bytes = Some(checkpoint);
    facts.ple_bytes = Some(ple_cache_bytes(caps));
    facts.media_reserve_bytes = Some(media);
    facts.media_per_extra_bank_bytes = Some(media_extra);
    facts.fit_headroom_bytes = Some(quote_fit_headroom(req, caps, facts));
    if caps.family == ModelFamily::Glm53 && req.ssd_streaming {
        // The largest 2048-row fresh worker retains about 2 GiB outside its
        // graph (CUDA/MMQ pools). Keep that plus native fit and host reserves.
        facts.fit_headroom_bytes = Some(
            facts
                .fit_headroom_bytes
                .unwrap_or(0)
                .saturating_add(FIT_BURST_MB * MIB)
                .saturating_add(GLM_SSD_RESERVE_BYTES),
        );
    }
    // Zero is an unsupported probe, not a host with no RAM.
    facts.host_available_bytes = (host.available_bytes > 0).then_some(host.available_bytes);
    facts.native_chunk = Some(native);

    // Ling-3.1 halves rows only down to LING31_NATIVE_MIN: below it the
    // fixed workspace terms dominate.
    let halves = match caps.family {
        ModelFamily::Glm53 => native > 1,
        ModelFamily::Glm53Vq => native > GLMVQ_NATIVE_MIN,
        ModelFamily::Ling31Vq => native > LING31_NATIVE_MIN,
        ModelFamily::Axk2Vq => native > AXK2_NATIVE_MIN,
        ModelFamily::K2hVq => native > K2H_NATIVE_MIN,
        ModelFamily::Inkling2Vq => native > INKLING2_NATIVE_MIN,
        ModelFamily::Hy4 => native > crate::hy4::PREFILL_MIN,
        _ => false,
    };
    // Let fill_quote_facts try the same width on one serial graph before
    // shrinking a Hy4.1 default to retain a second history for media.
    let try_serial = caps.variant == Variant::Hy41FlashVq
        && req.backend == Backend::Cuda
        && req.max_seqs == MaxSeqs::Auto
        && req.prefix_reuse != PrefixReuse::Partial
        && facts.cont_lane.is_none();
    if !halves || host.available_bytes == 0 || facts.cont_lane == Some(true) || try_serial {
        return;
    }
    let mut fitted = req.clone();
    // Price the requested banks before reducing their count. Width changes
    // workspace, while context, MTP and checkpoint state retain their budget.
    // Families that prioritize the single-user chunk price one bank at Auto.
    fitted.max_seqs = match req.max_seqs {
        MaxSeqs::Fixed(n) => MaxSeqs::Fixed(n),
        MaxSeqs::Off => MaxSeqs::Off,
        // Auto can trade the second Hy4.1 bank for faster single-user prefill.
        MaxSeqs::Auto if caps.variant == Variant::Hy41FlashVq => MaxSeqs::Fixed(1),
        MaxSeqs::Auto
            if matches!(
                caps.family,
                ModelFamily::Glm53Vq
                    | ModelFamily::Ling31Vq
                    | ModelFamily::BeamVq
                    | ModelFamily::MinimaxVq
                    | ModelFamily::Axk2Vq
                    | ModelFamily::K2hVq
            ) =>
        {
            MaxSeqs::Fixed(1)
        }
        MaxSeqs::Auto if caps.banks == BankLane::Persistent => {
            MaxSeqs::Fixed(caps.qualified_banks.unwrap_or(DEFAULT_MAX_SEQS))
        }
        MaxSeqs::Auto => MaxSeqs::Fixed(1),
    };
    let too_wide = crate::resolve_plan(&fitted, Some(caps), facts)
        .quote
        .is_some_and(|quote| {
            // A narrower quote can fit while refusing an explicit bank count.
            quote.total > quote.available
                || (caps.variant == Variant::Hy41FlashVq
                    && matches!(req.max_seqs, MaxSeqs::Fixed(n) if quote.banks < n))
        });
    if !too_wide {
        return;
    }
    // Past its ring Ling-3.3 decodes about 6% slower, whatever the ring's
    // length; a shorter chunk slows every prefill. Banks keep every row.
    let one = matches!(fitted.max_seqs, MaxSeqs::Fixed(1) | MaxSeqs::Off);
    if let Some(ring) = shape
        .filter(|_| one)
        .and_then(|s| ling33_shorter_ring(s, ctx, facts.ring_rows))
    {
        facts.ring_rows = Some(ring);
        quote_native_rows(facts, req, caps, shape, host);
        return;
    }
    fitted.native_chunk = Some((native / 2).max(1));
    quote_native_rows(facts, &fitted, caps, shape, host);
}

/// Layer interval a distributed slice keeps resident.
///
/// Mirrors the native `weights_model_map_spans` selection: layer 0 pulls the
/// token embedding in, and `output` adds the final norm/head tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightSlice {
    pub start: u32,
    /// Inclusive last layer; `u32::MAX` runs to the last block.
    pub end: u32,
    pub output: bool,
}

// Count only the additive copies. The Hy4.1 prefill set keeps Q-B, gate,
// the two 3,072-output FFN matrices, Engram and the first dense gate/up.
fn hy4_aligned_bytes(variant: Variant, recipe: Option<crate::hy4::Recipe>) -> u64 {
    let heads = (11 * 32 + 30 * 64) * 256u64;
    let dense = recipe.is_some_and(crate::hy4::Recipe::q8_dense);
    let mut weights = heads * (1024 + 3072);
    if dense {
        weights += 41 * 2 * 3072 * 1536 + 4 * 1536 * 15360 + 2 * 3072 * 13824;
    }
    if variant != Variant::Hy41FlashVq || std::env::var("DS4_HY41_Q8_PREFILL").as_deref() != Ok("1")
    {
        // Output projection, Q-A, the three smaller FFN matrices and head.
        weights += heads * 3072;
        if dense {
            weights += 42 * 3072 * 1024 + 41 * 3 * 3072 * 1536 + 3072 * 120832;
        }
    }
    weights / Q8_0_WEIGHTS * Q8_0_BYTES
}

/// Live host observation + GGUF span. Used by the CLI pre-open and post-fit.
///
/// After `Model::open` / fit, mapped weights and the fitted runtime have
/// already left MemAvailable. `resident` credits both so the quote is not
/// charged twice.
pub fn attach_host_quote(
    facts: &mut EngineFacts,
    req: &ServingRequest,
    caps: ServingCaps,
    shape: Option<Shape>,
    model_path: Option<&Path>,
    mtp_path: Option<&Path>,
    vision_path: Option<&Path>,
    dspark_path: Option<&Path>,
    split_count: u32,
    slice: Option<WeightSlice>,
    vision: bool,
    resident: bool,
) {
    // Only the base weights are sliced; MTP and drafter load whole.
    let mut weights_bytes = if req.ssd_streaming {
        // The server retains the validated tensor quote across open/fit.
        facts.ssd_mandatory_bytes.unwrap_or(u64::MAX)
    } else {
        model_path
            .map(|path| match slice {
                Some(slice) => gguf_slice_span_bytes(path, split_count, slice),
                None => gguf_span_bytes(path, split_count),
            })
            .unwrap_or(0)
    };
    // GB10 builds a second, aligned copy of Q8_0 matrices. The native builder
    // keeps the original tensors for batched matmuls.
    let artifacts = req.backend == Backend::Cuda
        && std::env::var_os("DS4_CUDA_NO_DERIVED_WEIGHTS").is_none()
        && std::env::var("DS4_CUDA_BUILD_ARTIFACTS").as_deref() != Ok("0")
        && crate::serving_cuda::device().is_some_and(|d| d.integrated);
    let q8_copies = artifacts
        && std::env::var("DS4_CUDA_NO_Q8_ALIGNED").map_or(true, |v| v.is_empty() || v == "0");
    if caps.variant == Variant::Intellect4 {
        let recoded = artifacts && std::env::var("DS4_FLASH_DENSE").as_deref() != Ok("0");
        let copied = INTELLECT4_COPIED + if recoded { 0 } else { INTELLECT4_RECODED };
        if q8_copies {
            weights_bytes += copied / Q8_0_WEIGHTS * Q8_0_BYTES;
        }
        if recoded {
            weights_bytes -= INTELLECT4_RECODED / Q8_0_WEIGHTS * (Q8_0_BYTES - Q8_0_WEIGHTS);
            weights_bytes -= INTELLECT4_HALVED;
        }
    }
    if q8_copies && caps.family == ModelFamily::Hy4 {
        let recipe = model_path.and_then(|p| crate::hy4::recipe(p).ok());
        weights_bytes += hy4_aligned_bytes(caps.variant, recipe);
    }
    // A Gemma-4 host-cold lane does not put the mapping on the device: the
    // map install promotes every non-cold tensor and leaves each cold record
    // a GVQ header (ds4: "152 resident spans, 2.35 GiB device-resident,
    // experts host-cold"). Charging the whole 9.37 GiB mapping against VRAM
    // over-stated the lane by 7 GiB while the expert slots were missing
    // entirely; the two errors nearly cancelled at chunk 4096 and let an arm
    // through that died in the first forward. Unreadable artifact: keep the
    // whole span, which over-charges but never under-charges.
    if !req.ssd_streaming && caps.family == ModelFamily::Gemma4Vq {
        let cold = gemma4_host_cold_layers();
        if cold > 0 {
            if let Some(bytes) =
                model_path.and_then(|path| crate::gemma4_vq::resident_span_bytes(path, cold))
            {
                weights_bytes = bytes;
            }
        }
    }
    let mut mtp_bytes = artifact_span_bytes(mtp_path);
    // A Hy4 drafter brings the Q8_0 copy the engine builds of a BF16 head.
    if caps.family == ModelFamily::Hy4
        && mtp_path.is_some()
        && req.backend == Backend::Cuda
        && model_path
            .and_then(|p| crate::hy4::recipe(p).ok())
            .is_none_or(|r| r.bf16_head())
        && std::env::var("DS4_HY4_DRAFT_HEAD_Q8").map_or(true, |v| v != "0")
    {
        mtp_bytes += crate::hy4::DRAFT_HEAD_BYTES;
    }
    // Ling maps its MTP or DSpark parts beside the trunk only when drafting,
    // which 3.3's qualified drafter also does under auto.
    if let Some(path) = model_path.filter(|_| {
        caps.family == ModelFamily::Ling31Vq
            && (req.mtp_mode == MtpMode::On || quote_serial_draft(req, caps, facts))
    }) {
        let part = |feature| crate::ling31_vq::part_bytes(path, feature).unwrap_or(0);
        mtp_bytes =
            part(crate::Ling31Feature::Mtp).saturating_sub(part(crate::Ling31Feature::Trunk));
    }
    // MiniMax maps its DSpark part beside the trunk only when drafting.
    if let (ModelFamily::MinimaxVq, MtpMode::On, Some(path)) =
        (caps.family, req.mtp_mode, model_path)
    {
        let part = |feature| crate::minimax_vq::resident_bytes(path, feature).unwrap_or(0);
        mtp_bytes =
            part(crate::MinimaxFeature::Draft).saturating_sub(part(crate::MinimaxFeature::Trunk));
    }
    if let Some(path) = model_path
        .filter(|_| caps.family == ModelFamily::Ernie55Vq && quote_serial_draft(req, caps, facts))
    {
        let part = |draft| crate::ernie55_vq::resident_bytes(path, draft).unwrap_or(0);
        mtp_bytes = part(true).saturating_sub(part(false));
    }
    if let Some(path) = model_path
        .filter(|_| caps.family == ModelFamily::Xing41Vq && quote_serial_draft(req, caps, facts))
    {
        let part = |draft| crate::xing41_vq::resident_bytes(path, draft).unwrap_or(0);
        mtp_bytes = part(true).saturating_sub(part(false));
    }
    if let Some(path) = model_path
        .filter(|_| caps.family == ModelFamily::NemochonkVq && quote_serial_draft(req, caps, facts))
    {
        let part = |draft| crate::nemochonk_vq::resident_bytes(path, draft).unwrap_or(0);
        mtp_bytes = part(true).saturating_sub(part(false));
    }
    if let Some(path) = model_path
        .filter(|_| caps.family == ModelFamily::Glm54Vq && quote_serial_draft(req, caps, facts))
    {
        let part = |draft| crate::glm54_vq::resident_bytes(path, draft).unwrap_or(0);
        mtp_bytes = part(true).saturating_sub(part(false));
    }
    // Inkling-2 maps its drafter part beside the trunk only when drafting.
    if let (ModelFamily::Inkling2Vq, MtpMode::On, Some(path)) =
        (caps.family, req.mtp_mode, model_path)
    {
        let part = |feature| crate::inkling2_vq::resident_bytes(path, feature).unwrap_or(0);
        mtp_bytes =
            part(crate::Inkling2Feature::Draft).saturating_sub(part(crate::Inkling2Feature::Trunk));
    }
    // MiMo VQ maps its MTP part beside the trunk only when drafting with it,
    // which its qualified MTP also does under auto (a DFlash `--mtp` file is
    // priced as that file).
    let drafts = req.mtp_mode == MtpMode::On
        || (req.mtp_mode == MtpMode::Auto && caps.mtp_support == Support::Qualified);
    if let (Variant::Mimo26FlashVq, true, Some(path), None) =
        (caps.variant, drafts, model_path, mtp_path)
    {
        let part = |feature| crate::mimo2_vq::resident_bytes(path, feature).unwrap_or(0);
        mtp_bytes =
            part(crate::Mimo2VqFeature::Mtp).saturating_sub(part(crate::Mimo2VqFeature::Trunk));
    }
    // MiMo VQ releases map their own vision and audio parts (the open's
    // `media_paths`): price them and their media workspace without `--vision`.
    let release_media = match (caps.variant, model_path) {
        (Variant::Hy4FlashMxq | Variant::Hy41FlashVq, Some(path)) => {
            crate::hy4::sidecar::vision_file(path)
                .ok()
                .filter(|tower| tower.is_file())
                .map(|_| 0)
        }
        (Variant::Mimo26FlashVq, Some(path)) => match crate::mimo2_vq::media_paths(path) {
            (Some(v), Some(a)) => {
                Some(artifact_span_bytes(Some(&v)) + artifact_span_bytes(Some(&a)))
            }
            _ => None,
        },
        // Inkling-2's vision part pages in per image; its workspace is the
        // media reserve.
        (Variant::Inkling2SmallVq, Some(path)) => crate::inkling2_vq::has_vision(path).then_some(0),
        // Ling-3.2 maps its CLIP part while media encodes.
        (Variant::Ling32FlashVq | Variant::Ling33FlashVq, Some(path))
            if crate::serving::serves_media(caps, req.ctx) =>
        {
            crate::ling31_vq::part_bytes(path, crate::Ling31Feature::Vision).ok()
        }
        _ => None,
    };
    let vision_bytes = if caps.family == ModelFamily::Hy4 {
        // Optional explicit --vision also streams one layer per frame.
        0
    } else {
        artifact_span_bytes(vision_path) + release_media.unwrap_or(0)
    };
    let mut dspark_bytes = artifact_span_bytes(dspark_path);
    let drafter_pending = req.backend == Backend::Cuda
        && !resident
        && facts.drafter_shared.is_none()
        && ipc_drafter_planned(dspark_bytes);
    if req.backend == Backend::Cuda && facts.drafter_shared == Some(true) {
        dspark_bytes = 0;
    }
    let ipc_pending = req.backend == Backend::Cuda
        && !resident
        && std::env::var_os(WEIGHT_IPC_MANIFEST_ENV).is_some_and(|v| !v.is_empty());
    facts.ipc_pending = ipc_pending || drafter_pending;
    // Native aborts on failed base/MTP imports. Only a successful open
    // proves these requested scopes are shared; a filename is not proof.
    let skip = if req.backend == Backend::Cuda && resident {
        ipc_weight_skip()
    } else {
        IpcSkip::None
    };
    match skip {
        IpcSkip::None => {}
        IpcSkip::Base => {
            weights_bytes = 0;
        }
        IpcSkip::Mtp => {
            mtp_bytes = 0;
        }
        IpcSkip::Both => {
            weights_bytes = 0;
            mtp_bytes = 0;
        }
    }

    let mapped = weights_bytes
        .saturating_add(facts.ssd_cache_bytes.unwrap_or(0))
        .saturating_add(facts.ssd_staging_bytes.unwrap_or(0))
        .saturating_add(facts.ssd_metadata_bytes.unwrap_or(0))
        // The Gemma-4 slot pool is allocated by the open itself
        // (gemma4_stream_alloc), like the SSD cache above: by the time the
        // post-open quote runs it is inside `live` already, so it must be
        // credited or the total would charge it twice.
        .saturating_add(facts.gemma4_pool_bytes.unwrap_or(0))
        .saturating_add(mtp_bytes)
        .saturating_add(vision_bytes)
        .saturating_add(dspark_bytes);
    // Defer import-dependent admission until open confirms ownership.
    // Check-config reports this as unsupported because it cannot import.
    let live = if facts.ipc_pending {
        0
    } else {
        let avail = host_available_bytes(req.backend);
        if matches!(caps.family, ModelFamily::Glm53 | ModelFamily::Gemma4Vq) && req.ssd_streaming {
            ssd_available(avail)
        } else {
            avail
        }
    };
    let allocated = if resident { resident_runtime(facts) } else { 0 };
    let mut quote_req = req.clone();
    if resident && caps.family == ModelFamily::Glm53 {
        quote_req.native_chunk = if facts.cont_lane == Some(true) {
            std::env::var("DS4_GLM53_PREFILL_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .or(facts.native_chunk)
                .or(req.native_chunk)
        } else {
            facts.native_chunk.or(req.native_chunk)
        };
    }
    let host = QuoteHost {
        weights_bytes: weights_bytes
            .saturating_add(vision_bytes)
            .saturating_add(dspark_bytes),
        mtp_bytes,
        available_bytes: if live == 0 {
            0
        } else {
            quote_available(live, mapped, resident).saturating_add(allocated)
        },
        native_chunk: req.native_chunk,
        vision: vision || release_media.is_some(),
    };
    fill_quote_facts(facts, &quote_req, caps, shape, host);
    if !resident {
        if let Some(shape) = shape {
            crate::ssd_quote::fit_auto_cache(facts, req, caps, shape);
        }
    }
    if resident {
        credit_resident(facts, live, mapped);
    }
}

enum IpcSkip {
    None,
    Base,
    Mtp,
    Both,
}

fn ipc_weight_skip() -> IpcSkip {
    let Ok(manifest) = std::env::var(WEIGHT_IPC_MANIFEST_ENV) else {
        return IpcSkip::None;
    };
    if manifest.is_empty() {
        return IpcSkip::None;
    }
    match std::env::var(WEIGHT_IPC_SCOPE_ENV).ok().as_deref() {
        Some("base") => IpcSkip::Base,
        Some("mtp") => IpcSkip::Mtp,
        Some("both") | None | Some("") => IpcSkip::Both,
        _ => IpcSkip::None,
    }
}

// Detect an unconfirmed pre-open import. Native drafter imports can fail
// softly, so this suspends the quote rather than claiming shared ownership.
fn ipc_drafter_planned(model_size: u64) -> bool {
    if model_size == 0 || std::env::var_os("DS4_CUDA_WEIGHT_IPC_NO_DRAFTER").is_some() {
        return false;
    }
    let Some(text) = std::env::var_os(WEIGHT_IPC_MANIFEST_ENV)
        .and_then(|path| std::fs::read_to_string(path).ok())
    else {
        return false;
    };
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'));
    let vmm = match lines.next() {
        Some(
            "DS4_WEIGHT_SERVER_IPC_V1" | "DS4_WEIGHT_SERVER_IPC_DERIVED_V1" | "DS4_WEIGHTD_IPC_V1",
        ) => false,
        Some("DS4_WEIGHT_SERVER_VMM_V1" | "DS4_WEIGHT_SERVER_VMM_DERIVED_V1") => true,
        _ => return false,
    };
    lines.any(|line| {
        let fields: Vec<_> = line.split_whitespace().collect();
        let record = if vmm { "alloc" } else { "range" };
        let id = if vmm { 2 } else { 1 };
        if fields.len() != id + 5 || fields[0] != record || fields[id] != "drafter" {
            return false;
        }
        let size = fields[id + 1].parse::<u64>().ok();
        let offset = fields[id + 2].parse::<u64>().ok();
        let bytes = fields[id + 3].parse::<u64>().ok();
        size == Some(model_size)
            && offset.zip(bytes).is_some_and(|(off, len)| {
                len > 0 && off.checked_add(len).is_some_and(|end| end <= model_size)
            })
    })
}

fn quote_available(live: u64, mapped: u64, resident: bool) -> u64 {
    if resident {
        live.saturating_add(mapped)
    } else {
        live
    }
}

// Sidecar GGUF may split independently of the base; unread metadata is one file.
fn artifact_span_bytes(path: Option<&Path>) -> u64 {
    let Some(path) = path else {
        return 0;
    };
    match GgufFile::open(path) {
        Ok(g) => gguf_span_bytes(path, g.split_count()),
        Err(_) => file_len(Some(path)),
    }
}

pub fn gguf_span_bytes(path: &Path, split_count: u32) -> u64 {
    // A GVQ1 release directory maps its named parts; an unreadable listing
    // prices 0 here and fails validation when the model opens.
    // A Hy4 trunk file stands for its release: Hy4.1's expert parts load
    // with the body it names.
    if let (false, Ok(bytes)) = (path.is_dir(), crate::hy4::trunk_bytes(path)) {
        return bytes;
    }
    // So does an Agnes body for its expert parts and vision tower.
    if let (false, Some(bytes)) = (path.is_dir(), crate::agnes_vq::resident_bytes(path)) {
        return bytes;
    }
    if path.is_dir() {
        if crate::hy4::is_release(path) {
            return crate::hy4::trunk_bytes(path).unwrap_or(0);
        }
        // Gemma-4's release keeps the MTP sidecar as a part, but the base
        // open maps only the trunk and the embedding; the drafter is a
        // separate --mtp file, priced through artifact_span_bytes. Charging
        // the 622 MB part here rejects a no-MTP boot that fits (the same
        // rule Ling-3.1 applies to its embedded MTP part).
        if crate::gemma4_vq::is_release(path) {
            let all = crate::glm_vq::part_bytes(path).unwrap_or(0);
            let part = |feature| crate::gemma4_vq::resident_bytes(path, feature).unwrap_or(0);
            let embedded_mtp = part(crate::Gemma4VqFeature::Mtp)
                .saturating_sub(part(crate::Gemma4VqFeature::Trunk));
            return all.saturating_sub(embedded_mtp);
        }
        // Beam's embedding part stays on SSD: only the trunk is resident.
        if crate::beam_vq::is_release(path) {
            return crate::beam_vq::trunk_bytes(path).unwrap_or(0);
        }
        // MiMo's embedding part stays on SSD; MTP joins only when drafting.
        if crate::mimo2_vq::is_release(path) {
            return crate::mimo2_vq::resident_bytes(path, crate::Mimo2VqFeature::Trunk)
                .unwrap_or(0);
        }
        // MiniMax's embedding and vision parts stay on SSD.
        if crate::minimax_vq::is_release(path) {
            return crate::minimax_vq::resident_bytes(path, crate::MinimaxFeature::Trunk)
                .unwrap_or(0);
        }
        // Inkling-2's embedding and vision parts stay on SSD (MiniMax's rule).
        if crate::inkling2_vq::is_release(path) {
            return crate::inkling2_vq::resident_bytes(path, crate::Inkling2Feature::Trunk)
                .unwrap_or(0);
        }
        if crate::ling31_vq::is_release(path) {
            return crate::ling31_vq::part_bytes(path, crate::Ling31Feature::Trunk).unwrap_or(0);
        }
        // A.X-K2's embedding part stays on SSD (Beam's rule).
        if crate::nemochonk_vq::is_release(path) {
            return crate::nemochonk_vq::resident_bytes(path, false).unwrap_or(0);
        }
        if crate::glm54_vq::is_release(path) {
            return crate::glm54_vq::resident_bytes(path, false).unwrap_or(0);
        }
        if crate::xing41_vq::is_release(path) {
            return crate::xing41_vq::resident_bytes(path, false).unwrap_or(0);
        }
        if crate::ernie55_vq::is_release(path) {
            return crate::ernie55_vq::resident_bytes(path, false).unwrap_or(0);
        }
        if crate::axk2_vq::is_release(path) {
            return crate::axk2_vq::trunk_bytes(path).unwrap_or(0);
        }
        // K2-Horizon's embedding part is read in host rows by default.
        if crate::k2h_vq::is_release(path) {
            return crate::k2h_vq::trunk_bytes(path).unwrap_or(0);
        }
        return crate::glm_vq::part_bytes(path).unwrap_or(0);
    }
    let count = split_count.max(1);
    if count == 1 {
        return file_len(Some(path));
    }
    let path_s = path.to_string_lossy();
    let mut total: u64 = 0;
    for i in 0..count {
        let shard: PathBuf = model_split_sibling_path(&path_s, i, count)
            .map(PathBuf::from)
            .unwrap_or_else(|| path.to_path_buf());
        total = total.saturating_add(file_len(Some(&shard)));
    }
    if total == 0 {
        file_len(Some(path))
    } else {
        total
    }
}

/// Bytes one distributed slice keeps resident.
///
/// A sliced boot restricts the model map to its own layer interval
/// (`weights_model_map_spans`), so pricing the whole sharded artifact
/// rejects a model larger than one GPU even when the slice fits. Spans
/// never overlap, so the selected tensor bytes are the mapped span.
/// An unreadable directory, or a selection that matches nothing, falls back
/// to the full artifact rather than under-pricing the boot.
pub fn gguf_slice_span_bytes(path: &Path, split_count: u32, slice: WeightSlice) -> u64 {
    let Ok(inventory) = TensorInventory::open(path) else {
        return gguf_span_bytes(path, split_count);
    };
    let mut span = 0u64;
    for tensor in &inventory.tensors {
        if slice_holds(&tensor.name, slice) {
            span = span.saturating_add(tensor.bytes);
        }
    }
    // An empty selection means the naming assumption missed, not a free slice.
    if span == 0 {
        return gguf_span_bytes(path, split_count);
    }
    span
}

/// `blk.N.*` belongs to layer N, the token embedding rides with layer 0, and
/// the output group is the native allowlist — not "whatever is left", which
/// would charge the vision and MTP groups to whoever owns the head.
fn slice_holds(name: &str, slice: WeightSlice) -> bool {
    let Some(rest) = name.strip_prefix(LAYER_TENSOR_PREFIX) else {
        if name == EMBED_TENSOR {
            return slice.start == 0;
        }
        return slice.output && OUTPUT_TENSORS.contains(&name);
    };
    let Some(layer) = rest.split('.').next().and_then(|n| n.parse::<u32>().ok()) else {
        return false;
    };
    layer >= slice.start && layer <= slice.end
}

pub fn host_available_bytes(backend: Backend) -> u64 {
    host_available_bytes_with(meminfo_available(), backend)
}

/// Price a backend from one host availability reading. Split from the public
/// entry so a caller can price several backends from the SAME reading:
/// /proc/meminfo MemAvailable drifts between reads, so two independent reads
/// are not equal even when both quote RAM.
fn host_available_bytes_with(avail: u64, backend: Backend) -> u64 {
    match backend {
        Backend::Cuda => quote_device(avail, crate::serving_cuda::device()),
        Backend::Metal | Backend::Cpu => avail,
    }
}

fn cgroup_available(root: &Path, group: &Path, mut avail: u64) -> u64 {
    // A high boundary throttles allocations before the host runs out of RAM.
    // Charge parent usage too, including sibling jobs and file cache.
    for path in group.ancestors().take_while(|path| path.starts_with(root)) {
        let Some(current) = std::fs::read_to_string(path.join(CGROUP_CURRENT))
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        else {
            continue;
        };
        for limit in CGROUP_LIMITS {
            if let Some(bytes) = std::fs::read_to_string(path.join(limit))
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
            {
                avail = avail.min(bytes.saturating_sub(current));
            }
        }
    }
    avail
}

fn ssd_available(avail: u64) -> u64 {
    if !cfg!(target_os = "linux") {
        return avail;
    }
    let Ok(text) = std::fs::read_to_string(CGROUP_MEMBERSHIP) else {
        return avail;
    };
    let Some(group) = text.lines().find_map(|line| line.strip_prefix("0::")) else {
        return avail;
    };
    let root = Path::new(CGROUP_ROOT);
    let limited = cgroup_available(root, &root.join(group.trim_start_matches('/')), avail);
    if limited < avail {
        eprintln!("GLM SSD memory: host_available={avail} cgroup_available={limited}");
    }
    limited
}

fn quote_device(avail: u64, device: Option<crate::serving_cuda::Device>) -> u64 {
    let Some(device) = device else {
        return 0;
    };
    if device.integrated {
        return avail;
    }
    quote_ceiling(nvidia_fb_probe(&device.uuid))
}

// Device identity/topology comes from CUDA, never relative RAM/VRAM capacity.
fn quote_ceiling(device: Option<(u64, u64)>) -> u64 {
    // Zero leaves host_available_bytes unset: RAM cannot price an unknown GPU.
    device.map(|(_, free)| free).unwrap_or(0)
}

fn nvidia_fb_probe(uuid: &str) -> Option<(u64, u64)> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .arg(format!("--id={uuid}"))
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_nvidia_csv(std::str::from_utf8(&out.stdout).ok()?)
}

fn parse_nvidia_csv(text: &str) -> Option<(u64, u64)> {
    let line = text.lines().next()?.trim();
    let mut parts = line.split(',');
    let total = parse_nvidia_mib(parts.next()?)?;
    let free = parse_nvidia_mib(parts.next()?)?;
    Some((total, free))
}

fn parse_nvidia_mib(raw: &str) -> Option<u64> {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("[n/a]") || t.eq_ignore_ascii_case("n/a") {
        return None;
    }
    let mib: u64 = t.parse().ok()?;
    Some(mib.saturating_mul(MIB))
}

fn family_native_limit(caps: ServingCaps) -> u32 {
    match caps.family {
        ModelFamily::Hy4 => crate::hy4::PREFILL_MAX,
        ModelFamily::IQuestQ1 => crate::iquest::PREFILL_MAX,
        ModelFamily::Mimo2 => MIMO_NATIVE_MAX,
        ModelFamily::NaiveN05 => crate::naive::PREFILL_MAX,
        ModelFamily::Qwen4Exp => QWEN_NATIVE_MAX,
        ModelFamily::Qwen35 => QWEN35_NATIVE_MAX,
        ModelFamily::Step37 => STEP_NATIVE_MAX,
        ModelFamily::Ling3Vl => LING_NATIVE_MAX,
        ModelFamily::Inkling => INKLING_NATIVE_MAX,
        ModelFamily::Glm53 => GLM_NATIVE_MAX,
        ModelFamily::Glm53Vq => GLMVQ_NATIVE_MAX,
        ModelFamily::Ling31Vq => LING31_NATIVE_MAX,
        ModelFamily::BeamVq => BEAM_NATIVE_MAX,
        ModelFamily::MinimaxVq => MINIMAX_NATIVE_MAX,
        ModelFamily::Inkling2Vq => INKLING2_NATIVE_MAX,
        ModelFamily::Xing41Vq => XING41_NATIVE_MAX,
        ModelFamily::NemochonkVq => NEMOCHONK_NATIVE_MAX,
        ModelFamily::Glm54Vq => GLM54_NATIVE_MAX,
        ModelFamily::Ernie55Vq => ERNIE55_NATIVE_MAX,
        ModelFamily::Axk2Vq => AXK2_NATIVE_MAX,
        ModelFamily::K2hVq => K2H_NATIVE_MAX,
        ModelFamily::Gemma4Vq => GEMMA4_NATIVE_MAX,
        ModelFamily::ExaoneMoe => FAMILY_NATIVE_MAX,
        ModelFamily::Motif3 => MOTIF_NATIVE_MAX,
        ModelFamily::Dots3Note => DOTS3_NATIVE_MAX,
        ModelFamily::SolarOpen2 | ModelFamily::DeepSeek4 => u32::MAX,
    }
}

// C inkling2_prefill_cap: the SSD K/V tier (a context past the resident
// threshold) keeps the smaller chunk; its memory is the scarce part.
fn inkling2_native_default(ctx: u32) -> u32 {
    let resident =
        env_u32(INKLING2_RESIDENT_CTX_ENV, INKLING2_RESIDENT_CTX, 0, 1 << 20) / 128 * 128;
    let nvfp4 = std::env::var("DS4_INKLING2_KV_BF16").as_deref() != Ok("1");
    if nvfp4 && ctx > resident {
        INKLING2_NATIVE_MIN
    } else {
        INKLING2_NATIVE_DEFAULT
    }
}

fn family_native_chunk(caps: ServingCaps, ctx: u32) -> u32 {
    let ctx = ctx.max(1);
    let cap = match caps.family {
        ModelFamily::Hy4 => env_u32(
            "DS4_HY4_PREFILL_CHUNK",
            if caps.variant == Variant::Hy41FlashVq {
                crate::hy4::PREFILL_41
            } else {
                crate::hy4::PREFILL
            },
            1,
            crate::hy4::PREFILL_MAX,
        ),
        ModelFamily::IQuestQ1 => env_u32(
            "DS4_IQUEST_PREFILL_CHUNK",
            crate::iquest::PREFILL,
            1,
            crate::iquest::PREFILL_MAX,
        ),
        ModelFamily::NaiveN05 => env_u32(
            "DS4_NAIVE_PREFILL_CHUNK",
            crate::naive::PREFILL_CAP,
            1,
            crate::naive::PREFILL_MAX,
        ),
        ModelFamily::Mimo2 => env_u32(
            MIMO_PREFILL_CHUNK_ENV,
            MIMO_NATIVE_DEFAULT,
            1,
            MIMO_NATIVE_MAX,
        ),
        ModelFamily::Qwen4Exp => env_u32(
            QWEN_PREFILL_CHUNK_ENV,
            if caps.variant == Variant::Agnes31ProVq && agnes_graph() {
                AGNES_NATIVE_DEFAULT
            } else {
                QWEN_NATIVE_DEFAULT
            },
            1,
            QWEN_NATIVE_MAX,
        ),
        ModelFamily::Qwen35 => env_u32(
            QWEN35_PREFILL_CHUNK_ENV,
            QWEN35_NATIVE_DEFAULT,
            1,
            QWEN35_NATIVE_MAX,
        ),
        ModelFamily::Step37 => env_u32(
            STEP_PREFILL_CHUNK_ENV,
            STEP_NATIVE_DEFAULT,
            1,
            STEP_NATIVE_MAX,
        ),
        ModelFamily::Ling3Vl => env_u32(
            LING_PREFILL_CHUNK_ENV,
            LING_NATIVE_DEFAULT,
            1,
            LING_NATIVE_MAX,
        ),
        ModelFamily::Inkling => env_u32(
            INKLING_PREFILL_CHUNK_ENV,
            INKLING_NATIVE_DEFAULT,
            1,
            INKLING_NATIVE_MAX,
        ),
        ModelFamily::Glm53 => GLM_NATIVE_DEFAULT,
        ModelFamily::Glm53Vq => env_u32(
            "DS4_GLMVQ_PREFILL_ROWS",
            GLMVQ_NATIVE_DEFAULT,
            1,
            GLMVQ_NATIVE_MAX,
        ),
        ModelFamily::Ling31Vq => env_u32(
            LING31_PREFILL_CHUNK_ENV,
            LING31_NATIVE_DEFAULT,
            1,
            LING31_NATIVE_MAX,
        ),
        ModelFamily::BeamVq => env_u32(
            BEAM_PREFILL_CHUNK_ENV,
            BEAM_NATIVE_DEFAULT,
            1,
            BEAM_NATIVE_MAX,
        ),
        ModelFamily::MinimaxVq => env_u32(
            MINIMAX_PREFILL_CHUNK_ENV,
            MINIMAX_NATIVE_DEFAULT,
            1,
            MINIMAX_NATIVE_MAX,
        ),
        ModelFamily::Inkling2Vq => env_u32(
            INKLING2_PREFILL_CHUNK_ENV,
            inkling2_native_default(ctx),
            1,
            INKLING2_NATIVE_MAX,
        ),
        ModelFamily::Glm54Vq => env_u32(GLM54_CHUNK_ENV, GLM54_DEFAULT_CHUNK, 1, GLM54_NATIVE_MAX),
        ModelFamily::Xing41Vq => {
            env_u32(XING41_CHUNK_ENV, XING41_DEFAULT_CHUNK, 1, XING41_NATIVE_MAX)
        }
        ModelFamily::NemochonkVq => env_u32(
            NEMOCHONK_CHUNK_ENV,
            NEMOCHONK_DEFAULT_CHUNK,
            1,
            NEMOCHONK_NATIVE_MAX,
        ),
        ModelFamily::Ernie55Vq => env_u32(
            ERNIE55_PREFILL_CHUNK_ENV,
            ERNIE55_NATIVE_DEFAULT,
            1,
            ERNIE55_NATIVE_MAX,
        ),
        ModelFamily::Axk2Vq => env_u32(
            AXK2_PREFILL_CHUNK_ENV,
            AXK2_NATIVE_DEFAULT,
            1,
            AXK2_NATIVE_MAX,
        ),
        ModelFamily::K2hVq => env_u32(K2H_PREFILL_CHUNK_ENV, K2H_NATIVE_DEFAULT, 1, K2H_NATIVE_MAX),
        // Same env as ds4_gemma4_bind.inc's gemma4_prefill_cap, which defaults
        // to min(ctx, 512). The graph groups the Q4 projections and the expert
        // routes over the chunk; DS4_GEMMA4_EXACT_PREFILL=1 restores the
        // one-row-per-route path for the byte-exactness gate.
        ModelFamily::Gemma4Vq => env_u32(
            GEMMA4_PREFILL_CHUNK_ENV,
            GEMMA4_NATIVE_DEFAULT,
            1,
            GEMMA4_NATIVE_MAX,
        ),
        ModelFamily::ExaoneMoe => env_u32(
            EXAONE_PREFILL_CHUNK_ENV,
            if caps.variant == Variant::K2Horizon375B {
                K2_NATIVE_DEFAULT
            } else {
                EXAONE_NATIVE_DEFAULT
            },
            1,
            FAMILY_NATIVE_MAX,
        ),
        ModelFamily::Motif3 => env_u32(
            MOTIF_PREFILL_CHUNK_ENV,
            MOTIF_NATIVE_DEFAULT,
            1,
            MOTIF_NATIVE_MAX,
        ),
        ModelFamily::SolarOpen2 => metal_native_chunk(ctx, SOLAR_NATIVE_DEFAULT),
        ModelFamily::DeepSeek4 => metal_native_chunk(ctx, DEFAULT_SCHED_CHUNK),
        ModelFamily::Dots3Note => env_u32(
            DOTS3_PREFILL_CHUNK_ENV,
            DOTS3_NATIVE_DEFAULT,
            1,
            DOTS3_NATIVE_MAX,
        ),
    };
    cap.min(ctx)
}

fn metal_native_chunk(ctx: u32, default: u32) -> u32 {
    let fallback = ctx.min(default).max(1);
    let Ok(raw) = std::env::var(SOLAR_PREFILL_CHUNK_ENV) else {
        return fallback;
    };
    if raw.is_empty() {
        return fallback;
    }
    let Ok(parsed) = raw.parse::<i64>() else {
        return fallback;
    };
    // C: value <= 0 pins the session cap to ctx.
    if parsed <= 0 {
        return ctx.max(1);
    }
    (parsed as u32).min(ctx).max(1)
}

fn env_u32(name: &str, fallback: u32, min: u32, max: u32) -> u32 {
    let Ok(raw) = std::env::var(name) else {
        return fallback;
    };
    if raw.is_empty() {
        return fallback;
    }
    let Ok(parsed) = raw.parse::<u32>() else {
        return fallback;
    };
    if parsed < min || parsed > max {
        return fallback;
    }
    parsed
}

fn qwen_qsa_score_rows(capacity: u32) -> u32 {
    if std::env::var_os(QWEN_QSA_NO_FUSED_ENV).is_some() {
        return capacity;
    }
    capacity.min(QWEN_QSA_SCORE_ROWS)
}

// C `qwen4exp_block_score_rows`.
fn qwen_block_score_rows(shape: Shape, cap: u32, blocks: u64) -> u64 {
    let cap = u64::from(cap);
    if shape.variant != Variant::Agnes31ProVq {
        return cap;
    }
    (AGNES_BLOCK_SCORE_BYTES / (blocks.max(1) * SIZEOF_F32)).clamp(1, cap)
}

// One token's K and V in a QSA layer, with Agnes's exponents.
fn qwen_kv_row_bytes(shape: Shape) -> u64 {
    let values = 2 * u64::from(shape.n_head_kv).saturating_mul(u64::from(shape.n_head_dim));
    let fp8 = shape.variant == Variant::Agnes31ProVq && agnes_on(AGNES_FP8_KV_ENV);
    if fp8 {
        values + AGNES_KV_EXPONENTS
    } else {
        values * SIZEOF_F32
    }
}

/// Whether Agnes runs its own graph; Qwen's loop needs the release's matrices.
pub(crate) fn agnes_graph() -> bool {
    agnes_on(AGNES_FP8_KV_ENV) && agnes_on(AGNES_GRAPH_ENV)
}

// C `agnes_on`.
fn agnes_on(switch: &str) -> bool {
    std::env::var(switch).as_deref() != Ok("0")
}

// C `agnes_graph_bytes`.
fn agnes_graph_bytes(shape: Shape, ctx: u64, p: u64) -> u64 {
    let hidden = u64::from(shape.n_embd);
    let hc = u64::from(shape.n_hc);
    let width = hidden * hc;
    let inner = u64::from(shape.n_head) * u64::from(shape.n_head_dim);
    let index_row = u64::from(shape.n_indexer_head_dim);
    let value_dim = QWEN_GDN_VALUE_HEADS * QWEN_GDN_HEAD;
    let conv_dim = 2 * QWEN_GDN_KEY_HEADS * QWEN_GDN_HEAD + value_dim;
    let qsa_layers = u64::from(shape.n_full_attn_count);
    let gdn_layers = u64::from(shape.n_layer).saturating_sub(qsa_layers);

    let embedded = p * (SIZEOF_I32 + hidden * SIZEOF_F32);
    let logits = 2 * u64::from(shape.n_vocab) * SIZEOF_F32;
    let streams = p.next_multiple_of(AGNES_STREAM_ROWS) * width * SIZEOF_U16;
    let codes = agnes_codes_bytes(hidden, p) + agnes_codes_bytes(inner, p);
    let rows = p * (hc * SIZEOF_F32 + 3 * hidden * SIZEOF_U16 + AGNES_ROOM_ROW) + AGNES_ROOM_PAD;
    let ngrams = AGNES_NGRAM_ROWS * (hidden * SIZEOF_U16 + (2 * hidden + 7 * width) * SIZEOF_F32)
        + p * 2 * (1 + QWEN_PLE_HOST_ID_LANES) * SIZEOF_U64
        + width * QWEN_PLE_CONV_TAPS * SIZEOF_F32;
    let recurrent = conv_dim * u64::from(shape.n_ssm_conv) + value_dim * QWEN_GDN_HEAD;
    let history = QWEN_GRAPH_RATIO * index_row * SIZEOF_F32
        + ctx / QWEN_GRAPH_RATIO * (index_row + SIZEOF_F32)
        + ctx * qwen_kv_row_bytes(shape);

    embedded
        + logits
        + streams
        + codes
        + rows
        + ngrams
        + gdn_layers * recurrent * SIZEOF_F32
        + qsa_layers * history
}

// C `agnes_drafts_bytes`: what each graph drafts with.
fn agnes_draft_bytes(shape: Shape, p: u64) -> u64 {
    const ROWS: u64 = 8;
    const WINDOW: u64 = 2048;
    const RING: u64 = 4096;
    const SLICE: u64 = 512;
    const TAPS: u64 = 5;
    const KV_ROW: u64 = 5 * 2 * 1024 * SIZEOF_U16;
    const ROOM: u64 = 2_637_824;
    const SELECTOR: u64 = 256 + 2 * 16;
    let hidden = u64::from(shape.n_embd);
    let slice = p.min(SLICE);
    let qsa_layers = u64::from(shape.n_full_attn_count);
    let gdn_layers = u64::from(shape.n_layer).saturating_sub(qsa_layers);
    let qkv = (2 * QWEN_GDN_KEY_HEADS + QWEN_GDN_VALUE_HEADS) * QWEN_GDN_HEAD;
    let index = u64::from(shape.n_indexer_head + 1) * u64::from(shape.n_indexer_head_dim);

    let past = RING * KV_ROW + agnes_codes_bytes(TAPS * hidden, p.min(WINDOW));
    let rows = slice * (KV_ROW + hidden * SIZEOF_F32) + agnes_codes_bytes(hidden, slice);
    let block =
        ROOM + 2 * hidden * SIZEOF_U16 + ROWS * (SELECTOR + u64::from(shape.n_vocab)) * SIZEOF_F32;
    let trial = ROWS
        * (gdn_layers * (qkv * SIZEOF_U16 + 2 * QWEN_GDN_VALUE_HEADS * SIZEOF_F32)
            + qsa_layers * index * SIZEOF_U16)
        + hidden * u64::from(shape.n_hc) * QWEN_PLE_CONV_TAPS * SIZEOF_F32;
    past + rows + block + trial
}

// C `ds4_agnes_codes_bytes`.
fn agnes_codes_bytes(columns: u64, rows: u64) -> u64 {
    rows.div_ceil(AGNES_CODE_TOKENS) * (columns / AGNES_CODE_COLUMNS) * AGNES_CODE_STAGE
}

// C `qwen4exp_graph_bytes_estimate`. Each continuous bank owns one copy.
fn qwen_graph_bytes(shape: Shape, ctx: u32, cap: u32) -> u64 {
    if ctx < 4 || cap == 0 || cap > ctx {
        return 0;
    }
    let p = u64::from(cap);
    let ctx = u64::from(ctx);
    let agnes = shape.variant == Variant::Agnes31ProVq;
    if agnes && agnes_graph() {
        return agnes_graph_bytes(shape, ctx, p);
    }
    let hidden = u64::from(shape.n_embd);
    let hc = u64::from(shape.n_hc);
    let width = hidden.saturating_mul(hc);
    let blocks = ctx / QWEN_GRAPH_RATIO;
    let selected_blocks = blocks.min(QWEN_GRAPH_SELECTED_BLOCKS_MAX);
    let selected_tokens = u64::from(shape.n_indexer_top_k).saturating_add(QWEN_GRAPH_RATIO - 1);
    let index_q =
        u64::from(shape.n_indexer_head).saturating_mul(u64::from(shape.n_indexer_head_dim));
    let index_qk = index_q.saturating_add(u64::from(shape.n_indexer_head_dim));
    let q = u64::from(shape.n_head).saturating_mul(u64::from(shape.n_head_dim));
    let kv = u64::from(shape.n_head_kv).saturating_mul(u64::from(shape.n_head_dim));
    let key_dim = QWEN_GDN_KEY_HEADS.saturating_mul(QWEN_GDN_HEAD);
    let value_dim = QWEN_GDN_VALUE_HEADS.saturating_mul(QWEN_GDN_HEAD);
    let conv_dim = key_dim.saturating_mul(2).saturating_add(value_dim);
    let qsa_layers = u64::from(shape.n_full_attn_count);
    let gdn_layers = u64::from(shape.n_layer).saturating_sub(qsa_layers);
    let score_rows = u64::from(qwen_qsa_score_rows(cap));

    let mut bytes = 0u64;
    bytes = bytes.saturating_add(p.saturating_mul(SIZEOF_I32));
    bytes = bytes.saturating_add(
        p.saturating_mul(
            hidden
                .saturating_add(width.saturating_mul(2))
                .saturating_add(hidden),
        )
        .saturating_mul(SIZEOF_F32),
    );
    bytes = bytes.saturating_add(
        2u64.saturating_mul(u64::from(shape.n_vocab))
            .saturating_mul(SIZEOF_F32),
    );
    bytes = bytes.saturating_add(
        p.saturating_mul(
            width
                .saturating_mul(2)
                .saturating_add(QWEN_GRAPH_LOWRANK)
                .saturating_add(hidden)
                .saturating_add(hc.saturating_mul(2)),
        )
        .saturating_mul(SIZEOF_F32),
    );
    bytes = bytes.saturating_add(p.saturating_mul(hidden).saturating_mul(SIZEOF_U16));
    bytes = bytes.saturating_add(
        p.saturating_mul(
            hidden
                .saturating_mul(2)
                .saturating_add(width.saturating_mul(6)),
        )
        .saturating_mul(SIZEOF_F32),
    );
    bytes = bytes.saturating_add(width.saturating_mul(9).saturating_mul(SIZEOF_F32));
    bytes = bytes.saturating_add(
        p.saturating_mul(1 + QWEN_PLE_HOST_ID_LANES)
            .saturating_mul(SIZEOF_U64),
    );
    bytes = bytes.saturating_add(
        p.saturating_mul(
            conv_dim
                .saturating_mul(2)
                .saturating_add(value_dim.saturating_mul(3))
                .saturating_add(QWEN_GDN_VALUE_HEADS.saturating_mul(4)),
        )
        .saturating_mul(SIZEOF_F32),
    );
    bytes = bytes.saturating_add(
        gdn_layers
            .saturating_mul(
                conv_dim.saturating_mul(4).saturating_add(
                    QWEN_GDN_VALUE_HEADS
                        .saturating_mul(QWEN_GDN_HEAD)
                        .saturating_mul(QWEN_GDN_HEAD),
                ),
            )
            .saturating_mul(SIZEOF_F32),
    );
    bytes = bytes.saturating_add(
        p.saturating_mul(
            index_qk
                .saturating_add(index_q)
                .saturating_add(q.saturating_mul(5))
                .saturating_add(kv.saturating_mul(2)),
        )
        .saturating_mul(SIZEOF_F32),
    );
    bytes = bytes.saturating_add(
        qwen_block_score_rows(shape, cap, blocks)
            .saturating_mul(blocks)
            .saturating_mul(SIZEOF_F32),
    );
    bytes = bytes.saturating_add(p.saturating_mul(selected_blocks).saturating_mul(SIZEOF_U32));
    bytes = bytes.saturating_add(p.saturating_mul(selected_tokens).saturating_mul(SIZEOF_I32));
    bytes = bytes.saturating_add(p.saturating_mul(SIZEOF_U32));
    bytes = bytes.saturating_add(
        score_rows
            .saturating_mul(u64::from(shape.n_head))
            .saturating_mul(selected_tokens)
            .saturating_mul(SIZEOF_F32),
    );
    // Agnes keeps raw index keys for one chunk and the block left open.
    let raw_rows = if agnes { p + QWEN_GRAPH_RATIO } else { ctx };
    bytes = bytes.saturating_add(
        qsa_layers.saturating_mul(
            raw_rows
                .saturating_add(blocks)
                .saturating_mul(u64::from(shape.n_indexer_head_dim))
                .saturating_mul(SIZEOF_F32)
                .saturating_add(ctx.saturating_mul(qwen_kv_row_bytes(shape))),
        ),
    );
    bytes = bytes.saturating_add(
        p.saturating_mul(u64::from(shape.n_expert))
            .saturating_mul(SIZEOF_F32),
    );
    bytes = bytes.saturating_add(
        p.saturating_mul(u64::from(shape.n_expert_used))
            .saturating_mul(2)
            .saturating_mul(SIZEOF_F32),
    );
    let routed = if agnes {
        hidden + hidden / AGNES_ROW_SCALE_CHANNELS
    } else {
        (u64::from(shape.n_ff_exp) * 3 + hidden) * SIZEOF_F32
    };
    bytes = bytes.saturating_add(
        p.saturating_mul(u64::from(shape.n_expert_used))
            .saturating_mul(routed),
    );
    bytes.saturating_add(
        p.saturating_mul(
            u64::from(shape.n_ff_shexp)
                .saturating_mul(3)
                .saturating_add(hidden),
        )
        .saturating_mul(SIZEOF_F32),
    )
}

// C `qwen4exp_qsa_state_alloc` for one MTP QSA layer (`mtp_qsa_state`).
fn qwen_qsa_state_bytes(shape: Shape, ctx: u32) -> u64 {
    let ctx = u64::from(ctx);
    let index = u64::from(shape.n_indexer_head_dim);
    let kv = u64::from(shape.n_head_kv).saturating_mul(u64::from(shape.n_head_dim));
    let blocks = ctx / QWEN_GRAPH_RATIO;
    ctx.saturating_mul(index)
        .saturating_add(blocks.saturating_mul(index))
        .saturating_add(ctx.saturating_mul(kv).saturating_mul(2))
        .saturating_mul(SIZEOF_F32)
}

// C `qwen4exp_graph_mtp_enable`: extra QSA + capacity hidden + pending HC.
fn qwen_mtp_enable_bytes(shape: Shape, ctx: u32, cap: u32) -> u64 {
    let width = u64::from(shape.n_embd).saturating_mul(u64::from(shape.n_hc));
    let hidden = u64::from(cap)
        .saturating_mul(width)
        .saturating_mul(SIZEOF_F32);
    let pending = width.saturating_mul(SIZEOF_F32);
    qwen_qsa_state_bytes(shape, ctx)
        .saturating_add(hidden)
        .saturating_add(pending)
}

fn qwen_checkpoint_slot_bytes(shape: Shape) -> u64 {
    let width = u64::from(shape.n_embd).saturating_mul(u64::from(shape.n_hc));
    let ple = width
        .saturating_mul(QWEN_PLE_CONV_TAPS)
        .saturating_mul(SIZEOF_F32);
    let key_dim = QWEN_GDN_KEY_HEADS.saturating_mul(QWEN_GDN_HEAD);
    let value_dim = QWEN_GDN_VALUE_HEADS.saturating_mul(QWEN_GDN_HEAD);
    let conv_dim = key_dim.saturating_mul(2).saturating_add(value_dim);
    let conv = conv_dim
        .saturating_mul(u64::from(shape.n_ssm_conv.max(1)))
        .saturating_mul(SIZEOF_F32);
    let recurrent = QWEN_GDN_VALUE_HEADS
        .saturating_mul(QWEN_GDN_HEAD)
        .saturating_mul(QWEN_GDN_HEAD)
        .saturating_mul(SIZEOF_F32);
    let gdn_layers = u64::from(shape.n_layer.saturating_sub(shape.n_full_attn_count));
    // Agnes also copies each QSA layer's open index block.
    let open = if shape.variant == Variant::Agnes31ProVq {
        QWEN_GRAPH_RATIO * u64::from(shape.n_indexer_head_dim) * SIZEOF_F32
    } else {
        0
    };
    ple.saturating_add(gdn_layers.saturating_mul(conv.saturating_add(recurrent)))
        .saturating_add(u64::from(shape.n_full_attn_count).saturating_mul(open))
}

fn qwen_checkpoint_pool_bytes(shape: Shape) -> u64 {
    qwen_checkpoint_slot_bytes(shape).saturating_mul(CHECKPOINT_SLOTS)
}

// C step37_ckpt_init: 32 slots of sliding-window KV, plus MTP windows/state.
fn step_checkpoint_slot_bytes(shape: Shape, mtp_on: bool) -> u64 {
    let period = shape.n_swa_period.max(1);
    let sliding = (0..shape.n_layer)
        .filter(|il| !il.is_multiple_of(period))
        .count() as u64;
    let window = u64::from(shape.n_swa.max(1));
    let row =
        2 * u64::from(shape.n_head_kv.max(1)) * u64::from(shape.n_head_dim.max(1)) * SIZEOF_U16;
    let mut slot = sliding.saturating_mul(window).saturating_mul(row);
    if mtp_on {
        let pred = u64::from(shape.n_nextn_predict.max(1));
        let state = u64::from(shape.n_embd).saturating_mul(SIZEOF_F32);
        slot = slot
            .saturating_add(pred.saturating_mul(window.saturating_mul(row).saturating_add(state)));
    }
    slot
}

fn step_checkpoint_pool_bytes(shape: Shape, mtp_on: bool) -> u64 {
    step_checkpoint_slot_bytes(shape, mtp_on).saturating_mul(CHECKPOINT_SLOTS)
}

// C `g->state_bytes`: KDA layers only (il % 4 != 0). 32 copies in the slab.
fn solar_checkpoint_slot_bytes(shape: Shape) -> u64 {
    let kda_dim = u64::from(shape.n_head).saturating_mul(u64::from(shape.n_kda_head_dim.max(1)));
    let recurrent = u64::from(shape.n_head)
        .saturating_mul(u64::from(shape.n_kda_head_dim.max(1)))
        .saturating_mul(u64::from(shape.n_kda_head_dim.max(1)))
        .saturating_mul(SIZEOF_F32);
    let conv = kda_dim
        .saturating_mul(u64::from(shape.n_ssm_conv.max(1)))
        .saturating_mul(SIZEOF_F32);
    let per = recurrent.saturating_add(conv.saturating_mul(3));
    let n_kda = (0..shape.n_layer).filter(|il| il % 4 != 0).count() as u64;
    per.saturating_mul(n_kda)
}

fn solar_checkpoint_pool_bytes(shape: Shape) -> u64 {
    solar_checkpoint_slot_bytes(shape).saturating_mul(CHECKPOINT_SLOTS)
}

// C `ling3vl_memory` raw_bytes: only the 7 MLA blocks hold a per-token latent
// cache; the 35 recurrent blocks own a context-free tile and three conv rings.
fn ling_state_bytes(s: Shape) -> u64 {
    let kda_dim = u64::from(s.n_head).saturating_mul(u64::from(s.n_kda_head_dim.max(1)));
    let per = kda_dim
        .saturating_mul(u64::from(s.n_kda_head_dim.max(1)))
        .saturating_add(3 * kda_dim * u64::from(s.n_ssm_conv.max(1)))
        .saturating_mul(SIZEOF_F32);
    per.saturating_mul(ling_kda_layers(s))
}

fn ling_kda_layers(s: Shape) -> u64 {
    (0..s.n_layer)
        .filter(|il| ling3vl::layer_is_kda(*il))
        .count() as u64
}

// C `ling3vl_graph_alloc` control_pool: conv weights, decay, dt_bias and
// o_norm for each KDA block. Uploaded once; not part of the checkpoint slab.
fn ling_control_bytes(s: Shape) -> u64 {
    let heads = u64::from(s.n_head);
    let kda_head = u64::from(s.n_kda_head_dim.max(1));
    let kda_dim = heads.saturating_mul(kda_head);
    let conv = kda_dim
        .saturating_mul(u64::from(s.n_ssm_conv.max(1)))
        .saturating_mul(SIZEOF_F32);
    (conv.saturating_mul(3)
        + heads.saturating_mul(SIZEOF_F32)
        + kda_dim.saturating_mul(SIZEOF_F32)
        + kda_head.saturating_mul(SIZEOF_F32))
    .saturating_mul(ling_kda_layers(s))
}

fn ling_latent_bytes(s: Shape, ctx: u64) -> u64 {
    let row = u64::from(s.n_kv_lora).saturating_add(u64::from(s.n_rot));
    let mla = u64::from(s.n_layer).saturating_sub(ling_kda_layers(s));
    mla.saturating_mul(ctx)
        .saturating_mul(row)
        .saturating_mul(SIZEOF_U16)
}

// C `ling3vl_memory` scratch_bytes: one complete graph per bank, so two banks
// price two workspaces rather than one shared scratch.
fn ling_graph_bytes(s: Shape, native: u32) -> u64 {
    let pc = u64::from(native);
    let hidden = u64::from(s.n_embd);
    let heads = u64::from(s.n_head);
    let kda_head = u64::from(s.n_kda_head_dim.max(1));
    let kda_dim = heads * kda_head;
    let q_dim = heads * u64::from(s.n_key_mla);
    let latent = heads * u64::from(s.n_kv_lora);
    let kv_row = u64::from(s.n_kv_lora) + u64::from(s.n_rot);
    let used = u64::from(s.n_expert_used);
    let ff = u64::from(s.n_ff_exp);
    let common = 5 * hidden
        + 2 * q_dim
        + 2 * kda_dim
        + 3 * u64::from(s.n_ff_dense)
        + 3 * ff
        + u64::from(s.n_expert)
        + 2 * used
        + 3 * used * ff
        + used * hidden;
    let family = kv_row + u64::from(s.n_kv_lora) + 2 * latent + 2 * kda_dim + 2 * heads + 4;
    let pairs = u64::from(s.n_rot) / 2;
    (pc * (common + family) + pairs + u64::from(s.n_vocab)) * SIZEOF_F32
        + kda_prefill_scratch_bytes(pc, heads, kda_head)
        + ling_control_bytes(s)
}

// C `ling3vl_ckpt_init`: 32 slots of the recurrent state, reserved and mapped
// on demand. The latent caches need no slot; they are append-only.
fn ling_checkpoint_pool_bytes(s: Shape) -> u64 {
    ling_state_bytes(s).saturating_mul(CHECKPOINT_SLOTS)
}

// C `ling3vl_session_bytes` vision terms: the ViT workspace for a full
// 16,384-patch budget plus the F32 projected-row plane the session fills.
// Images run on the serial lane, so this is reserved once, not per bank.
// When banks stay live, fill_quote_facts adds one language graph on top.
fn ling_media_bytes(s: Shape, ctx: u64) -> u64 {
    let patches = u64::from(LING_MEDIA_ROWS);
    let tower = patches
        * (u64::from(3 * ling3vl::VISION_PATCH * ling3vl::VISION_PATCH)
            + 6 * ling3vl::VISION_EMBED
            + ling3vl::VISION_FF
            + 10)
        + patches / 4 * u64::from(s.n_embd);
    let rows = ctx.min(u64::from(LING_MEDIA_ROWS));
    (tower + rows * u64::from(s.n_embd)) * SIZEOF_F32
}

// C `ling32_media_bytes`: the BF16 feature rows and the host's frame bytes at
// the request row limit, and what the tower needs for its largest frame pair (a
// one-frame clip at 2304 x 4096, its MLP in 4,096-patch chunks) past the row
// buffers it borrows from the graph.
fn ling32_media_bytes(s: Shape, ctx: u64, native: u32) -> u64 {
    let width = u64::from(s.n_embd);
    let frame = u64::from(3 * ling3vl::VISION_PATCH * ling3vl::VISION_PATCH);
    let rows = ctx.min(u64::from(crate::ling32_media::Limits::of(s.variant).rows));
    rows * (width * SIZEOF_U16 + 4 * 2 * frame)
        + ling32_tower_extra(width, frame, ling31_row_bytes(s, u64::from(native)))
}

// C `ling3vl_pair_extra` for GB10's fused tower (BF16 norm rows, a chunk of
// QKV rows): each buffer lies in the borrowed row slab while it still fits.
fn ling32_tower_extra(width: u64, frame: u64, slab: u64) -> u64 {
    const PATCHES: u64 = 36_864;
    const FF_ROWS: u64 = 4_096;
    const ALIGN: u64 = 256;
    let hidden = PATCHES * ling3vl::VISION_EMBED;
    let buffers = [
        2 * PATCHES * frame,
        3 * 256 * SIZEOF_F32,
        hidden * SIZEOF_F32,
        hidden * SIZEOF_U16,
        FF_ROWS * 3 * ling3vl::VISION_EMBED * SIZEOF_F32,
        FF_ROWS * ling3vl::VISION_FF * SIZEOF_F32,
        hidden * SIZEOF_F32,
        PATCHES / 4 * width * SIZEOF_F32,
        PATCHES * 4 * SIZEOF_U32,
        PATCHES * 4 * SIZEOF_F32,
        PATCHES * SIZEOF_U32,
        PATCHES * SIZEOF_U32,
        PATCHES * SIZEOF_U32,
        PATCHES * SIZEOF_U32,
    ];
    let (mut room, mut extra) = (slab, 0);
    for bytes in buffers {
        let bytes = bytes.next_multiple_of(ALIGN);
        match room.checked_sub(bytes) {
            Some(left) => room = left,
            None => extra += bytes,
        }
    }
    extra
}

// Native checkpoints contain only SWA windows; full prefixes stay in the bank.
fn motif_checkpoint_pool_bytes(shape: Shape) -> u64 {
    let sliding = (0..shape.n_layer)
        .filter(|&il| !motif_layer_is_full(shape, il))
        .count() as u64;
    sliding
        .saturating_mul(u64::from(shape.n_swa))
        .saturating_mul(motif_kv_row_bytes(shape))
        .saturating_mul(CHECKPOINT_SLOTS)
}

// Same gate as apply_env publishing DS4_SERVER_FORK_PARTIAL=1.
// EXAONE LLLG snapshots contain the 36 local GQA windows; global layers
// stay in the source bank. The appended MTP block is not executed here.
fn exaone_checkpoint_bytes(shape: Shape, ctx: u64) -> u64 {
    if shape.variant != Variant::Kexaone236B || shape.n_swa_period == 0 {
        return 0;
    }
    let n_exec = shape.n_layer.saturating_sub(shape.n_nextn_predict);
    let local = (0..n_exec)
        .filter(|il| il % shape.n_swa_period != shape.n_swa_period - 1)
        .count() as u64;
    local
        * ctx.min(u64::from(shape.n_swa))
        * 2
        * u64::from(shape.n_head_kv)
        * u64::from(shape.n_head_dim)
        * SIZEOF_U16
        * CHECKPOINT_SLOTS
}

// dots3 snapshots only local MLA latent/RoPE windows. Full MLA and F32
// indexer keys remain in the source bank; the MTP block owns no state.
fn dots3_checkpoint_bytes(shape: Shape, ctx: u64) -> u64 {
    let local = (0..shape.n_layer.saturating_sub(shape.n_nextn_predict))
        .filter(|il| *il != 0 && (shape.n_swa_period == 0 || il % shape.n_swa_period != 1))
        .count() as u64;
    local
        * ctx.min(u64::from(shape.n_swa))
        * u64::from(shape.n_swa_kv_lora + shape.n_rot)
        * SIZEOF_U16
        * CHECKPOINT_SLOTS
}

// C mimo2_memory for the artifact: the VQ release swaps the routed rows for
// its own expert runtime.
fn mimo_context_bytes(variant: Variant, ctx: u32, cap: u32) -> u64 {
    if variant == Variant::Mimo26FlashVq {
        return crate::mimo2::vq_context_bytes(ctx, cap).unwrap_or(0);
    }
    crate::mimo2::context_bytes(ctx, cap).unwrap_or(0)
}

fn mimo_checkpoint_pool_bytes() -> u64 {
    let slot = (0..crate::mimo2::TRUNK_LAYERS)
        .filter_map(crate::mimo2::Mimo2Layer::new)
        .filter(|layer| layer.sliding_window().is_some())
        .map(|layer| {
            u64::from(crate::mimo2::SWA_WINDOW) * u64::from(layer.kv_heads()) * (192 + 128) * 2
        })
        .sum::<u64>();
    slot * MIMO_CHECKPOINT_SLOTS
}

fn quote_partial(req: &ServingRequest, caps: ServingCaps, facts: &EngineFacts) -> bool {
    if caps.reuse != ReuseKind::Partial
        || (req.prefix_reuse == PrefixReuse::Auto && caps.reuse_support != Support::Qualified)
    {
        return false;
    }
    match req.prefix_reuse {
        PrefixReuse::Off | PrefixReuse::Exact => false,
        PrefixReuse::Partial | PrefixReuse::Auto => {
            quote_bank_lane(req, caps, facts) && facts.partial_reuse != Some(false)
        }
    }
}

fn quote_bank_lane(req: &ServingRequest, caps: ServingCaps, facts: &EngineFacts) -> bool {
    req.lane != LaneMode::Serial
        && facts.cont_lane != Some(false)
        && quote_batch_alloc(req, caps, facts)
}

fn quote_serial_draft(req: &ServingRequest, caps: ServingCaps, facts: &EngineFacts) -> bool {
    req.backend == Backend::Cuda
        && (req.mtp_mode == MtpMode::On
            || (req.mtp_mode == MtpMode::Auto && caps.mtp_support == Support::Qualified))
        && req.mtp_draft.unwrap_or(caps.default_draft()) >= caps.spec_draft_min
        && !quote_bank_lane(req, caps, facts)
}

// Static coalescing still creates banks when the continuous driver is off.
fn quote_batch_alloc(req: &ServingRequest, caps: ServingCaps, facts: &EngineFacts) -> bool {
    if req.backend != Backend::Cuda
        || caps.banks == BankLane::Serial
        || (matches!(caps.family, ModelFamily::Glm53Vq | ModelFamily::Hy4)
            && facts.cont_lane == Some(false))
    {
        return false;
    }

    let want = match req.max_seqs {
        MaxSeqs::Off => {
            return false;
        }
        MaxSeqs::Auto => match caps.banks {
            BankLane::Serial | BankLane::OptIn => 1,
            BankLane::Persistent => caps.qualified_banks.unwrap_or(DEFAULT_MAX_SEQS),
        },
        MaxSeqs::Fixed(n) => n,
    };
    let width = facts.banks_fitted.unwrap_or(want).min(want);

    if caps.family == ModelFamily::Mimo2 {
        // Serial speculation skips native bank fitting, including at width one.
        let serial = width < 2 || req.lane == LaneMode::Serial || facts.cont_lane == Some(false);
        let mtp = req.mtp_mode == MtpMode::On
            || (req.mtp_mode == MtpMode::Auto && caps.mtp_support == Support::Qualified);
        let draft = req.mtp_draft.unwrap_or(caps.spec_draft_min);
        return !(serial && mtp && draft >= caps.spec_draft_min);
    }

    // Explicit Naive width one still allocates a partial-restore bank.
    caps.banks != BankLane::OptIn
        || width >= 2
        || (caps.family == ModelFamily::NaiveN05 && req.max_seqs == MaxSeqs::Fixed(1) && width == 1)
}

// C kv_cache_init + cpu_decode_scratch_init + the session logits row.
fn deepseek_cpu_bytes(s: Shape, ctx: u64) -> (u64, u64) {
    let dim = u64::from(s.n_head_dim);
    let index = u64::from(s.n_indexer_head_dim);
    let raw = u64::from(s.n_swa).min(ctx).max(1);
    let mut cache = u64::from(s.n_layer) * raw * dim * SIZEOF_F32;
    for il in 0..s.n_layer {
        let ratio = deepseek_comp_ratio(s, il);
        if ratio == 0 {
            continue;
        }
        let cap = ctx / ratio + 2;
        let coff = if ratio == 4 { 2 } else { 1 };
        let width = dim + if ratio == 4 { index } else { 0 };
        cache += (cap * width + 2 * coff * coff * width * ratio) * SIZEOF_F32;
    }
    let hidden = u64::from(s.n_embd);
    let hc = u64::from(s.n_hc);
    let q = u64::from(s.n_head) * dim;
    let ff = u64::from(s.n_ff_exp);
    let used = u64::from(s.n_expert_used);
    let comp = ctx / 4 + 2;
    let floats = 11 * hidden
        + 6 * hc * hidden
        + 2 * q
        + 2 * u64::from(s.n_lora_q)
        + 8 * dim
        + index
        + u64::from(s.n_out_group) * u64::from(s.n_lora_o)
        + raw
        + 2 * comp
        + u64::from(s.n_indexer_head) * (index + 1)
        + (3 + used) * ff
        + 2 * hc
        + u64::from(s.n_vocab);
    // block_q8_K is 292 bytes for 256 values; q8_xq uses 32 bytes + F32 scale.
    let quant = (hidden / 256 + used * (ff / 256)) * 292 + q.div_ceil(32) * 36;
    (cache, floats * SIZEOF_F32 + comp + quant)
}

// CPU prefill holds full-prompt HC rows, independent of the GPU native cap.
// Bound the attention and FFN peaks, including optional parallel-prefix masks
// and all 32 native workers. Per-worker decode scratch conservatively covers
// the smaller token/compressor/indexer temporaries across CPU debug paths.
fn deepseek_cpu_prefill(s: Shape, ctx: u64, decode: u64) -> u64 {
    let hidden = u64::from(s.n_embd);
    let hc = u64::from(s.n_hc);
    let dim = u64::from(s.n_head_dim);
    let q = u64::from(s.n_head) * dim;
    let rank = u64::from(s.n_lora_q);
    let ff = u64::from(s.n_ff_exp);
    let used = u64::from(s.n_expert_used);
    // layer_grouped_out_batch uses eight groups of rank 1024 on CPU.
    let low = 8 * 1024;
    let attn_row = 3 * hidden + hc * hidden + 2 * rank + 2 * q + 2 * dim + hc + hc * hc + low;
    let attn = ctx
        * (attn_row * SIZEOF_F32
            + q.max(hidden).max(rank).max(low).div_ceil(32) * 36
            + (ctx / 4 + 2).div_ceil(8)
            + 5);
    let ffn_rows = ctx * (4 * hidden + hc + hc * hc) * SIZEOF_F32;
    let shared = ctx * (3 * ff * SIZEOF_F32 + hidden.max(ff).div_ceil(32) * 36);
    // Routed batch holds selected/weight/pairs/ids, F32 mid and Q8_K mirrors.
    let routed = ctx.min(CPU_FFN_BATCH_MAX)
        * (used * (ff * SIZEOF_F32 + 20) + (hidden / 256 + used * (ff / 256)) * 292);
    let ffn = ffn_rows + shared.max(routed).max(ctx * hidden * SIZEOF_F32);
    3 * ctx * hc * hidden * SIZEOF_F32 + attn.max(ffn) + CPU_MAX_THREADS * decode
}

// C metal_graph_alloc_bytes_estimate, including its initial cache set and
// 96 MiB allocator slack. Price both CUDA packed mirrors conservatively:
// native may refuse them when VMM is unavailable. F32 also bounds Metal F16.
fn deepseek_graph_bytes(s: Shape, ctx: u64, native: u32) -> u64 {
    let pc = u64::from(native);
    let dim = u64::from(s.n_head_dim);
    let index_dim = u64::from(s.n_indexer_head_dim);
    let hidden = u64::from(s.n_embd);
    let heads = u64::from(s.n_head);
    let hc = u64::from(s.n_hc);
    let groups = u64::from(s.n_out_group);
    let used = u64::from(s.n_expert_used);
    let ff = u64::from(s.n_ff_exp);
    let row = 4 * hc * hidden
        + 2 * (2 * hc + hc * hc)
        + 7 * hidden
        + 2 * u64::from(s.n_lora_q)
        + 2 * heads * dim
        + 2 * dim
        + 4 * dim.max(index_dim)
        + u64::from(s.n_indexer_head) * (index_dim + 1)
        + groups * u64::from(s.n_lora_o)
        + dim * (heads / groups)
        + u64::from(s.n_lora_o)
        + 3 * ff
        + 2 * u64::from(s.n_expert)
        + 3 * used * ff
        + used * hidden;
    let (cache, state) = deepseek_cache_bytes(s, ctx, native);
    let bytes = cache + 2 * state;
    // C metal_graph_score_bytes: score rows up to DS4_INDEX_SCORE_CELLS and
    // the one mask row.
    let keys = ctx / 4 + 2;
    let score_rows = (4096 * (65_536 / 4 + 2) / keys).min(pc);
    // Flash and Pro cover these with their F32 caches: per row the packed index
    // queries and two F16 norms; then the longest layer, unpacked for decode
    // and as F16 for prefill's tiles (C metal_graph_sticky_estimate).
    let small = if s.variant == Variant::Intellect4 {
        let query = index_dim / 2 + index_dim / 32 * SIZEOF_F32;
        let unpacked = u64::from(deepseek_switch_on("DS4_CUDA_FP8_KV")) * SIZEOF_F32;
        pc * (u64::from(s.n_indexer_head) * query + 2 * hidden * SIZEOF_U16)
            + ctx / 4 * dim * (unpacked + SIZEOF_U16)
    } else {
        0
    };
    bytes
        + small
        + (keys * (score_rows + 1)
            + u64::from(s.n_indexer_top_k) * pc
            + 129 * u64::from(s.n_vocab)
            + pc * row)
            * SIZEOF_F32
        + (96 << 20)
}

// C ds4_cuda_fp8_kv_enabled and its siblings: on unless switched off.
fn deepseek_switch_on(key: &str) -> bool {
    let value = std::env::var(key).unwrap_or_default();
    !(value.starts_with('0')
        || matches!(
            value.as_str(),
            "off" | "OFF" | "no" | "NO" | "false" | "FALSE"
        ))
}

// C ds4_batch_vmm_comp_enabled: eager slabs map every page, and native then
// refuses the packed primaries too.
fn deepseek_eager_slabs() -> bool {
    std::env::var("DS4_BATCH_VMM_COMP").as_deref() == Ok("0")
        || env_nonnegative_mb("DS4_BATCH_SLAB_POISON").unwrap_or(0) >= 1
}

// Memory that `key` leaves reserved but never mapped. INTELLECT-4 is measured
// on this price; Flash and Pro keep the conservative one.
fn deepseek_unmapped(s: Shape, key: &str) -> bool {
    s.variant == Variant::Intellect4 && !deepseek_eager_slabs() && deepseek_switch_on(key)
}

// F32 bytes per element beside a packed primary.
fn deepseek_f32_bytes(s: Shape, key: &str) -> u64 {
    if deepseek_unmapped(s, key) {
        0
    } else {
        SIZEOF_F32
    }
}

// Cache mirrors use the same conservative policy as the shared graph.
// Return cache bytes and one compressor state plane for slab-depth accounting.
fn deepseek_cache_bytes(s: Shape, ctx: u64, native: u32) -> (u64, u64) {
    let dim = u64::from(s.n_head_dim);
    let index_dim = u64::from(s.n_indexer_head_dim);
    let comp_f32 = dim * deepseek_f32_bytes(s, "DS4_CUDA_FP8_KV");
    let index_f32 = index_dim * deepseek_f32_bytes(s, "DS4_CUDA_FP4_INDEX");
    let raw = deepseek_raw_cap(s, ctx, native);
    let mut cache = u64::from(s.n_layer) * raw * dim * SIZEOF_F32;
    let mut state = 0;
    let packed = dim - u64::from(s.n_rot)
        + u64::from(s.n_rot) * SIZEOF_F32
        + (dim - u64::from(s.n_rot)) / 64 * SIZEOF_F32;
    for il in 0..s.n_layer {
        let ratio = deepseek_comp_ratio(s, il);
        if ratio == 0 {
            continue;
        }
        let cap = ctx / ratio + 2;
        let coff = if ratio == 4 { 2 } else { 1 };
        cache += cap * (comp_f32 + packed);
        state += coff * coff * dim * ratio * SIZEOF_F32;
        if ratio == 4 {
            cache += cap * (index_f32 + index_dim / 2 + index_dim / 32 * SIZEOF_F32);
            state += coff * coff * index_dim * ratio * SIZEOF_F32;
        }
    }
    (cache, state)
}

// C ds4_batch_slabs_bank_bytes, full-depth cache capacity (vmm_comp=false).
// Four rollback depths are always allocated, independent of MTP/reuse mode.
fn deepseek_bank_bytes(s: Shape, ctx: u64, native: u32) -> u64 {
    let (cache, state) = deepseek_cache_bytes(s, ctx, native);
    cache + (2 + 2 * 4) * state
}

// Match native's max(virtual capacity, banded active-page envelope). CUDA
// uses separate slab reservations; only banks inside one slab share pages.
// Spark's 2 MiB pages conservatively cover devices with smaller VMM pages.
fn deepseek_page_extra(s: Shape, ctx: u64, banks: u64) -> u64 {
    if deepseek_eager_slabs() {
        return 0;
    }
    let dim = u64::from(s.n_head_dim);
    let index = u64::from(s.n_indexer_head_dim);
    let comp_f32 = dim * deepseek_f32_bytes(s, "DS4_CUDA_FP8_KV");
    let index_f32 = index * deepseek_f32_bytes(s, "DS4_CUDA_FP4_INDEX");
    let packed = dim - u64::from(s.n_rot) + u64::from(s.n_rot) * SIZEOF_F32;
    let comp_row = if deepseek_switch_on("DS4_CUDA_FP8_KV") {
        packed
    } else {
        dim * SIZEOF_F32
    };
    let index_row = if deepseek_switch_on("DS4_CUDA_FP4_INDEX") {
        index / 2
    } else {
        index * SIZEOF_F32
    };
    let page = 2 * MIB;
    let mut virtual_bytes = 0;
    let mut page_bytes = 0;
    for il in 0..s.n_layer {
        let ratio = deepseek_comp_ratio(s, il);
        if ratio == 0 {
            continue;
        }
        let rows = banks * (ctx / ratio + 2);
        virtual_bytes += rows * (comp_f32 + packed);
        page_bytes += (rows * comp_row).div_ceil(page) * page;
        if ratio == 4 {
            virtual_bytes += rows * (index_f32 + index / 2);
            page_bytes += (rows * index_row).div_ceil(page) * page;
        }
    }
    let band = env_nonnegative_mb("DS4_CONT_ADMIT_BAND_X1024")
        .filter(|n| *n > 0)
        .unwrap_or(1045)
        .clamp(1024, 2048);
    (page_bytes * band)
        .div_ceil(1024)
        .saturating_sub(virtual_bytes)
}

fn deepseek_mtp_bank_bytes(s: Shape, ctx: u64, native: u32) -> u64 {
    let raw = deepseek_raw_cap(s, ctx, native) * u64::from(s.n_head_dim);
    let hc = u64::from(s.n_hc) * u64::from(s.n_embd);
    (raw + 7 * hc + 3 * u64::from(s.n_embd) + u64::from(s.n_vocab) + 3) * SIZEOF_F32
}

// C metal_graph_alloc_bytes_estimate(enable_dspark) + ds4_dspark_slabs_alloc.
fn deepseek_dspark_bytes(s: Shape, ctx: u64, native: u32) -> (u64, u64) {
    let raw = 3 * deepseek_raw_cap(s, ctx, native) * u64::from(s.n_head_dim);
    let workspace = u64::from(native) * (4 * u64::from(s.n_embd) + u64::from(s.n_head_dim));
    (
        (raw + workspace + 5 * u64::from(s.n_vocab)) * SIZEOF_F32,
        raw * SIZEOF_F32,
    )
}

fn deepseek_comp_ratio(s: Shape, il: u32) -> u64 {
    if il < 2 {
        if matches!(s.variant, Variant::Flash | Variant::Intellect4) {
            0
        } else {
            128
        }
    } else if il.is_multiple_of(2) {
        4
    } else {
        128
    }
}

fn deepseek_raw_cap(s: Shape, ctx: u64, native: u32) -> u64 {
    let window = u64::from(s.n_swa).min(ctx).max(1);
    let default = (window + u64::from(native)).min(ctx).div_ceil(256) * 256;
    let raw = std::env::var("DS4_METAL_GRAPH_RAW_CAP")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(default.min(8192));
    raw.min(8192).max(window).min(ctx)
}

// Loaded support graphs allocate rollback states even with speculation off.
fn deepseek_mtp_bytes(s: Shape, ctx: u64, native: u32) -> u64 {
    let dim = u64::from(s.n_head_dim);
    let mut floats = 2 * deepseek_raw_cap(s, ctx, native) * dim + 16 * u64::from(s.n_vocab);
    for il in 0..s.n_layer {
        let ratio = deepseek_comp_ratio(s, il);
        let coff = if ratio == 4 { 2 } else { 1 };
        let state_dim = dim
            + if ratio == 4 {
                u64::from(s.n_indexer_head_dim)
            } else {
                0
            };
        floats += 6 * coff * coff * state_dim * ratio;
    }
    floats * SIZEOF_F32
}

// Shared geometry from the native Solar/EXAONE plain GQA MoE workspace.
fn plain_graph_row_elems(s: Shape) -> u64 {
    let hidden = u64::from(s.n_embd);
    let used = u64::from(s.n_expert_used);
    5 * hidden
        + 2 * u64::from(s.n_head) * u64::from(s.n_head_dim)
        + 2 * u64::from(s.n_head_kv) * u64::from(s.n_head_dim)
        + 3 * u64::from(s.n_ff_dense)
        + 3 * u64::from(s.n_ff_shexp)
        + u64::from(s.n_expert)
        + 2 * used
        + 3 * used * u64::from(s.n_ff_exp)
        + used * hidden
}

// C solar_graph_context_memory_estimate, excluding bank-owned KV/KDA state.
fn solar_graph_bytes(s: Shape, ctx: u64, native: u32, backend: Backend) -> u64 {
    let pc = u64::from(native);
    let heads = u64::from(s.n_head);
    let dim = u64::from(s.n_kda_head_dim);
    let kda = heads * dim;
    let conv = kda * u64::from(s.n_ssm_conv);
    let n_kda = (0..s.n_layer).filter(|il| il % 4 != 0).count() as u64;
    let controls = n_kda * (3 * conv + heads + kda + dim);
    let row = plain_graph_row_elems(s) + 3 * kda + dim + heads;
    ((pc + 1) * row + u64::from(s.n_vocab) + controls) * SIZEOF_F32
        + solar_split_bytes(s, ctx, backend)
        + pc * SIZEOF_I32
        + kda_prefill_scratch_bytes(pc, heads, dim)
}

// C `ds4_gpu_solar_kda_prefill_scratch_bytes`: the chunked delta-rule path
// owns six 256-aligned planes and one per-chunk score tile. Zero means the
// shape or a short append falls back to the generic sequence path.
fn kda_prefill_scratch_bytes(tokens: u64, heads: u64, head_dim: u64) -> u64 {
    if tokens < 64 || heads == 0 || head_dim != 128 {
        return 0;
    }
    let plane = (tokens * heads * head_dim * SIZEOF_F32).div_ceil(256) * 256;
    let mq = (tokens.div_ceil(64) * heads * 64 * 64 * SIZEOF_F32).div_ceil(256) * 256;
    6 * plane + mq
}

fn solar_split_bytes(s: Shape, ctx: u64, backend: Backend) -> u64 {
    let baseline = backend != Backend::Cuda
        || std::env::var("DS4_CUDA_SOLAR_GQA_GROUPED").ok().as_deref() == Some("0");
    let chunk = if baseline {
        2048
    } else {
        std::env::var("DS4_CUDA_SOLAR_GQA_CHUNK")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| matches!(v, 64 | 128 | 256 | 512 | 1024 | 2048))
            .unwrap_or(64)
    };
    u64::from(s.n_head) * ctx.div_ceil(chunk) * (u64::from(s.n_head_dim) + 2) * SIZEOF_F32
}

// prepare_media retains all normalized images through synchronous native
// encoding/prefill. Bound four inputs and the image-or-audio span by context.
fn inkling_media_bytes(s: Shape, ctx: u64) -> u64 {
    let rows = ctx.min(INKLING_MEDIA_INPUTS * INKLING_MEDIA_ROWS);
    let pixels = rows * INKLING_IMAGE_VALUES * SIZEOF_F32;
    let projected = rows * u64::from(s.n_embd) * SIZEOF_F32;
    let pointers = ctx * std::mem::size_of::<usize>() as u64;
    // Two native image buffers, each 16 patches of 2*8*8*128 floats.
    let encoder = rows.min(16) * 2 * (2 * 8 * 8 * 128) * SIZEOF_F32;
    // Decoder working/output buffers or EXIF/RGB copies can overlap, each
    // bounded by 128 MiB. They finish before projected features are created.
    // Audio's 80 codes/frame, waveform/FFT and encoder fit under these bounds.
    pixels + (2 * INKLING_DECODE_LIMIT).max(projected + pointers + encoder)
}

// Embedded vision is always available on Qwen CUDA, with up to four images.
// Match qwen4exp_graph_prepare_images, bounding image rows by prompt capacity.
fn qwen_media_bytes(s: Shape, req: &ServingRequest) -> (u64, u64) {
    let ctx = req.ctx.max(1) as u64;
    if req.backend != Backend::Cuda || ctx < 64 {
        return (0, 0);
    }
    let tokens_per_image = QWEN_IMAGE_MAX_PIXELS / QWEN_IMAGE_FACTOR.pow(2);
    let features = ctx.min(QWEN_IMAGE_MAX_COUNT * tokens_per_image);
    let patches = 4 * features;
    let row = 2 * QWEN_VISION_PATCH + 5 * QWEN_VISION_HIDDEN + QWEN_VISION_FF + 24;
    // Pixel/aspect limits bound every axis below 65536. Nearest-32 rounding
    // can add at most 16 columns to the horizontal resize intermediate.
    let horizontal = QWEN_IMAGE_MAX_PIXELS + (QWEN_IMAGE_FACTOR / 2) * QWEN_IMAGE_MAX_AXIS;
    let resize = 9 * QWEN_IMAGE_MAX_PIXELS + 3 * horizontal + 32 * 4 * QWEN_IMAGE_MAX_AXIS;
    let projected = features * u64::from(s.n_embd) * SIZEOF_F32;
    let tower = if s.variant == Variant::Agnes31ProVq && agnes_on(AGNES_VISION_ENV) {
        agnes_sight_bytes(4 * ctx.min(tokens_per_image))
    } else {
        patches * row * SIZEOF_F32
    };
    // Encoding is synchronous. The solver scales other banks' retained
    // features/M-RoPE with each candidate width; neither is resident credit.
    (
        tower + projected + 6 * ctx * SIZEOF_I32 + resize,
        projected + 3 * ctx * SIZEOF_I32,
    )
}

// C `agnes_sight_bytes` and `agnes_sight_host_bytes`: Agnes encodes its images
// one by one, `patches` of the largest.
fn agnes_sight_bytes(patches: u64) -> u64 {
    const ROWS: u64 = 1024;
    let wide = patches.min(ROWS) * QWEN_VISION_FF * (SIZEOF_F32 + SIZEOF_U16);
    let device = 2 * QWEN_VISION_HIDDEN * (SIZEOF_F32 + SIZEOF_U16) + 10 * SIZEOF_I32;
    let host = QWEN_VISION_PATCH * SIZEOF_F32 + 12 * SIZEOF_I32;
    wide + patches * (device + host)
}

// Maximum glm53_vision_smart_resize grid: 8000 merged tokens, four patches
// each. Encoder buffers: patch; a/b/q/k/v/attention; QKV; gate/up/mid.
// The merger reuses these same allocations.
fn glm_media_bytes() -> u64 {
    let rows = 8000 * 4;
    let encoder = rows * (1176 + 6 * 1024 + 3072 + 3 * 4096) * SIZEOF_F32;
    // Host patches live until GPU encoding returns. The bridge retains all
    // four images' host embeddings until sync completes, and encodes them
    // before validating their spans against the prompt, so ctx cannot cap
    // this allocation. Decode/resize finishes before the larger GPU peak.
    let host_patches = rows * 1176 * SIZEOF_F32;
    let embeddings = 4 * 8000 * 4096 * SIZEOF_F32;
    encoder + host_patches + embeddings
}

// C step37_memory: GQA workspace plus Step controls, gates and RoPE tables.
fn step_graph_bytes(s: Shape, native: u32) -> u64 {
    let hidden = u64::from(s.n_embd);
    let heads = u64::from(s.n_head.max(s.n_swa_head));
    let head_dim = u64::from(s.n_head_dim);
    let kv = u64::from(s.n_head_kv) * head_dim;
    let used = u64::from(s.n_expert_used);
    let ff = u64::from(s.n_ff_exp);
    let common = 5 * hidden
        + 2 * heads * head_dim
        + 2 * kv
        + 3 * u64::from(s.n_ff_dense)
        + 3 * ff
        + u64::from(s.n_expert)
        + 2 * used
        + 3 * used * ff
        + used * hidden;
    let controls = 2 + heads + head_dim + head_dim / 2;
    (u64::from(native) * (common + controls) + head_dim * 3 / 4 + u64::from(s.n_vocab)) * SIZEOF_F32
}

// C step37_draft_bytes + step37_mtp_memory: predictor scratch/windows,
// combined embeddings, tail and joined verification input.
fn step_spec_bytes(s: Shape, ctx: u64, native: u32) -> u64 {
    let cap = u64::from(native);
    let pred = u64::from(s.n_nextn_predict);
    let rows = ctx.min(u64::from(s.n_swa) + cap);
    let row_bytes = 2 * u64::from(s.n_head_kv) * u64::from(s.n_head_dim) * SIZEOF_U16;
    step_graph_bytes(s, native)
        + pred * rows * row_bytes
        + (3 * cap + 2 * pred) * u64::from(s.n_embd) * SIZEOF_F32
}

// C step37_vision_bytes(728) plus the serial session's prepared image features.
fn step_media_bytes(s: Shape, ctx: u64) -> u64 {
    let grid = STEP_VISION_EDGE / STEP_VISION_PATCH;
    let hidden = u64::from(s.n_embd);
    let workspace = grid
        * grid
        * (3 * STEP_VISION_PATCH * STEP_VISION_PATCH
            + 10 * STEP_VISION_DIM
            + STEP_VISION_FFN
            + hidden / 16
            + 2)
        * SIZEOF_F32;
    let rows = ctx.min(STEP_MEDIA_ROWS);
    // 728^2/169 and 504^2/81 both equal 56^2 pixels per image token.
    // Prepared crops remain live through native encoding and prefill.
    let crops = rows * STEP_PIXELS_PER_TOKEN * SIZEOF_F32;
    let native = workspace + rows * hidden * SIZEOF_F32;
    // Decoder/EXIF copies and RGB horizontal resize can hold two 128 MiB
    // buffers. Two maximum base RGB images also bound crop/resize staging
    // and filter coefficients; F32 crop normalization fits below this peak.
    let prepare = 2 * STEP_RGB_LIMIT + 2 * STEP_SOURCE_EDGE.pow(2) * 3;
    // Session graph initialization allocates native vision buffers even on
    // text-only requests and retains them until ds4_session_free. A later
    // image preparation therefore overlaps that entire native allocation.
    crops + native + prepare
}

// C inkling_context_memory / inkling_mtp_memory: return base and loaded-MTP
// totals. Local KV stays fixed at 512 rows, including for shorter contexts.
fn inkling_runtime_bytes(s: Shape, ctx: u64, native: u32) -> (u64, u64) {
    let hidden = u64::from(s.n_embd);
    let kv = u64::from(s.n_head_kv) * u64::from(s.n_head_dim);
    let layers = u64::from(s.n_layer);
    let globals = u64::from(s.n_full_attn_count);
    let local = u64::from(s.n_swa);
    let history = u64::from(s.n_ssm_conv.saturating_sub(1));
    let conv = 2 * kv + 2 * hidden;
    let kv_row = 2 * kv * SIZEOF_U16;
    let hidden_row = hidden * SIZEOF_F32;
    let used = u64::from(s.n_expert_used);
    let shared = u64::from(s.n_expert_shared);
    // Sum inkling_width: activations, relative attention, routing and FFN.
    let width = 7 * hidden
        + 4 * kv
        + u64::from(s.n_head) * (INKLING_REL_DIM + INKLING_GLOBAL_ROWS)
        + u64::from(s.n_expert)
        + 3 * shared
        + 2 * used
        + 3 * u64::from(s.n_ff_dense)
        + (used + shared) * hidden
        + 3 * shared * u64::from(s.n_ff_exp)
        + 2;
    let cap = u64::from(native);
    let raw = ((layers - globals) * local + globals * ctx) * kv_row
        + layers * history * conv * SIZEOF_F32;
    let scratch = (cap * width + u64::from(s.n_vocab)) * SIZEOF_F32;
    let pred = u64::from(s.n_nextn_predict);
    let verify = ctx.min(pred + 1);
    let draft_raw = ((pred - INKLING_DRAFT_GLOBALS) * local + INKLING_DRAFT_GLOBALS * ctx) * kv_row
        + pred * history * conv * SIZEOF_F32
        + pred * hidden_row;
    let journals = (layers + pred) * (verify * kv_row + (history + verify) * conv * SIZEOF_F32);
    let mtp = raw + draft_raw + 2 * scratch + (3 * cap + pred) * hidden_row + journals;
    (raw + scratch, mtp)
}

// C dots3_graph_memory_estimate without the separately priced serial MTP.
// Each persistent bank owns its complete prefill scratch.
fn dots3_graph_bytes(s: Shape, ctx: u64, native: u32) -> u64 {
    let hidden = u64::from(s.n_embd);
    let heads = u64::from(s.n_head);
    let latent = u64::from(s.n_kv_lora);
    let sliding_latent = u64::from(s.n_swa_kv_lora);
    let rot = u64::from(s.n_rot);
    let q_lora = u64::from(s.n_lora_q);
    let index = u64::from(s.n_indexer_head_dim);
    let index_heads = u64::from(s.n_indexer_head);
    let used = u64::from(s.n_expert_used);
    let ff = u64::from(s.n_ff_exp);
    let cap = u64::from(native);
    let mut cache = 0;
    let mut norms = 0;
    for il in 0..s.n_layer.saturating_sub(s.n_nextn_predict) {
        let full = il == 0 || (s.n_swa_period != 0 && il % s.n_swa_period == 1);
        let layer_latent = if full { latent } else { sliding_latent };
        let rows = if full {
            ctx
        } else {
            ctx.min(u64::from(s.n_swa) + cap)
        };
        cache += rows * (layer_latent + rot) * SIZEOF_U16;
        norms += q_lora + layer_latent + rot;
        if full {
            cache += rows * index * SIZEOF_F32;
            norms += 2 * index;
        }
    }
    let row_f32 = 6 * hidden
        + q_lora
        + heads * u64::from(s.n_key_mla)
        + 2 * heads * latent
        + 2 * sliding_latent
        + 2 * rot
        + heads * u64::from(s.n_value_mla)
        + heads
        + 3 * u64::from(s.n_ff_dense)
        + 3 * ff
        + u64::from(s.n_expert)
        + used
        + 3 * used * ff
        + used * hidden
        + index
        + index_heads * index
        + index_heads;
    let row_i32 = 2 + used + u64::from(s.n_indexer_top_k);
    let fixed = rot + hidden + u64::from(s.n_vocab) + norms;
    let partial = DOTS3_PARTIAL_ROWS * DOTS3_PARTIAL_SPLITS * heads * (sliding_latent + 4);
    cache
        + (cap * row_f32 + fixed + cap.min(DOTS3_INDEX_ROWS) * ctx + partial) * SIZEOF_F32
        + cap * row_i32 * SIZEOF_I32
}

// C dots3_spec_bytes: one scalar draft, target hidden rows and four-row undo.
// Predictor layer46 is local attention and has no DSA score workspace.
fn dots3_mtp_bytes(s: Shape, ctx: u64, native: u32) -> u64 {
    let rot = u64::from(s.n_rot);
    let local = u64::from(s.n_swa_kv_lora);
    let q_lora = u64::from(s.n_lora_q);
    let index = u64::from(s.n_indexer_head_dim);
    let ring = ctx.min(u64::from(s.n_swa) + 1);
    let mut cache = 0;
    let mut norms = 0;
    let mut journal = 0;
    for il in 0..s.n_layer {
        let full = il == 0 || (s.n_swa_period != 0 && il % s.n_swa_period == 1);
        let latent = if full { u64::from(s.n_kv_lora) } else { local };
        let row = (latent + rot) * SIZEOF_U16 + if full { index * SIZEOF_F32 } else { 0 };
        journal += DOTS3_TRIAL_ROWS * row;
        if il < s.n_layer.saturating_sub(s.n_nextn_predict) {
            cache += if full { ctx } else { ring } * row;
            norms += q_lora + latent + rot + if full { 2 * index } else { 0 };
        }
    }
    let scratch = dots3_graph_bytes(s, ctx, 1) - cache - (norms + ctx) * SIZEOF_F32;
    scratch
        + ring * (local + rot) * SIZEOF_U16
        + (q_lora + local + rot) * SIZEOF_F32
        + (u64::from(native).max(DOTS3_TRIAL_ROWS) + 3) * u64::from(s.n_embd) * SIZEOF_F32
        + journal
        + (DOTS3_TRIAL_ROWS + 1) * u64::from(s.n_vocab) * SIZEOF_F32
}

/// Which native graph a GLM quote mirrors: the source KDA/dense scratch or
/// the VQ engine's own (gvq_extra_bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlmGraph {
    Source,
    Vq,
}

impl GlmGraph {
    fn of(family: ModelFamily) -> Self {
        if family == ModelFamily::Glm53Vq {
            Self::Vq
        } else {
            Self::Source
        }
    }
}

// C glm53_graph_bytes_for: batched row views, KDA state/control/tails,
// FP16 latent/pool cache and delta-rule scratch. Both predictor carries
// exist even with MTP disabled, so snapshots have one state layout.
fn glm_graph_bytes(s: Shape, ctx: u64, rows: u64, kind: GlmGraph) -> u64 {
    let expanded = std::env::var(GLM_DSA_DIAG_ENV).ok().as_deref() == Some("1");
    if rows == 0 || (expanded && ctx > 2048) {
        return u64::MAX;
    }
    let hidden = u64::from(s.n_embd);
    let hc_count = u64::from(s.n_hc);
    let hc = hc_count * hidden;
    let heads = u64::from(s.n_head);
    let qdim = heads * u64::from(s.n_key_mla);
    let kda_head = u64::from(s.n_kda_head_dim);
    let kda_dim = heads * kda_head;
    let used = u64::from(s.n_expert_used);
    let ff = u64::from(s.n_ff_dense).max(used * u64::from(s.n_ff_exp));
    let pools = ctx.div_ceil(GLM_POOL_SIZE);
    let index_dim = u64::from(s.n_indexer_head_dim);
    let index_heads = u64::from(s.n_indexer_head);
    let floats = 4 * hidden
        + 4 * hc
        + 2 * hc_count * (hc_count + 2)
        + hc_count
        + 2 * u64::from(s.n_lora_q)
        + 2 * u64::from(s.n_kv_lora)
        + 4 * qdim
        + 3 * ff
        + used * hidden
        + used
        + 2 * heads * u64::from(s.n_kv_lora)
        + index_heads * index_dim
        + 2 * index_dim
        + index_heads
        + pools;
    let indices = 1
        + used
        + u64::from(s.n_indexer_top_k) / GLM_POOL_SIZE
        + u64::from(s.n_indexer_top_k)
        + GLM_POOL_SIZE
        - 1;
    let scratch = match kind {
        GlmGraph::Source => kda_prefill_scratch_bytes(rows, heads, kda_head),
        GlmGraph::Vq => glm_vq_extra_bytes(s, ctx, rows),
    };
    if scratch == u64::MAX {
        return u64::MAX;
    }
    let workspace = u64::from(s.n_vocab) * SIZEOF_F32
        + rows * (indices * SIZEOF_I32 + floats * SIZEOF_F32)
        + scratch;
    let conv = kda_dim * u64::from(s.n_ssm_conv) * SIZEOF_F32;
    let controls = 3 * conv + (heads + kda_dim + kda_head) * SIZEOF_F32;
    let state = kda_dim * kda_head * SIZEOF_F32 + 3 * conv;
    let exec = s.n_layer.saturating_sub(s.n_nextn_predict);
    let dsa = (0..exec)
        .filter(|il| il % GLM_ATTENTION_PERIOD == GLM_ATTENTION_PERIOD - 1)
        .count() as u64;
    let tail = 2 * GLM_POOL_SIZE * index_dim * SIZEOF_F32;
    let cache = if expanded {
        ctx * qdim * 2 * SIZEOF_U16
    } else {
        (ctx * u64::from(s.n_kv_lora) + pools * index_dim) * SIZEOF_U16
    };
    workspace
        + (u64::from(exec) - dsa) * (state + controls)
        + dsa * (tail + cache)
        + 2 * hidden * SIZEOF_F32
}

// C gvq_extra_bytes on the default kernels (flash attention, fused prefill
// index scores, direct Q4_K head): the largest per-forward scratch, cuBLAS
// and expert-item workspace, decode/verify buffers and row positions.
// Diagnostic paths that allocate more refuse the quote.
fn glm_vq_extra_bytes(s: Shape, ctx: u64, rows: u64) -> u64 {
    let off = |name: &str| std::env::var(name).ok().as_deref() == Some("0");
    if off("DS4_GLMVQ_FLASH") || off("DS4_GLMVQ_INDEX_FUSED") || off("DS4_GLMVQ_Q4_DIRECT") {
        return u64::MAX;
    }
    let hidden = u64::from(s.n_embd);
    let heads = u64::from(s.n_head);
    let latent = u64::from(s.n_kv_lora);
    let align = |n: u64| n.div_ceil(GLMVQ_FLASH_ALIGN) * GLMVQ_FLASH_ALIGN;
    // gvq_flash_plan: BF16 query/output and latent rows; verify widths split keys.
    let query = align(rows * heads * u64::from(s.n_key_mla) * SIZEOF_U16);
    let low = align(rows * heads * latent * SIZEOF_U16);
    let splits = if rows <= GLMVQ_VERIFY_ROWS {
        rows * (GLMVQ_FLASH_SPLITS / rows.max(1))
    } else {
        0
    };
    let flash = 2 * query
        + 2 * low
        + align(splits * heads * latent * SIZEOF_F32)
        + align(splits * heads * 2 * SIZEOF_F32);
    // cuBLAS index scores serve at most three rows next to the fused kernel.
    let index_rows = if rows > GLMVQ_VERIFY_ROWS - 1 {
        GLMVQ_VERIFY_ROWS - 1
    } else {
        rows
    };
    let index_heads = u64::from(s.n_indexer_head);
    let index = index_rows
        * index_heads
        * (u64::from(s.n_indexer_head_dim) * SIZEOF_U16 + ctx.div_ceil(GLM_POOL_SIZE) * SIZEOF_F32);
    let kda_head = u64::from(s.n_kda_head_dim);
    let planes = kda_prefill_scratch_bytes(rows, heads, kda_head);
    let kda = if planes == 0 {
        0
    } else {
        (planes + rows * heads * SIZEOF_F32).max(rows.div_ceil(64) * heads * GLMVQ_KDA_RECORD_BYTES)
    };
    // FP8 projections restore their BF16 weights beside BF16 rows.
    let fp8 = |out: u64, cols: u64| (out * cols + rows * (out + cols)) * SIZEOF_U16;
    let scratch = [
        flash,
        index,
        kda,
        fp8(u64::from(s.n_ff_dense), hidden),
        fp8(hidden, heads * u64::from(s.n_key_mla)),
        u64::from(s.n_expert) * hidden * SIZEOF_F32,
        (u64::from(s.n_vocab) + hidden) * SIZEOF_U16,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let used = u64::from(s.n_expert_used);
    let mma = if rows >= GLMVQ_MMA_TOKENS {
        rows * used * GLMVQ_MMA_PAIR_BYTES
    } else {
        0
    };
    scratch
        + GLMVQ_CUBLAS_WORKSPACE
        + rows * used * SIZEOF_U32
        + mma
        + GLMVQ_DECODE_BYTES
        + rows * SIZEOF_U32
}

// C glm53_mtp_verify_bytes: per-layer index stash, verified hidden rows and
// logits for the batched verify. Shared by every bank.
fn glm_mtp_verify_bytes(s: Shape, kind: GlmGraph) -> u64 {
    if kind != GlmGraph::Vq {
        return 0;
    }
    let slot = 2 * (GLM_POOL_SIZE + GLM_MTP_ROWS) * u64::from(s.n_indexer_head_dim) * SIZEOF_F32;
    let hidden = u64::from(s.n_embd);
    u64::from(s.n_layer) * slot
        + hidden * SIZEOF_F32
        + GLM_MTP_ROWS * (3 * hidden + u64::from(s.n_vocab)) * SIZEOF_F32
}

fn glm_state_bytes(s: Shape) -> u64 {
    let heads = u64::from(s.n_head);
    let dim = heads * u64::from(s.n_kda_head_dim);
    let exec = s.n_layer.saturating_sub(s.n_nextn_predict);
    let dsa = u64::from(exec / GLM_ATTENTION_PERIOD);
    let kda = u64::from(exec) - dsa;
    let state =
        (dim * u64::from(s.n_kda_head_dim) + 3 * dim * u64::from(s.n_ssm_conv)) * SIZEOF_F32;
    let tail = 2 * GLM_POOL_SIZE * u64::from(s.n_indexer_head_dim) * SIZEOF_F32;
    kda * state + dsa * tail + 2 * u64::from(s.n_embd) * SIZEOF_F32
}

fn glm_history_bytes(s: Shape, ctx: u64) -> u64 {
    let exec = s.n_layer.saturating_sub(s.n_nextn_predict);
    let dsa = u64::from(exec / GLM_ATTENTION_PERIOD);
    let rows = if std::env::var(GLM_DSA_DIAG_ENV).ok().as_deref() == Some("1") {
        ctx * u64::from(s.n_head) * u64::from(s.n_key_mla) * 2
    } else {
        ctx * u64::from(s.n_kv_lora) + ctx.div_ceil(GLM_POOL_SIZE) * u64::from(s.n_indexer_head_dim)
    };
    dsa * rows * SIZEOF_U16
}

fn glm_checkpoint_bytes(s: Shape, mtp: bool) -> u64 {
    // All eight lazy slots can become physically mapped. Latent/pool rows
    // remain bank-owned; slots save recurrent state and two MTP cursors.
    let cursors = if mtp { 2 * SIZEOF_U32 } else { 0 };
    let slab = GLM_CHECKPOINT_SLOTS * (glm_state_bytes(s) + cursors);
    slab.div_ceil(GLM_CHECKPOINT_PAGE) * GLM_CHECKPOINT_PAGE
        + GLM_CHECKPOINT_SLOTS * u64::from(s.n_vocab) * SIZEOF_F32
}

fn glm_mtp_bytes(s: Shape, ctx: u64, kind: GlmGraph) -> u64 {
    // Native session quote covers KV, concat and rollback state. The host
    // also keeps five target-logit rows until accepted-prefix commit.
    ctx * u64::from(s.n_kv_lora) * SIZEOF_U16
        + 2 * u64::from(s.n_embd) * SIZEOF_F32
        + GLM_MTP_SAVES * (glm_state_bytes(s) + u64::from(s.n_vocab) * SIZEOF_F32)
        + glm_mtp_verify_bytes(s, kind)
}

// C ling31_state_bytes: every KDA tile and convolution tail plus the carried
// hidden row; one per bank, checkpoint slot and MTP journal slot.
fn ling31_state_bytes(s: Shape) -> u64 {
    let recent = if s.variant == Variant::Ling33FlashVq {
        u64::from(s.n_full_attn_count) * LING33_RECENT_BYTES
    } else {
        0
    };
    ling31_kda_layers(s) * ling31_tile_bytes(s) + u64::from(s.n_embd) * SIZEOF_F32 + recent
}

// C ling31_kda_state_bytes: one layer's tile and three convolution tails.
fn ling31_tile_bytes(s: Shape) -> u64 {
    let dim = u64::from(s.n_head) * u64::from(s.n_kda_head_dim);
    (dim * u64::from(s.n_kda_head_dim) + 3 * dim * u64::from(s.n_ssm_conv)) * SIZEOF_F32
}

// C ling31_latent_mode: FP8 latent rows unless DS4_LING31_LATENT=bf16|sim or
// DS4_LING31_FLASH=0 (Motif's kernels) keep BF16 ones.
fn ling31_latent_fp8() -> bool {
    let latent = std::env::var(LING31_LATENT_ENV).ok();
    !matches!(latent.as_deref(), Some("bf16" | "sim"))
        && std::env::var(LING31_FLASH_ENV).ok().as_deref() != Some("0")
}

// C ling31_latent_bytes: one MLA layer's rows. FP8: 512 E4M3 bytes and an
// exponent per row; BF16: 512 values. Rope keys stay BF16 either way.
// Ling-3.3 adds a BF16 index key per four rows.
fn ling31_latent_bytes(s: Shape, ctx: u64) -> u64 {
    let lora = u64::from(s.n_kv_lora);
    let latent = if ling31_latent_fp8() {
        ctx * lora + ctx.div_ceil(LING31_EXP_ALIGN) * LING31_EXP_ALIGN
    } else {
        ctx * lora * SIZEOF_U16
    };
    let keys = if s.variant == Variant::Ling33FlashVq {
        ctx.div_ceil(LING33_POOL) * LING33_KEY_BYTES
    } else {
        0
    };
    latent + ctx * u64::from(s.n_rot) * SIZEOF_U16 + keys
}

/// C ling33_ring_rows: resident rows per layer when a context outgrows them;
/// `None` keeps every row resident. `fitted` is what a plan already picked.
fn ling33_ring_rows(s: Shape, ctx: u64, fitted: Option<u32>) -> Option<u64> {
    let ring = ling33_ring(s, fitted)?;
    (ctx > ring).then_some(ring)
}

/// The next shorter ring that takes memory off a context of `ctx` tokens.
fn ling33_shorter_ring(s: Shape, ctx: u64, fitted: Option<u32>) -> Option<u32> {
    let mut ring = ling33_ring(s, fitted)? / 2;
    while ring >= LING33_RING_ROWS_FITTED {
        if ctx > ring {
            return u32::try_from(ring).ok();
        }
        ring /= 2;
    }
    None
}

fn ling33_ring(s: Shape, fitted: Option<u32>) -> Option<u64> {
    if s.variant != Variant::Ling33FlashVq || !ling31_latent_fp8() {
        return None;
    }
    if let Some(rows) = fitted {
        return Some(u64::from(rows));
    }
    let set = std::env::var(LING33_RING_ENV)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| {
            v.is_power_of_two()
                && (2 * u64::from(LING31_NATIVE_MAX)..=u64::from(s.rope_orig_ctx)).contains(&v)
        });
    Some(set.unwrap_or(LING33_RING_ROWS_DEFAULT))
}

/// C ling31_kv_bytes of a tiered context: index keys, stage slots and file
/// exponents of every row, then the three planes of ring and stage rows.
fn ling33_tier_bytes(s: Shape, ctx: u64, ring: u64) -> u64 {
    let layers = u64::from(s.n_full_attn_count);
    let rows = ctx.div_ceil(LING33_POOL) * LING33_POOL;
    let staged = rows - ring + LING33_FILE_ROWS;
    let page = |bytes: u64| bytes.div_ceil(LING33_VMM_PAGE) * LING33_VMM_PAGE;
    let planes = [u64::from(s.n_kv_lora), 1, u64::from(s.n_rot) * SIZEOF_U16];
    let index = rows / LING33_POOL * (LING33_KEY_BYTES + SIZEOF_I32) + rows;
    layers * index
        + planes
            .iter()
            .map(|width| page(layers * ring * width) + page(staged * width))
            .sum::<u64>()
}

// C ling33_draft_bytes: what DSpark adds to a graph of `rows` rows. Tapped
// hidden rows, each block's context ring and latent maps, a second recurrent
// state with the verify's raw KDA rows (q, k, v, forget, beta), its logits.
fn ling33_draft_bytes(s: Shape, rows: u64) -> u64 {
    let heads = u64::from(s.n_head);
    let dim = heads * u64::from(s.n_kda_head_dim);
    let lora = u64::from(s.n_kv_lora);
    let nope = u64::from(s.n_key_mla - s.n_rot);
    let taps = rows.min(LING33_TAP_ROWS) * LING33_DRAFT_LAYERS * u64::from(s.n_embd) * SIZEOF_U16;
    let ring = LING33_RING_ROWS * (lora + u64::from(s.n_rot)) * SIZEOF_U16;
    let maps = lora * SIZEOF_F32 + 2 * heads * lora * nope * SIZEOF_U16;
    let kept = ling31_kda_layers(s) * LING33_VERIFY_ROWS * (4 * dim + heads) * SIZEOF_F32;
    taps + LING33_DRAFT_LAYERS * (ring + maps)
        + ling31_kda_layers(s) * ling31_tile_bytes(s)
        + kept
        + LING33_VERIFY_ROWS * u64::from(s.n_vocab) * SIZEOF_F32
        + LING33_UNION_BYTES
}

// 72 trunk blocks: 9 MLA at (il + 1) % 8 == 0, the rest KDA.
fn ling31_kda_layers(s: Shape) -> u64 {
    u64::from(s.n_layer - s.n_nextn_predict - s.n_full_attn_count)
}

// C ling31_control_bytes: KDA convolution, decay and norm weights, then each
// MLA block's latent norm and BF16 k_b/v_b (the MTP block's included).
fn ling31_control_bytes(s: Shape) -> u64 {
    let heads = u64::from(s.n_head);
    let dim = heads * u64::from(s.n_kda_head_dim);
    let lora = u64::from(s.n_kv_lora);
    let nope = u64::from(s.n_key_mla - s.n_rot);
    let kda = (3 * dim * u64::from(s.n_ssm_conv) + heads + dim) * SIZEOF_F32;
    let mla = lora * SIZEOF_F32 + 2 * heads * lora * nope * SIZEOF_U16;
    ling31_kda_layers(s) * kda + u64::from(s.n_full_attn_count + s.n_nextn_predict) * mla
}

// C ling31_row_bytes, its alignment aside: the L31_ROW_BUFFERS slab.
fn ling31_row_bytes(s: Shape, rows: u64) -> u64 {
    let heads = u64::from(s.n_head);
    // Four-byte rows: token, 3 positions, cur/norm/attn_out/ffn_out, q, k/v/f,
    // g/heads, q ranks, kv_raw, kv_norm, head gate/beta, router, routes.
    let row = 4
        + 4 * u64::from(s.n_embd)
        + heads * u64::from(s.n_key_mla)
        + 3 * u64::from(s.n_ff_dense)
        + 2 * heads * u64::from(s.n_kda_head_dim)
        + 2 * u64::from(s.n_lora_q)
        + u64::from(s.n_head_dim)
        + u64::from(s.n_kv_lora)
        + 2 * heads
        + u64::from(s.n_expert)
        + 2 * u64::from(s.n_expert_used);
    rows * row * SIZEOF_F32
}

// C ling31_workspace_bytes on the CUDA kernels: logits, the L31_ROW_BUFFERS
// rows, absorbed-MLA scores, the largest GVQ temporary, cuBLAS and experts.
fn ling31_workspace_bytes(s: Shape, rows: u64) -> u64 {
    let hidden = u64::from(s.n_embd);
    let heads = u64::from(s.n_head);
    let dim = heads * u64::from(s.n_kda_head_dim);
    let dense = u64::from(s.n_ff_dense);
    let used = u64::from(s.n_expert_used);
    let ff = u64::from(s.n_ff_exp);
    let absorbed = 2 * rows.min(LING31_MLA_EXPAND_MIN) * heads * u64::from(s.n_kv_lora);
    // ling31_gvq_scratch: tensor-core KDA records (Solar chunked planes under
    // DS4_GLMVQ_KDA_MMA=0), FP8 restores beside BF16 rows, the F32 router
    // weight, BF16 rows, the q4p dense-down input.
    let planes = kda_prefill_scratch_bytes(rows, heads, u64::from(s.n_kda_head_dim));
    let records = rows.div_ceil(64) * heads * GLMVQ_KDA_RECORD_BYTES;
    let kda = if planes == 0 {
        0
    } else if std::env::var(GLMVQ_KDA_MMA_ENV).ok().as_deref() == Some("0") {
        (planes + rows * heads * SIZEOF_F32).max(records)
    } else {
        records
    };
    let gvq = [
        kda,
        (dim * hidden + rows * (dim + hidden)) * SIZEOF_U16,
        u64::from(s.n_expert) * hidden * SIZEOF_F32,
        rows * (heads + hidden) * SIZEOF_U16,
        rows * 3 * hidden * SIZEOF_U16,
        rows * dense * 2 * SIZEOF_U16,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    // l31_mma_plan above verify widths: E4M3 rows and scales, gate, SwiGLU
    // E4M3 rows and scales, down, worklist and order, then the 12-bit
    // warp-specialized items and each pair's token row and scale.
    let align = |n: u64| n.div_ceil(LING31_ALIGN) * LING31_ALIGN;
    let pairs = rows * used;
    let mma = if rows > GLMVQ_VERIFY_ROWS {
        align(rows * hidden)
            + align(rows * hidden / LING31_SCALE_BLOCK * SIZEOF_F32)
            + align(pairs * ff * SIZEOF_U16)
            + align(pairs * ff)
            + align(pairs * ff / LING31_SCALE_BLOCK * SIZEOF_F32)
            + align(pairs * hidden * SIZEOF_U16)
            + align(pairs * LING31_MMA_ITEM_BYTES)
            + align(pairs * SIZEOF_U32)
            + align(3 * (u64::from(s.n_expert) + pairs / LING31_WS_TOKENS) * LING31_WS_ITEM_BYTES)
            + align(pairs * SIZEOF_U32)
            + align(pairs * SIZEOF_F32)
    } else {
        0
    };
    (u64::from(s.n_vocab) + u64::from(s.n_rot) / 2 + absorbed) * SIZEOF_F32
        + ling31_row_bytes(s, rows)
        + gvq
        + GLMVQ_CUBLAS_WORKSPACE
        + rows * used * SIZEOF_U32
        + LING31_DECODE_BYTES
        + mma
}

// C beam_kv_bytes: the nine full layers keep every position as Solar's FP8
// row (f16 [K | V] under DS4_BEAM_FULL_KV=f16), the 43 sliding layers a ring
// of the 512-row window plus one prefill chunk of f16 [K | V] rows.
fn beam_kv_bytes(ctx: u64, native: u32) -> u64 {
    const KV: u64 = 8 * 128;
    let ring_row = 2 * KV * SIZEOF_U16;
    let full_row = if std::env::var("DS4_BEAM_FULL_KV").as_deref() == Ok("f16") {
        ring_row
    } else {
        2 * KV + 2 * 8 * SIZEOF_U16
    };
    let ring = ctx.min(512 + u64::from(native));
    9 * ctx * full_row + 43 * ring * ring_row
}

// C minimax_kv_bytes: every layer keeps every position, 72 bytes of NVFP4
// index key per token and 73,728-byte K/V pages per 128-token block. Past
// the resident context the pages live on SSD and a pinned pool holds one
// layer's every block (at least 128 per layer) plus 33 pins per layer, with
// an int32 slot table per layer and block and a device stage of up to 1,024
// blocks for prefill attention.
fn minimax_kv_bytes(ctx: u64) -> u64 {
    const LAYERS: u64 = 60;
    const PAGE: u64 = 73_728;
    let blocks = ctx.div_ceil(128);
    let index = LAYERS * ctx * 72;
    let resident = env_u32(MINIMAX_RESIDENT_CTX_ENV, MINIMAX_RESIDENT_CTX, 0, 1 << 20);
    if ctx <= u64::from(resident) {
        return index + LAYERS * blocks * PAGE;
    }
    let pool = blocks.max(LAYERS * 128) + LAYERS * (u64::from(MINIMAX_NATIVE_MAX) / 128 + 1);
    index + (pool + blocks.min(1024)) * PAGE + LAYERS * blocks * SIZEOF_I32
}

// C inkling2_kv_bytes: four 3-row F32 convolution histories per layer; 40
// sliding layers keep chunk + 1,023 BF16 K/V rows, the 8 full layers
// 147,456-byte NVFP4 blocks of 128 positions (DS4_INKLING2_KV_BF16=1: BF16
// rows). Past the resident context the full layers keep their resident
// blocks on the device and the rest in a file; pinned memory holds each full
// layer's window (chunk / 128 + 2 blocks), two 256-block read buffers and
// the attention state of a chunk.
fn inkling2_kv_bytes(ctx: u64, native: u32) -> u64 {
    const KV_ROW: u64 = 2 * 1024 * SIZEOF_U16;
    const BLOCK: u64 = 147_456;
    let rows = u64::from(native);
    let hist = 48 * 3 * (2 * 1024 + 2 * 4608) * SIZEOF_F32;
    let rings = 40 * (rows + 1023) * KV_ROW;
    if std::env::var("DS4_INKLING2_KV_BF16").as_deref() == Ok("1") {
        return hist + rings + 8 * ctx * KV_ROW;
    }
    let resident =
        env_u32(INKLING2_RESIDENT_CTX_ENV, INKLING2_RESIDENT_CTX, 0, 1 << 20) / 128 * 128;
    if ctx <= u64::from(resident) {
        return hist + rings + 8 * ctx.div_ceil(128) * BLOCK;
    }
    let pinned = (8 * (rows / 128 + 2) + 2 * 256) * BLOCK;
    let state = rows * 48 * 130 * SIZEOF_F32;
    hist + rings + 8 * (u64::from(resident) / 128).max(1) * BLOCK + pinned + state
}

// C inkling2_draft_bytes: tap rows of one chunk, its mixtures and context
// K/V, the four sliding draft layers' 1,040-row rings and the global one's
// last 65,536 positions (BF16 K and V), the 8-row block, seven proposal steps
// (base and corrected logits, recurrence input and projection), the head
// folded through hidden_out, verify logits and a trial's histories and
// convolution inputs.
fn inkling2_draft_bytes(ctx: u64, rows: u64) -> u64 {
    const H: u64 = 4608;
    const KV: u64 = 1024;
    const Q: u64 = 6144;
    const FF: u64 = 18_432;
    const V: u64 = 201_024;
    const RANK: u64 = 256;
    const RNN_IN: u64 = 2 * RANK + 2 * H;
    const B: u64 = 8;
    const STEPS: u64 = B - 1;
    const TAPS: u64 = 8;
    const LAYERS: u64 = 5;
    const LOCAL: u64 = 1031 + B + 1;
    const GLOBAL: u64 = 65_536;
    const TRIAL_ROW: u64 = 2 * KV + 2 * H;
    let f = SIZEOF_F32;
    let rings = ((LAYERS - 1) * LOCAL + ctx.min(GLOBAL) + B + 1) * 2 * KV * SIZEOF_U16;
    (LAYERS + 1) * TAPS * f
        + rows * TAPS * H * SIZEOF_U16
        + rows * (2 * H + 2 * KV) * f
        + H * f
        + rings
        + B * (4 * H + 2 * Q + 2 * KV + 2 * FF) * f
        + STEPS * (2 * V + RNN_IN + 3 * RANK) * f
        + 5 * RANK * f
        + B * SIZEOF_I32
        + V * (RANK + 1) * SIZEOF_U16
        + B * V * f
        + B * SIZEOF_I32
        + 48 * 3 * TRIAL_ROW * f
        + 48 * B * TRIAL_ROW * f
}

// C inkling2_workspace_bytes on the CUDA kernels: logits, the
// INKLING2_ROW_BUFFERS rows, decode attention partials, the q4p input (at
// least the router widened to F32), cuBLAS and routes, the routed-expert
// decode tables and, above verify widths, the FP8 MMA planes.
fn inkling2_workspace_bytes(rows: u64) -> u64 {
    const HIDDEN: u64 = 4608;
    const FFN: u64 = 2304;
    const USED: u64 = 8;
    let align = |n: u64| n.div_ceil(256) * 256;
    // F32 words: x/resid/xq/xk/xv, q/gate/heads, r, sinks, k/v inputs,
    // dynamic taps, attention and MoE outputs, router, routes and weights;
    // BF16: embedding, relative-bias and block-state rows.
    let row = (5 * HIDDEN + 3 * 6144 + 768 + 48 + 2 * 1024 + 2 * 32 + 2 * HIDDEN + 384 + 2 * USED)
        * SIZEOF_F32
        + (HIDDEN + 48 * 1024 + 8 * HIDDEN) * SIZEOF_U16;
    let partials = 8 * 48 * 64 * 132 * SIZEOF_F32;
    let q4p = (rows * 6144 * SIZEOF_U16 * 2).max(384 * HIDDEN * SIZEOF_F32);
    let linear = GLMVQ_CUBLAS_WORKSPACE + rows * USED * SIZEOF_U32;
    let pairs = rows * USED;
    // FP8 rows and scales, gate, E4M3 SwiGLU rows and scales, down, order,
    // three item lists (32-byte items), pair rows and scales.
    let mma = if rows > GLMVQ_VERIFY_ROWS {
        align(rows * HIDDEN)
            + align(rows * SIZEOF_F32)
            + align(pairs * FFN * SIZEOF_U16)
            + align(pairs * FFN)
            + align(pairs * FFN / 128 * SIZEOF_F32)
            + align(pairs * HIDDEN * SIZEOF_U16)
            + align(pairs * SIZEOF_U32)
            + align(3 * (384 + pairs / 128) * 32)
            + align(pairs * SIZEOF_U32)
            + align(pairs * SIZEOF_F32)
    } else {
        0
    };
    201_024 * SIZEOF_F32 + rows * row + partials + q4p + linear + INKLING2_DECODE_BYTES + mma
}

// C minimax_draft_bytes: BF16 taps of one chunk, the widened fc input
// (256 rows), context and K/V rows, five BF16 rings of 4,104 positions,
// then the seven block rows (residual, norm, output, q, heads, attention
// partials, k, v, FFN gate/up, RoPE, draft logits) and the eight verify
// rows (logits, draft and target ids).
fn minimax_draft_bytes(rows: u64) -> u64 {
    const HIDDEN: u64 = 6144;
    const Q: u64 = 8192;
    const KV: u64 = 512;
    const FF: u64 = 12_288;
    let taps = rows * 5 * HIDDEN * SIZEOF_U16;
    let fcin = 256 * 5 * HIDDEN * SIZEOF_F32;
    let context = rows * (HIDDEN + 2 * KV) * SIZEOF_F32;
    let rings = 5 * 2 * 4104 * KV * SIZEOF_U16;
    // Draft attention partials: 64 heads x 33 chunks of 128 ring keys x 130.
    let block =
        7 * (3 * HIDDEN + 2 * Q + 2 * KV + 2 * FF + 64 + 200_064 + 64 * 33 * 130) * SIZEOF_F32;
    // Verify rows: the anchor and seven proposals (logits, draft and target ids).
    let verify = 8 * (200_064 + 2) * SIZEOF_F32;
    taps + fcin + context + rings + block + verify
}

// C minimax_workspace_bytes on the CUDA kernels: logits, the
// MINIMAX_ROW_BUFFERS rows, decode attention partials, the indexer's block
// scores, the q4p input, cuBLAS and routes, then the routed-expert decode
// tables and, above decode widths, the FP8 MMA planes.
fn minimax_workspace_bytes(ctx: u64, rows: u64) -> u64 {
    const HIDDEN: u64 = 6144;
    const FFN: u64 = 3072;
    const USED: u64 = 4;
    let align = |n: u64| n.div_ceil(256) * 256;
    // token, cur/norm/attn_out/ffn_out/shared, q/heads, k/v/index_q,
    // index_k, the dense gate/up, q4p's prepared FP16 rows and their scale,
    // router, routes and weights, block ids, BF16 embedding staging, RoPE rows.
    let row = 1
        + 5 * HIDDEN
        + 2 * 8192
        + 3 * 512
        + 128
        + 2 * 12_288
        + 12_288 / 2
        + 1
        + 128
        + 2 * USED
        + 64
        + HIDDEN / 2
        + 64;
    // Split attention partials of up to eight rows (decode, DSpark verify).
    let partials = 8 * 64 * 16 * (128 + 2) * SIZEOF_F32;
    let score_row = 4 * ctx.div_ceil(128) * SIZEOF_F32;
    let score_cap = if MINIMAX_SCORE_BUDGET > score_row {
        MINIMAX_SCORE_BUDGET / score_row * score_row
    } else {
        score_row
    };
    let scores = (rows * score_row).min(score_cap);
    let q4p = rows * 12_288 * SIZEOF_U16 * 2;
    let linear = GLMVQ_CUBLAS_WORKSPACE + rows * 8 * SIZEOF_U32;
    let pairs = rows * USED;
    // Up to eight rows run the decode experts row by row (C MM_DECODE_ROWS).
    let mma = if rows > 8 {
        align(rows * HIDDEN)
            + align(rows * HIDDEN / 128 * SIZEOF_F32)
            + align(pairs * FFN * SIZEOF_U16)
            + align(pairs * FFN)
            + align(pairs * FFN / 128 * SIZEOF_F32)
            + align(pairs * HIDDEN * SIZEOF_U16)
            + align(pairs * BEAM_MMA_ITEM_BYTES)
            + align(pairs * SIZEOF_U32)
            // Warp-specialized items (gate, up, down; 48 B each) and pair tokens.
            + align(3 * (128 + pairs / 64) * 48)
            + align(pairs * SIZEOF_U32)
    } else {
        0
    };
    (200_064 + rows * row) * SIZEOF_F32
        + partials
        + scores
        + q4p
        + linear
        + MINIMAX_DECODE_BYTES
        + mma
}

// C axk2_kv_bytes: every layer keeps every position: a 512-byte E4M3
// latent row and 64 BF16 rope keys, a 128-byte FP8 index key (256 BF16
// bytes under DS4_AXK2_INDEX_KEYS=bf16), each FP8 cache with one exponent
// per row rounded up to 32 rows.
fn axk2_kv_bytes(ctx: u64) -> u64 {
    let exps = ctx.div_ceil(32) * 32;
    let keys = if std::env::var("DS4_AXK2_INDEX_KEYS").as_deref() == Ok("bf16") {
        ctx * 128 * SIZEOF_U16
    } else {
        ctx * 128 + exps
    };
    61 * (ctx * 512 + exps + ctx * 64 * SIZEOF_U16 + keys)
}

// C axk2_workspace_bytes on the CUDA kernels: logits, the AXK2_ROW_BUFFERS
// rows, attention slices of up to 256 rows (q_abs, latent output, the
// cuBLAS absorb operands above four rows), flash partials, index scores
// within AXK2_SCORE_BUDGET and the top-k tree's candidates (at most as
// many), the q4p input, cuBLAS and routes, then the routed-expert decode
// tables and, above one row, the FP8 MMA planes.
fn axk2_workspace_bytes(ctx: u64, rows: u64) -> u64 {
    const HIDDEN: u64 = 7168;
    const FFN: u64 = 2048;
    const USED: u64 = 8;
    const LATENT: u64 = 64 * 512;
    const NOPE: u64 = 64 * 128;
    let align = |n: u64| n.div_ceil(256) * 256;
    // Four-byte columns of AXK2_ROW_BUFFERS: cur/norm/attn_out/shared/
    // ffn_out, q ranks, q_b input, kv, q_b, q, gate/heads, indexer q/k/w,
    // selected, FFN up, router, routes and weights, embedding, RoPE and the
    // gated norm's decode scratch.
    const ROW: u64 = 5 * HIDDEN
        + 2 * 1536
        + 3072
        + 576
        + 20_480
        + 12_288
        + 2 * 8192
        + 8192
        + 128
        + 64
        + 2048
        + 18_432
        + 256
        + 2 * USED
        + HIDDEN / 2
        + 64
        + 17;
    let slice = rows.min(256);
    let attn = 2 * slice * LATENT * SIZEOF_F32;
    // kv_b restored to BF16, q's BF16 nope part and latent output, F32 value.
    let absorb = if slice > 4 {
        align(16_384 * 512 * SIZEOF_U16)
            + align(slice * NOPE * SIZEOF_U16)
            + align(slice * LATENT * SIZEOF_U16)
            + align(slice * NOPE * SIZEOF_F32)
    } else {
        0
    };
    let scores = 2
        * (AXK2_SCORE_BUDGET / (ctx.max(1) * SIZEOF_F32))
            .min(rows)
            .max(1)
        * ctx
        * SIZEOF_F32;
    let q4p = (rows * 18_432 * SIZEOF_U16 * 2).max(256 * HIDDEN * SIZEOF_F32);
    let linear = GLMVQ_CUBLAS_WORKSPACE + rows * USED * SIZEOF_U32;
    let pairs = rows * USED;
    let mma = if rows > 1 {
        align(rows * HIDDEN)
            + align(rows * (HIDDEN / 128) * SIZEOF_F32)
            + align(pairs * FFN * SIZEOF_U16)
            + align(pairs * FFN)
            + align(pairs * (FFN / 128) * SIZEOF_F32)
            + align(pairs * HIDDEN * SIZEOF_U16)
            + align(pairs * BEAM_MMA_ITEM_BYTES)
            + align(pairs * SIZEOF_U32)
    } else {
        0
    };
    (163_840 + 32 + rows * ROW) * SIZEOF_F32
        + attn
        + absorb
        + AXK2_FLASH_BYTES
        + scores
        + q4p
        + linear
        + AXK2_DECODE_BYTES
        + mma
}

// C k2h_kv_bytes: every layer keeps NVFP4 K and V pages of 128 positions,
// 8 KV heads x 18,432 bytes per page (70,272 bytes per token over 61 layers).
fn k2h_kv_bytes(ctx: u64) -> u64 {
    const LAYERS: u64 = 61;
    const PAGE: u64 = 147_456;
    LAYERS * ctx.div_ceil(128) * PAGE
}

// C k2h_workspace_bytes: logits, the two FFN buffers (the shared expert's
// rows, at least one 16,384-wide dense row), the K2H_ROW_BUFFERS rows, the
// decode attention partials, 1 MiB of GVQ scratch, cuBLAS and the routes,
// then the expert decode tables and, above verify widths, the FP8 MMA planes
// (k2h_mma_plan, 256-byte aligned pieces).
fn k2h_workspace_bytes(rows: u64) -> u64 {
    const VOCAB: u64 = 250_624;
    let ff = 2 * (rows * 1792).max(16_384) * SIZEOF_F32;
    let gvq = MIB + GLMVQ_CUBLAS_WORKSPACE + rows * 8 * SIZEOF_U32;
    let mut experts = K2H_DECODE_BYTES;
    if rows > 4 {
        let pairs = rows * 8;
        let a = |bytes: u64| bytes.div_ceil(256) * 256;
        // x8, xs, gate, mid8, ms, down, order, 64-pair items (48 B), tokens.
        experts += a(rows * 6144)
            + a(rows * 48 * SIZEOF_F32)
            + a(pairs * 1792 * 2)
            + a(pairs * 1792)
            + a(pairs * 14 * SIZEOF_F32)
            + a(pairs * 6144 * 2)
            + a(pairs * SIZEOF_U32)
            + a(3 * (192 + pairs / 64) * 48)
            + a(pairs * SIZEOF_U32);
    }
    VOCAB * SIZEOF_F32 + ff + rows * K2H_ROW_BYTES + K2H_ATTN_BYTES + gvq + experts
}

// C beam_workspace_bytes on the CUDA kernels: logits, the BEAM_ROW_BUFFERS
// rows, split-decode partials, the q4p input, cuBLAS and routes, then the
// routed-expert decode tables and, above verify widths, the FP8 MMA planes.
fn beam_workspace_bytes(rows: u64) -> u64 {
    const HIDDEN: u64 = 5120;
    const FFN: u64 = 2560;
    const USED: u64 = 8;
    let align = |n: u64| n.div_ceil(256) * 256;
    // token, cur/norm/attn_out/ffn_out, q/gate/heads, k/v, the dense
    // gate/up, router, routes and weights, BF16 embedding staging, the
    // RoPE cos/sin and query-scale row.
    let row = 1 + 4 * HIDDEN + 3 * 6144 + 2 * 1024 + 2 * 20480 + 256 + 2 * USED + HIDDEN / 2 + 129;
    let partials = 48 * 128 * (128 + 2) * SIZEOF_F32;
    let q4p = rows * 20480 * SIZEOF_U16 * 2;
    let linear = GLMVQ_CUBLAS_WORKSPACE + rows * USED * SIZEOF_U32;
    let pairs = rows * USED;
    let mma = if rows > GLMVQ_VERIFY_ROWS {
        align(rows * HIDDEN)
            + align(rows * HIDDEN / 128 * SIZEOF_F32)
            + align(pairs * FFN * SIZEOF_U16)
            + align(pairs * FFN)
            + align(pairs * FFN / 128 * SIZEOF_F32)
            + align(pairs * HIDDEN * SIZEOF_U16)
            + align(pairs * BEAM_MMA_ITEM_BYTES)
            + align(pairs * SIZEOF_U32)
    } else {
        0
    };
    (151_936 + rows * row) * SIZEOF_F32 + partials + q4p + linear + BEAM_DECODE_BYTES + mma
}

// C beam_draft_bytes: five f16 [K | V] context rings of 4,096 + 16 slots, the
// tap rows of one prefill chunk, then the 16-row block (six hidden-wide rows,
// conv coefficients, K/V, the SwiGLU pair, capped logits, selector rows, ids).
fn beam_draft_bytes(rows: u64) -> u64 {
    const HIDDEN: u64 = 5120;
    const KV: u64 = 1024;
    let rings = 5 * (4096 + 16) * 2 * KV * SIZEOF_U16;
    let taps = rows * (2 * HIDDEN + 2 * KV) * SIZEOF_F32;
    let block = 16 * (6 * HIDDEN + 1280 + 2 * KV + 2 * 17408 + 151_936 + 256 + 1) * SIZEOF_F32;
    rings + taps + block
}

// C motif3_graph_memory_estimate, excluding the separately quoted bank caches.
fn motif_graph_bytes(s: Shape, native: u32) -> u64 {
    let hidden = u64::from(s.n_embd);
    let hc = u64::from(s.n_hc);
    let heads = u64::from(s.n_head);
    let kv_heads = u64::from(s.n_head_kv);
    let head_dim = u64::from(s.n_head_dim);
    let value_dim = u64::from(s.n_value_dim);
    let clean_heads = heads - u64::from(s.n_noise_head);
    let latent = u64::from(s.n_kv_lora);
    let rot = u64::from(s.n_rot);
    let used = u64::from(s.n_expert_used);
    let ff = u64::from(s.n_ff_exp);
    let row_f32 = 3 * hc * hidden
        + 4 * hc
        + 2 * hc * hc
        + 9 * hidden
        + 2 * u64::from(s.n_lora_q)
        + 2 * heads * head_dim
        + 2 * clean_heads * value_dim
        + 3 * latent
        + rot
        + kv_heads * (head_dim - rot + value_dim)
        + 2 * heads * latent
        + kv_heads * (head_dim + value_dim)
        + clean_heads
        + 2 * heads * value_dim
        + 2 * heads
        + 3 * u64::from(s.n_ff_dense)
        + 3 * ff
        + 2 * u64::from(s.n_expert)
        + used
        + 3 * used * ff
        + used * hidden;
    let cap = u64::from(native);
    (cap * row_f32 + rot + u64::from(s.n_vocab)) * SIZEOF_F32 + cap * (2 + used) * SIZEOF_I32
}

// Preserve both bank-fit and serial-fallback margins. These are reserves,
// not resident memory: never credit them back after model open.
fn quote_fit_headroom(req: &ServingRequest, caps: ServingCaps, facts: &EngineFacts) -> u64 {
    let serial = quote_session_headroom(req);
    if !quote_batch_alloc(req, caps, facts)
        || !matches!(
            caps.family,
            ModelFamily::Motif3
                | ModelFamily::ExaoneMoe
                | ModelFamily::Step37
                | ModelFamily::Glm53
                | ModelFamily::DeepSeek4
                | ModelFamily::Ling31Vq
                | ModelFamily::BeamVq
                | ModelFamily::MinimaxVq
                | ModelFamily::Inkling2Vq
                | ModelFamily::Ernie55Vq
                | ModelFamily::Axk2Vq
                | ModelFamily::K2hVq
                | ModelFamily::Hy4
        )
    {
        return serial;
    }
    if let Some(mb) = env_nonnegative_mb(FIT_HEADROOM_ENV) {
        return mb.saturating_mul(MIB).max(serial);
    }
    if std::env::var(FIT_DERIVED_ENV).as_deref() == Ok("0") {
        return (FIT_STATIC_MB * MIB).max(serial);
    }
    let burst = env_nonnegative_mb(FIT_BURST_ENV).unwrap_or(
        if crate::ling32_media::serves(caps.variant as i32) {
            LING32_FIT_BURST_MB
        } else if caps.family == ModelFamily::Ling31Vq {
            LING31_FIT_BURST_MB
        } else {
            FIT_BURST_MB
        },
    );
    req.mem_floor_gb
        .saturating_mul(GIB)
        .saturating_add(burst.saturating_mul(MIB))
        .max(serial)
}

fn quote_session_headroom(req: &ServingRequest) -> u64 {
    if req.backend != Backend::Cuda || std::env::var(SESSION_FIT_ENV).as_deref() == Ok("0") {
        return 0;
    }
    env_nonnegative_mb(SESSION_HEADROOM_ENV)
        .unwrap_or(SESSION_HEADROOM_MB)
        .saturating_mul(MIB)
}

// Native atol accepts a signed decimal prefix and maps nonnumeric text to 0.
fn env_nonnegative_mb(key: &str) -> Option<u64> {
    let raw = std::env::var(key).ok()?;
    if raw.is_empty() {
        return None;
    }
    let text = raw.trim_start();
    let negative = text.starts_with('-');
    let digits = text
        .strip_prefix('-')
        .or_else(|| text.strip_prefix('+'))
        .unwrap_or(text);
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    let n = digits[..end].parse::<u64>().unwrap_or(0);
    if negative && n != 0 {
        return None;
    }
    Some(n)
}

fn resident_runtime(facts: &EngineFacts) -> u64 {
    // A refused batch fit destroys its runtime. The serial graph is still
    // lazy, so only the model mappings may be credited on that fallback.
    if facts.cont_lane == Some(false) || facts.banks_fitted.is_none() {
        return 0;
    }
    // Media stays lazy until image use. Checkpoint slabs reserve virtual
    // addresses at fit but map physical pages only on capture. Both costs
    // must remain available after a successful fit, without resident credit.
    let banks = facts.banks_fitted.unwrap_or(0);
    facts
        .per_bank_bytes
        .unwrap_or(0)
        .saturating_mul(u64::from(banks))
        .saturating_add(facts.mtp_state_bytes.unwrap_or(0))
        .saturating_add(facts.scratch_bytes.unwrap_or(0))
        .saturating_add(facts.ple_bytes.unwrap_or(0))
}

fn credit_resident(facts: &mut EngineFacts, live: u64, mapped: u64) {
    if live == 0 {
        return;
    }
    facts.host_available_bytes = Some(
        live.saturating_add(mapped)
            .saturating_add(resident_runtime(facts)),
    );
}

fn bank_kv_bytes(shape: Shape, ctx: u64, native: u32) -> u64 {
    if shape.family == ModelFamily::SolarOpen2 {
        let gqa = (0..shape.n_layer).filter(|il| il % 4 == 0).count() as u64;
        return gqa
            .saturating_mul(ctx)
            .saturating_mul(solar_kv_row_bytes(shape))
            .saturating_add(solar_checkpoint_slot_bytes(shape));
    }
    if shape.family == ModelFamily::Gemma4Vq {
        // ds4_gemma4_plan.h (gemma4_is_full) and ds4_gemma4.h
        // (ds4_gemma4_kv_rows): 25 sliding layers hold window + the widest
        // block one forward writes in a ring (the prefill chunk or one draft
        // round's verify block), the five full layers hold the whole context.
        // The generic 30 x ctx charge prices layers the engine never
        // allocates at that width.
        // ds4_gemma4.h (ds4_gemma4_full_kv_row): the five full layers may
        // keep E4M3 K | E4M3 V | one f16 scale per KV head each under
        // DS4_GEMMA4_FULL_KV=fp8; the sliding rings stay bf16.
        let fp8 = std::env::var("DS4_GEMMA4_FULL_KV").ok().as_deref() == Some("fp8");
        let full_row = if fp8 {
            GEMMA4_FULL_KV_HEADS * GEMMA4_FULL_HEAD_DIM * 2 + GEMMA4_FULL_KV_HEADS * 2 * 2
        } else {
            GEMMA4_FULL_KV_HEADS * GEMMA4_FULL_HEAD_DIM * 2 * 2
        };
        let sliding_row = GEMMA4_SLIDING_KV_HEADS * GEMMA4_SLIDING_HEAD_DIM * 2 * 2;
        let block = u64::from(native).max(GEMMA4_MTP_DRAFTS as u64 + 1);
        let sliding = ctx.min(GEMMA4_WINDOW + block);
        let mut rows = 0u64;
        for il in 0..GEMMA4_LAYERS {
            let is_full = matches!(il, 5 | 11 | 17 | 23 | 29);
            rows = rows.saturating_add(if is_full {
                ctx.saturating_mul(full_row)
            } else {
                sliding.saturating_mul(sliding_row)
            });
        }
        return rows;
    }
    if shape.family == ModelFamily::Motif3 {
        // Native reserves an extra MTP window even when speculation is off.
        let sliding = ctx.min(u64::from(shape.n_swa) + 1 + u64::from(native));
        let rows = (0..=shape.n_layer).fold(0u64, |rows, il| {
            rows.saturating_add(if motif_layer_is_full(shape, il) {
                ctx
            } else {
                sliding
            })
        });
        return rows.saturating_mul(motif_kv_row_bytes(shape));
    }
    let row = if shape.n_kv_lora > 0 {
        u64::from(shape.n_kv_lora + shape.n_key_mla + shape.n_value_mla).max(1) * 2
    } else {
        2 * u64::from(shape.n_head_kv.max(1))
            * u64::from(shape.n_head_dim.max(shape.n_value_dim).max(1))
            * 2
    };
    let tokens = match shape.family {
        ModelFamily::ExaoneMoe => exaone_kv_tokens(shape, ctx, native),
        ModelFamily::Step37 => step_kv_tokens(shape, ctx, native),
        _ => u64::from(shape.n_layer).saturating_mul(ctx),
    };
    tokens.saturating_mul(row)
}

/// How many layers of a Gemma-4 artifact keep their routed experts host-cold
/// on the lane this request selects. The native rule
/// (ds4.c:74380-74395): DS4_GEMMA4_CPU_MOE and the slot-cache lane leave
/// every layer cold, the per-layer host split leaves the first N cold, and
/// the all-GPU lanes leave none cold.
fn gemma4_host_cold_layers() -> u32 {
    let cpu_moe = matches!(
        std::env::var(GEMMA4_CPU_MOE_ENV).as_deref(),
        Ok("1" | "true" | "on")
    );
    if cpu_moe || gemma4_env_count(GEMMA4_CACHE_MIB_ENV) > 0 {
        return GEMMA4_LAYERS;
    }
    gemma4_env_count(GEMMA4_CPU_LAYERS_ENV).min(GEMMA4_LAYERS)
}

/// A non-negative count the engine parses with strtol; anything else is 0.
fn gemma4_env_count(name: &str) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
}

/// Peak shared split/softmax buffer. Match the native geometry and its strtol span.
fn gemma4_split_peak(ctx: u32, cap: u32, drafts: u32) -> u64 {
    let off = |name| matches!(std::env::var(name).as_deref(), Ok("0" | "false" | "off"));
    if off("DS4_GEMMA4_ATTN_SPLIT") {
        return 0;
    }
    let exact = matches!(
        std::env::var("DS4_GEMMA4_EXACT_PREFILL").as_deref(),
        Ok("1" | "true" | "on")
    );
    let rows = if exact {
        1
    } else {
        cap.max(drafts + 1).min(GEMMA4_HEAD_ROWS).min(ctx)
    };
    let sliding_only = std::env::var("DS4_GEMMA4_FULL_KV").as_deref() == Ok("fp8")
        && off("DS4_GEMMA4_ATTN_SPLIT_MMA");
    let (keys, dim) = if sliding_only {
        (u64::from(ctx).min(GEMMA4_WINDOW), GEMMA4_SLIDING_HEAD_DIM)
    } else {
        (u64::from(ctx), GEMMA4_FULL_HEAD_DIM)
    };
    let raw = std::env::var("DS4_GEMMA4_ATTN_SPLIT_SPAN").unwrap_or_default();
    let start = raw.trim_start();
    let span = start
        .strip_prefix('+')
        .unwrap_or(start)
        .bytes()
        .take_while(u8::is_ascii_digit)
        .fold(0u64, |n, digit| {
            (n * 10 + u64::from(digit - b'0')).min(4096)
        });
    let span = if span == 0 { 64 } else { span.max(16) };
    u64::from(rows) * keys.div_ceil(span) * GEMMA4_HEADS * (dim + 2) * SIZEOF_F32
}

/// The Gemma-4 session graph's non-KV half, term for term
/// `gemma4_session_memory` (ds4_gemma4_bind.inc:283-290): the activation set
/// `gemma4_activation_bytes` (ds4_gemma4_plan.h), the linear workspace
/// `ds4_gpu_gvq_workspace_linear` (ds4_glmvq_gpu.cuh:311) and the
/// routed-expert scratch `ds4_gpu_g4_moe_bytes` (ds4_gemma4_gpu.cuh:818).
/// The KV rows are priced by `bank_kv_bytes`.
///
/// The rows are `gemma4_token_rows(cap)`: a draft round's verify block is
/// seven rows even when the prefill chunk is narrower.
fn gemma4_workspace_bytes(cap: u32) -> u64 {
    let rows = u64::from(cap.max(GEMMA4_MTP_DRAFTS + 1));
    // gemma4_activation_bytes: five hidden rows (cur, norm, branch, tmp,
    // exp_acc), three dense-FF rows, the wide query and attention buffers at
    // the full-layer width, two widest KV rows, the router scores and the
    // top-8 selection, plus token/position rows, tied logits and rotary tables.
    let per_row = 5 * GEMMA4_EMBED
        + 3 * GEMMA4_DENSE
        + 2 * GEMMA4_HEADS * GEMMA4_FULL_HEAD_DIM
        + 2 * GEMMA4_SLIDING_KV_HEADS * GEMMA4_SLIDING_HEAD_DIM
        + GEMMA4_EXPERTS
        + 2 * GEMMA4_USED;
    let activation = rows * per_row * SIZEOF_F32
        + rows * (SIZEOF_I32 + SIZEOF_U32)
        + (GEMMA4_VOCAB + GEMMA4_SLIDING_HEAD_DIM / 2 + GEMMA4_FULL_HEAD_DIM / 2) * SIZEOF_F32;
    let linear = GVQ_CUBLAS_WORKSPACE + rows * GVQ_USED * SIZEOF_U32;
    // ds4_gpu_g4_moe_bytes: one pair per (row, expert use) with in/out at the
    // hidden width, gate/up/mid at the expert FF width, order/routes/tokpair
    // index rows, the layer book of glmvq_matrix, and the bf16 staging row.
    let pairs = rows * GEMMA4_USED;
    let moe = pairs * GEMMA4_EMBED * SIZEOF_F32 * 2
        + pairs * GEMMA4_FF * SIZEOF_F32 * 3
        + pairs * SIZEOF_U32
        + pairs * GEMMA4_USED * SIZEOF_U32
        + pairs * SIZEOF_I32
        + pairs * SIZEOF_F32
        + u64::from(GEMMA4_LAYERS) * 3 * GEMMA4_EXPERTS * GLMVQ_MATRIX_BYTES
        + GEMMA4_USED * GEMMA4_FF * SIZEOF_U16;
    activation.saturating_add(linear).saturating_add(moe)
}

/// The native fit gate reserves a maximum-width draft block and its own
/// one-row linear context, independent of the trunk's shared workspace.
fn gemma4_mtp_bytes() -> u64 {
    let rows = u64::from(GEMMA4_MTP_DRAFTS + 1);
    let floats = 4 * GEMMA4_EMBED
        + 3 * GEMMA4_MTP_EMBED
        + 2 * GEMMA4_HEADS * GEMMA4_FULL_HEAD_DIM
        + 3 * GEMMA4_MTP_FFN
        + (rows + 1) * GEMMA4_VOCAB;
    floats * SIZEOF_F32
        + 2 * rows * SIZEOF_I32
        + SIZEOF_U32
        + GVQ_CUBLAS_WORKSPACE
        + GVQ_USED * SIZEOF_U32
}

/// Bonsai (qwen35) per-bank footprint.
///
/// Only every `n_swa_period`-th layer is gated attention and keeps a key/value
/// row per token; the rest are gated delta-net layers whose state is a fixed
/// recurrent matrix plus a convolution window, so their cost does not grow with
/// the context. The generic `bank_kv_bytes` charges all 64 blocks as attention
/// rows and overstates the bank fourfold, which is what refused the plan at any
/// usable context.
///
/// The numbers mirror the native allocations: `qwen35_graph_open` (CUDA, f16
/// rows for the attention layers and the chunk-sized transient buffers) and
/// `ds4_qwen35_ref_state_init` (CPU, one f32 row per token per block).
fn qwen35_bank_bytes(shape: Shape, ctx: u32, cap: u32, backend: Backend) -> u64 {
    if ctx == 0 {
        return 0;
    }
    let ctx = u64::from(ctx);
    let interval = shape.n_swa_period.max(1);
    let full = (0..shape.n_layer)
        .filter(|il| (il + 1) % interval == 0)
        .count() as u64;
    let linear = u64::from(shape.n_layer).saturating_sub(full);
    let head_dim = u64::from(shape.n_kda_head_dim);
    let v_heads = u64::from(crate::qwen35::LIN_V_HEAD);
    let k_heads = u64::from(crate::qwen35::LIN_K_HEAD);
    let v_dim = v_heads.saturating_mul(head_dim);
    let conv_dim = k_heads
        .saturating_mul(2)
        .saturating_add(v_heads)
        .saturating_mul(head_dim);
    let kv_elems = u64::from(shape.n_head_kv).saturating_mul(u64::from(shape.n_head_dim));

    let (cache_layers, element) = match backend {
        Backend::Cuda => (full, SIZEOF_U16),
        Backend::Metal | Backend::Cpu => (u64::from(shape.n_layer), SIZEOF_F32),
    };
    let mut bytes = cache_layers
        .saturating_mul(ctx)
        .saturating_mul(2 * kv_elems)
        .saturating_mul(element);
    bytes = bytes
        .saturating_add(
            linear
                .saturating_mul(v_dim)
                .saturating_mul(head_dim)
                .saturating_mul(SIZEOF_F32),
        )
        .saturating_add(
            linear
                .saturating_mul(u64::from(shape.n_ssm_conv.saturating_sub(1)))
                .saturating_mul(conv_dim)
                .saturating_mul(SIZEOF_F32),
        );
    if backend == Backend::Cuda {
        bytes = bytes.saturating_add(qwen35_transient_bytes(shape, ctx, cap));
    }
    bytes.saturating_add(u64::from(shape.n_vocab).saturating_mul(SIZEOF_F32))
}

/// The chunk-sized buffers `qwen35_graph_open` allocates once, in f32. `cap` is
/// the rows one forward carries (`DS4_QWEN35_PREFILL_CHUNK`, 512 by default).
fn qwen35_transient_bytes(shape: Shape, ctx: u64, cap: u32) -> u64 {
    if cap == 0 {
        return 0;
    }
    let rows = u64::from(cap);
    let hidden = u64::from(shape.n_embd);
    let head = u64::from(shape.n_head).saturating_mul(u64::from(shape.n_head_dim));
    let kv = u64::from(shape.n_head_kv).saturating_mul(u64::from(shape.n_head_dim));
    let v_heads = u64::from(crate::qwen35::LIN_V_HEAD);
    let v_dim = v_heads.saturating_mul(u64::from(shape.n_kda_head_dim));
    let conv_dim = (u64::from(crate::qwen35::LIN_K_HEAD)
        .saturating_mul(2)
        .saturating_add(v_heads))
    .saturating_mul(u64::from(shape.n_kda_head_dim));
    let widest = hidden.max(u64::from(shape.n_ff_dense)).max(v_dim).max(head);
    let ffn = u64::from(shape.n_ff_dense);
    // h, normed, blk, xt, qkv, z, ga, gb, lin_o, qg, q, gate, kp, vp, o, ffn_g, ffn_u
    let width = hidden
        .saturating_mul(2)
        .saturating_add(widest.saturating_mul(2))
        .saturating_add(conv_dim)
        .saturating_add(v_dim.saturating_mul(2))
        .saturating_add(v_heads.saturating_mul(2))
        .saturating_add(head.saturating_mul(4))
        .saturating_add(kv.saturating_mul(2))
        .saturating_add(ffn.saturating_mul(2));
    let mut bytes = rows.saturating_mul(width).saturating_mul(SIZEOF_F32);
    // tokens (u32 rows), h_row (one hidden row), pos3 (ctx rows of four u32).
    bytes = bytes
        .saturating_add(rows.saturating_mul(SIZEOF_U32))
        .saturating_add(hidden.saturating_mul(SIZEOF_F32))
        .saturating_add(ctx.saturating_mul(4).saturating_mul(SIZEOF_U32));
    bytes
}

fn step_kv_tokens(shape: Shape, ctx: u64, native: u32) -> u64 {
    let sliding = ctx.min(u64::from(shape.n_swa) + u64::from(native));
    (0..shape.n_layer)
        .map(|il| {
            if il.is_multiple_of(shape.n_swa_period.max(1)) {
                ctx
            } else {
                sliding
            }
        })
        .sum()
}

fn motif_layer_is_full(shape: Shape, il: u32) -> bool {
    il < shape.n_layer && shape.n_swa_period != 0 && il.is_multiple_of(shape.n_swa_period)
}

fn motif_kv_row_bytes(shape: Shape) -> u64 {
    (u64::from(shape.n_kv_lora) + u64::from(shape.n_rot)) * SIZEOF_U16
}

// Match solar_kv_row_bytes, including the per-head quantization scales.
fn solar_kv_row_bytes(shape: Shape) -> u64 {
    let dim = u64::from(shape.n_head_kv) * u64::from(shape.n_head_dim);
    let scales = u64::from(shape.n_head_kv) * 2 * SIZEOF_U16;
    let format = std::env::var(SOLAR_KV_FORMAT_ENV).unwrap_or_default();
    match format.as_str() {
        "" | "hybrid" | "kfp8-vfp4" | "k-fp8/v-fp4" => dim + dim / 2 + scales,
        "fp8" | "e4m3" => dim * 2 + scales,
        "fp4" | "e2m1" => dim + scales,
        // Unknown values fail native open; keep their quote conservative.
        _ => dim * 2 * SIZEOF_U16,
    }
}

// C `exaone_graph_layer_kv_cap`: 12 LLLG global layers own ctx; the other
// 36 keep the 128-token window plus one prefill chunk.
fn exaone_kv_tokens(shape: Shape, ctx: u64, native: u32) -> u64 {
    let ctx_u32 = ctx.min(u64::from(u32::MAX)) as u32;
    let n_exec = shape.n_layer.saturating_sub(shape.n_nextn_predict);
    let prefill = native.min(ctx_u32);

    (0..n_exec)
        .map(|il| u64::from(exaone_layer_kv_cap(il, ctx_u32, prefill, shape)))
        .sum()
}

fn exaone_layer_kv_cap(il: u32, ctx: u32, prefill: u32, shape: Shape) -> u32 {
    if !exaone_layer_is_sliding(il, shape) {
        return ctx;
    }
    (u64::from(shape.n_swa) + u64::from(prefill)).min(u64::from(ctx)) as u32
}

fn exaone_layer_is_sliding(il: u32, shape: Shape) -> bool {
    shape.n_swa != 0
        && shape.n_swa_period != 0
        && (il % shape.n_swa_period) != shape.n_swa_period - 1
}

fn ple_cache_bytes(caps: ServingCaps) -> u64 {
    if caps.family != ModelFamily::Qwen4Exp {
        return 0;
    }
    ple_cache_mb().saturating_mul(MIB)
}

// C qwen4exp_engine_open_ple: only 512/1024/2048, else 2048.
fn ple_cache_mb() -> u64 {
    let Ok(raw) = std::env::var(PLE_CACHE_MB_ENV) else {
        return DEFAULT_PLE_CACHE_MB;
    };
    let Ok(mb) = raw.parse::<u64>() else {
        return DEFAULT_PLE_CACHE_MB;
    };
    if !ple_cache_mb_valid(mb) {
        return DEFAULT_PLE_CACHE_MB;
    }
    mb
}

fn ple_cache_mb_valid(mb: u64) -> bool {
    mb == PLE_CACHE_MB_512 || mb == PLE_CACHE_MB_1024 || mb == DEFAULT_PLE_CACHE_MB
}

fn file_len(path: Option<&Path>) -> u64 {
    path.and_then(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0)
}

#[cfg(any(target_os = "macos", test))]
fn parse_vm_stat(text: &str) -> Option<u64> {
    let page_size = text
        .lines()
        .next()?
        .split_once("page size of ")?
        .1
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    if page_size == 0 {
        return None;
    }
    let mut pages = 0u64;
    // vm_stat subtracts speculative pages from its printed free count.
    // Purgeable pages overlap other queues, so do not add them again.
    for key in ["Pages free:", "Pages inactive:", "Pages speculative:"] {
        let value = text.lines().find_map(|line| line.strip_prefix(key))?;
        let count = value.trim().trim_end_matches('.').parse::<u64>().ok()?;
        pages = pages.checked_add(count)?;
    }
    pages.checked_mul(page_size)
}

#[cfg(target_os = "macos")]
fn meminfo_available() -> u64 {
    let Ok(out) = std::process::Command::new("/usr/bin/vm_stat").output() else {
        return 0;
    };
    if !out.status.success() {
        return 0;
    }
    std::str::from_utf8(&out.stdout)
        .ok()
        .and_then(parse_vm_stat)
        .unwrap_or(0)
}

#[cfg(not(target_os = "macos"))]
fn meminfo_available() -> u64 {
    meminfo_kb("MemAvailable:")
}

#[cfg(not(target_os = "macos"))]
fn meminfo_kb(prefix: &str) -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        let Some(rest) = line.strip_prefix(prefix) else {
            continue;
        };
        let kb: u64 = rest
            .split_whitespace()
            .next()
            .and_then(|n| n.parse().ok())
            .unwrap_or(0);
        return kb.saturating_mul(1024);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::{
        resolve_plan, serving_caps, MaxSeqs, MtpMode, PrefixReuse, ReuseKind, PREFILL_CHUNK_FENCE,
    };
    use crate::shape::{
        Variant, SHAPE_BEAM_VQ, SHAPE_DOTS3_NOTE_PREV, SHAPE_GLM53_FLASH, SHAPE_GLM53_VQ,
        SHAPE_INKLING_SMALL, SHAPE_K2_HORIZON_375B, SHAPE_KEXAONE_236B, SHAPE_LING30_FLASH_VL,
        SHAPE_LING31_VQ, SHAPE_LING32_VQ, SHAPE_MOTIF3, SHAPE_QWEN38_FLASH_NEXT,
        SHAPE_SOLAR_OPEN2_250B, SHAPE_STEP37_FLASH,
    };
    use std::io::Write;

    #[test]
    fn ernie_serial_draft_quote_matches_the_open() {
        let caps = serving_caps(ModelFamily::Ernie55Vq, Variant::Ernie55FlashPreviewVq);
        for (mode, width, requested, expected) in [
            (MtpMode::Auto, MaxSeqs::Auto, None, Some(2)),
            (MtpMode::Auto, MaxSeqs::Fixed(1), Some(3), Some(3)),
            (MtpMode::On, MaxSeqs::Fixed(1), Some(7), Some(7)),
            (MtpMode::Auto, MaxSeqs::Fixed(1), Some(1), None),
            (MtpMode::Auto, MaxSeqs::Fixed(2), None, None),
            (MtpMode::Off, MaxSeqs::Fixed(1), Some(3), None),
        ] {
            let req = ServingRequest {
                mtp_mode: mode,
                max_seqs: width,
                mtp_draft: requested,
                ctx: 4096,
                ..Default::default()
            };
            let mut facts = EngineFacts::default();
            fill_quote_facts(
                &mut facts,
                &req,
                caps,
                Some(crate::shape::SHAPE_ERNIE55_VQ),
                qwen_host(Some(512)),
            );
            let plan = resolve_plan(&req, Some(caps), &facts);
            assert_eq!(plan.effective.mtp_draft, expected, "{mode:?} {width:?}");
            assert_eq!(
                facts.mtp_state_bytes.unwrap() > 0,
                expected.is_some(),
                "{mode:?} {width:?} {requested:?}"
            );
        }
    }

    fn glm_vq_quote(ctx: i32, native_chunk: Option<u32>) -> EngineFacts {
        let req = ServingRequest {
            ctx,
            native_chunk,
            max_seqs: MaxSeqs::Off,
            prefix_reuse: PrefixReuse::Off,
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &req,
            serving_caps(ModelFamily::Glm53Vq, Variant::Glm53FlashVq),
            Some(SHAPE_GLM53_VQ),
            QuoteHost {
                weights_bytes: 0,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        facts
    }

    #[test]
    fn glm_vq_embedded_vision_quote() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLMVQ_PREFILL_ROWS");
        assert_eq!(
            glm_vq_quote(8192, None).media_reserve_bytes,
            Some(glm_media_bytes() + 3 * 8000 * 4 * 1176 * SIZEOF_F32)
        );
    }

    #[test]
    fn glm_vq_halves_rows_beside_the_image_reserve() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLMVQ_PREFILL_ROWS");
        let _fit = EnvGuard::unset(FIT_HEADROOM_ENV);
        let _burst = EnvGuard::unset(FIT_BURST_ENV);
        // The 19-layer R13+8 release at its native 1M context, two drafts
        // and a 4 GiB floor on a 117.8 GiB host: the 4,096-row workspace no
        // longer fits beside the 3.75 GiB image reserve, 2,048 rows do.
        let quote = |available: u64, native_chunk: Option<u32>| {
            let req = ServingRequest {
                ctx: 1 << 20,
                native_chunk,
                max_seqs: MaxSeqs::Off,
                prefix_reuse: PrefixReuse::Off,
                mtp_mode: MtpMode::On,
                mtp_draft: Some(2),
                mem_floor_gb: 4,
                ..ServingRequest::default()
            };
            let mut facts = EngineFacts::default();
            fill_quote_facts(
                &mut facts,
                &req,
                serving_caps(ModelFamily::Glm53Vq, Variant::Glm53FlashVq),
                Some(SHAPE_GLM53_VQ),
                QuoteHost {
                    weights_bytes: 94_491_696_768,
                    mtp_bytes: 0,
                    available_bytes: available,
                    native_chunk: None,
                    vision: false,
                },
            );
            facts.native_chunk
        };
        assert_eq!(quote(126_447_779_840, None), Some(2048));
        assert_eq!(quote(126_447_779_840, Some(4096)), Some(2048));
        assert_eq!(quote(140 * GIB, None), Some(4096));
        // Rows stop at 1,024: a host too small for that reports the overflow.
        assert_eq!(quote(100 * GIB, None), Some(1024));
    }

    #[test]
    fn glm_vq_auto_fits_one_media_session() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLMVQ_PREFILL_ROWS");
        let _fit = EnvGuard::unset(FIT_HEADROOM_ENV);
        let _burst = EnvGuard::unset(FIT_BURST_ENV);
        let caps = serving_caps(ModelFamily::Glm53Vq, Variant::Glm53FlashVq);
        let request = ServingRequest {
            ctx: 1_048_576,
            mtp_mode: MtpMode::On,
            mtp_draft: Some(2),
            mem_floor_gb: 4,
            ..ServingRequest::default()
        };
        let quote = |req: &ServingRequest, available| {
            let mut facts = EngineFacts::default();
            fill_quote_facts(
                &mut facts,
                req,
                caps,
                Some(SHAPE_GLM53_VQ),
                QuoteHost {
                    weights_bytes: 94_491_697_792,
                    mtp_bytes: 0,
                    available_bytes: available,
                    native_chunk: None,
                    vision: false,
                },
            );
            crate::resolve_plan(req, Some(caps), &facts)
        };
        // Measured Swift release and memory on GB10. The second graph for
        // images cannot fit beside a text bank, even at 1,024 prefill rows.
        let available = 127_114_059_776;
        let auto = quote(&request, available);
        assert!(auto.may_listen(), "{}", auto.report());
        assert_eq!(auto.effective.ctx, request.ctx);
        assert_eq!(auto.effective.max_seqs, 1);
        assert_eq!(auto.effective.prefix_reuse, ReuseKind::Exact);
        assert_eq!(auto.effective.mtp_draft, Some(2));
        assert_eq!(auto.effective.mem_floor_gb, 4);
        let media = auto.quote.as_ref().unwrap().media_reserve;
        assert_eq!(media, glm_media_bytes() + 3 * 8000 * 4 * 1176 * SIZEOF_F32);
        let bank = ServingRequest {
            max_seqs: MaxSeqs::Fixed(1),
            ..request.clone()
        };
        let partial = ServingRequest {
            prefix_reuse: PrefixReuse::Partial,
            ..request.clone()
        };
        for req in [bank, partial] {
            assert!(!quote(&req, available).may_listen());
        }
        let roomy = quote(&request, 180 * GIB);
        assert!(roomy.may_listen());
        assert_eq!(roomy.effective.prefix_reuse, ReuseKind::Partial);
        assert!(roomy.quote.unwrap().media_reserve > media);
        assert!(!quote(&request, 100 * GIB).may_listen());
    }

    #[test]
    fn glm_vq_prefill_keeps_4096_rows() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLMVQ_PREFILL_ROWS");
        let caps = serving_caps(ModelFamily::Glm53Vq, Variant::Glm53FlashVq);
        assert_eq!(family_native_limit(caps), 4096);
        assert_eq!(family_native_chunk(caps, 1 << 20), 4096);
        assert_eq!(glm_vq_quote(8192, None).native_chunk, Some(4096));
        assert_eq!(glm_vq_quote(8192, Some(4096)).native_chunk, Some(4096));
    }

    #[test]
    fn glm_vq_quote_matches_the_native_graph() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLMVQ_PREFILL_ROWS");
        // Native eager graph logs at 4096 rows (KV, state, workspace MiB);
        // KV is exact here: 11 DSA layers of FP16 latent and pool rows.
        for (ctx, workspace) in [(4096u64, 6817.05), (32768, 6929.05), (1 << 20, 10897.05)] {
            let kv = 11 * (ctx * 512 + ctx / 4 * 128) * SIZEOF_U16;
            let native = (workspace + 148.82) * MIB as f64 + kv as f64;
            let facts = glm_vq_quote(ctx as i32, None);
            let quoted = (facts.per_bank_bytes.unwrap() + facts.scratch_bytes.unwrap()) as f64;
            assert!(
                (quoted / native - 1.0).abs() < 0.005,
                "ctx {ctx}: {quoted} vs {native}"
            );
        }
    }

    #[test]
    fn ling31_quote_matches_the_native_graph() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(LING31_PREFILL_CHUNK_ENV);
        let _latent = EnvGuard::unset(LING31_LATENT_ENV);
        let _flash = EnvGuard::unset(LING31_FLASH_ENV);
        // Native graph logs: workspace GiB per prefill chunk, state and
        // control MiB.
        let s = SHAPE_LING31_VQ;
        for (rows, gib) in [(1024u64, 0.54), (2048, 1.00), (4096, 1.95)] {
            let quoted = ling31_workspace_bytes(s, rows) as f64 / GIB as f64;
            assert!((quoted - gib).abs() < 0.005, "{rows}: {quoted} GiB");
        }
        assert!((ling31_state_bytes(s) as f64 / MIB as f64 - 275.6).abs() < 0.05);
        assert!((ling31_control_bytes(s) as f64 / MIB as f64 - 185.6).abs() < 0.05);

        // Two 32K banks drafting twice: graph 0 is ling31_memory +
        // ling31_mtp_bytes, the second bank ling31_bank_bytes.
        let req = ServingRequest {
            ctx: 32768,
            max_seqs: MaxSeqs::Fixed(2),
            prefix_reuse: PrefixReuse::Partial,
            mtp_mode: MtpMode::On,
            mtp_draft: Some(2),
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &req,
            serving_caps(ModelFamily::Ling31Vq, Variant::Ling31FlashVq),
            Some(s),
            QuoteHost {
                weights_bytes: 0,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        let state = ling31_state_bytes(s);
        // FP8 rows: 512 E4M3 bytes, one exponent, 64 BF16 rope values.
        let latent = 32768 * (512 + 1 + 128);
        assert_eq!(ling31_latent_bytes(s, 32768), latent);
        let host = 157_184 * SIZEOF_F32 + 32768 * SIZEOF_I32;
        assert_eq!(facts.native_chunk, Some(4096));
        assert_eq!(facts.per_bank_bytes, Some(state + 10 * latent + host));
        assert_eq!(
            facts.scratch_bytes,
            Some(
                ling31_workspace_bytes(s, 4096)
                    + ling31_control_bytes(s)
                    + 4096 * u64::from(s.n_embd) * SIZEOF_F32
            )
        );
        assert_eq!(
            facts.mtp_state_bytes,
            Some(2 * state + 6 * 4096 * SIZEOF_F32 + 4 * 157_184 * SIZEOF_F32)
        );
        assert_eq!(facts.checkpoint_pool_bytes, Some(0));
    }

    #[test]
    fn beam_quote_matches_the_native_graph() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(BEAM_PREFILL_CHUNK_ENV);
        let _kv = EnvGuard::unset("DS4_BEAM_FULL_KV");
        // Native graph log at ctx 4096, 2048-row chunks: KV 0.49 GiB,
        // workspace 1.12 GiB; at 1M the FP8 rows are 18.28 GiB and the
        // rings 0.42 GiB (handoff memory-budget.json).
        let gib = |b: u64| b as f64 / GIB as f64;
        assert!((gib(beam_kv_bytes(4096, 2048)) - 0.49).abs() < 0.005);
        assert!((gib(beam_workspace_bytes(2048)) - 1.12).abs() < 0.005);
        assert!((gib(beam_kv_bytes(1 << 20, 2048)) - 18.70).abs() < 0.005);

        let s = SHAPE_BEAM_VQ;
        let req = ServingRequest {
            ctx: 32768,
            max_seqs: MaxSeqs::Fixed(2),
            prefix_reuse: PrefixReuse::Partial,
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &req,
            serving_caps(ModelFamily::BeamVq, Variant::BeamVq),
            Some(s),
            QuoteHost {
                weights_bytes: 0,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.native_chunk, Some(2048));
        let host = 151_936 * SIZEOF_F32 + 32768 * SIZEOF_I32;
        assert_eq!(
            facts.per_bank_bytes,
            Some(beam_kv_bytes(32768, 2048) + host)
        );
        assert_eq!(
            facts.scratch_bytes,
            Some(beam_workspace_bytes(2048) + 2048 * 5120 * SIZEOF_U16)
        );
        assert_eq!(facts.checkpoint_pool_bytes, Some(0));
        assert_eq!(facts.mtp_state_bytes, Some(0));

        // The DFlash2 runtime (native beam_draft_bytes): 80.3 MiB of rings,
        // 96 MiB of tap rows at 2,048 rows, 13.5 MiB of block rows.
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &ServingRequest {
                mtp_path: Some("drafter.gguf".into()),
                ..req
            },
            serving_caps(ModelFamily::BeamVq, Variant::BeamVq),
            Some(s),
            QuoteHost {
                weights_bytes: 0,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.mtp_state_bytes, Some(beam_draft_bytes(2048)));
        assert!((beam_draft_bytes(2048) as f64 / (1 << 20) as f64 - 189.8).abs() < 0.01);
    }

    #[test]
    fn minimax_quote_matches_the_native_graph() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(MINIMAX_PREFILL_CHUNK_ENV);
        // Native graph logs: ctx 16384, 2048-row chunks: KV 0.59 GiB,
        // workspace 0.94 GiB; ctx 12288 / 20480, 4096-row chunks: workspace
        // 1.85 / 1.85 GiB. Every layer keeps 648 bytes per token up to 128K;
        // 1M keeps its 4.22 GiB of index keys, a 0.75 GiB pool and a 0.07 GiB
        // prefill stage.
        let _tier = EnvGuard::unset(MINIMAX_RESIDENT_CTX_ENV);
        let gib = |b: u64| b as f64 / GIB as f64;
        assert!((gib(minimax_kv_bytes(16384)) - 0.59).abs() < 0.005);
        assert!((gib(minimax_workspace_bytes(16384, 2048)) - 0.94).abs() < 0.005);
        assert!((gib(minimax_workspace_bytes(12288, 4096)) - 1.85).abs() < 0.005);
        assert!((gib(minimax_workspace_bytes(20480, 4096)) - 1.85).abs() < 0.005);
        assert_eq!(minimax_kv_bytes(131_072), 60 * 131_072 * 648);
        assert_eq!(
            minimax_kv_bytes(1 << 20),
            60 * (1 << 20) * 72 + (8192 + 60 * 33 + 1024) * 73_728 + 60 * 8192 * 4
        );

        let s = crate::shape::SHAPE_MINIMAX_VQ;
        let req = ServingRequest {
            ctx: 16384,
            max_seqs: MaxSeqs::Fixed(1),
            prefix_reuse: PrefixReuse::Partial,
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &req,
            serving_caps(ModelFamily::MinimaxVq, Variant::MinimaxVq),
            Some(s),
            QuoteHost {
                weights_bytes: 0,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.native_chunk, Some(4096));
        let host = 200_064 * SIZEOF_F32 + 16384 * SIZEOF_I32;
        assert_eq!(facts.per_bank_bytes, Some(minimax_kv_bytes(16384) + host));
        assert_eq!(
            facts.scratch_bytes,
            Some(
                minimax_workspace_bytes(16384, 4096) + 4096 * (6144 * SIZEOF_U16 + 64 * SIZEOF_I32)
            )
        );
    }

    #[test]
    fn inkling2_quote_matches_the_native_graph() {
        let _env = lock_test_env();
        let _tier = EnvGuard::unset(INKLING2_RESIDENT_CTX_ENV);
        let _bf16 = EnvGuard::unset("DS4_INKLING2_KV_BF16");
        // Native graph logs: ctx 16384, 2048-row chunks: KV 0.62 GiB,
        // workspace 1.11 GiB; ctx 8192, 512-row chunks: 0.31 / 0.31 GiB.
        let gib = |b: u64| b as f64 / GIB as f64;
        assert!((gib(inkling2_kv_bytes(16384, 2048)) - 0.62).abs() < 0.005);
        assert!((gib(inkling2_workspace_bytes(2048)) - 1.11).abs() < 0.005);
        assert!((gib(inkling2_kv_bytes(8192, 512)) - 0.31).abs() < 0.005);
        assert!((gib(inkling2_workspace_bytes(512)) - 0.31).abs() < 0.005);
        // 1M keeps 256K positions resident; the rest of the full layers'
        // blocks live on SSD behind an 18-block window per layer, two read
        // buffers and the attention state.
        let below = inkling2_kv_bytes(262_144, 2048);
        let rings = 48 * 3 * (2 * 1024 + 2 * 4608) * 4 + 40 * 3071 * 4096;
        assert_eq!(below, rings + 8 * 2048 * 147_456);
        assert_eq!(
            inkling2_kv_bytes(1 << 20, 2048),
            below + (8 * 18 + 512) * 147_456 + 2048 * 48 * 130 * 4
        );
    }

    #[test]
    fn inkling2_tier_keeps_the_small_chunk() {
        let _env = lock_test_env();
        let _tier = EnvGuard::unset(INKLING2_RESIDENT_CTX_ENV);
        let _bf16 = EnvGuard::unset("DS4_INKLING2_KV_BF16");
        assert_eq!(
            inkling2_native_default(INKLING2_RESIDENT_CTX),
            INKLING2_NATIVE_DEFAULT
        );
        assert_eq!(
            inkling2_native_default(INKLING2_RESIDENT_CTX + 1),
            INKLING2_NATIVE_MIN
        );
    }

    #[test]
    fn axk2_quote_matches_the_native_graph() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(AXK2_PREFILL_CHUNK_ENV);
        let _keys = EnvGuard::unset("DS4_AXK2_INDEX_KEYS");
        // Native graph logs at 2,048-row chunks: ctx 4096 KV 0.18 GiB,
        // workspace 1.62 GiB; 16384: 0.72 / 1.81; 65536: 2.87 / 1.81. Every
        // layer keeps 770 bytes per token (a 641-byte latent row and a
        // 129-byte index key).
        let gib = |b: u64| b as f64 / GIB as f64;
        for (ctx, kv, workspace) in [(4096, 0.18, 1.62), (16384, 0.72, 1.81), (65536, 2.87, 1.81)] {
            assert!((gib(axk2_kv_bytes(ctx)) - kv).abs() < 0.005);
            assert!((gib(axk2_workspace_bytes(ctx, 2048)) - workspace).abs() < 0.005);
        }
        assert_eq!(axk2_kv_bytes(262_144), 61 * 262_144 * 770);

        let s = crate::shape::SHAPE_AXK2_VQ;
        let req = ServingRequest {
            ctx: 262_144,
            max_seqs: MaxSeqs::Fixed(1),
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &req,
            serving_caps(ModelFamily::Axk2Vq, Variant::Axk2Vq),
            Some(s),
            QuoteHost {
                weights_bytes: 0,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.native_chunk, Some(AXK2_NATIVE_DEFAULT));
        let host = 163_840 * SIZEOF_F32 + 262_144 * SIZEOF_I32;
        assert_eq!(facts.per_bank_bytes, Some(axk2_kv_bytes(262_144) + host));
        assert_eq!(
            facts.scratch_bytes,
            Some(axk2_workspace_bytes(262_144, 2048) + 2048 * 7168 * SIZEOF_U16)
        );
    }

    #[test]
    fn k2h_quote_matches_the_kv_contract() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(K2H_PREFILL_CHUNK_ENV);
        // release.json kv_contract: 70,272 NVFP4 bytes per token over 61
        // layers, 36,842,766,336 at the native 524,288 positions.
        assert_eq!(k2h_kv_bytes(524_288), 61 * 4096 * 147_456);
        assert_eq!(k2h_kv_bytes(524_288), 36_842_766_336);
        assert_eq!(k2h_kv_bytes(129), 2 * 61 * 147_456);

        let s = crate::shape::SHAPE_K2H_VQ;
        let req = ServingRequest {
            ctx: 524_288,
            max_seqs: MaxSeqs::Fixed(1),
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &req,
            serving_caps(ModelFamily::K2hVq, Variant::K2HorizonVq),
            Some(s),
            QuoteHost {
                weights_bytes: 0,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.native_chunk, Some(K2H_NATIVE_DEFAULT));
        let host = 250_624 * SIZEOF_F32 + 524_288 * SIZEOF_I32;
        assert_eq!(facts.per_bank_bytes, Some(k2h_kv_bytes(524_288) + host));
        assert_eq!(
            facts.scratch_bytes,
            Some(k2h_workspace_bytes(4096) + 4096 * K2H_EMBED_ROW_BYTES)
        );
        // The native graph's log line (ds4_k2h_graph.inc) at these chunks.
        assert_eq!(k2h_workspace_bytes(4096), 1_478_571_520);
        assert_eq!(k2h_workspace_bytes(2048), 760_980_992);
        assert_eq!(k2h_workspace_bytes(1), 43_681_760);
    }

    #[test]
    fn ling33_quote_adds_the_index() {
        let _env = lock_test_env();
        // Per CSA layer: a 256-byte key per four rows, 16 KiB of operands in
        // the state; no control set for an MTP block.
        let _latent = EnvGuard::unset(LING31_LATENT_ENV);
        let _flash = EnvGuard::unset(LING31_FLASH_ENV);
        let (old, new) = (SHAPE_LING31_VQ, crate::shape::SHAPE_LING33_VQ);
        assert_eq!(
            ling31_latent_bytes(new, 1 << 20) - ling31_latent_bytes(old, 1 << 20),
            64 << 20
        );
        assert_eq!(ling31_state_bytes(old), 289_030_144);
        assert_eq!(ling31_state_bytes(new), 289_030_144 + 9 * 16_384);
        assert_eq!(
            ling31_control_bytes(old) - ling31_control_bytes(new),
            16 * MIB + 2048
        );
        assert_eq!(
            ling31_workspace_bytes(old, 4096),
            ling31_workspace_bytes(new, 4096)
        );
        // Past 262,144 rows a layer keeps that many: 1M takes 2.6 GiB, not 6.2.
        let _ring = EnvGuard::unset(LING33_RING_ENV);
        assert_eq!(ling33_ring_rows(new, 262_144, None), None);
        assert_eq!(ling33_ring_rows(old, 1 << 20, None), None);
        assert_eq!(ling33_ring_rows(new, 1 << 20, None), Some(262_144));
        // A fit shortens it to 65,536 rows, and only where that helps.
        assert_eq!(ling33_shorter_ring(new, 1 << 20, None), Some(131_072));
        assert_eq!(
            ling33_shorter_ring(new, 1 << 20, Some(131_072)),
            Some(65_536)
        );
        assert_eq!(ling33_shorter_ring(new, 1 << 20, Some(65_536)), None);
        assert_eq!(ling33_shorter_ring(new, 100_000, None), Some(65_536));
        assert_eq!(ling33_shorter_ring(new, 65_536, None), None);
        assert_eq!(ling33_shorter_ring(old, 1 << 20, None), None);
        let tiered = ling33_tier_bytes(new, 1 << 20, 262_144) as f64 / GIB as f64;
        assert!((tiered - 2.48).abs() < 0.02, "{tiered} GiB");
        // The largest frame pair takes 0.71 GiB, all of it in the row buffers
        // of a 4,096-row chunk; a shorter chunk's hold what fits. Feature and
        // frame bytes take 0.49.
        let media = |rows| ling32_media_bytes(new, 1 << 20, rows) as f64 / GIB as f64;
        assert!((media(4096) - 0.49).abs() < 0.01, "{}", media(4096));
        assert!((media(2048) - 0.63).abs() < 0.01, "{}", media(2048));
        assert!((media(1024) - 0.91).abs() < 0.01, "{}", media(1024));
        // Taps 48 MiB, rings 6.8, maps 48, the second state 275.6, its rows
        // 47.3, logits 3.6, union scratch 1.
        let draft = ling33_draft_bytes(new, 4096);
        assert_eq!(draft, ling33_draft_bytes(new, 2048));
        assert!((draft as f64 / MIB as f64 - 430.3).abs() < 0.1, "{draft}");
    }

    #[test]
    fn ling31_latent_follows_the_native_switches() {
        let _env = lock_test_env();
        let s = SHAPE_LING31_VQ;
        let _flash = EnvGuard::unset(LING31_FLASH_ENV);
        for (value, row) in [
            (None, 641),
            (Some("fp8"), 641),
            (Some("bf16"), 1152),
            (Some("sim"), 1152),
        ] {
            let _latent = match value {
                Some(v) => EnvGuard::set(LING31_LATENT_ENV, v),
                None => EnvGuard::unset(LING31_LATENT_ENV),
            };
            assert_eq!(ling31_latent_bytes(s, 1024), 1024 * row, "{value:?}");
        }
        // Exponents round up to 32 rows; Motif's kernels read BF16 only.
        let _latent = EnvGuard::unset(LING31_LATENT_ENV);
        assert_eq!(ling31_latent_bytes(s, 1000), 1000 * 640 + 1024);
        let _motif = EnvGuard::set(LING31_FLASH_ENV, "0");
        assert_eq!(ling31_latent_bytes(s, 1000), 1000 * 1152);
    }

    #[test]
    fn ling31_halves_rows_before_the_native_context() {
        let _env = lock_test_env();
        // Start from 2,048 rows; the 262K default is already 512.
        let _rows = EnvGuard::set(LING31_PREFILL_CHUNK_ENV, "2048");
        let _fit = EnvGuard::unset(FIT_HEADROOM_ENV);
        let _burst = EnvGuard::unset(FIT_BURST_ENV);
        let _latent = EnvGuard::unset(LING31_LATENT_ENV);
        let _flash = EnvGuard::unset(LING31_FLASH_ENV);
        // One 262,144-token bank beside the trunk: 2,048-row workspace does
        // not fit the floor, 1,024 rows do; banks drop before rows.
        let s = SHAPE_LING31_VQ;
        let ctx = 262_144u64;
        let weights = 108 * GIB;
        let bank = ling31_state_bytes(s)
            + 9 * ling31_latent_bytes(s, ctx)
            + u64::from(s.n_vocab) * SIZEOF_F32
            + ctx * SIZEOF_I32;
        let fixed = ling31_control_bytes(s) + 4 * GIB + (LING31_FIT_BURST_MB + 64) * MIB;
        let quote = |available: u64| {
            let req = ServingRequest {
                ctx: ctx as i32,
                ..ServingRequest::default()
            };
            let mut facts = EngineFacts::default();
            fill_quote_facts(
                &mut facts,
                &req,
                serving_caps(ModelFamily::Ling31Vq, Variant::Ling31FlashVq),
                Some(s),
                QuoteHost {
                    weights_bytes: weights,
                    mtp_bytes: 0,
                    available_bytes: available,
                    native_chunk: None,
                    vision: false,
                },
            );
            facts.native_chunk
        };
        let room = |rows| weights + bank + ling31_workspace_bytes(s, rows) + fixed;
        assert_eq!(quote(room(2048)), Some(2048));
        assert_eq!(quote(room(1024)), Some(1024));
        assert_eq!(quote(room(512)), Some(512));
        assert_eq!(quote(room(512) - GIB), Some(512));
    }

    #[test]
    fn axk2_halves_rows_before_the_native_context() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(AXK2_PREFILL_CHUNK_ENV);
        let _keys = EnvGuard::unset("DS4_AXK2_INDEX_KEYS");
        let _fit = EnvGuard::unset(FIT_HEADROOM_ENV);
        let _burst = EnvGuard::unset(FIT_BURST_ENV);
        // One 262,144-token bank beside the 98.05 GiB trunk: rows halve
        // when the 2,048-row workspace does not fit, down to 512.
        let s = crate::shape::SHAPE_AXK2_VQ;
        let ctx = 262_144u64;
        let weights = 105_276_451_840;
        let bank = axk2_kv_bytes(ctx) + u64::from(s.n_vocab) * SIZEOF_F32 + ctx * SIZEOF_I32;
        let fixed = 4 * GIB + FIT_BURST_MB * MIB;
        let quote = |available: u64| {
            let req = ServingRequest {
                ctx: ctx as i32,
                ..ServingRequest::default()
            };
            let mut facts = EngineFacts::default();
            fill_quote_facts(
                &mut facts,
                &req,
                serving_caps(ModelFamily::Axk2Vq, Variant::Axk2Vq),
                Some(s),
                QuoteHost {
                    weights_bytes: weights,
                    mtp_bytes: 0,
                    available_bytes: available,
                    native_chunk: None,
                    vision: false,
                },
            );
            facts.native_chunk
        };
        let room = |rows: u64| {
            weights + bank + axk2_workspace_bytes(ctx, rows) + rows * 7168 * SIZEOF_U16 + fixed
        };
        assert_eq!(quote(room(2048)), Some(2048));
        assert_eq!(quote(room(2048) - 1), Some(1024));
        assert_eq!(quote(room(1024)), Some(1024));
        assert_eq!(quote(room(512) - GIB), Some(512));
    }

    #[test]
    fn ling31_default_rows_hold_to_the_native_context() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(LING31_PREFILL_CHUNK_ENV);
        let caps = serving_caps(ModelFamily::Ling31Vq, Variant::Ling31FlashVq);
        for ctx in [4096, 131_072, 262_144, 1_048_576] {
            assert_eq!(family_native_chunk(caps, ctx), 4096, "ctx {ctx}");
        }
        assert_eq!(family_native_chunk(caps, 1000), 1000);
        let _pinned = EnvGuard::set(LING31_PREFILL_CHUNK_ENV, "1024");
        assert_eq!(family_native_chunk(caps, 262_144), 1024);
    }

    #[test]
    fn ling31_serial_fallback_fits() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(LING31_PREFILL_CHUNK_ENV);
        let _latent = EnvGuard::unset(LING31_LATENT_ENV);
        let _flash = EnvGuard::unset(LING31_FLASH_ENV);
        let _fit = EnvGuard::unset(FIT_HEADROOM_ENV);
        let _burst = EnvGuard::unset(FIT_BURST_ENV);
        // The server's facts after the 262K bank fit is refused. The serial
        // gate never spends the floor, so first-request growth stays priced.
        // 8.17 GiB free beside v1's trunk keeps 2,048 rows with FP8 latents.
        let req = ServingRequest {
            ctx: 262_144,
            mem_floor_gb: 4,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Ling31Vq, Variant::Ling31FlashVq);
        let weights = 108 * GIB;
        let mut facts = EngineFacts {
            banks_fitted: Some(1),
            cont_lane: Some(false),
            partial_reuse: Some(false),
            ..EngineFacts::default()
        };
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_LING31_VQ),
            QuoteHost {
                weights_bytes: weights,
                mtp_bytes: 0,
                available_bytes: weights + 8 * GIB + 170 * MIB,
                native_chunk: None,
                vision: false,
            },
        );
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(plan.may_listen(), "{:?}", plan.issues);
        assert_eq!(facts.native_chunk, Some(2048));
        assert_eq!(
            plan.quote.unwrap().floor,
            4 * GIB + LING31_FIT_BURST_MB * MIB
        );
    }

    #[test]
    fn ling32_yarn_keeps_floor() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(LING31_PREFILL_CHUNK_ENV);
        let _latent = EnvGuard::unset(LING31_LATENT_ENV);
        let _fit = EnvGuard::unset(FIT_HEADROOM_ENV);
        let _burst = EnvGuard::unset(FIT_BURST_ENV);
        // 11.49 GiB available after load at 1M. 1,024 rows left 3.9-4.3 GiB
        // after the first requests, under the floor every later one needs.
        let req = ServingRequest {
            ctx: 1_048_576,
            mem_floor_gb: 4,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Ling31Vq, Variant::Ling32FlashVq);
        let weights = 105 * GIB;
        let mut facts = EngineFacts {
            banks_fitted: Some(1),
            cont_lane: Some(false),
            partial_reuse: Some(false),
            ..EngineFacts::default()
        };
        let host = QuoteHost {
            weights_bytes: weights,
            mtp_bytes: 0,
            available_bytes: weights + 11 * GIB + 500 * MIB,
            native_chunk: None,
            vision: false,
        };
        fill_quote_facts(&mut facts, &req, caps, Some(SHAPE_LING32_VQ), host);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(plan.may_listen(), "{:?}", plan.issues);
        assert_eq!(facts.native_chunk, Some(512));
    }

    #[test]
    fn ssd_quote_uses_resident_spans() {
        let _env = lock_test_env();
        let _ipc = EnvGuard::unset(WEIGHT_IPC_MANIFEST_ENV);
        let req = ServingRequest {
            ssd_streaming: true,
            ssd_streaming_cache_bytes: Some(GIB),
            ctx: 2048,
            max_seqs: MaxSeqs::Off,
            prefix_reuse: PrefixReuse::Off,
            mtp_mode: MtpMode::Off,
            mem_floor_gb: 0,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        let mut facts = EngineFacts {
            ssd_mandatory_bytes: Some(4 * GIB),
            ssd_cache_experts: Some(8),
            ssd_cache_bytes: Some(GIB),
            ssd_staging_bytes: Some(2 * 1024 * 1024),
            ssd_metadata_bytes: Some(256),
            ..EngineFacts::default()
        };
        // A retained inventory quote must work without reopening the GGUF.
        attach_host_quote(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_GLM53_FLASH),
            Some(Path::new("missing-ssd-fixture.gguf")),
            None,
            None,
            None,
            1,
            None,
            false,
            false,
        );
        facts.host_available_bytes = Some(u64::MAX);
        let plan = resolve_plan(&req, Some(caps), &facts);
        let quote = plan.quote.unwrap();
        assert_eq!(quote.shared_weights, 4 * GIB);
        assert_eq!(quote.expert_cache, GIB);
        assert_eq!(quote.expert_staging, 2 * 1024 * 1024);
        assert_eq!(quote.expert_metadata, 256);
        assert_eq!(
            quote.total,
            5 * GIB + quote.per_bank + quote.expert_staging + quote.expert_metadata + quote.floor
        );
        assert!(plan.to_json()["qualified"]["ctx"].is_null());
        assert_eq!(plan.to_json()["qualified"]["ssd_streaming"], "unverified");
        assert_eq!(
            plan.to_json()["effective"]["ssd_streaming_cache_bytes"],
            GIB
        );
        facts.host_available_bytes = Some(quote.total);
        assert!(!resolve_plan(&req, Some(caps), &facts).has_errors());
        facts.host_available_bytes = Some(quote.total - 1);
        assert!(resolve_plan(&req, Some(caps), &facts)
            .issues
            .iter()
            .any(|i| i.code == "quote_overflow"));
    }

    #[test]
    fn ssd_copy_admission() {
        let _env = lock_test_env();
        let keys = [
            "DS4_MODEL_ANON_HUGE",
            WEIGHT_IPC_MANIFEST_ENV,
            "DS4_CUDA_COPY_MODEL",
            "DS4_CUDA_COPY_MODEL_CHUNKED",
        ];
        let _unset: Vec<_> = keys.iter().map(|key| EnvGuard::unset(key)).collect();
        for key in keys {
            let _copy = EnvGuard::set(key, "");
            assert!(
                crate::check_ssd_options(
                    &[crate::ModelOpenOption::SsdStreaming],
                    Some(ModelFamily::Glm53),
                    Backend::Cuda,
                    None
                )
                .is_err(),
                "{key}"
            );
        }
    }

    // The native log for `-c 8192` prints KV=0.06 GiB state=76.6 MiB
    // workspace=1.24 GiB per graph; the quote has to reach the same bytes or
    // --check-config approves a configuration the allocator cannot fund.
    #[test]
    fn ling_quote_prices_the_graph_and_the_checkpoint_pool() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(LING_PREFILL_CHUNK_ENV);
        let _partial = EnvGuard::unset("DS4_SERVER_FORK_PARTIAL");
        let s = SHAPE_LING30_FLASH_VL;
        assert_eq!(ling_latent_bytes(s, 8192), 66_060_288);
        assert_eq!(ling_state_bytes(s), 80_281_600);
        // C ling3vl_graph_alloc control_pool: 35 KDA layers, not in the
        // checkpoint slab (that slab is state_bytes only).
        assert_eq!(ling_control_bytes(s), 7_477_120);
        assert_eq!(ling_graph_bytes(s, LING_NATIVE_DEFAULT), 1_336_815_616);
        assert_eq!(ling_checkpoint_pool_bytes(s), 80_281_600 * CHECKPOINT_SLOTS);

        let mut facts = EngineFacts::default();
        let req = ServingRequest {
            ctx: 8192,
            max_seqs: MaxSeqs::Fixed(2),
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Ling3Vl, Variant::Ling30FlashVl);
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(s),
            QuoteHost {
                weights_bytes: 78 * GIB,
                mtp_bytes: 0,
                available_bytes: 110 * GIB,
                native_chunk: None,
                vision: true,
            },
        );
        assert_eq!(facts.per_bank_bytes, Some(1_483_157_504));
        assert_eq!(facts.checkpoint_pool_bytes, Some(2_569_011_200));
        // No predictor block, and the graph is per bank rather than shared.
        assert_eq!(facts.mtp_state_bytes, Some(0));
        assert_eq!(facts.scratch_bytes, Some(0));
        // Banks stay live; the first image allocates an independent
        // ling3vl_graph_alloc. C ling3vl_session_bytes is that language
        // memory plus the 16,384-patch ViT workspace and projected rows.
        assert_eq!(facts.media_reserve_bytes, Some(2_395_025_408));

        let mut serial = EngineFacts::default();
        let serial_req = ServingRequest {
            ctx: 8192,
            max_seqs: MaxSeqs::Fixed(1),
            ..ServingRequest::default()
        };
        fill_quote_facts(
            &mut serial,
            &serial_req,
            caps,
            Some(s),
            QuoteHost {
                weights_bytes: 78 * GIB,
                mtp_bytes: 0,
                available_bytes: 110 * GIB,
                native_chunk: None,
                vision: true,
            },
        );
        // Width 1 is the serial session itself; do not price a second graph.
        assert_eq!(serial.media_reserve_bytes, Some(911_867_904));
    }

    #[test]
    fn ling_native_chunk_is_published() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(LING_PREFILL_CHUNK_ENV);
        let req = ServingRequest {
            ctx: 8192,
            native_chunk: Some(1024),
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Ling3Vl, Variant::Ling30FlashVl);
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_LING30_FLASH_VL),
            QuoteHost {
                weights_bytes: 78 * GIB,
                mtp_bytes: 0,
                available_bytes: 110 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.native_chunk, Some(1024));
        let p = resolve_plan(&req, Some(caps), &facts);
        assert!(p
            .env_overrides()
            .contains(&(LING_PREFILL_CHUNK_ENV.into(), "1024".into())));
    }

    #[test]
    fn fill_quote_facts_names_every_budget() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let mut facts = EngineFacts::default();
        let req = ServingRequest::default();
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            QuoteHost {
                weights_bytes: 10 * GIB,
                mtp_bytes: GIB,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.shared_weights_bytes, Some(11 * GIB));
        assert!(facts.per_bank_bytes.unwrap() > 0);
        assert_eq!(facts.mtp_state_bytes, Some(0));
        assert_eq!(facts.scratch_bytes, Some(0));
        assert!(facts.checkpoint_pool_bytes.unwrap() > 0);
        assert!(facts.ple_bytes.unwrap() > 0);
        assert!(facts.media_reserve_bytes.unwrap() > 0);
        assert_eq!(facts.host_available_bytes, Some(100 * GIB));
        assert_eq!(facts.native_chunk, Some(QWEN_NATIVE_DEFAULT));

        let plan = resolve_plan(&req, Some(caps), &facts);
        let quote = plan.quote.expect("host adapter must produce a quote");
        assert_eq!(quote.shared_weights, 11 * GIB);
        assert_eq!(quote.available, 100 * GIB);
        assert!(quote.per_bank > 0);
        assert_eq!(quote.mtp_state, 0);
        assert_eq!(quote.scratch, 0);
        assert!(quote.checkpoint_pool > 0);
        assert!(quote.ple > 0);
        assert_eq!(quote.floor, req.mem_floor_gb * GIB);
        assert!(!plan.to_json()["quote"].is_null());
    }

    #[test]
    fn qwen_invalid_ple_mb_falls_back() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let req = ServingRequest::default();
        {
            let _ple = EnvGuard::set(PLE_CACHE_MB_ENV, "512");
            let facts = fill_qwen(&req, qwen_host(None));
            assert_eq!(facts.ple_bytes, Some(PLE_CACHE_MB_512 * MIB));
        }
        for mb in ["0", "1", "768"] {
            let _ple = EnvGuard::set(PLE_CACHE_MB_ENV, mb);
            let facts = fill_qwen(&req, qwen_host(None));
            assert_eq!(
                facts.ple_bytes,
                Some(DEFAULT_PLE_CACHE_MB * MIB),
                "env {mb}"
            );
        }
    }

    #[test]
    fn gguf_span_bytes_sums_named_release_parts() {
        // A GVQ1 release is a directory of named parts listed in files.json.
        let dir = std::env::temp_dir().join(format!("ds4-quote-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, len) in [("a.gguf", 100usize), ("b.gguf", 40), ("README.md", 7)] {
            std::fs::write(dir.join(name), vec![0u8; len]).unwrap();
        }
        std::fs::write(
            dir.join("files.json"),
            r#"{"files":[{"path":"a.gguf"},{"path":"b.gguf"},{"path":"README.md"}]}"#,
        )
        .unwrap();

        assert_eq!(gguf_span_bytes(&dir, 2), 140);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn attach_host_quote_reads_the_mapped_span() {
        let _env = lock_test_env();
        let _man = EnvGuard::unset(WEIGHT_IPC_MANIFEST_ENV);
        let _scope = EnvGuard::unset(WEIGHT_IPC_SCOPE_ENV);
        let dir = std::env::temp_dir().join(format!("ds4-quote-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let a = dir.join("model-00001-of-00002.gguf");
        let b = dir.join("model-00002-of-00002.gguf");
        std::fs::File::create(&a)
            .unwrap()
            .write_all(&[0u8; 100])
            .unwrap();
        std::fs::File::create(&b)
            .unwrap()
            .write_all(&[0u8; 40])
            .unwrap();

        assert_eq!(gguf_span_bytes(&a, 2), 140);

        let mut facts = EngineFacts::default();
        let req = ServingRequest {
            backend: Backend::Cpu,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        attach_host_quote(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            Some(&a),
            None,
            None,
            None,
            2,
            None,
            false,
            false,
        );
        assert_eq!(facts.shared_weights_bytes, Some(140));
        assert!(facts.host_available_bytes.unwrap() > 0);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(plan.quote.is_some(), "{:?}", plan.to_json());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Minimal GGUF directory: names + dims only, one F32 tensor per entry.
    fn write_slice_gguf(path: &Path, tensors: &[(&str, u64)]) {
        fn put_u32(buf: &mut Vec<u8>, v: u32) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fn put_u64(buf: &mut Vec<u8>, v: u64) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        fn put_str(buf: &mut Vec<u8>, s: &str) {
            put_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        }

        const GGUF_MAGIC: u32 = 0x4655_4747;
        const GGUF_VERSION: u32 = 3;
        const GGUF_TYPE_F32: u32 = 0;
        const ALIGN: u64 = 32;

        let mut buf = Vec::new();
        put_u32(&mut buf, GGUF_MAGIC);
        put_u32(&mut buf, GGUF_VERSION);
        put_u64(&mut buf, tensors.len() as u64);
        put_u64(&mut buf, 0);
        let mut rel = 0u64;
        for (name, elems) in tensors {
            put_str(&mut buf, name);
            put_u32(&mut buf, 1);
            put_u64(&mut buf, *elems);
            put_u32(&mut buf, GGUF_TYPE_F32);
            put_u64(&mut buf, rel);
            rel += elems * SIZEOF_F32;
        }
        let data_pos = (buf.len() as u64).div_ceil(ALIGN) * ALIGN;
        buf.resize((data_pos + rel) as usize, 0);
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn worker_slice_prices_only_its_layers() {
        let _env = lock_test_env();
        let _man = EnvGuard::unset(WEIGHT_IPC_MANIFEST_ENV);
        let _scope = EnvGuard::unset(WEIGHT_IPC_SCOPE_ENV);
        let dir = std::env::temp_dir().join(format!("ds4-slice-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("sliced.gguf");
        // 4 blocks of 64 F32 each, plus embedding and output heads.
        write_slice_gguf(
            &path,
            &[
                ("token_embd.weight", 128),
                ("blk.0.attn_norm.weight", 64),
                ("blk.1.attn_norm.weight", 64),
                ("blk.2.attn_norm.weight", 64),
                ("blk.3.attn_norm.weight", 64),
                ("output_norm.weight", 32),
                ("output.weight", 96),
                ("hc_input.norm.weight", 16),
                // Groups a sliced map never retains, whoever owns the head.
                ("token_embd_mtp.weight", 256),
                ("vblk.0.attn_norm.weight", 512),
                ("mtp.0.attn_norm.weight", 512),
            ],
        );
        let whole = gguf_span_bytes(&path, 1);

        // Middle worker: two blocks, no embedding, no head.
        let middle = WeightSlice {
            start: 1,
            end: 2,
            output: false,
        };
        assert_eq!(gguf_slice_span_bytes(&path, 1, middle), 2 * 64 * SIZEOF_F32);

        // Tail worker owns the output group: the native allowlist only, so
        // the vision/MTP groups stay off the price. `u32::MAX` runs to the
        // last block.
        let tail = WeightSlice {
            start: 3,
            end: u32::MAX,
            output: true,
        };
        assert_eq!(
            gguf_slice_span_bytes(&path, 1, tail),
            (64 + 32 + 96 + 16) * SIZEOF_F32
        );

        // Head worker pulls the token embedding in with layer 0, but not the
        // sidecar embedding that shares its prefix.
        let head = WeightSlice {
            start: 0,
            end: 0,
            output: false,
        };
        assert_eq!(
            gguf_slice_span_bytes(&path, 1, head),
            (128 + 64) * SIZEOF_F32
        );

        let mut facts = EngineFacts::default();
        let req = ServingRequest {
            backend: Backend::Cpu,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        attach_host_quote(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            Some(&path),
            None,
            None,
            None,
            1,
            Some(middle),
            false,
            false,
        );
        assert_eq!(facts.shared_weights_bytes, Some(2 * 64 * SIZEOF_F32));
        assert!(facts.shared_weights_bytes.unwrap() < whole);

        // Undistributed serving still prices the whole artifact.
        let mut full = EngineFacts::default();
        attach_host_quote(
            &mut full,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            Some(&path),
            None,
            None,
            None,
            1,
            None,
            false,
            false,
        );
        assert_eq!(full.shared_weights_bytes, Some(whole));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_host_probe_does_not_quote() {
        let _env = lock_test_env();
        let mut facts = EngineFacts::default();
        let req = ServingRequest::default();
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            QuoteHost {
                weights_bytes: 10 * GIB,
                mtp_bytes: GIB,
                available_bytes: 0,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.host_available_bytes, None);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(plan.quote.is_none(), "{:?}", plan.to_json());
        assert!(
            !plan.issues.iter().any(|i| i.code == "quote_overflow"),
            "{:?}",
            plan.issues
        );
    }

    #[test]
    fn quote_includes_sidecar_spans() {
        let _env = lock_test_env();
        let _man = EnvGuard::unset(WEIGHT_IPC_MANIFEST_ENV);
        let _scope = EnvGuard::unset(WEIGHT_IPC_SCOPE_ENV);
        let dir = std::env::temp_dir().join(format!("ds4-quote-sidecars-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let a = dir.join("model-00001-of-00002.gguf");
        let b = dir.join("model-00002-of-00002.gguf");
        let mtp = dir.join("mtp.gguf");
        let vision = dir.join("vision.gguf");
        let dspark = dir.join("dspark.gguf");
        std::fs::File::create(&a)
            .unwrap()
            .write_all(&[0u8; 100])
            .unwrap();
        std::fs::File::create(&b)
            .unwrap()
            .write_all(&[0u8; 40])
            .unwrap();
        std::fs::File::create(&mtp)
            .unwrap()
            .write_all(&[0u8; 25])
            .unwrap();
        std::fs::File::create(&vision)
            .unwrap()
            .write_all(&[0u8; 17])
            .unwrap();
        std::fs::File::create(&dspark)
            .unwrap()
            .write_all(&[0u8; 11])
            .unwrap();

        {
            let _man = EnvGuard::set(WEIGHT_IPC_MANIFEST_ENV, "/tmp/ds4-weights.manifest");
            let _scope = EnvGuard::set(WEIGHT_IPC_SCOPE_ENV, "mtp");
            let facts = attach_ipc(&a, Some(&mtp), Some(&vision), Some(&dspark), false);
            assert_eq!(facts.shared_weights_bytes, Some(193));
            assert!(facts.ipc_pending);
        }

        let facts = attach_ipc(&a, Some(&mtp), Some(&vision), Some(&dspark), false);
        assert_eq!(facts.shared_weights_bytes, Some(193));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn host_available_bytes_reads_this_host() {
        let _env = lock_test_env();
        assert!(host_available_bytes(Backend::Cpu) > 0);
    }

    #[test]
    fn ssd_cgroup_ceiling() {
        let dir = std::env::temp_dir().join(format!("ds4-ssd-cgroup-{}", std::process::id()));
        let group = dir.join("parent/job");
        std::fs::create_dir_all(&group).unwrap();
        let set = |path: &Path, high: &str, max: &str, current: u64| {
            std::fs::write(path.join("memory.high"), high).unwrap();
            std::fs::write(path.join("memory.max"), max).unwrap();
            std::fs::write(path.join("memory.current"), current.to_string()).unwrap();
        };
        set(
            &group,
            &(100 * GIB).to_string(),
            &(104 * GIB).to_string(),
            2 * GIB,
        );
        assert_eq!(cgroup_available(&dir, &group, 118 * GIB), 98 * GIB);
        assert_eq!(cgroup_available(&dir, &group, 30 * GIB), 30 * GIB);

        // A parent charges siblings too; a child cannot spend that headroom.
        set(
            group.parent().unwrap(),
            "max",
            &(90 * GIB).to_string(),
            20 * GIB,
        );
        assert_eq!(cgroup_available(&dir, &group, 118 * GIB), 70 * GIB);
        set(&group, "0", "max", 2 * GIB);
        assert_eq!(cgroup_available(&dir, &group, 118 * GIB), 0);
        set(&group, "max", "max", 2 * GIB);
        set(group.parent().unwrap(), "max", "max", 20 * GIB);
        assert_eq!(cgroup_available(&dir, &group, 118 * GIB), 118 * GIB);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn resident_span_is_credited_to_available() {
        let _env = lock_test_env();
        assert_eq!(quote_available(30 * GIB, 80 * GIB, false), 30 * GIB);
        assert_eq!(quote_available(30 * GIB, 80 * GIB, true), 110 * GIB);

        let mut cold = EngineFacts::default();
        let mut hot = EngineFacts::default();
        let req = ServingRequest::default();
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let leftover = 30 * GIB;
        let mapped = 80 * GIB;
        fill_quote_facts(
            &mut cold,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            QuoteHost {
                weights_bytes: mapped,
                mtp_bytes: 0,
                available_bytes: leftover,
                native_chunk: None,
                vision: false,
            },
        );
        fill_quote_facts(
            &mut hot,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            QuoteHost {
                weights_bytes: mapped,
                mtp_bytes: 0,
                available_bytes: quote_available(leftover, mapped, true),
                native_chunk: None,
                vision: false,
            },
        );
        let cold_plan = resolve_plan(&req, Some(caps), &cold);
        let hot_plan = resolve_plan(&req, Some(caps), &hot);
        assert!(
            cold_plan.has_errors(),
            "leftover without credit must overflow"
        );
        assert!(
            cold_plan.issues.iter().any(|i| i.code == "quote_overflow"),
            "{:?}",
            cold_plan.issues
        );
        assert!(!hot_plan.has_errors(), "{:?}", hot_plan.issues);
        assert_eq!(hot_plan.effective.max_seqs, 2);
    }

    // catalog-parity runs `cargo test -p ds4-core` without --test-threads=1.
    // Quote helpers read process env, so those tests must not overlap.
    fn lock_test_env() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|p| p.into_inner())
    }

    struct EnvGuard {
        key: &'static str,
        prev: Option<String>,
    }

    impl EnvGuard {
        fn set(key: &'static str, value: &str) -> Self {
            let prev = std::env::var(key).ok();
            std::env::set_var(key, value);
            Self { key, prev }
        }

        fn unset(key: &'static str) -> Self {
            let prev = std::env::var(key).ok();
            std::env::remove_var(key);
            Self { key, prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match self.prev.as_ref() {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }

    fn qwen_host(native_chunk: Option<u32>) -> QuoteHost {
        QuoteHost {
            weights_bytes: 10 * GIB,
            mtp_bytes: 0,
            available_bytes: 100 * GIB,
            native_chunk,
            vision: false,
        }
    }

    fn fill_qwen(req: &ServingRequest, host: QuoteHost) -> EngineFacts {
        let mut facts = EngineFacts::default();
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        fill_quote_facts(&mut facts, req, caps, Some(SHAPE_QWEN38_FLASH_NEXT), host);
        facts
    }

    #[test]
    fn qwen_native_defaults_to_runtime_256() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let req = ServingRequest::default();
        let facts = fill_qwen(&req, qwen_host(None));
        let native = QWEN_NATIVE_DEFAULT.min(req.ctx.max(1) as u32);
        assert_eq!(facts.native_chunk, Some(native));
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert_eq!(plan.effective.native_chunk, Some(native));
        assert_ne!(plan.effective.native_chunk, Some(PREFILL_CHUNK_FENCE));
    }

    #[test]
    fn qwen_native_reads_prefill_chunk_env() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(QWEN_PREFILL_CHUNK_ENV, "512");
        let req = ServingRequest::default();
        let facts = fill_qwen(&req, qwen_host(None));
        assert_eq!(facts.native_chunk, Some(512));
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert_eq!(plan.effective.native_chunk, Some(512));
    }

    #[test]
    fn native_cli_overrides_default() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let mut req = ServingRequest::default();
        req.native_chunk = Some(512);
        req.sched_chunk = Some(512);
        let facts = fill_qwen(&req, qwen_host(None));
        assert_eq!(facts.native_chunk, Some(512));
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let p = resolve_plan(&req, Some(caps), &facts);
        assert!(p.may_listen(), "{:?}", p.issues);
        assert!(p
            .env_overrides()
            .contains(&(QWEN_PREFILL_CHUNK_ENV.into(), "512".into())));
        let _small_env = EnvGuard::set(QWEN_PREFILL_CHUNK_ENV, "128");
        assert_eq!(fill_qwen(&req, qwen_host(None)).native_chunk, Some(512));
        req.ctx = 32768;
        req.native_chunk = Some(65536);
        assert_eq!(
            fill_qwen(&req, qwen_host(None)).native_chunk,
            Some(QWEN_NATIVE_MAX)
        );
        req.ctx = 128;
        assert_eq!(fill_qwen(&req, qwen_host(None)).native_chunk, Some(128));
    }

    #[test]
    fn qwen_explicit_yield_past_runtime_native_errors() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let mut req = ServingRequest::default();
        req.sched_chunk = Some(512);
        let facts = fill_qwen(&req, qwen_host(None));
        assert_eq!(facts.native_chunk, Some(QWEN_NATIVE_DEFAULT));
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(plan.has_errors(), "{:?}", plan.issues);
        assert!(
            plan.issues.iter().any(|i| i.code == "chunk_past_native"),
            "{:?}",
            plan.issues
        );
        assert!(!plan.may_listen());
    }

    fn facts_cost(facts: &EngineFacts, req: &ServingRequest, banks: u32) -> u64 {
        facts
            .shared_weights_bytes
            .unwrap_or(0)
            .saturating_add(
                facts
                    .per_bank_bytes
                    .unwrap_or(0)
                    .saturating_mul(u64::from(banks)),
            )
            .saturating_add(facts.mtp_state_bytes.unwrap_or(0))
            .saturating_add(facts.scratch_bytes.unwrap_or(0))
            .saturating_add(facts.checkpoint_pool_bytes.unwrap_or(0))
            .saturating_add(facts.ple_bytes.unwrap_or(0))
            .saturating_add(facts.media_reserve_bytes.unwrap_or(0))
            .saturating_add(
                facts
                    .media_per_extra_bank_bytes
                    .unwrap_or(0)
                    .saturating_mul(u64::from(banks.saturating_sub(1))),
            )
            .saturating_add(
                req.mem_floor_gb
                    .saturating_mul(GIB)
                    .max(facts.fit_headroom_bytes.unwrap_or(0)),
            )
    }

    #[test]
    fn qwen_two_bank_quote_charges_each_graph() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(QWEN_PREFILL_CHUNK_ENV, "8192");
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 0;
        let facts = fill_qwen(&req, qwen_host(None));
        let kv = bank_kv_bytes(SHAPE_QWEN38_FLASH_NEXT, req.ctx.max(1) as u64, 0);
        let per_bank = facts.per_bank_bytes.unwrap();
        assert_eq!(facts.scratch_bytes, Some(0));
        assert_eq!(
            facts.checkpoint_pool_bytes,
            Some(qwen_checkpoint_pool_bytes(SHAPE_QWEN38_FLASH_NEXT))
        );
        assert!(per_bank > kv, "each bank owns a graph, not only KV");
        assert_eq!(
            facts_cost(&facts, &req, 2) - facts_cost(&facts, &req, 1),
            per_bank + facts.media_per_extra_bank_bytes.unwrap()
        );

        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let plan = resolve_plan(&req, Some(caps), &facts);
        let quote = plan.quote.expect("quote");
        assert_eq!(quote.scratch, 0);
        assert_eq!(quote.per_bank, per_bank);
        assert_eq!(quote.total, facts_cost(&facts, &req, quote.banks));
    }

    #[test]
    fn qwen_tight_budget_does_not_quote_two_graphs() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(QWEN_PREFILL_CHUNK_ENV, "8192");
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 0;
        let sized = fill_qwen(&req, qwen_host(None));
        let kv = bank_kv_bytes(SHAPE_QWEN38_FLASH_NEXT, req.ctx.max(1) as u64, 0);
        let per_bank = sized.per_bank_bytes.unwrap();
        assert!(per_bank > kv);
        let cost1 = facts_cost(&sized, &req, 1);
        let cost2 = facts_cost(&sized, &req, 2);
        assert!(
            cost2 > cost1 + kv,
            "second bank must add a graph, not only KV"
        );

        let mut host = qwen_host(None);
        host.available_bytes = cost1 + (per_bank - kv) / 2;
        assert!(host.available_bytes >= cost1);
        assert!(host.available_bytes < cost2);
        let facts = fill_qwen(&req, host);
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert_eq!(plan.effective.max_seqs, 1, "{:?}", plan.to_json());
        assert!(
            !plan.issues.iter().any(|i| i.code == "quote_overflow"),
            "{:?}",
            plan.issues
        );
    }

    #[test]
    fn qwen_mtp_is_charged_per_bank() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let mut off_req = ServingRequest::default();
        off_req.mtp_mode = MtpMode::Off;
        off_req.mem_floor_gb = 0;
        let mut on_req = off_req.clone();
        on_req.mtp_mode = MtpMode::On;
        let off = fill_qwen(&off_req, qwen_host(None));
        let on = fill_qwen(&on_req, qwen_host(None));
        let mtp = on.per_bank_bytes.unwrap() - off.per_bank_bytes.unwrap();
        assert!(
            mtp > 8 * MIB,
            "MTP QSA+hidden is per bank, not a shared draft row"
        );
        assert_eq!(on.mtp_state_bytes, Some(0));
        assert_eq!(off.mtp_state_bytes, Some(0));
        assert_eq!(
            facts_cost(&on, &on_req, 2) - facts_cost(&off, &off_req, 2),
            2 * mtp
        );
    }

    #[test]
    fn qwen_auto_draft_1_skips_mtp_enable() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let mut off = ServingRequest::default();
        off.mtp_mode = MtpMode::Off;
        off.mem_floor_gb = 0;
        let mut draft1 = off.clone();
        draft1.mtp_mode = MtpMode::Auto;
        draft1.mtp_draft = Some(1);
        let mut draft2 = draft1.clone();
        draft2.mtp_draft = Some(2);
        let off_facts = fill_qwen(&off, qwen_host(None));
        let d1 = fill_qwen(&draft1, qwen_host(None));
        let d2 = fill_qwen(&draft2, qwen_host(None));
        assert_eq!(d1.per_bank_bytes, off_facts.per_bank_bytes);
        assert!(
            d2.per_bank_bytes.unwrap() > d1.per_bank_bytes.unwrap(),
            "draft 2 must charge per-bank MTP enable"
        );
    }

    // The sizes that the native graph prints for the same context and chunk.
    #[test]
    fn agnes_graph_matches_the_native_plan() {
        let _env = lock_test_env();
        let shape = crate::shape::shape_for_variant(Variant::Agnes31ProVq);
        for (ctx, cap, tenths) in [(36_929, 4096, 10_950), (8192, 256, 3547)] {
            let mib = super::qwen_graph_bytes(shape, ctx, cap) as f64 / (1 << 20) as f64;
            assert_eq!((mib * 10.).round() as u64, tenths);
        }
        let drafting =
            super::qwen_graph_bytes(shape, 8192, 8192) + super::agnes_draft_bytes(shape, 8192);
        assert_eq!((drafting as f64 / (1 << 20) as f64).round() as u64, 1188);
    }

    #[test]
    fn agnes_images_match_the_native_charge() {
        // `workspace=` of native's line for a 4,096 x 4,096 image: 65,536
        // patches one by one, less features, positions and the decoder's own.
        let mib = super::agnes_sight_bytes(65_536) as f64 / (1 << 20) as f64;
        assert_eq!(mib.round() as u64, 1279);
    }

    #[test]
    fn agnes_graph_prefills_long_chunks() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Agnes31ProVq);
        assert_eq!(
            family_native_chunk(caps, 65_536),
            super::AGNES_NATIVE_DEFAULT
        );
        let _graph = EnvGuard::set(super::AGNES_GRAPH_ENV, "0");
        assert_eq!(family_native_chunk(caps, 65_536), QWEN_NATIVE_DEFAULT);
    }

    #[test]
    fn qwen_checkpoint_uses_recurrent_slots() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 0;
        let facts = fill_qwen(&req, qwen_host(None));
        let kv = bank_kv_bytes(SHAPE_QWEN38_FLASH_NEXT, req.ctx.max(1) as u64, 0);
        let pool = facts.checkpoint_pool_bytes.unwrap();
        assert_ne!(pool, kv, "checkpoint slab is recurrent slots, not one KV");
        assert_eq!(pool % CHECKPOINT_SLOTS, 0);
        assert!(pool > 2 * GIB, "32 GDN/PLE slots are several GiB");
    }

    #[test]
    fn qwen_off_reuse_skips_checkpoint_pool() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 0;
        req.prefix_reuse = PrefixReuse::Off;
        let facts = fill_qwen(&req, qwen_host(None));
        assert_eq!(facts.checkpoint_pool_bytes, Some(0));
        req.prefix_reuse = PrefixReuse::Exact;
        let facts = fill_qwen(&req, qwen_host(None));
        assert_eq!(facts.checkpoint_pool_bytes, Some(0));
    }

    #[test]
    fn qwen_auto_reuse_follows_resolved_lane() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 0;
        req.prefix_reuse = PrefixReuse::Auto;
        req.max_seqs = MaxSeqs::Off;
        let facts = fill_qwen(&req, qwen_host(None));
        assert_eq!(facts.checkpoint_pool_bytes, Some(0));
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert_eq!(plan.effective.prefix_reuse, ReuseKind::Exact);
        assert!(plan
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_SERVER_FORK_PARTIAL" && v == "0"));

        req.max_seqs = MaxSeqs::Fixed(2);
        let facts = fill_qwen(&req, qwen_host(None));
        assert_eq!(
            facts.checkpoint_pool_bytes,
            Some(qwen_checkpoint_pool_bytes(SHAPE_QWEN38_FLASH_NEXT))
        );
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert_eq!(plan.effective.prefix_reuse, ReuseKind::Partial);
        assert!(plan
            .env_overrides()
            .iter()
            .any(|(k, v)| k == "DS4_SERVER_FORK_PARTIAL" && v == "1"));
    }

    #[test]
    fn inkling_embedded_media_reserve() {
        let _env = lock_test_env();
        let _floor = EnvGuard::set(SESSION_FIT_ENV, "0");
        let caps = serving_caps(ModelFamily::Inkling, Variant::InklingSmall);
        for (ctx, expected) in [
            (1024, 307_757_056),
            (8192, 583_008_256),
            (16384, 899_809_280),
            (32768, 1_797_521_408),
            (65536, 1_797_783_552),
        ] {
            let req = ServingRequest {
                ctx,
                mem_floor_gb: 0,
                ..ServingRequest::default()
            };
            let mut facts = fill_family(
                ModelFamily::Inkling,
                Variant::InklingSmall,
                SHAPE_INKLING_SMALL,
                &req,
                qwen_host(None),
            );
            assert!(!caps.media_serial);
            assert_eq!(facts.media_reserve_bytes, Some(expected));
            facts.host_available_bytes = Some(facts_cost(&facts, &req, 1) - 1);
            assert!(resolve_plan(&req, Some(caps), &facts)
                .issues
                .iter()
                .any(|issue| issue.code == "quote_overflow"));
            let resident = resident_runtime(&facts);
            facts.media_reserve_bytes = Some(0);
            assert_eq!(resident_runtime(&facts), resident);
        }
    }

    #[test]
    fn hy4_rows_default_to_2048_and_halve_to_fit() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_HY4_PREFILL_CHUNK");
        let caps = serving_caps(ModelFamily::Hy4, Variant::Hy4FlashMxq);
        assert_eq!(family_native_chunk(caps, 1_048_576), crate::hy4::PREFILL);
        assert_eq!(family_native_chunk(caps, 1000), 1000);
        let req = ServingRequest {
            ctx: 1_048_576,
            ..Default::default()
        };
        let quote = |available: u64| {
            let host = QuoteHost {
                weights_bytes: 103 * GIB,
                mtp_bytes: 0,
                available_bytes: available,
                native_chunk: None,
                vision: false,
            };
            fill_family(
                ModelFamily::Hy4,
                Variant::Hy4FlashMxq,
                crate::shape::SHAPE_HY4,
                &req,
                host,
            )
            .native_chunk
        };
        assert_eq!(quote(160 * GIB), Some(crate::hy4::PREFILL));
        assert_eq!(quote(119 * GIB), Some(crate::hy4::PREFILL / 2));
        // Halving stops at the floor even when nothing fits.
        assert_eq!(quote(100 * GIB), Some(crate::hy4::PREFILL_MIN));
    }

    #[test]
    fn hy41_prices_q8_copies() {
        let _env = lock_test_env();
        let _mode = EnvGuard::unset("DS4_HY41_Q8_PREFILL");
        let variant = Variant::Hy41FlashVq;
        let full = hy4_aligned_bytes(variant, Some(crate::hy4::Recipe::VqQ8));
        assert_eq!(full, 6_182_764_544);
        let _pin = EnvGuard::set("DS4_HY41_Q8_PREFILL", "1");
        assert_eq!(
            hy4_aligned_bytes(variant, Some(crate::hy4::Recipe::VqQ8)),
            3_132_882_944
        );
        assert_eq!(
            hy4_aligned_bytes(Variant::Hy4FlashMxq, Some(crate::hy4::Recipe::Mq5Q8)),
            full
        );
    }

    #[test]
    fn hy41_fits_chunk_before_banks() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_HY4_PREFILL_CHUNK");
        let caps = serving_caps(ModelFamily::Hy4, Variant::Hy41FlashVq);
        assert_eq!(family_native_chunk(caps, 65_536), 4096);
        assert_eq!(family_native_chunk(caps, 1000), 1000);

        let mut req = ServingRequest {
            ctx: 65_536,
            max_seqs: MaxSeqs::Fixed(2),
            ..Default::default()
        };
        let quote = |req: &ServingRequest, available_bytes| {
            let host = QuoteHost {
                weights_bytes: 102 * GIB,
                mtp_bytes: GIB,
                available_bytes,
                native_chunk: None,
                vision: true,
            };
            let facts = fill_family(
                caps.family,
                caps.variant,
                crate::shape::SHAPE_HY41,
                req,
                host,
            );
            resolve_plan(req, Some(caps), &facts)
        };
        let wide = quote(&req, 128 * GIB);
        assert_eq!(wide.effective.native_chunk, Some(4096));
        assert_eq!(wide.effective.sched_chunk, 4096);

        let budget = wide.quote.unwrap();
        assert_eq!(budget.media_reserve, budget.per_bank);

        // One byte short for two banks with the wide workspace. A fixed
        // width keeps both banks by halving the chunk.
        let limit = budget.total - 1;
        let small = quote(&req, limit);
        assert!(!small.has_errors(), "{:?}", small.issues);
        assert_eq!(small.effective.max_seqs, 2);
        assert_eq!(small.effective.native_chunk, Some(2048));
        assert_eq!(small.effective.sched_chunk, 2048);
        req.max_seqs = MaxSeqs::Auto;
        let auto = quote(&req, limit);
        assert_eq!(auto.effective.max_seqs, 1);
        assert_eq!(auto.effective.native_chunk, Some(4096));
        req.max_seqs = MaxSeqs::Fixed(1);
        assert_eq!(quote(&req, limit).effective.native_chunk, Some(4096));

        // One serial graph fits 512K. Keeping a spare media history would
        // force narrower rows. An explicit partial lane still keeps both.
        req.ctx = 524_288;
        req.max_seqs = MaxSeqs::Auto;
        let single = quote(&req, 118 * GIB);
        assert_eq!(single.effective.native_chunk, Some(4096));
        assert_eq!(single.quote.unwrap().media_reserve, 0);
        req.prefix_reuse = PrefixReuse::Partial;
        let partial = quote(&req, 118 * GIB);
        assert!(partial.quote.unwrap().media_reserve > 0);
        assert!(partial.effective.native_chunk.unwrap() < 4096);
        req.prefix_reuse = PrefixReuse::Auto;

        // A native history, aligned Q8 weights and DFly fit the 4K workspace.
        req.ctx = 1_048_576;
        req.max_seqs = MaxSeqs::Auto;
        let native = quote(&req, 118 * GIB);
        assert!(!native.has_errors(), "{:?}", native.issues);
        assert_eq!(native.effective.native_chunk, Some(4096));
        assert_eq!(native.effective.max_seqs, 1);

        req.ctx = 65_536;
        req.max_seqs = MaxSeqs::Fixed(1);
        let _pin = EnvGuard::set("DS4_HY4_PREFILL_CHUNK", "1024");
        assert_eq!(quote(&req, limit).effective.native_chunk, Some(1024));
        req.native_chunk = Some(2048);
        assert_eq!(quote(&req, limit).effective.native_chunk, Some(2048));
    }

    #[test]
    fn hy4_auto_reuses_one_graph_at_native_context() {
        let _env = lock_test_env();
        let family = ModelFamily::Hy4;
        let variant = Variant::Hy4FlashMxq;
        let caps = serving_caps(family, variant);
        let mut req = ServingRequest {
            ctx: 1_048_576,
            mem_floor_gb: 4,
            ..Default::default()
        };
        let host = QuoteHost {
            weights_bytes: 103 * GIB,
            mtp_bytes: 0,
            available_bytes: 119 * GIB,
            native_chunk: Some(512),
            vision: true,
        };
        let shape = crate::shape::SHAPE_HY4;
        let serial = fill_family(family, variant, shape, &req, host);
        assert_eq!(serial.cont_lane, Some(false));
        assert_eq!(serial.media_reserve_bytes, Some(0));
        assert!(!resolve_plan(&req, Some(caps), &serial).has_errors());
        req.max_seqs = MaxSeqs::Fixed(2);
        let banks = fill_family(family, variant, shape, &req, host);
        assert!(banks.media_reserve_bytes.unwrap() > 8 * GIB);
        assert!(resolve_plan(&req, Some(caps), &banks).has_errors());
    }

    #[test]
    fn qwen_auto_shrinks_media_cost() {
        let _env = lock_test_env();
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let mut req = ServingRequest {
            ctx: 65536,
            ..ServingRequest::default()
        };
        let mut facts = fill_qwen(&req, qwen_host(None));
        let serial_media = 14_684_782_592;
        let one_bank =
            facts_cost(&facts, &req, 1) - facts.media_reserve_bytes.unwrap() + serial_media;
        facts.host_available_bytes = Some(one_bank);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(plan.may_listen(), "{:?}", plan.issues);
        assert_eq!(plan.effective.max_seqs, 1);
        assert_eq!(plan.quote.unwrap().media_reserve, serial_media);
        assert_eq!(plan.quote.unwrap().total, one_bank);
        req.max_seqs = MaxSeqs::Fixed(2);
        assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
    }

    #[test]
    fn qwen_embedded_vision_reserve() {
        let _env = lock_test_env();
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        // Native vision charge plus the bounded decoder/resize peak. Width
        // two also retains one bank's projected features and M-RoPE rows.
        for (ctx, serial, two_banks) in [
            (1024, 438_984_704, 449_482_752),
            (16384, 3_830_841_344, 3_998_810_112),
            (65536, 14_684_782_592, 15_356_657_664),
            (262144, 14_689_501_184, 15_363_735_552),
        ] {
            for (max_seqs, expected) in [(MaxSeqs::Off, serial), (MaxSeqs::Auto, two_banks)] {
                let req = ServingRequest {
                    ctx,
                    max_seqs,
                    ..ServingRequest::default()
                };
                let mut facts = fill_qwen(&req, qwen_host(None));
                assert!(!caps.media_serial);
                assert_eq!(facts.media_reserve_bytes, Some(serial));
                facts.host_available_bytes = Some(facts_cost(&facts, &req, 2));
                assert_eq!(
                    resolve_plan(&req, Some(caps), &facts)
                        .quote
                        .unwrap()
                        .media_reserve,
                    expected
                );
                facts.host_available_bytes = Some(facts_cost(&facts, &req, 1) - 1);
                assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
                let resident = resident_runtime(&facts);
                facts.media_reserve_bytes = Some(0);
                facts.media_per_extra_bank_bytes = Some(0);
                assert_eq!(resident_runtime(&facts), resident);
            }
        }
    }

    #[test]
    fn cpu_prefill_reserves_full_rows() {
        let _env = lock_test_env();
        for shape in [crate::shape::SHAPE_FLASH, crate::shape::SHAPE_PRO] {
            for ctx in [8192, 262144] {
                let req = ServingRequest {
                    backend: Backend::Cpu,
                    ctx,
                    native_chunk: Some(256),
                    ..ServingRequest::default()
                };
                let mut facts =
                    fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
                // All three outer HC buffers and both full-prompt Q/heads
                // coexist with the session's decode scratch during prefill.
                let (_, decode) = deepseek_cpu_bytes(shape, ctx as u64);
                let minimum = decode
                    + ctx as u64
                        * SIZEOF_F32
                        * (3 * shape.n_hc as u64 * shape.n_embd as u64
                            + 2 * shape.n_head as u64 * shape.n_head_dim as u64);
                assert!(facts.scratch_bytes.unwrap() >= minimum);
                facts.host_available_bytes = Some(facts_cost(&facts, &req, 1) - 1);
                let plan = resolve_plan(
                    &req,
                    Some(serving_caps(shape.family, shape.variant)),
                    &facts,
                );
                assert!(plan
                    .issues
                    .iter()
                    .any(|issue| issue.code == "quote_overflow"));
            }
        }
    }

    #[test]
    fn missing_cuda_memory_is_unknown() {
        assert_eq!(quote_ceiling(None), 0);
        assert_eq!(quote_device(50 * GIB, None), 0);
    }

    #[test]
    fn cpu_deepseek_uses_cpu_buffers() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(SOLAR_PREFILL_CHUNK_ENV);
        for (shape, ctx, cache, scratch) in [
            (crate::shape::SHAPE_FLASH, 8192, 136_389_632, 1_591_858),
            (crate::shape::SHAPE_PRO, 8192, 196_331_520, 2_405_186),
            (crate::shape::SHAPE_FLASH, 262144, 3_630_769_152, 2_163_250),
            (crate::shape::SHAPE_PRO, 262144, 5_198_170_112, 2_976_578),
        ] {
            for native in [256, 4096] {
                let req = ServingRequest {
                    backend: Backend::Cpu,
                    ctx,
                    native_chunk: Some(native),
                    ..ServingRequest::default()
                };
                let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
                assert_eq!(facts.per_bank_bytes, Some(cache));
                assert_eq!(deepseek_cpu_bytes(shape, ctx as u64), (cache, scratch));
                assert!(facts.scratch_bytes.unwrap() > scratch);
                assert_eq!(facts.mtp_state_bytes, Some(0));
            }
        }
    }

    #[test]
    fn equal_ram_vram_is_discrete() {
        assert_eq!(quote_ceiling(Some((24 * GIB, GIB))), GIB);
        assert_eq!(quote_ceiling(Some((48 * GIB, GIB))), GIB);
    }

    #[test]
    fn native_quote_glm_vision() {
        let _env = lock_test_env();
        let req = ServingRequest {
            ctx: 2048,
            max_seqs: MaxSeqs::Off,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        for (host_vision, loaded) in [(true, false), (false, true), (false, false)] {
            let mut facts = EngineFacts {
                vision_loaded: loaded,
                ..EngineFacts::default()
            };
            fill_quote_facts(
                &mut facts,
                &req,
                caps,
                Some(SHAPE_GLM53_FLASH),
                QuoteHost {
                    vision: host_vision,
                    ..qwen_host(None)
                },
            );
            assert_eq!(
                facts.media_reserve_bytes,
                Some(if host_vision || loaded {
                    3_577_856_000
                } else {
                    0
                })
            );
        }
    }

    #[test]
    fn native_quote_solar_workspace() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(SOLAR_PREFILL_CHUNK_ENV);
        let _group = EnvGuard::unset("DS4_CUDA_SOLAR_GQA_GROUPED");
        let _split = EnvGuard::unset("DS4_CUDA_SOLAR_GQA_CHUNK");
        for (ctx, native, scratch, bank_extra) in [
            (8192, 2048, 1_784_901_696, 5_046_280),
            (262144, 2048, 1_916_956_736, 137_101_320),
            (8192, 256, 241_538_112, 5_046_280),
            (32, 32, 37_575_360, 819_720),
        ] {
            let req = ServingRequest {
                ctx,
                native_chunk: Some(native),
                ..ServingRequest::default()
            };
            let shape = SHAPE_SOLAR_OPEN2_250B;
            let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
            assert_eq!(facts.scratch_bytes, Some(scratch));
            assert_eq!(
                facts.per_bank_bytes,
                Some(bank_kv_bytes(shape, ctx as u64, native) + bank_extra)
            );
        }
    }

    #[test]
    fn native_quote_exaone_workspace() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(EXAONE_PREFILL_CHUNK_ENV);
        for (shape, shared, bank) in [
            (SHAPE_KEXAONE_236B, 428_113_920, 499_089_984),
            (SHAPE_K2_HORIZON_375B, 786_235_392, 2_049_593_152),
        ] {
            let mut req = ServingRequest::default();
            let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
            assert_eq!(facts.scratch_bytes, Some(shared));
            assert_eq!(facts.per_bank_bytes, Some(bank));
            req.max_seqs = MaxSeqs::Off;
            let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
            assert_eq!(
                facts.per_bank_bytes,
                Some(bank - u64::from(shape.n_vocab) * SIZEOF_F32)
            );
        }
    }

    #[test]
    fn fitted_media_stays_reserved() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(STEP_PREFILL_CHUNK_ENV);
        let _batch = EnvGuard::set(FIT_HEADROOM_ENV, "0");
        let _session = EnvGuard::set(SESSION_HEADROOM_ENV, "0");
        let req = ServingRequest {
            ctx: 8192,
            mem_floor_gb: 0,
            max_seqs: MaxSeqs::Fixed(2),
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Step37, Variant::Step37Flash);
        let mapped = 10 * GIB;
        let media = 1_037_997_440;
        for (live, can_listen) in [(media - 1, false), (media, true)] {
            let mut facts = EngineFacts {
                banks_fitted: Some(2),
                cont_lane: Some(true),
                vision_loaded: true,
                ..EngineFacts::default()
            };
            fill_quote_facts(
                &mut facts,
                &req,
                caps,
                Some(SHAPE_STEP37_FLASH),
                QuoteHost {
                    weights_bytes: mapped,
                    available_bytes: live,
                    vision: true,
                    ..qwen_host(None)
                },
            );
            assert_eq!(facts.media_reserve_bytes, Some(media));
            let live = live + facts.checkpoint_pool_bytes.unwrap();
            credit_resident(&mut facts, live, mapped);
            let plan = resolve_plan(&req, Some(caps), &facts);
            assert_eq!(plan.may_listen(), can_listen, "{:?}", plan.issues);
        }
    }

    #[test]
    fn failed_fit_credits_only_model() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let req = ServingRequest {
            mem_floor_gb: 4,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let mapped = 10 * GIB;
        for (live, can_listen) in [(4 * GIB, false), (40 * GIB, true)] {
            // Same facts as the server's batch_ctx_fit Err fallback.
            let mut facts = EngineFacts {
                banks_fitted: Some(1),
                cont_lane: Some(false),
                partial_reuse: Some(false),
                ..EngineFacts::default()
            };
            fill_quote_facts(
                &mut facts,
                &req,
                caps,
                Some(SHAPE_QWEN38_FLASH_NEXT),
                QuoteHost {
                    weights_bytes: mapped,
                    available_bytes: live,
                    ..qwen_host(None)
                },
            );
            credit_resident(&mut facts, live, mapped);
            let plan = resolve_plan(&req, Some(caps), &facts);
            assert_eq!(plan.may_listen(), can_listen, "{:?}", plan.issues);
            assert_eq!(facts.host_available_bytes, Some(live + mapped));
            assert_eq!(resident_runtime(&facts), 0);
            assert_eq!(
                plan.issues.iter().any(|i| i.code == "quote_overflow"),
                !can_listen
            );
        }
    }

    #[test]
    fn checkpoint_pages_stay_reserved() {
        let facts = EngineFacts {
            banks_fitted: Some(2),
            cont_lane: Some(true),
            per_bank_bytes: Some(3 * GIB),
            scratch_bytes: Some(GIB),
            checkpoint_pool_bytes: Some(2 * GIB),
            ..EngineFacts::default()
        };
        assert_eq!(resident_runtime(&facts), 7 * GIB);
        let req = ServingRequest {
            mem_floor_gb: 0,
            max_seqs: MaxSeqs::Fixed(2),
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        for (live, allowed) in [(2 * GIB - 1, false), (2 * GIB, true)] {
            let mut facts = facts.clone();
            credit_resident(&mut facts, live, 0);
            let p = resolve_plan(&req, Some(caps), &facts);
            assert_eq!(p.may_listen(), allowed, "{:?}", p.issues);
        }
    }

    #[test]
    fn fitted_runtime_is_credited_after_fit() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(QWEN_PREFILL_CHUNK_ENV);
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 4;
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let mut facts = EngineFacts {
            banks_fitted: Some(2),
            ..EngineFacts::default()
        };
        let leftover = 4 * GIB;
        let mapped = 10 * GIB;
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            QuoteHost {
                weights_bytes: mapped,
                mtp_bytes: 0,
                available_bytes: leftover,
                native_chunk: None,
                vision: false,
            },
        );
        credit_resident(&mut facts, leftover, mapped);
        assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
        // Open banks leave media and checkpoint pages lazy. Supply these
        // reserves in live memory before checking resident runtime credit.
        let with_media = leftover
            + facts.media_reserve_bytes.unwrap()
            + facts.media_per_extra_bank_bytes.unwrap()
            + facts.checkpoint_pool_bytes.unwrap();
        credit_resident(&mut facts, with_media, mapped);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(
            !plan.issues.iter().any(|i| i.code == "quote_overflow"),
            "{:?}",
            plan.issues
        );
        assert!(plan.may_listen(), "{:?}", plan.issues);
        assert_eq!(plan.effective.max_seqs, 2, "{:?}", plan.to_json());
    }

    #[test]
    fn step_graph_is_charged_per_bank() {
        let _env = lock_test_env();
        let mut req = ServingRequest::default();
        req.mtp_mode = MtpMode::Off;
        req.mem_floor_gb = 0;
        let mut facts = EngineFacts::default();
        let caps = serving_caps(ModelFamily::Step37, Variant::Step37Flash);
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_STEP37_FLASH),
            QuoteHost {
                weights_bytes: 10 * GIB,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        let kv = bank_kv_bytes(SHAPE_STEP37_FLASH, req.ctx.max(1) as u64, 0);
        let per_bank = facts.per_bank_bytes.unwrap();
        assert_eq!(facts.scratch_bytes, Some(0));
        assert!(per_bank > kv, "each Step bank owns a graph");
        assert_eq!(
            facts_cost(&facts, &req, 2) - facts_cost(&facts, &req, 1),
            per_bank
        );
    }

    #[test]
    fn step_checkpoint_uses_sliding_slots() {
        let _env = lock_test_env();
        let mut req = ServingRequest::default();
        req.mtp_mode = MtpMode::Off;
        req.mem_floor_gb = 0;
        req.max_seqs = MaxSeqs::Fixed(2);
        req.prefix_reuse = PrefixReuse::Partial;
        let facts = fill_family(
            ModelFamily::Step37,
            Variant::Step37Flash,
            SHAPE_STEP37_FLASH,
            &req,
            QuoteHost {
                weights_bytes: 10 * GIB,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        let kv = bank_kv_bytes(SHAPE_STEP37_FLASH, req.ctx.max(1) as u64, 0);
        let pool = facts.checkpoint_pool_bytes.unwrap();
        // C step37_ckpt_init: 32 slots of every sliding layer's 512-row
        // window × 2 × kv × 2 bytes. Full-attn layers stay in the bank.
        let sliding = (0..SHAPE_STEP37_FLASH.n_layer)
            .filter(|il| !il.is_multiple_of(SHAPE_STEP37_FLASH.n_swa_period))
            .count() as u64;
        let row = 2
            * u64::from(SHAPE_STEP37_FLASH.n_head_kv)
            * u64::from(SHAPE_STEP37_FLASH.n_head_dim)
            * SIZEOF_U16;
        let want = sliding
            .saturating_mul(u64::from(SHAPE_STEP37_FLASH.n_swa))
            .saturating_mul(row)
            .saturating_mul(CHECKPOINT_SLOTS);
        assert_eq!(pool, want);
        assert!(pool > kv, "32 SWA slots exceed one full-context KV");
    }

    #[test]
    fn motif_graph_matches_native() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(MOTIF_PREFILL_CHUNK_ENV, "4096");
        let mut req = ServingRequest::default();
        req.ctx = 262144;
        let facts = fill_family(
            ModelFamily::Motif3,
            Variant::Motif3,
            SHAPE_MOTIF3,
            &req,
            qwen_host(None),
        );
        // Sum of unconditional M3_ALLOC requests, without bank caches.
        assert_eq!(facts.scratch_bytes, Some(5_794_820_352));
        let mut tight = facts.clone();
        tight.host_available_bytes = Some(facts_cost(&facts, &req, 1) - GIB);
        assert!(resolve_plan(
            &req,
            Some(serving_caps(ModelFamily::Motif3, Variant::Motif3)),
            &tight
        )
        .has_errors());
    }

    #[test]
    fn motif_fit_margin_quote() {
        let _env = lock_test_env();
        let _headroom = EnvGuard::unset("DS4_BATCH_FIT_HEADROOM_MB");
        let _derived = EnvGuard::unset("DS4_BATCH_FIT_HEADROOM_DERIVED");
        let _burst = EnvGuard::unset("DS4_BATCH_FIT_BURST_MB");
        let caps = serving_caps(ModelFamily::Motif3, Variant::Motif3);
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 4;
        req.ctx = 262144;
        for (key, value, expected) in [
            ("DS4_BATCH_FIT_BURST_MB", "2048", 6 * GIB),
            ("DS4_BATCH_FIT_BURST_MB", "3072", 7 * GIB),
            ("DS4_BATCH_FIT_HEADROOM_DERIVED", "0", 6 * GIB),
            ("DS4_BATCH_FIT_HEADROOM_MB", "8192", 8 * GIB),
            ("DS4_BATCH_FIT_HEADROOM_MB", "1024", 4 * GIB),
        ] {
            let _setting = EnvGuard::set(key, value);
            let mut facts = fill_family(
                ModelFamily::Motif3,
                Variant::Motif3,
                SHAPE_MOTIF3,
                &req,
                qwen_host(None),
            );
            let quote = resolve_plan(&req, Some(caps), &facts).quote.unwrap();
            assert_eq!(quote.floor, expected, "{key}={value}");
            facts.host_available_bytes = Some(
                quote.total - quote.per_bank * u64::from(quote.banks) + 2 * quote.per_bank - 1,
            );
            let plan = resolve_plan(&req, Some(caps), &facts);
            assert_eq!(plan.effective.max_seqs, 1);
            assert!(!plan.has_errors(), "{:?}", plan.issues);
            req.max_seqs = MaxSeqs::Fixed(2);
            assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
            req.max_seqs = MaxSeqs::Auto;
        }
    }

    #[test]
    fn solar_bank_uses_gqa_and_kda() {
        let _env = lock_test_env();
        // Native Solar: 12 GQA layers and 36 fixed recurrent/conv states.
        let state = 36 * (64 * 128 * 128 + 3 * 64 * 128 * 4) * 4;
        for (format, row) in [
            ("hybrid", 1568),
            ("bf16", 4096),
            ("fp8", 2080),
            ("fp4", 1056),
        ] {
            let _format = EnvGuard::set("DS4_SOLAR_KV_FORMAT", format);
            for ctx in [64, 262144] {
                assert_eq!(
                    bank_kv_bytes(SHAPE_SOLAR_OPEN2_250B, ctx, 2048),
                    12 * ctx * row + state,
                    "{format} ctx={ctx}"
                );
            }
        }
    }

    #[test]
    fn motif_bank_uses_latent_windows() {
        // Native includes 14 full layers, 39 SWA layers and one MTP window.
        for ctx in [64u64, 262144] {
            for native in [256, 4096] {
                let rows = 14 * ctx + 40 * ctx.min(128 + 1 + u64::from(native));
                assert_eq!(
                    bank_kv_bytes(SHAPE_MOTIF3, ctx, native),
                    rows * (512 + 64) * 2
                );
            }
        }
    }

    #[test]
    fn motif_checkpoint_stays_fixed() {
        let _env = lock_test_env();
        for ctx in [4096, 262144] {
            let mut req = ServingRequest::default();
            req.ctx = ctx;
            for reuse in [
                PrefixReuse::Auto,
                PrefixReuse::Partial,
                PrefixReuse::Off,
                PrefixReuse::Exact,
            ] {
                req.prefix_reuse = reuse;
                let facts = fill_family(
                    ModelFamily::Motif3,
                    Variant::Motif3,
                    SHAPE_MOTIF3,
                    &req,
                    qwen_host(None),
                );
                let expected = if matches!(reuse, PrefixReuse::Auto | PrefixReuse::Partial) {
                    32 * 39 * 128 * (512 + 64) * 2
                } else {
                    0
                };
                assert_eq!(
                    facts.checkpoint_pool_bytes,
                    Some(expected),
                    "ctx={ctx} reuse={reuse:?}"
                );
            }
        }
    }

    #[test]
    fn qwen_static_skips_auto_mtp() {
        let _env = lock_test_env();
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        for (max_seqs, cont_lane, lane) in [
            (MaxSeqs::Auto, Some(false), LaneMode::Auto),
            (MaxSeqs::Off, None, LaneMode::Auto),
            (MaxSeqs::Auto, None, LaneMode::Serial),
        ] {
            let mut req = ServingRequest::default();
            req.max_seqs = max_seqs;
            req.lane = lane;
            let mut off = EngineFacts {
                cont_lane,
                ..EngineFacts::default()
            };
            req.mtp_mode = MtpMode::Off;
            fill_quote_facts(
                &mut off,
                &req,
                caps,
                Some(SHAPE_QWEN38_FLASH_NEXT),
                qwen_host(None),
            );
            let mut auto = EngineFacts {
                cont_lane,
                ..EngineFacts::default()
            };
            req.mtp_mode = MtpMode::Auto;
            fill_quote_facts(
                &mut auto,
                &req,
                caps,
                Some(SHAPE_QWEN38_FLASH_NEXT),
                qwen_host(None),
            );
            assert_eq!(
                resolve_plan(&req, Some(caps), &auto).effective.mtp_mode,
                MtpMode::Off
            );
            assert_eq!(auto.per_bank_bytes, off.per_bank_bytes);
            auto.host_available_bytes = Some(facts_cost(&off, &req, 1));
            let plan = resolve_plan(&req, Some(caps), &auto);
            assert!(!plan.has_errors(), "{:?}", plan.issues);
        }
    }

    #[test]
    fn solar_checkpoint_uses_kda_state_slots() {
        let _env = lock_test_env();
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 0;
        req.prefix_reuse = PrefixReuse::Partial;
        let facts = fill_family(
            ModelFamily::SolarOpen2,
            Variant::SolarOpen2_250B,
            SHAPE_SOLAR_OPEN2_250B,
            &req,
            QuoteHost {
                weights_bytes: 10 * GIB,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        let kv = bank_kv_bytes(SHAPE_SOLAR_OPEN2_250B, req.ctx.max(1) as u64, 0);
        let pool = facts.checkpoint_pool_bytes.unwrap();
        assert_eq!(pool, solar_checkpoint_pool_bytes(SHAPE_SOLAR_OPEN2_250B));
        assert_ne!(pool, kv);
        assert!(pool > 4 * GIB, "32 KDA state copies are several GiB");
    }

    #[test]
    fn discrete_cuda_uses_device_free_not_ram() {
        let avail = 50 * GIB;
        let vram = 24 * GIB;
        let free = 20 * GIB;
        assert_eq!(quote_ceiling(Some((vram, free))), free);
        assert_eq!(quote_ceiling(None), 0);
        assert_eq!(
            quote_device(
                avail,
                Some(crate::serving_cuda::Device {
                    uuid: String::new(),
                    integrated: true,
                })
            ),
            avail
        );
        assert_eq!(parse_nvidia_csv("[N/A], [N/A]\n"), None);
        assert_eq!(
            parse_nvidia_csv("24576, 20480\n"),
            Some((24576 * MIB, 20480 * MIB))
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn smi_uses_first_visible_gpu() {
        if let Ok(expected) = std::env::var("DS4_TEST_CUDA_FREE") {
            assert_eq!(
                host_available_bytes(Backend::Cuda),
                expected.parse::<u64>().unwrap()
            );
            return;
        }
        let dir = std::env::temp_dir().join(format!("ds4-driver-smi-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("cuda.c");
        std::fs::write(&source, include_str!("../tests/fixtures/cuda_probe.c")).unwrap();
        let build = std::process::Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&source)
            .arg("-o")
            .arg(dir.join("libcuda.so.1"))
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let smi = dir.join("nvidia-smi");
        std::fs::write(&smi, r#"#!/bin/sh
if [ "$DS4_TEST_SMI_FAIL" = "1" ]; then exit 1; fi
for arg in "$@"; do
    case "$arg" in
        --id=0|--id=GPU-00000000-0000-0000-0000-000000000000) printf '24576, 20000\n'; exit 0 ;;
        --id=1|--id=GPU-11111111-1111-1111-1111-111111111111) printf '8192, 2048\n'; exit 0 ;;
        --query-gpu=uuid) printf 'GPU-00000000-0000-0000-0000-000000000000\nGPU-11111111-1111-1111-1111-111111111111\n'; exit 0 ;;
    esac
done
exit 1
"#).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&smi, std::fs::Permissions::from_mode(0o755)).unwrap();
        for (visible, order, free) in [
            ("0", "FASTEST_FIRST", 2048),
            ("0", "PCI_BUS_ID", 20000),
            ("1", "FASTEST_FIRST", 20000),
            ("1,0", "PCI_BUS_ID", 2048),
            (
                "GPU-11111111-1111-1111-1111-111111111111",
                "FASTEST_FIRST",
                2048,
            ),
            ("GPU-11111111", "FASTEST_FIRST", 2048),
            ("0", "FASTEST_FIRST", 0),
        ] {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "serving_host::tests::smi_uses_first_visible_gpu",
                    "--nocapture",
                ])
                .env("LD_LIBRARY_PATH", &dir)
                .env(
                    "PATH",
                    format!(
                        "{}:{}",
                        dir.display(),
                        std::env::var("PATH").unwrap_or_default()
                    ),
                )
                .env("CUDA_VISIBLE_DEVICES", visible)
                .env("CUDA_DEVICE_ORDER", order)
                .env("DS4_TEST_CUDA_FREE", (free * MIB).to_string())
                .env("DS4_TEST_SMI_FAIL", if free == 0 { "1" } else { "0" })
                .output()
                .unwrap();
            assert!(
                child.status.success(),
                "{visible} {order}: {} {}",
                String::from_utf8_lossy(&child.stdout),
                String::from_utf8_lossy(&child.stderr)
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cpu_quote_uses_ram_not_discrete_fb() {
        let _env = lock_test_env();
        let ram = meminfo_available();
        assert!(ram > 512 * MIB, "need host RAM above the fake FB");

        let dir = std::env::temp_dir().join(format!(
            "ds4-quote-smi-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let smi = dir.join("nvidia-smi");
        std::fs::write(&smi, "#!/bin/sh\necho '1024, 512'\n").unwrap();
        let mut perm = std::fs::metadata(&smi).unwrap().permissions();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            perm.set_mode(0o755);
        }
        std::fs::set_permissions(&smi, perm).unwrap();

        let path = format!(
            "{}:{}",
            dir.display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let _path = EnvGuard::set("PATH", &path);
        // One MemAvailable reading feeds both backends. Two independent reads
        // drift apart mid-test (CI runners especially), which is what made
        // this test flaky; the quote itself is deterministic.
        let avail = meminfo_available();
        let cpu = host_available_bytes_with(avail, Backend::Cpu);
        let metal = host_available_bytes_with(avail, Backend::Metal);
        assert_eq!(cpu, metal);
        assert_eq!(cpu, avail);
        assert!(cpu > 512 * MIB);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn fill_family(
        family: ModelFamily,
        variant: Variant,
        shape: Shape,
        req: &ServingRequest,
        host: QuoteHost,
    ) -> EngineFacts {
        let mut facts = EngineFacts::default();
        let caps = serving_caps(family, variant);
        fill_quote_facts(&mut facts, req, caps, Some(shape), host);
        facts
    }

    #[test]
    fn mimo_two_banks_reserve_serial_media() {
        let _env = lock_test_env();
        let _partial = EnvGuard::unset("DS4_SERVER_FORK_PARTIAL");
        let _chunk = EnvGuard::unset("DS4_MIMO2_PREFILL_CHUNK");
        let req = ServingRequest {
            ctx: 262_144,
            max_seqs: MaxSeqs::Fixed(2),
            prefix_reuse: PrefixReuse::Partial,
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let facts = fill_family(
            ModelFamily::Mimo2,
            Variant::Mimo26Flash,
            crate::shape::SHAPE_MIMO26_FLASH,
            &req,
            QuoteHost {
                vision: true,
                ..qwen_host(None)
            },
        );
        let cap = crate::mimo2::PREFILL_CAP;
        let graph = crate::mimo2::context_bytes(req.ctx as u32, cap).unwrap();
        let kv = crate::mimo2::kv_bytes(req.ctx as u32, cap).unwrap();
        assert_eq!(facts.per_bank_bytes, Some(kv));
        assert!(facts.scratch_bytes.unwrap() >= graph - kv);
        assert_eq!(facts.media_reserve_bytes, Some(graph + GIB));
        assert!(facts.checkpoint_pool_bytes.unwrap() > 0);
    }

    #[test]
    fn naive_quote_full_history() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_NAIVE_PREFILL_CHUNK");
        for ctx in [262_144, 524_288, 1_048_576] {
            let req = ServingRequest {
                ctx,
                max_seqs: MaxSeqs::Fixed(1),
                prefix_reuse: PrefixReuse::Off,
                mtp_mode: MtpMode::Off,
                ..ServingRequest::default()
            };
            let facts = fill_family(
                ModelFamily::NaiveN05,
                Variant::NaiveN05Flash,
                crate::shape::SHAPE_NAIVE_N05_FLASH,
                &req,
                qwen_host(None),
            );
            // Full DSA BF16 K/V plus the source E4M3 codes/F32 scales.
            let dsa = 9 * ctx as u64 * 4 * (192 + 128) * 2;
            let swa = 39 * (128 - 1 + 2048) * 8 * (192 + 128) * 2;
            let index = 9 * ctx as u64 * (128 + 4);
            assert_eq!(facts.per_bank_bytes, Some(dsa + swa + index));
            assert!(facts.scratch_bytes.unwrap() > 0);
            assert_eq!(facts.mtp_state_bytes, Some(0));
            if ctx == 1_048_576 {
                assert_eq!(facts.scratch_bytes, Some(1_837_994_240));
            }
        }
    }

    #[test]
    fn naive_single_bank_pool() {
        let _env = lock_test_env();
        let _partial = EnvGuard::unset("DS4_SERVER_FORK_PARTIAL");
        let req = ServingRequest {
            ctx: 1_048_576,
            max_seqs: MaxSeqs::Fixed(1),
            prefix_reuse: PrefixReuse::Partial,
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::NaiveN05, Variant::NaiveN05Flash);
        for loaded in [false, true] {
            let mut facts = EngineFacts {
                dspark_ok: Some(loaded),
                banks_fitted: Some(1),
                cont_lane: Some(true),
                ..EngineFacts::default()
            };
            fill_quote_facts(
                &mut facts,
                &req,
                caps,
                Some(crate::shape::SHAPE_NAIVE_N05_FLASH),
                qwen_host(None),
            );
            let slot = crate::naive::swa_ckpt_bytes()
                + if loaded {
                    crate::naive::draft_ckpt_bytes()
                } else {
                    0
                };
            assert_eq!(
                facts.checkpoint_pool_bytes,
                Some(slot * crate::naive::CHECKPOINTS)
            );
        }
    }

    #[test]
    fn naive_quote_prices_draft() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_NAIVE_PREFILL_CHUNK");
        let req = ServingRequest {
            ctx: 262_144,
            max_seqs: MaxSeqs::Fixed(2),
            prefix_reuse: PrefixReuse::Partial,
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::NaiveN05, Variant::NaiveN05Flash);
        let mut facts = EngineFacts {
            dspark_ok: Some(true),
            ..EngineFacts::default()
        };
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(crate::shape::SHAPE_NAIVE_N05_FLASH),
            qwen_host(None),
        );
        let target = crate::naive::memory_plan(req.ctx as u32, crate::naive::PREFILL_CAP).unwrap();
        let (scratch, cache) = crate::naive::draft_bytes();
        // Loaded sidecars retain target-derived context even with trials off.
        assert_eq!(facts.per_bank_bytes, Some(target.cache_bytes() + cache));
        assert_eq!(facts.scratch_bytes, Some(target.scratch_bytes() + scratch));
        assert_eq!(
            facts.checkpoint_pool_bytes,
            Some(
                (crate::naive::swa_ckpt_bytes() + crate::naive::draft_ckpt_bytes())
                    * crate::naive::CHECKPOINTS
            )
        );
    }

    #[test]
    fn mimo_serial_mtp_quote() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(MIMO_PREFILL_CHUNK_ENV);
        let caps = serving_caps(ModelFamily::Mimo2, Variant::Mimo26Flash);
        let ctx = 262_144;
        let cap = crate::mimo2::PREFILL_CAP;
        let graph = crate::mimo2::context_bytes(ctx, cap).unwrap();

        for (max_seqs, mtp_mode, mtp_path) in [
            (MaxSeqs::Auto, MtpMode::Auto, None),
            (MaxSeqs::Fixed(1), MtpMode::Auto, Some("dflash.gguf")),
            (MaxSeqs::Fixed(1), MtpMode::On, None),
        ] {
            let req = ServingRequest {
                ctx: ctx as i32,
                max_seqs,
                mtp_mode,
                mtp_path: mtp_path.map(str::to_owned),
                ..ServingRequest::default()
            };
            let host = QuoteHost {
                weights_bytes: 0,
                mtp_bytes: 0,
                available_bytes: graph + GIB + req.mem_floor_gb * GIB + MIB,
                native_chunk: Some(cap),
                vision: true,
            };
            let facts = fill_family(
                ModelFamily::Mimo2,
                Variant::Mimo26Flash,
                crate::shape::SHAPE_MIMO26_FLASH,
                &req,
                host,
            );
            assert_eq!(facts.per_bank_bytes, Some(graph));
            assert_eq!(facts.scratch_bytes, Some(0));
            assert_eq!(facts.media_reserve_bytes, Some(GIB));

            let plan = resolve_plan(&req, Some(caps), &facts);
            assert!(plan.may_listen(), "{:?}", plan.issues);
            assert!(plan.uses_serial_mtp());
        }
    }

    #[test]
    fn mimo_one_bank_quote_includes_draft() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_MIMO2_PREFILL_CHUNK");
        let req = ServingRequest {
            ctx: 1_048_576,
            max_seqs: MaxSeqs::Fixed(1),
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let facts = fill_family(
            ModelFamily::Mimo2,
            Variant::Mimo26Flash,
            crate::shape::SHAPE_MIMO26_FLASH,
            &req,
            qwen_host(None),
        );
        let cap = crate::mimo2::PREFILL_CAP;
        let kv = crate::mimo2::kv_bytes(req.ctx as u32, cap).unwrap();
        let graph = crate::mimo2::context_bytes(req.ctx as u32, cap).unwrap();
        assert_eq!(facts.per_bank_bytes, Some(kv));
        assert!(facts.scratch_bytes.unwrap() > graph - kv);
        assert_eq!(
            facts.checkpoint_pool_bytes,
            Some(mimo_checkpoint_pool_bytes())
        );
    }

    #[test]
    fn deepseek_preserves_chunk_env() {
        let _env = lock_test_env();
        let shape = crate::shape::SHAPE_FLASH;
        let req = ServingRequest::default();
        let caps = serving_caps(shape.family, shape.variant);
        for (value, expected) in [("256", 256), ("512", 512), ("0", 8192)] {
            let _chunk = EnvGuard::set("DS4_METAL_PREFILL_CHUNK", value);
            let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
            assert_eq!(facts.native_chunk, Some(expected));
            let plan = resolve_plan(&req, Some(caps), &facts);
            assert_eq!(plan.batch_max_total_tokens(8192, 2), expected as i32);
            assert!(plan
                .env_overrides()
                .contains(&("DS4_METAL_PREFILL_CHUNK".into(), expected.to_string())));
        }
    }

    #[test]
    fn deepseek_short_page_quote() {
        let _env = lock_test_env();
        let _raw = EnvGuard::unset("DS4_METAL_GRAPH_RAW_CAP");
        let _vmm = EnvGuard::unset("DS4_BATCH_VMM_COMP");
        let _poison = EnvGuard::unset("DS4_BATCH_SLAB_POISON");
        let _fp8 = EnvGuard::unset("DS4_CUDA_FP8_KV");
        let _fp4 = EnvGuard::unset("DS4_CUDA_FP4_INDEX");
        let _band = EnvGuard::unset("DS4_CONT_ADMIT_BAND_X1024");
        let shape = crate::shape::SHAPE_FLASH;
        let req = ServingRequest {
            ctx: 2048,
            max_seqs: MaxSeqs::Fixed(2),
            native_chunk: Some(64),
            mtp_mode: MtpMode::Off,
            ..ServingRequest::default()
        };
        let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
        // 62 separate packed slabs round to 124 MiB total, shared by both
        // banks. Banded admission costs 132689920 B, versus 73826304 B
        // of unrounded F32+packed cache capacity in the old two-bank quote.
        let extra = (132_689_920u64 - 73_826_304) / 2;
        assert_eq!(facts.per_bank_bytes, Some(120_972_952 + extra));
        assert_eq!(
            deepseek_page_extra(shape, 2048, 1),
            132_689_920 - 36_913_152
        );
        assert_eq!(deepseek_page_extra(shape, 2048, 4), 0);
        {
            let _fp8 = EnvGuard::set("DS4_CUDA_FP8_KV", "off");
            // F32 primary's 21 ratio-4 slabs need two pages each at width2.
            assert_eq!(
                deepseek_page_extra(shape, 2048, 2),
                177_633_280 - 73_826_304
            );
        }
        {
            let _vmm = EnvGuard::set("DS4_BATCH_VMM_COMP", "0");
            assert_eq!(deepseek_page_extra(shape, 2048, 2), 0);
        }
        let mut fitted = EngineFacts {
            banks_fitted: Some(1),
            ..EngineFacts::default()
        };
        fill_quote_facts(
            &mut fitted,
            &req,
            serving_caps(shape.family, shape.variant),
            Some(shape),
            qwen_host(None),
        );
        assert_eq!(
            fitted.per_bank_bytes,
            Some(120_972_952 + 132_689_920 - 36_913_152)
        );
    }

    #[test]
    fn deepseek_banks_match_native() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_METAL_PREFILL_CHUNK");
        let _raw = EnvGuard::unset("DS4_METAL_GRAPH_RAW_CAP");
        for (shape, ctx, expected, mtp_bank) in [
            (crate::shape::SHAPE_FLASH, 8192, 593_119_128, 9_937_932),
            (crate::shape::SHAPE_PRO, 8192, 850_305_176, 10_318_860),
            (crate::shape::SHAPE_FLASH, 262144, 5_199_141_784, 9_937_932),
            (crate::shape::SHAPE_PRO, 262144, 7_443_732_376, 10_318_860),
        ] {
            let mut req = ServingRequest {
                ctx,
                mtp_mode: MtpMode::Off,
                ..ServingRequest::default()
            };
            let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
            assert_eq!(facts.per_bank_bytes, Some(expected));
            assert_eq!(facts.checkpoint_pool_bytes, Some(0));
            req.mtp_path = Some("support.gguf".into());
            let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
            assert_eq!(facts.per_bank_bytes, Some(expected + mtp_bank));
            req.max_seqs = MaxSeqs::Off;
            let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
            assert_eq!(facts.per_bank_bytes, Some(0));
        }
    }

    #[test]
    fn deepseek_dspark_runtime_quoted() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_METAL_PREFILL_CHUNK");
        let _raw = EnvGuard::unset("DS4_METAL_GRAPH_RAW_CAP");
        let _off = EnvGuard::set("DS4_CONT_DSPARK", "0");
        for (shape, shared) in [
            (crate::shape::SHAPE_FLASH, 306_148_352),
            (crate::shape::SHAPE_PRO, 507_474_944),
        ] {
            let mut req = ServingRequest::default();
            for width in [MaxSeqs::Auto, MaxSeqs::Off] {
                req.max_seqs = width;
                let caps = serving_caps(shape.family, shape.variant);
                let base = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
                let mut loaded = EngineFacts {
                    dspark_ok: Some(true),
                    ..EngineFacts::default()
                };
                fill_quote_facts(&mut loaded, &req, caps, Some(shape), qwen_host(None));
                assert_eq!(
                    loaded.scratch_bytes.unwrap() - base.scratch_bytes.unwrap(),
                    shared
                );
                let bank = if width == MaxSeqs::Off { 0 } else { 26_738_688 };
                assert_eq!(
                    loaded.per_bank_bytes.unwrap() - base.per_bank_bytes.unwrap(),
                    bank
                );
            }
        }
    }

    #[test]
    fn v41_boot_quote_has_no_session() {
        let _env = lock_test_env();
        let _fit = EnvGuard::set(SESSION_FIT_ENV, "0");
        let shape = crate::shape_for_variant(Variant::DeepSeek41Flash);
        let caps = serving_caps(shape.family, shape.variant);
        let host = QuoteHost {
            available_bytes: 14 * GIB,
            ..qwen_host(None)
        };
        for prefix_reuse in [PrefixReuse::Auto, PrefixReuse::Exact, PrefixReuse::Off] {
            let req = ServingRequest {
                ctx: 1_048_576,
                prefix_reuse,
                mem_floor_gb: 4,
                ..ServingRequest::default()
            };
            let mut facts = fill_family(shape.family, shape.variant, shape, &req, host);
            assert_eq!(
                facts.per_bank_bytes,
                Some(0),
                "V4.1 has no V4 session banks"
            );
            assert_eq!(facts.scratch_bytes, Some(0));
            assert_eq!(facts.mtp_state_bytes, Some(0));
            assert_eq!(facts.checkpoint_pool_bytes, Some(0));
            let plan = resolve_plan(&req, Some(caps), &facts);
            assert!(plan.may_listen(), "{:?}", plan.issues);
            assert_eq!(plan.quote.unwrap().total, host.weights_bytes + 4 * GIB);
            facts.host_available_bytes = Some(host.available_bytes - 1);
            assert!(resolve_plan(&req, Some(caps), &facts)
                .issues
                .iter()
                .any(|issue| issue.code == "quote_overflow"));
        }
    }

    // Eager slabs map the F32 rows and refuse the packed primaries.
    #[test]
    fn intellect4_eager_slab_quote() {
        let _env = lock_test_env();
        let _raw = EnvGuard::unset("DS4_METAL_GRAPH_RAW_CAP");
        let _vmm = EnvGuard::unset("DS4_BATCH_VMM_COMP");
        let _poison = EnvGuard::unset("DS4_BATCH_SLAB_POISON");
        let cache = |shape| deepseek_cache_bytes(shape, 8192, 4096).0;
        let full = cache(crate::shape::SHAPE_FLASH);
        assert!(cache(crate::shape::SHAPE_INTELLECT4) < full);
        for key in ["DS4_BATCH_VMM_COMP", "DS4_BATCH_SLAB_POISON"] {
            let _eager = EnvGuard::set(key, if key.ends_with("COMP") { "0" } else { "1" });
            assert_eq!(cache(crate::shape::SHAPE_INTELLECT4), full, "{key}");
        }
    }

    #[test]
    fn deepseek_quote_native_graph() {
        let _env = lock_test_env();
        let _raw = EnvGuard::unset("DS4_METAL_GRAPH_RAW_CAP");
        for (shape, ctx, native, expected) in [
            (crate::shape::SHAPE_FLASH, 8192, 4096, 4_924_623_776),
            (crate::shape::SHAPE_PRO, 8192, 4096, 8_205_051_040),
            (crate::shape::SHAPE_FLASH, 262144, 4096, 9_765_756_832),
            (crate::shape::SHAPE_FLASH, 8192, 256, 636_818_336),
            (crate::shape::SHAPE_INTELLECT4, 8192, 4096, 4_486_906_888),
            (
                crate::shape::SHAPE_INTELLECT4,
                1_048_576,
                4096,
                5_521_812_488,
            ),
        ] {
            let req = ServingRequest {
                ctx,
                native_chunk: Some(native),
                mtp_mode: MtpMode::Off,
                ..ServingRequest::default()
            };
            let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
            assert_eq!(facts.scratch_bytes, Some(expected));
        }
    }

    #[test]
    fn deepseek_loaded_mtp_allocated() {
        let _env = lock_test_env();
        let _raw = EnvGuard::unset("DS4_METAL_GRAPH_RAW_CAP");
        for (shape, expected) in [
            (crate::shape::SHAPE_FLASH, 62_717_952),
            (crate::shape::SHAPE_PRO, 82_231_296),
        ] {
            let req = ServingRequest {
                ctx: 8192,
                native_chunk: Some(4096),
                mtp_mode: MtpMode::Off,
                mtp_path: Some("support.gguf".into()),
                ..ServingRequest::default()
            };
            let facts = fill_family(shape.family, shape.variant, shape, &req, qwen_host(None));
            assert_eq!(facts.mtp_state_bytes, Some(expected));
        }
    }

    #[test]
    fn glm_bank_native_allocations() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLM53_PREFILL_ROWS");
        let _expanded = EnvGuard::unset(GLM_DSA_DIAG_ENV);
        let mut caps = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        caps.banks = BankLane::Persistent;
        caps.reuse = ReuseKind::Partial;
        caps.reuse_support = Support::Present;

        // Golden bytes follow native ROW_BUFFERS, bank clone and MTP clone
        // allocations for the artifact's 34 KDA + 11 DSA trunk blocks.
        for (cap, shared) in [(1, 16_782_240), (128, 332_674_560), (256, 650_839_552)] {
            // The artifact's padded 7,603,500-byte slots resolve the default
            // 24 GiB budget to 3,389 entries; None is the resident arm.
            for slots in [None, Some(8), Some(1024), Some(3389)] {
                let rows = cap;
                let workspace = match rows {
                    1 => 16_782_240,
                    128 => 332_674_560,
                    256 => shared,
                    _ => unreachable!(),
                };
                for mtp in [MtpMode::Off, MtpMode::On] {
                    for vision in [false, true] {
                        let req = ServingRequest {
                            ctx: 1_048_576,
                            max_seqs: MaxSeqs::Fixed(2),
                            native_chunk: Some(cap),
                            prefix_reuse: PrefixReuse::Partial,
                            mtp_mode: mtp,
                            ssd_streaming: slots.is_some(),
                            ..ServingRequest::default()
                        };
                        let mut facts = EngineFacts {
                            ssd_cache_experts: slots,
                            ..EngineFacts::default()
                        };
                        let mut host = qwen_host(None);
                        host.vision = vision;
                        fill_quote_facts(&mut facts, &req, caps, Some(SHAPE_GLM53_FLASH), host);
                        let enabled = mtp == MtpMode::On;
                        assert_eq!(facts.native_chunk, Some(rows));
                        assert_eq!(
                            facts.per_bank_bytes,
                            Some(if enabled {
                                13_787_683_840
                            } else {
                                12_710_844_416
                            }),
                            "cap={cap}, slots={slots:?}, mtp={mtp:?}"
                        );
                        assert_eq!(facts.scratch_bytes, Some(workspace));
                        assert_eq!(
                            facts.mtp_state_bytes,
                            Some(if enabled { 780_300_288 } else { 0 })
                        );
                        assert_eq!(facts.checkpoint_pool_bytes, Some(1_254_858_752));
                        let serial =
                            12_706_030_592 + workspace + if enabled { 1_857_139_712 } else { 0 };
                        assert_eq!(
                            facts.media_reserve_bytes,
                            Some(if vision { 3_577_856_000 + serial } else { 0 })
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn glm_bank_lazy_admission() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLM53_PREFILL_ROWS");
        let _expanded = EnvGuard::unset(GLM_DSA_DIAG_ENV);
        let _fit = EnvGuard::set(FIT_HEADROOM_ENV, "0");
        let _session = EnvGuard::set(SESSION_HEADROOM_ENV, "0");
        let mut caps = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        caps.banks = BankLane::Persistent;
        caps.bank_support = Support::Present;
        caps.reuse = ReuseKind::Partial;
        caps.reuse_support = Support::Present;
        let req = ServingRequest {
            ctx: 1_048_576,
            max_seqs: MaxSeqs::Fixed(2),
            native_chunk: Some(128),
            prefix_reuse: PrefixReuse::Partial,
            mtp_mode: MtpMode::On,
            mem_floor_gb: 0,
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts {
            banks_fitted: Some(2),
            ..EngineFacts::default()
        };
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_GLM53_FLASH),
            qwen_host(None),
        );
        let total = 10 * GIB + 2 * 13_787_683_840 + 332_674_560 + 780_300_288 + 1_254_858_752;
        facts.host_available_bytes = Some(total - 1);
        assert!(resolve_plan(&req, Some(caps), &facts)
            .issues
            .iter()
            .any(|i| i.code == "banks_not_quoted"));
        facts.host_available_bytes = Some(total);
        assert_eq!(
            resolve_plan(&req, Some(caps), &facts).quote.unwrap().total,
            total
        );

        // Lazy capture must remain funded after already allocated banks are
        // credited back to the current MemAvailable observation.
        let resident = 2 * 13_787_683_840 + 332_674_560 + 780_300_288;
        assert_eq!(resident_runtime(&facts), resident);
        assert_eq!(
            total - 10 * GIB - resident,
            facts.checkpoint_pool_bytes.unwrap()
        );
    }

    #[test]
    fn glm_bank_scope_funding() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLM53_PREFILL_ROWS");
        let _expanded = EnvGuard::unset(GLM_DSA_DIAG_ENV);
        let _fit = EnvGuard::unset(FIT_HEADROOM_ENV);
        let _derived = EnvGuard::unset(FIT_DERIVED_ENV);
        let _burst = EnvGuard::unset(FIT_BURST_ENV);
        let _session_fit = EnvGuard::unset(SESSION_FIT_ENV);
        let _session = EnvGuard::unset(SESSION_HEADROOM_ENV);
        let mut caps = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        caps.banks = BankLane::Persistent;
        caps.reuse = ReuseKind::Partial;
        caps.reuse_support = Support::Present;
        let mut req = ServingRequest {
            ctx: 1_048_576,
            max_seqs: MaxSeqs::Fixed(2),
            prefix_reuse: PrefixReuse::Partial,
            mtp_mode: MtpMode::Off,
            mem_floor_gb: 12,
            native_chunk: Some(128),
            ..ServingRequest::default()
        };
        let mut host = qwen_host(None);
        host.vision = true;
        let mut facts = EngineFacts::default();
        fill_quote_facts(&mut facts, &req, caps, Some(SHAPE_GLM53_FLASH), host);
        assert_eq!(facts.fit_headroom_bytes, Some(14 * GIB));
        assert_eq!(facts.checkpoint_pool_bytes, Some(1_254_858_752));

        req.prefix_reuse = PrefixReuse::Off;
        fill_quote_facts(&mut facts, &req, caps, Some(SHAPE_GLM53_FLASH), host);
        assert_eq!(facts.checkpoint_pool_bytes, Some(0));
        req.prefix_reuse = PrefixReuse::Partial;
        facts.partial_reuse = Some(false);
        fill_quote_facts(&mut facts, &req, caps, Some(SHAPE_GLM53_FLASH), host);
        assert_eq!(facts.checkpoint_pool_bytes, Some(0));

        // A serial session already owns its language graph; only image
        // buffers are extra. No batch slab or second language lane exists.
        req.max_seqs = MaxSeqs::Off;
        req.mtp_mode = MtpMode::On;
        fill_quote_facts(&mut facts, &req, caps, Some(SHAPE_GLM53_FLASH), host);
        assert_eq!(facts.per_bank_bytes, Some(13_038_705_152));
        assert_eq!(facts.scratch_bytes, Some(0));
        assert_eq!(facts.mtp_state_bytes, Some(1_857_139_712));
        assert_eq!(facts.checkpoint_pool_bytes, Some(0));
        assert_eq!(facts.media_reserve_bytes, Some(3_577_856_000));
        assert_eq!(facts.fit_headroom_bytes, Some(GIB));
    }

    #[test]
    fn glm_window_budget_and_yield() {
        let _env = lock_test_env();
        let _window = EnvGuard::unset("DS4_GLM53_PREFILL_WINDOW");
        let shape = SHAPE_GLM53_FLASH;
        let caps = crate::caps_from_shape(shape);
        let mut req = ServingRequest {
            ctx: 32768,
            max_seqs: MaxSeqs::Fixed(1),
            native_chunk: Some(2048),
            ssd_streaming: true,
            ssd_streaming_cache_experts: Some(1024),
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts {
            ssd_cache_experts: Some(1024),
            ..EngineFacts::default()
        };
        let host = qwen_host(None);
        fill_quote_facts(&mut facts, &req, caps, Some(shape), host);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert_eq!(plan.effective.native_chunk, Some(2048));
        assert_eq!(plan.effective.prefill_window, Some(4096));
        assert_eq!(
            crate::ssd_quote::window_bytes(&req, shape, 2048, Some(1024)),
            512 * MIB
        );
        assert!(plan
            .env_overrides()
            .iter()
            .any(|(key, value)| key == "DS4_CONT_PREFILL_CHUNK" && value == "4096"));
        req.max_seqs = MaxSeqs::Fixed(2);
        fill_quote_facts(&mut facts, &req, caps, Some(shape), host);
        assert_eq!(
            resolve_plan(&req, Some(caps), &facts)
                .effective
                .prefill_window,
            None
        );
        req.max_seqs = MaxSeqs::Fixed(1);
        assert_eq!(
            crate::ssd_quote::prefill_window(&req, Some(8), 2048, shape.n_expert),
            None
        );
        let _disabled = EnvGuard::set("DS4_GLM53_PREFILL_WINDOW", "0");
        assert_eq!(
            crate::ssd_quote::prefill_window(&req, Some(1024), 2048, shape.n_expert),
            None
        );
    }

    #[test]
    fn glm_fit_keeps_retry_window() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLM53_PREFILL_ROWS");
        let _window = EnvGuard::unset("DS4_GLM53_PREFILL_WINDOW");
        let shape = SHAPE_GLM53_FLASH;
        let req = ServingRequest {
            ctx: 8192,
            max_seqs: MaxSeqs::Fixed(2),
            mtp_mode: MtpMode::Off,
            ssd_streaming: true,
            ssd_streaming_cache_experts: Some(2 * shape.n_expert),
            native_chunk: Some(2048),
            ..ServingRequest::default()
        };
        let caps = crate::caps_from_shape(shape);
        let mut facts = EngineFacts {
            ssd_cache_experts: req.ssd_streaming_cache_experts,
            ..EngineFacts::default()
        };
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(shape),
            QuoteHost {
                weights_bytes: 0,
                mtp_bytes: 0,
                available_bytes: 90 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(!plan.has_errors(), "{}", plan.report());
        assert_eq!(plan.effective.prefill_window, None);
        crate::apply_glm_fit(&req, shape, &plan);

        // Pass the actual Rust allocation policy into the native retry fixture.
        if let Some(path) = std::env::var_os("DS4_GLM_FIT_POLICY_RECEIPT") {
            std::fs::write(path, std::env::var("DS4_GLM53_PREFILL_WINDOW").unwrap()).unwrap();
        }
        assert_eq!(std::env::var("DS4_GLM53_PREFILL_WINDOW").unwrap(), "4096");

        std::env::set_var("DS4_GLM53_PREFILL_WINDOW", "0");
        crate::apply_glm_fit(&req, shape, &plan);
        assert_eq!(std::env::var("DS4_GLM53_PREFILL_WINDOW").unwrap(), "0");
    }

    #[test]
    fn glm_window_plan_reenables() {
        let _env = lock_test_env();
        let _vars: Vec<_> = [
            "DS4_MEM_FLOOR_GB",
            "DS4_SERVER_COALESCE_MAX",
            "DS4_SERVER_FORK",
            "DS4_SERVER_FORK_PARTIAL",
            "DS4_GLM53_PREFILL_WINDOW",
            "DS4_GLM53_PREFILL_ROWS",
            "DS4_GLM53_MTP",
            "DS4_MTP_SPEC_DISABLE",
            "DS4_SERVER_CONTINUOUS",
            "DS4_CONT_PREFILL_CHUNK",
            "DS4_CONT_PREFILL_CHUNK_LIVE",
        ]
        .into_iter()
        .map(EnvGuard::unset)
        .collect();
        let shape = SHAPE_GLM53_FLASH;
        let caps = crate::caps_from_shape(shape);
        let mut req = ServingRequest {
            ctx: 32768,
            max_seqs: MaxSeqs::Fixed(2),
            native_chunk: Some(2048),
            mtp_mode: MtpMode::Off,
            ssd_streaming: true,
            ssd_streaming_cache_experts: Some(1024),
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts {
            ssd_cache_experts: Some(1024),
            ..EngineFacts::default()
        };
        fill_quote_facts(&mut facts, &req, caps, Some(shape), qwen_host(None));
        let banked = resolve_plan(&req, Some(caps), &facts);
        assert!(!banked.has_errors(), "{}", banked.report());
        assert_eq!(banked.effective.prefill_window, None);
        banked.apply_env();
        assert_eq!(std::env::var("DS4_GLM53_PREFILL_WINDOW").unwrap(), "0");

        // A serial allocation must refit against user intent, not the bank
        // plan's native override, and price its two HC buffers before use.
        req.max_seqs = MaxSeqs::Off;
        let serial = std::thread::spawn(move || {
            fill_quote_facts(&mut facts, &req, caps, Some(shape), qwen_host(None));
            assert_eq!(
                crate::ssd_quote::window_bytes(&req, shape, 2048, Some(1024)),
                512 * MIB
            );
            resolve_plan(&req, Some(caps), &facts)
        })
        .join()
        .unwrap();
        assert!(!serial.has_errors(), "{}", serial.report());
        assert_eq!(serial.effective.prefill_window, Some(4096));
        serial.apply_env();
        assert_eq!(std::env::var("DS4_GLM53_PREFILL_WINDOW").unwrap(), "4096");
    }

    #[test]
    fn glm_window_keeps_user_off() {
        let _env = lock_test_env();
        let _window = EnvGuard::set("DS4_GLM53_PREFILL_WINDOW", "0");
        let req = ServingRequest {
            ctx: 32768,
            max_seqs: MaxSeqs::Off,
            ssd_streaming: true,
            ssd_streaming_cache_experts: Some(1024),
            ..ServingRequest::default()
        };
        let shape = SHAPE_GLM53_FLASH;
        crate::ssd_quote::apply_window(None);
        assert_eq!(
            crate::ssd_quote::prefill_window(&req, Some(1024), 2048, shape.n_expert),
            None
        );
        assert_eq!(
            crate::ssd_quote::window_bytes(&req, shape, 2048, Some(1024)),
            0
        );

        // An external diagnostic change replaces the remembered input.
        std::env::set_var("DS4_GLM53_PREFILL_WINDOW", "4096");
        crate::ssd_quote::apply_window(Some(4096));
        assert_eq!(
            crate::ssd_quote::prefill_window(&req, Some(1024), 2048, shape.n_expert),
            Some(4096)
        );
    }

    #[test]
    fn unopened_bank_has_no_credit() {
        let facts = EngineFacts {
            per_bank_bytes: Some(7 * GIB),
            scratch_bytes: Some(GIB),
            ..EngineFacts::default()
        };
        assert_eq!(resident_runtime(&facts), 0);
    }

    #[test]
    fn glm_rows_fit_before_banks() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLM53_PREFILL_ROWS");
        let _expanded = EnvGuard::unset(GLM_DSA_DIAG_ENV);
        let mut caps = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        caps.banks = BankLane::Persistent;
        caps.reuse = ReuseKind::Partial;
        caps.reuse_support = Support::Present;
        let mut req = ServingRequest {
            ctx: 32768,
            max_seqs: MaxSeqs::Fixed(2),
            native_chunk: Some(1024),
            prefix_reuse: PrefixReuse::Partial,
            mtp_mode: MtpMode::On,
            mem_floor_gb: 12,
            ..ServingRequest::default()
        };
        let mut host = qwen_host(None);
        host.available_bytes = 128 * GIB;
        host.vision = true;
        let mut facts = EngineFacts::default();
        fill_quote_facts(&mut facts, &req, caps, Some(SHAPE_GLM53_FLASH), host);
        host.available_bytes = resolve_plan(&req, Some(caps), &facts).quote.unwrap().total;
        req.native_chunk = Some(2048);
        fill_quote_facts(&mut facts, &req, caps, Some(SHAPE_GLM53_FLASH), host);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert_eq!(facts.native_chunk, Some(1024));
        assert_eq!(plan.requested.ctx, 32768);
        assert_eq!(plan.effective.max_seqs, 2);
        assert!(plan.quote.unwrap().total <= host.available_bytes);
    }

    #[test]
    fn glm_quote_matches_native() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLM53_PREFILL_ROWS");
        let _expanded = EnvGuard::unset("DS4_GLM53_DSA_EXPANDED");
        let caps = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        let mut req = ServingRequest::default();
        req.ctx = 2048;
        req.mem_floor_gb = 0;
        req.max_seqs = MaxSeqs::Off;
        req.native_chunk = Some(128); // Retain the original native byte oracle.
        let mut facts = fill_family(
            ModelFamily::Glm53,
            Variant::Glm53Flash,
            SHAPE_GLM53_FLASH,
            &req,
            qwen_host(None),
        );
        assert_eq!(
            facts.per_bank_bytes.unwrap() + facts.scratch_bytes.unwrap(),
            379_902_464
        );
        assert_eq!(facts.native_chunk, Some(128));
        facts.host_available_bytes = Some(facts_cost(&facts, &req, 1) - 1);
        assert!(resolve_plan(&req, Some(caps), &facts).has_errors());

        req.ctx = 1_048_576;
        let facts = fill_family(
            ModelFamily::Glm53,
            Variant::Glm53Flash,
            SHAPE_GLM53_FLASH,
            &req,
            qwen_host(None),
        );
        assert_eq!(facts.per_bank_bytes, Some(13_038_705_152));
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(!plan.has_errors());
        assert_eq!(plan.qualified.ctx, Some(2048));
        assert!(plan.issues.iter().any(|i| i.code == "ctx_unqualified"));
    }

    #[test]
    fn glm_quote_row_modes() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLM53_PREFILL_ROWS");
        let _expanded = EnvGuard::unset(GLM_DSA_DIAG_ENV);
        let caps = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        let mut req = ServingRequest {
            ctx: 2048,
            max_seqs: MaxSeqs::Off,
            ssd_streaming: true,
            native_chunk: Some(128),
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts {
            ssd_cache_experts: Some(8),
            ..EngineFacts::default()
        };
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_GLM53_FLASH),
            qwen_host(None),
        );
        assert_eq!(facts.native_chunk, Some(128));
        assert_eq!(facts.per_bank_bytes, Some(379_902_464));
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(plan
            .env_overrides()
            .iter()
            .any(|(key, value)| key == "DS4_GLM53_PREFILL_ROWS" && value == "128"));

        req.ssd_streaming = false;
        req.native_chunk = Some(256);
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_GLM53_FLASH),
            qwen_host(None),
        );
        assert_eq!(facts.per_bank_bytes, Some(564_111_872));
        req.native_chunk = Some(128);
        let _expanded = EnvGuard::set(GLM_DSA_DIAG_ENV, "1");
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_GLM53_FLASH),
            qwen_host(None),
        );
        assert_eq!(facts.per_bank_bytes, Some(1_831_787_008));
        req.ctx = 2049;
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_GLM53_FLASH),
            qwen_host(None),
        );
        assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
    }

    #[test]
    fn glm_mtp_quote_reserves_state() {
        let _env = lock_test_env();
        let _rows = EnvGuard::unset("DS4_GLM53_PREFILL_ROWS");
        let _expanded = EnvGuard::unset(GLM_DSA_DIAG_ENV);
        let caps = serving_caps(ModelFamily::Glm53, Variant::Glm53Flash);
        let mut req = ServingRequest {
            ctx: 2048,
            max_seqs: MaxSeqs::Off,
            mtp_mode: MtpMode::On,
            mem_floor_gb: 0,
            native_chunk: Some(128),
            ..ServingRequest::default()
        };
        let mut facts = fill_family(
            ModelFamily::Glm53,
            Variant::Glm53Flash,
            SHAPE_GLM53_FLASH,
            &req,
            qwen_host(None),
        );
        assert_eq!(facts.mtp_state_bytes, Some(785_495_040));
        assert_eq!(
            resolve_plan(&req, Some(caps), &facts).quote.unwrap().total,
            11 * GIB + 1_165_397_504
        );
        facts.host_available_bytes = Some(facts_cost(&facts, &req, 1) - 1);
        assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
        for mode in [MtpMode::Off, MtpMode::Auto] {
            req.mtp_mode = mode;
            fill_quote_facts(
                &mut facts,
                &req,
                caps,
                Some(SHAPE_GLM53_FLASH),
                qwen_host(None),
            );
            assert_eq!(facts.mtp_state_bytes, Some(0));
        }
    }

    #[test]
    fn serial_fit_keeps_headroom() {
        let _env = lock_test_env();
        let _fit = EnvGuard::unset("DS4_SESSION_GRAPH_FIT");
        let _margin = EnvGuard::unset("DS4_SESSION_GRAPH_HEADROOM_MB");
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let mut req = ServingRequest::default();
        req.max_seqs = MaxSeqs::Off;
        req.mem_floor_gb = 0;
        for (key, value, expected) in [
            ("DS4_SESSION_GRAPH_FIT", "1", GIB),
            ("DS4_SESSION_GRAPH_HEADROOM_MB", "2048", 2 * GIB),
            ("DS4_SESSION_GRAPH_FIT", "0", 0),
        ] {
            let _setting = EnvGuard::set(key, value);
            let mut facts = fill_qwen(&req, qwen_host(None));
            assert_eq!(
                resolve_plan(&req, Some(caps), &facts).quote.unwrap().floor,
                expected
            );
            facts.host_available_bytes = Some(facts_cost(&facts, &req, 1) - 1);
            assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
        }
        req.backend = Backend::Cpu;
        let facts = fill_qwen(&req, qwen_host(None));
        assert_eq!(
            resolve_plan(&req, Some(caps), &facts).quote.unwrap().floor,
            0
        );
    }

    #[test]
    fn static_fit_keeps_headroom() {
        let _env = lock_test_env();
        let _headroom = EnvGuard::unset(FIT_HEADROOM_ENV);
        let _derived = EnvGuard::unset(FIT_DERIVED_ENV);
        let _burst = EnvGuard::unset(FIT_BURST_ENV);
        let caps = serving_caps(ModelFamily::Motif3, Variant::Motif3);
        let mut req = ServingRequest::default();
        req.mem_floor_gb = 4;
        for lane in [LaneMode::Auto, LaneMode::Serial] {
            req.lane = lane;
            let mut facts = EngineFacts {
                cont_lane: Some(false),
                ..EngineFacts::default()
            };
            fill_quote_facts(&mut facts, &req, caps, Some(SHAPE_MOTIF3), qwen_host(None));
            let plan = resolve_plan(&req, Some(caps), &facts);
            assert_eq!(plan.quote.unwrap().floor, 6 * GIB);
            facts.host_available_bytes = Some(facts_cost(&facts, &req, 2) - 1);
            assert_eq!(resolve_plan(&req, Some(caps), &facts).effective.max_seqs, 1);
        }
        req.max_seqs = MaxSeqs::Off;
        let facts = fill_family(
            ModelFamily::Motif3,
            Variant::Motif3,
            SHAPE_MOTIF3,
            &req,
            qwen_host(None),
        );
        assert_eq!(
            resolve_plan(&req, Some(caps), &facts).quote.unwrap().floor,
            4 * GIB
        );
    }

    #[test]
    fn dots3_quote_matches_native() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(DOTS3_PREFILL_CHUNK_ENV, "4096");
        let caps = serving_caps(ModelFamily::Dots3Note, Variant::Dots3NotePrev);
        for (ctx, expected) in [(8192, 6_112_078_720u64), (262144, 11_735_591_808)] {
            let mut req = ServingRequest::default();
            req.ctx = ctx;
            req.mem_floor_gb = 0;
            let mut facts = fill_family(
                ModelFamily::Dots3Note,
                Variant::Dots3NotePrev,
                SHAPE_DOTS3_NOTE_PREV,
                &req,
                qwen_host(None),
            );
            let runtime = facts.per_bank_bytes.unwrap() + facts.scratch_bytes.unwrap();
            assert_eq!(runtime, expected, "ctx={ctx}");
            facts.host_available_bytes = Some(facts_cost(&facts, &req, 1) - 1);
            assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
        }
    }

    #[test]
    fn dots3_mtp_quote_matches_native() {
        let _env = lock_test_env();
        for (ctx, native, expected) in [
            (4096, 128, 26_068_040),
            (1024, 32, 24_101_960),
            (262144, 4096, 107_332_680),
        ] {
            for mode in [MtpMode::Off, MtpMode::Auto, MtpMode::On] {
                let req = ServingRequest {
                    ctx,
                    native_chunk: Some(native),
                    mtp_mode: mode,
                    ..ServingRequest::default()
                };
                let facts = fill_family(
                    ModelFamily::Dots3Note,
                    Variant::Dots3NotePrev,
                    SHAPE_DOTS3_NOTE_PREV,
                    &req,
                    qwen_host(Some(native)),
                );
                assert_eq!(
                    facts.mtp_state_bytes,
                    Some(if mode == MtpMode::On { expected } else { 0 }),
                    "ctx={ctx}, mode={mode:?}"
                );
            }
        }
    }

    #[test]
    fn dots3_bank_quote_has_local_pool() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(DOTS3_PREFILL_CHUNK_ENV, "64");
        for (reuse, expected) in [
            (PrefixReuse::Partial, 1_178_800_128),
            (PrefixReuse::Auto, 1_178_800_128),
            (PrefixReuse::Exact, 0),
        ] {
            let req = ServingRequest {
                ctx: 2048,
                max_seqs: MaxSeqs::Fixed(2),
                prefix_reuse: reuse,
                mtp_mode: MtpMode::Off,
                ..ServingRequest::default()
            };
            let facts = fill_family(
                ModelFamily::Dots3Note,
                Variant::Dots3NotePrev,
                SHAPE_DOTS3_NOTE_PREV,
                &req,
                qwen_host(Some(64)),
            );
            assert_eq!(facts.checkpoint_pool_bytes, Some(expected));
            assert_eq!(
                facts.per_bank_bytes,
                Some(
                    dots3_graph_bytes(SHAPE_DOTS3_NOTE_PREV, 2048, 64)
                        + u64::from(SHAPE_DOTS3_NOTE_PREV.n_vocab) * SIZEOF_F32
                )
            );
        }
    }

    #[test]
    fn inkling_loaded_off_quote() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(INKLING_PREFILL_CHUNK_ENV, "1024");
        let caps = serving_caps(ModelFamily::Inkling, Variant::InklingSmall);
        let mut req = ServingRequest::default();
        req.ctx = 1024;
        req.mtp_mode = MtpMode::Off;
        for (path, expected) in [
            (None, 766_264_576u64),
            (Some("inkling-mtp.gguf".into()), 1_523_575_296),
        ] {
            req.mtp_path = path;
            let mut facts = fill_family(
                ModelFamily::Inkling,
                Variant::InklingSmall,
                SHAPE_INKLING_SMALL,
                &req,
                qwen_host(None),
            );
            assert_eq!(
                facts.per_bank_bytes.unwrap()
                    + facts.scratch_bytes.unwrap()
                    + facts.mtp_state_bytes.unwrap(),
                expected
            );
            facts.host_available_bytes = Some(facts_cost(&facts, &req, 1) - 1);
            assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
        }
        req.mtp_path = None;
        let mut loaded = EngineFacts {
            mtp_loaded: true,
            ..EngineFacts::default()
        };
        fill_quote_facts(
            &mut loaded,
            &req,
            caps,
            Some(SHAPE_INKLING_SMALL),
            qwen_host(None),
        );
        assert_eq!(loaded.per_bank_bytes, Some(1_523_575_296));
        req.ctx = 16;
        req.native_chunk = Some(1);
        fill_quote_facts(
            &mut loaded,
            &req,
            caps,
            Some(SHAPE_INKLING_SMALL),
            qwen_host(None),
        );
        assert_eq!(loaded.native_chunk, Some(9));
        assert_eq!(loaded.per_bank_bytes, Some(133_007_264));
    }

    #[test]
    fn step_media_retained_buffers() {
        let _env = lock_test_env();
        let mut req = ServingRequest::default();
        for (ctx, expected) in [
            (1024, 650_810_752),
            (8192, 1_037_997_440),
            (16384, 1_037_997_440),
        ] {
            req.ctx = ctx;
            let no_media = fill_family(
                ModelFamily::Step37,
                Variant::Step37Flash,
                SHAPE_STEP37_FLASH,
                &req,
                qwen_host(None),
            );
            assert_eq!(no_media.media_reserve_bytes, Some(0));
            let mut host = qwen_host(None);
            host.vision = true;
            let facts = fill_family(
                ModelFamily::Step37,
                Variant::Step37Flash,
                SHAPE_STEP37_FLASH,
                &req,
                host,
            );
            assert_eq!(facts.media_reserve_bytes, Some(expected));
        }
    }

    #[test]
    fn step_quote_matches_native() {
        let _env = lock_test_env();
        let caps = serving_caps(ModelFamily::Step37, Variant::Step37Flash);
        for (ctx, cap, expected) in [
            (8192, 4096, 3_464_772_992u64),
            (262144, 2048, 14_451_080_576),
        ] {
            let _chunk = EnvGuard::set(STEP_PREFILL_CHUNK_ENV, &cap.to_string());
            let mut req = ServingRequest::default();
            req.ctx = ctx;
            req.max_seqs = MaxSeqs::Fixed(2);
            let mut facts = fill_family(
                ModelFamily::Step37,
                Variant::Step37Flash,
                SHAPE_STEP37_FLASH,
                &req,
                qwen_host(None),
            );
            assert_eq!(facts.per_bank_bytes, Some(expected), "ctx={ctx} cap={cap}");
            facts.host_available_bytes = Some(facts_cost(&facts, &req, 2) - 1);
            assert!(resolve_plan(&req, Some(caps), &facts).has_errors());
        }
    }

    #[test]
    fn step_loaded_off_keeps_memory() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(STEP_PREFILL_CHUNK_ENV, "4096");
        let caps = serving_caps(ModelFamily::Step37, Variant::Step37Flash);
        let mut req = ServingRequest::default();
        req.max_seqs = MaxSeqs::Fixed(2);
        req.ctx = 8192;
        req.mtp_path = Some("step-mtp.gguf".into());
        let on = fill_family(
            ModelFamily::Step37,
            Variant::Step37Flash,
            SHAPE_STEP37_FLASH,
            &req,
            qwen_host(None),
        );
        assert_eq!(on.per_bank_bytes, Some(6_161_571_072));
        assert_eq!(
            on.checkpoint_pool_bytes,
            Some(32 * (33 * 512 * 4096 + 3 * (512 * 4096 + 4096 * 4)))
        );
        for mode in [MtpMode::Off, MtpMode::Auto] {
            req.mtp_mode = mode;
            req.mtp_draft = Some(0);
            let off = fill_family(
                ModelFamily::Step37,
                Variant::Step37Flash,
                SHAPE_STEP37_FLASH,
                &req,
                qwen_host(None),
            );
            assert_eq!(off.per_bank_bytes, on.per_bank_bytes);
            assert_eq!(off.checkpoint_pool_bytes, on.checkpoint_pool_bytes);
            assert_eq!(
                resolve_plan(&req, Some(caps), &off).effective.mtp_mode,
                MtpMode::Off
            );
        }
        req.mtp_path = None;
        let mut loaded = EngineFacts {
            mtp_loaded: true,
            ..EngineFacts::default()
        };
        fill_quote_facts(
            &mut loaded,
            &req,
            caps,
            Some(SHAPE_STEP37_FLASH),
            qwen_host(None),
        );
        assert_eq!(loaded.per_bank_bytes, on.per_bank_bytes);
        assert_eq!(loaded.checkpoint_pool_bytes, on.checkpoint_pool_bytes);
        req.ctx = 8;
        req.native_chunk = Some(1);
        fill_quote_facts(
            &mut loaded,
            &req,
            caps,
            Some(SHAPE_STEP37_FLASH),
            qwen_host(None),
        );
        assert_eq!(loaded.native_chunk, Some(4));
        assert_eq!(loaded.per_bank_bytes, Some(8_177_472));
    }

    #[test]
    fn step_auto_mtp_without_path_skips_spec() {
        let _env = lock_test_env();
        let mut auto = ServingRequest::default();
        auto.mem_floor_gb = 0;
        let mut off = auto.clone();
        off.mtp_mode = MtpMode::Off;
        let host = QuoteHost {
            weights_bytes: 10 * GIB,
            mtp_bytes: 0,
            available_bytes: 100 * GIB,
            native_chunk: None,
            vision: false,
        };
        let auto_facts = fill_family(
            ModelFamily::Step37,
            Variant::Step37Flash,
            SHAPE_STEP37_FLASH,
            &auto,
            host,
        );
        let off_facts = fill_family(
            ModelFamily::Step37,
            Variant::Step37Flash,
            SHAPE_STEP37_FLASH,
            &off,
            host,
        );
        assert_eq!(auto_facts.per_bank_bytes, off_facts.per_bank_bytes);
    }

    #[test]
    fn exaone_checkpoint_uses_lllg() {
        let _env = lock_test_env();
        let _partial = EnvGuard::unset("DS4_SERVER_FORK_PARTIAL");
        for (reuse, ctx, expected) in [
            (PrefixReuse::Partial, 512, 603_979_776),
            (PrefixReuse::Partial, 64, 301_989_888),
            (PrefixReuse::Auto, 512, 603_979_776),
            (PrefixReuse::Exact, 512, 0),
            (PrefixReuse::Off, 512, 0),
        ] {
            let req = ServingRequest {
                prefix_reuse: reuse,
                ctx,
                ..ServingRequest::default()
            };
            let facts = fill_family(
                ModelFamily::ExaoneMoe,
                Variant::Kexaone236B,
                SHAPE_KEXAONE_236B,
                &req,
                QuoteHost {
                    weights_bytes: GIB,
                    mtp_bytes: 0,
                    available_bytes: 100 * GIB,
                    native_chunk: Some(32),
                    vision: false,
                },
            );
            assert_eq!(facts.checkpoint_pool_bytes, Some(expected));
        }
    }

    #[test]
    fn exaone_native_defaults_to_runtime_512() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_EXAONE_PREFILL_CHUNK");
        let facts = fill_family(
            ModelFamily::ExaoneMoe,
            Variant::Kexaone236B,
            SHAPE_KEXAONE_236B,
            &ServingRequest::default(),
            QuoteHost {
                weights_bytes: GIB,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.native_chunk, Some(512));
    }

    #[test]
    fn exaone_kv_matches_native_layer_caps() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_EXAONE_PREFILL_CHUNK");
        let mut req = ServingRequest::default();
        req.ctx = 8192;
        req.native_chunk = Some(512);
        req.mem_floor_gb = 0;
        let facts = fill_family(
            ModelFamily::ExaoneMoe,
            Variant::Kexaone236B,
            SHAPE_KEXAONE_236B,
            &req,
            QuoteHost {
                weights_bytes: GIB,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: Some(512),
                vision: false,
            },
        );
        let ctx = 8192u32;
        let native = 512u32;
        let n_swa = SHAPE_KEXAONE_236B.n_swa;
        let period = SHAPE_KEXAONE_236B.n_swa_period;
        let n_exec = SHAPE_KEXAONE_236B
            .n_layer
            .saturating_sub(SHAPE_KEXAONE_236B.n_nextn_predict);
        let mut tokens = 0u64;
        for il in 0..n_exec {
            let cap = if period != 0 && (il % period) == period - 1 {
                ctx
            } else {
                n_swa.saturating_add(native).min(ctx)
            };
            tokens = tokens.saturating_add(u64::from(cap));
        }
        let row = 2
            * u64::from(SHAPE_KEXAONE_236B.n_head_kv)
            * u64::from(SHAPE_KEXAONE_236B.n_head_dim)
            * SIZEOF_U16;
        let want = tokens.saturating_mul(row);
        let full = u64::from(n_exec)
            .saturating_mul(u64::from(ctx))
            .saturating_mul(row);
        assert!(want < full, "sliding rings must shrink past 12 full layers");
        assert_eq!(
            bank_kv_bytes(SHAPE_KEXAONE_236B, u64::from(ctx), native),
            want
        );
        // The bank also owns its decode workspace and two logits rows.
        assert_eq!(facts.per_bank_bytes, Some(want + 2_064_960));
        assert_eq!(facts.native_chunk, Some(512));
    }

    #[test]
    fn k2_native_defaults_to_runtime_1024() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_EXAONE_PREFILL_CHUNK");
        let facts = fill_family(
            ModelFamily::ExaoneMoe,
            Variant::K2Horizon375B,
            SHAPE_K2_HORIZON_375B,
            &ServingRequest::default(),
            QuoteHost {
                weights_bytes: GIB,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: None,
                vision: false,
            },
        );
        assert_eq!(facts.native_chunk, Some(1024));
    }

    #[test]
    fn motif_native_is_published_to_c_env() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_MOTIF3_PREFILL_CHUNK");
        let mut req = ServingRequest::default();
        req.native_chunk = Some(256);
        let facts = fill_family(
            ModelFamily::Motif3,
            Variant::Motif3,
            SHAPE_MOTIF3,
            &req,
            QuoteHost {
                weights_bytes: GIB,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: Some(256),
                vision: false,
            },
        );
        assert_eq!(facts.native_chunk, Some(256));
        let caps = serving_caps(ModelFamily::Motif3, Variant::Motif3);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(
            plan.env_overrides()
                .iter()
                .any(|(k, v)| k == "DS4_MOTIF3_PREFILL_CHUNK" && v == "256"),
            "{:?}",
            plan.env_overrides()
        );
    }

    #[test]
    fn solar_native_is_published_to_c_env() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset("DS4_METAL_PREFILL_CHUNK");
        let mut req = ServingRequest::default();
        req.native_chunk = Some(256);
        let facts = fill_family(
            ModelFamily::SolarOpen2,
            Variant::SolarOpen2_250B,
            SHAPE_SOLAR_OPEN2_250B,
            &req,
            QuoteHost {
                weights_bytes: GIB,
                mtp_bytes: 0,
                available_bytes: 100 * GIB,
                native_chunk: Some(256),
                vision: false,
            },
        );
        assert_eq!(facts.native_chunk, Some(256));
        let caps = serving_caps(ModelFamily::SolarOpen2, Variant::SolarOpen2_250B);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(
            plan.env_overrides()
                .iter()
                .any(|(k, v)| k == "DS4_METAL_PREFILL_CHUNK" && v == "256"),
            "{:?}",
            plan.env_overrides()
        );
    }

    #[test]
    fn qwen_native_is_published_to_c_env() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(QWEN_PREFILL_CHUNK_ENV, "8192");
        let mut req = ServingRequest::default();
        req.native_chunk = Some(256);
        let facts = fill_qwen(&req, qwen_host(Some(256)));
        assert_eq!(facts.native_chunk, Some(256));
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(
            plan.env_overrides()
                .iter()
                .any(|(k, v)| k == "DS4_QWEN_PREFILL_CHUNK" && v == "256"),
            "{:?}",
            plan.env_overrides()
        );
    }

    #[test]
    fn qwen_env_allows_wider_yield() {
        let _env = lock_test_env();
        let _chunk = EnvGuard::set(QWEN_PREFILL_CHUNK_ENV, "1024");
        let mut req = ServingRequest::default();
        req.sched_chunk = Some(512);
        let facts = fill_qwen(&req, qwen_host(None));
        assert_eq!(facts.native_chunk, Some(1024));
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(
            !plan.issues.iter().any(|i| i.code == "chunk_past_native"),
            "{:?}",
            plan.issues
        );
        assert!(plan.may_listen(), "{:?}", plan.issues);
    }

    fn attach_ipc(
        model: &Path,
        mtp: Option<&Path>,
        vision: Option<&Path>,
        dspark: Option<&Path>,
        resident: bool,
    ) -> EngineFacts {
        let mut facts = EngineFacts::default();
        let req = ServingRequest::default();
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        attach_host_quote(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            Some(model),
            mtp,
            vision,
            dspark,
            2,
            None,
            vision.is_some(),
            resident,
        );
        facts
    }

    #[test]
    fn ipc_drafter_span_is_shared() {
        let _env = lock_test_env();
        let dir = std::env::temp_dir().join(format!("ds4-quote-drafter-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("model.gguf");
        let drafter = dir.join("drafter.gguf");
        let manifest = dir.join("weights.manifest");
        std::fs::write(&model, [0u8; 100]).unwrap();
        std::fs::write(&drafter, [0u8; 11]).unwrap();
        let _man = EnvGuard::set(WEIGHT_IPC_MANIFEST_ENV, manifest.to_str().unwrap());
        let _scope = EnvGuard::set(WEIGHT_IPC_SCOPE_ENV, "both");
        let _disable = EnvGuard::unset("DS4_CUDA_WEIGHT_IPC_NO_DRAFTER");
        for header in ["DS4_WEIGHT_SERVER_IPC_V1", "DS4_WEIGHT_SERVER_VMM_V1"] {
            let record = if header.contains("VMM") {
                "broker /tmp/weights.sock\nalloc 0 drafter 11 0 11 65536".to_owned()
            } else {
                format!("range drafter 11 0 11 {}", "00".repeat(64))
            };
            std::fs::write(&manifest, format!("{header}\n{record}\n")).unwrap();
            let facts = attach_ipc(&model, None, None, Some(&drafter), false);
            assert_eq!(
                facts.shared_weights_bytes,
                Some(gguf_span_bytes(&model, 2) + 11)
            );
            assert_eq!(facts.host_available_bytes, None, "import not yet confirmed");
        }
        for (shared, resident, expected) in [
            (Some(true), true, 0),
            (Some(false), true, 11),
            (None, true, 11),
        ] {
            let mut facts = EngineFacts {
                drafter_shared: shared,
                ..EngineFacts::default()
            };
            let req = ServingRequest::default();
            let caps = serving_caps(ModelFamily::DeepSeek4, Variant::Flash);
            attach_host_quote(
                &mut facts,
                &req,
                caps,
                Some(crate::shape::SHAPE_FLASH),
                Some(&model),
                None,
                None,
                Some(&drafter),
                1,
                None,
                false,
                resident,
            );
            assert_eq!(facts.shared_weights_bytes, Some(expected));
        }
        {
            let _disable = EnvGuard::set("DS4_CUDA_WEIGHT_IPC_NO_DRAFTER", "");
            assert!(!ipc_drafter_planned(11));
        }
        assert!(!ipc_drafter_planned(12), "mismatched artifact size");
        std::fs::write(
            &manifest,
            "DS4_WEIGHT_SERVER_VMM_V1\nalloc 0 base 11 0 11 65536\n",
        )
        .unwrap();
        assert!(!ipc_drafter_planned(11), "no drafter ranges");
        std::fs::write(&manifest, "invalid\nalloc 0 drafter 11 0 11 65536\n").unwrap();
        assert!(!ipc_drafter_planned(11), "invalid manifest header");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ipc_check_requires_import() {
        let _env = lock_test_env();
        let _man = EnvGuard::set(WEIGHT_IPC_MANIFEST_ENV, "/missing/owner.manifest");
        let _scope = EnvGuard::set(WEIGHT_IPC_SCOPE_ENV, "both");
        let req = ServingRequest {
            check_config: true,
            ..ServingRequest::default()
        };
        let caps = serving_caps(ModelFamily::Qwen4Exp, Variant::Qwen38FlashNext);
        let mut facts = EngineFacts::default();
        attach_host_quote(
            &mut facts,
            &req,
            caps,
            Some(SHAPE_QWEN38_FLASH_NEXT),
            None,
            None,
            None,
            None,
            1,
            None,
            false,
            false,
        );
        let p = resolve_plan(&req, Some(caps), &facts);
        assert!(
            !p.may_listen(),
            "unconfirmed import must not pass check-config"
        );
    }

    #[test]
    fn mac_memory_reads_vm_pages() {
        for page_size in [4096, 16384] {
            let text = format!("Mach Virtual Memory Statistics: (page size of {page_size} bytes)\nPages free: 10.\nPages inactive: 20.\nPages speculative: 3.\nPages purgeable: 8.\nPages wired down: 1000.\n");
            assert_eq!(parse_vm_stat(&text), Some(33 * page_size));
        }
        assert_eq!(parse_vm_stat(""), None);
        assert_eq!(
            parse_vm_stat("Mach Virtual Memory Statistics: (page size of 0 bytes)"),
            None
        );
    }

    #[test]
    fn ipc_manifest_skips_imported_spans() {
        let _env = lock_test_env();
        let dir = std::env::temp_dir().join(format!("ds4-quote-ipc-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let a = dir.join("model-00001-of-00002.gguf");
        let b = dir.join("model-00002-of-00002.gguf");
        let mtp = dir.join("mtp.gguf");
        let vision = dir.join("vision.gguf");
        let dspark = dir.join("dspark.gguf");
        std::fs::File::create(&a)
            .unwrap()
            .write_all(&[0u8; 100])
            .unwrap();
        std::fs::File::create(&b)
            .unwrap()
            .write_all(&[0u8; 40])
            .unwrap();
        std::fs::File::create(&mtp)
            .unwrap()
            .write_all(&[0u8; 25])
            .unwrap();
        std::fs::File::create(&vision)
            .unwrap()
            .write_all(&[0u8; 17])
            .unwrap();
        std::fs::File::create(&dspark)
            .unwrap()
            .write_all(&[0u8; 11])
            .unwrap();
        assert_eq!(gguf_span_bytes(&a, 2), 140);

        {
            let _man = EnvGuard::unset(WEIGHT_IPC_MANIFEST_ENV);
            let facts = attach_ipc(&a, Some(&mtp), Some(&vision), Some(&dspark), false);
            assert_eq!(facts.shared_weights_bytes, Some(140 + 25 + 17 + 11));
        }
        {
            let _man = EnvGuard::set(WEIGHT_IPC_MANIFEST_ENV, "/tmp/ds4-weights.manifest");
            let _scope = EnvGuard::unset(WEIGHT_IPC_SCOPE_ENV);
            let facts = attach_ipc(&a, Some(&mtp), Some(&vision), Some(&dspark), true);
            assert_eq!(facts.shared_weights_bytes, Some(17 + 11));
        }
        {
            let _man = EnvGuard::set(WEIGHT_IPC_MANIFEST_ENV, "/tmp/ds4-weights.manifest");
            let _scope = EnvGuard::set(WEIGHT_IPC_SCOPE_ENV, "both");
            let facts = attach_ipc(&a, Some(&mtp), None, None, true);
            assert_eq!(facts.shared_weights_bytes, Some(0));
        }
        {
            let _man = EnvGuard::set(WEIGHT_IPC_MANIFEST_ENV, "/tmp/ds4-weights.manifest");
            let _scope = EnvGuard::set(WEIGHT_IPC_SCOPE_ENV, "mtp");
            let facts = attach_ipc(&a, Some(&mtp), None, None, true);
            assert_eq!(facts.shared_weights_bytes, Some(140));
        }
        {
            let _man = EnvGuard::set(WEIGHT_IPC_MANIFEST_ENV, "/tmp/ds4-weights.manifest");
            let _scope = EnvGuard::set(WEIGHT_IPC_SCOPE_ENV, "base");
            let facts = attach_ipc(&a, Some(&mtp), None, None, true);
            assert_eq!(facts.shared_weights_bytes, Some(25));
        }

        for scope in ["base", "mtp", "both", "invalid"] {
            let _man = EnvGuard::set(WEIGHT_IPC_MANIFEST_ENV, "/missing/owner.manifest");
            let _scope = EnvGuard::set(WEIGHT_IPC_SCOPE_ENV, scope);
            let facts = attach_ipc(&a, Some(&mtp), None, None, false);
            assert_eq!(facts.shared_weights_bytes, Some(165));
            assert!(facts.ipc_pending);
            assert_eq!(facts.host_available_bytes, None);
        }

        let live = host_available_bytes(Backend::Cuda);
        if live > 0 {
            let _man = EnvGuard::set(WEIGHT_IPC_MANIFEST_ENV, "/tmp/ds4-weights.manifest");
            let _scope = EnvGuard::set(WEIGHT_IPC_SCOPE_ENV, "both");
            let facts = attach_ipc(&a, Some(&mtp), None, None, true);
            assert_eq!(facts.shared_weights_bytes, Some(0));
            let got = facts.host_available_bytes.unwrap();
            let expect = live.saturating_add(resident_runtime(&facts));
            assert!(
                got.abs_diff(expect) < 256 * MIB,
                "resident ceiling {got} vs {expect}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ds4_gemma4.h (ds4_gemma4_kv_rows): 25 sliding layers at window + the
    /// widest block one forward writes (here one draft round's seven verify
    /// rows), five full layers at the whole context, f16 key and value. At
    /// ctx 2048 that is 253,091,840 bytes.
    #[test]
    fn gemma4_bank_kv_prices_the_hybrid_layout() {
        let shape = crate::shape::SHAPE_GEMMA4_A4B_VQ;
        assert_eq!(bank_kv_bytes(shape, 2048, 1), 253_091_840);
        // Charging every layer at the full context is what refused the plan.
        let generic = 30 * 2048 * 2 * 8 * 256 * 2;
        assert!(bank_kv_bytes(shape, 2048, 1) < generic);
    }

    /// The SSD option is opt-in and its cache is charged in the quote; the
    /// GLM auto-budget reserve is not applied to Gemma.
    #[test]
    fn gemma4_ssd_quote_charges_the_bounded_cache() {
        let shape = crate::shape::SHAPE_GEMMA4_A4B_VQ;
        let caps = serving_caps(ModelFamily::Gemma4Vq, Variant::Gemma4A4bVq);
        let host = QuoteHost {
            weights_bytes: 7_200_000_000,
            mtp_bytes: 0,
            available_bytes: 11 * 1024 * MIB,
            native_chunk: None,
            vision: false,
        };
        let mut facts = EngineFacts::default();
        let req = ServingRequest {
            ctx: 2048,
            ssd_streaming: true,
            ..ServingRequest::default()
        };
        fill_quote_facts(&mut facts, &req, caps, Some(shape), host);
        assert_eq!(facts.ssd_cache_bytes, Some(G4_SSD_DEFAULT_BYTES));
        assert!(facts.ssd_cache_experts.unwrap_or(0) > 0);

        let mut facts = EngineFacts::default();
        let req = ServingRequest {
            ctx: 2048,
            ssd_streaming: true,
            ssd_streaming_cache_experts: Some(128),
            ..ServingRequest::default()
        };
        fill_quote_facts(&mut facts, &req, caps, Some(shape), host);
        assert!(facts.ssd_cache_bytes.unwrap() >= 128 * 1_000_000);
        assert_eq!(facts.ssd_cache_experts, Some(128));

        // Without the option nothing is charged.
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &ServingRequest {
                ctx: 2048,
                ..ServingRequest::default()
            },
            caps,
            Some(shape),
            host,
        );
        assert_eq!(facts.ssd_cache_bytes, None);
    }

    /// The measured arm that passed --check-config and then OOM'd: chunk
    /// 4096, a 6,144 MiB slot pool, ctx 8192. The quote must carry the
    /// graph's workspace and the pool. The original session log undercounted
    /// activations; tests/test_gemma4_memory.py checks the actual allocator.
    #[test]
    fn gemma4_quote_prices_the_graph_workspace_and_the_slot_pool() {
        let _env = lock_test_env();
        let _kv = EnvGuard::set("DS4_GEMMA4_FULL_KV", "fp8");
        let _split = EnvGuard::set("DS4_GEMMA4_ATTN_SPLIT", "1");
        let _mma = EnvGuard::set("DS4_GEMMA4_ATTN_SPLIT_MMA", "1");
        let _span = EnvGuard::set("DS4_GEMMA4_ATTN_SPLIT_SPAN", "64");
        let _exact = EnvGuard::unset("DS4_GEMMA4_EXACT_PREFILL");
        let shape = crate::shape::SHAPE_GEMMA4_A4B_VQ;
        let caps = serving_caps(ModelFamily::Gemma4Vq, Variant::Gemma4A4bVq);
        let host = QuoteHost {
            weights_bytes: 2_518_251_580,
            mtp_bytes: 0,
            available_bytes: 11 * 1024 * MIB,
            native_chunk: None,
            vision: false,
        };
        let req = ServingRequest {
            ctx: 8192,
            native_chunk: Some(4096),
            ..ServingRequest::default()
        };
        let pool = EnvGuard::set(GEMMA4_CACHE_MIB_ENV, "6144");
        let mut facts = EngineFacts::default();
        fill_quote_facts(&mut facts, &req, caps, Some(shape), host);
        drop(pool);
        // gemma4_session_memory's scratch terms at rows 4096, byte for byte.
        assert_eq!(facts.scratch_bytes, Some(1_724_379_648 + 33_685_504));
        assert_eq!(facts.gemma4_pool_bytes, Some(6144 * MIB));
        // The KV rows stay in the bank term.
        assert_eq!(facts.per_bank_bytes, Some(1_132_789_760));

        // With no pool the lane allocates no slots, so nothing is charged.
        let mut facts = EngineFacts::default();
        fill_quote_facts(
            &mut facts,
            &ServingRequest {
                ctx: 8192,
                native_chunk: Some(4096),
                ..ServingRequest::default()
            },
            caps,
            Some(shape),
            host,
        );
        assert_eq!(facts.gemma4_pool_bytes, None);
        assert_eq!(facts.scratch_bytes, Some(1_724_379_648 + 33_685_504));
    }

    #[test]
    fn gemma4_quote_prices_split_at_the_active_width() {
        let _env = lock_test_env();
        let _split = EnvGuard::set("DS4_GEMMA4_ATTN_SPLIT", "1");
        let _span = EnvGuard::set("DS4_GEMMA4_ATTN_SPLIT_SPAN", "64");
        let _kv = EnvGuard::unset("DS4_GEMMA4_FULL_KV");
        let _exact = EnvGuard::unset("DS4_GEMMA4_EXACT_PREFILL");
        let per_row = 4096 * 16 * (512 + 2) * SIZEOF_F32;
        assert_eq!(gemma4_split_peak(262144, 1, 0), per_row);
        assert_eq!(gemma4_split_peak(262144, 1, 2), 3 * per_row);
        assert_eq!(gemma4_split_peak(262144, 1, 6), 7 * per_row);
        assert_eq!(gemma4_split_peak(262144, 512, 0), 8 * per_row);
        let _exact = EnvGuard::set("DS4_GEMMA4_EXACT_PREFILL", "1");
        assert_eq!(gemma4_split_peak(262144, 512, 0), per_row);
        let _kv = EnvGuard::set("DS4_GEMMA4_FULL_KV", "fp8");
        let _mma = EnvGuard::set("DS4_GEMMA4_ATTN_SPLIT_MMA", "0");
        assert_eq!(
            gemma4_split_peak(262144, 512, 0),
            16 * 16 * 258 * SIZEOF_F32
        );
        let _split = EnvGuard::set("DS4_GEMMA4_ATTN_SPLIT", "off");
        assert_eq!(gemma4_split_peak(262144, 1, 6), 0);
    }

    #[test]
    fn gemma4_quote_includes_mtp() {
        let _env = lock_test_env();
        let caps = serving_caps(ModelFamily::Gemma4Vq, Variant::Gemma4A4bVq);
        let host = QuoteHost {
            weights_bytes: 0,
            mtp_bytes: 621_995_136,
            available_bytes: 11 * 1024 * MIB,
            native_chunk: None,
            vision: false,
        };
        for (mode, promote, bytes) in [
            (MtpMode::On, "0", 42_164_316),
            (MtpMode::On, "1", 42_164_316 + host.mtp_bytes),
            (MtpMode::Off, "1", 0),
        ] {
            let _promote = EnvGuard::set("DS4_GEMMA4_DRAFTER_DEVICE", promote);
            let mut facts = EngineFacts::default();
            fill_quote_facts(
                &mut facts,
                &ServingRequest {
                    ctx: 8192,
                    mtp_path: Some("drafter.gguf".into()),
                    mtp_mode: mode,
                    ..ServingRequest::default()
                },
                caps,
                Some(crate::shape::SHAPE_GEMMA4_A4B_VQ),
                host,
            );
            // The maximum draft block's allocations, including its own
            // linear workspace (tests/test_gemma4_memory.py).
            assert_eq!(facts.mtp_state_bytes, Some(bytes));
        }
    }

    /// ds4.c:74380-74395: the slot-cache lane and CPU_MOE leave every layer
    /// cold; the per-layer split leaves the first N; the resident lane none.
    #[test]
    fn gemma4_host_cold_layers_follow_the_native_rule() {
        let _env = lock_test_env();
        let _cpu = EnvGuard::unset(GEMMA4_CPU_MOE_ENV);
        let _layers = EnvGuard::unset(GEMMA4_CPU_LAYERS_ENV);
        let _pool = EnvGuard::unset(GEMMA4_CACHE_MIB_ENV);
        assert_eq!(gemma4_host_cold_layers(), 0);
        for (name, value, cold) in [
            (GEMMA4_CACHE_MIB_ENV, "4096", 30),
            (GEMMA4_CPU_LAYERS_ENV, "12", 12),
            (GEMMA4_CPU_MOE_ENV, "1", 30),
            // The native knob clamps at 30, so the quote must too.
            (GEMMA4_CPU_LAYERS_ENV, "99", 30),
        ] {
            let _set = EnvGuard::set(name, value);
            assert_eq!(gemma4_host_cold_layers(), cold, "{name}={value}");
        }
    }

    #[test]
    fn nemochonk_chunk_env_bounds() {
        let caps = serving_caps(ModelFamily::NemochonkVq, Variant::NemochonkFlashVq);
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(NEMOCHONK_CHUNK_ENV);
        assert_eq!(family_native_chunk(caps, 65_536), NEMOCHONK_DEFAULT_CHUNK);
        for (value, expected) in [
            ("768", 768),
            ("2048", 2048),
            ("4096", 4096),
            ("4097", 4096),
            ("0", 4096),
        ] {
            let _set = EnvGuard::set(NEMOCHONK_CHUNK_ENV, value);
            assert_eq!(family_native_chunk(caps, 65_536), expected);
        }
        assert_eq!(family_native_limit(caps), NEMOCHONK_NATIVE_MAX);
    }

    /// The ring prices `min(ctx, resident)` K/V rows. A spill adds one
    /// layer's spilled rows to the scratch, at least a tile of them.
    #[test]
    fn nemo_ring_prices_kv() {
        let caps = serving_caps(ModelFamily::NemochonkVq, Variant::NemochonkFlashVq);
        let _env = lock_test_env();
        let _rows = EnvGuard::unset(NEMOCHONK_KV_RESIDENT_ENV);
        let quote = |ctx: u32| {
            let req = ServingRequest {
                ctx: ctx as i32,
                ..ServingRequest::default()
            };
            let mut facts = EngineFacts::default();
            fill_quote_facts(
                &mut facts,
                &req,
                caps,
                Some(crate::shape::SHAPE_NEMOCHONK_VQ),
                QuoteHost {
                    weights_bytes: 0,
                    mtp_bytes: 0,
                    available_bytes: u64::MAX,
                    native_chunk: None,
                    vision: false,
                },
            );
            (facts.per_bank_bytes.unwrap(), facts.scratch_bytes.unwrap())
        };
        let row = NEMOCHONK_DSA_LAYERS * NEMOCHONK_KV_ROW;
        let tile = 64 * NEMOCHONK_TOPK;
        let native = 1 << 20;
        let cold = |resident: u32| match u64::from(native - resident) {
            0 => 0,
            spill => spill.max(tile) * NEMOCHONK_KV_ROW,
        };
        let (bank, scratch) = quote(native);
        for (value, resident) in [
            ("131072", 131_072),
            ("1048576", native),
            ("1048000", 1_048_000),
            ("4095", NEMOCHONK_KV_RESIDENT_ROWS),
        ] {
            let _set = EnvGuard::set(NEMOCHONK_KV_RESIDENT_ENV, value);
            let (b, s) = quote(native);
            let rows = i128::from(resident) - i128::from(NEMOCHONK_KV_RESIDENT_ROWS);
            assert_eq!(
                i128::from(b) - i128::from(bank),
                rows * i128::from(row),
                "{value}"
            );
            assert_eq!(
                s - cold(resident),
                scratch - cold(NEMOCHONK_KV_RESIDENT_ROWS),
                "{value}"
            );
        }
    }

    #[test]
    fn xing41_host_prices_batched_rows() {
        let caps = serving_caps(ModelFamily::Xing41Vq, Variant::Xing41PreviewVq);
        let _env = lock_test_env();
        let _chunk = EnvGuard::unset(XING41_CHUNK_ENV);
        assert_eq!(family_native_chunk(caps, 65_536), XING41_DEFAULT_CHUNK);
        for (value, expected) in [("768", 768), ("8192", 8192), ("8193", 4096), ("0", 4096)] {
            let _set = EnvGuard::set(XING41_CHUNK_ENV, value);
            assert_eq!(family_native_chunk(caps, 65_536), expected);
        }
        assert_eq!(family_native_chunk(caps, 256), 256);
        assert_eq!(family_native_limit(caps), XING41_NATIVE_MAX);
    }

    /// The graph groups its Q4 projections and expert routes over a prefill
    /// chunk, so the native cap is the family chunk (512), not one row; the
    /// scheduler's verified widths must not fence it.
    #[test]
    fn gemma4_declares_the_serial_chunk() {
        let caps = serving_caps(ModelFamily::Gemma4Vq, Variant::Gemma4A4bVq);
        assert_eq!(family_native_chunk(caps, 2048), GEMMA4_NATIVE_DEFAULT);
        let req = ServingRequest {
            ctx: 2048,
            max_seqs: MaxSeqs::Auto,
            mem_floor_gb: 2,
            native_chunk: Some(GEMMA4_NATIVE_DEFAULT),
            ..ServingRequest::default()
        };
        let mut facts = EngineFacts::default();
        facts.host_available_bytes = Some(11 * 1024 * MIB);
        fill_quote_facts(
            &mut facts,
            &req,
            caps,
            Some(crate::shape::SHAPE_GEMMA4_A4B_VQ),
            QuoteHost {
                weights_bytes: 7_200_000_000,
                mtp_bytes: 0,
                available_bytes: 11 * 1024 * MIB,
                native_chunk: None,
                vision: false,
            },
        );
        let plan = resolve_plan(&req, Some(caps), &facts);
        assert!(
            !plan.issues.iter().any(|i| i.code == "chunk_unverified"),
            "{:?}",
            plan.issues
        );
        assert!(
            !plan.issues.iter().any(|i| i.code == "quote_overflow"),
            "{:?}",
            plan.issues
        );
    }
}
