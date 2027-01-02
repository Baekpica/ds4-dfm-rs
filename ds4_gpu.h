#ifndef DS4_GPU_H
#define DS4_GPU_H

#include <stdbool.h>
#include <stdint.h>

#include "ds4_flash_run.h"

/* Every definition behind this header is C linkage; the guard lets CUDA/C++
 * test drivers include it directly (they link against ds4_cuda.o's
 * extern "C" symbols). */
#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * GPU Tensor and Command Lifetime.
 * =========================================================================
 *
 * Opaque device tensor used by the DS4-specific GPU executor.
 *
 * The public GPU API is tensor-resident: activations, KV state, and scratch
 * buffers stay device-owned across the whole prefill/decode command sequence.
 */
typedef struct ds4_gpu_tensor ds4_gpu_tensor;

typedef struct ds4_gpu_top2_result {
    uint32_t id0;
    uint32_t id1;
    float    value0;
    float    value1;
} ds4_gpu_top2_result;

typedef struct ds4_gpu_candidate_cert_result {
    uint32_t candidate_id;
    uint32_t certified;
    uint32_t bound_id;
    float    candidate_logit;
    float    max_bound;
} ds4_gpu_candidate_cert_result;

int ds4_gpu_init(void);
void ds4_gpu_cleanup(void);

ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes);
/* CUDA-owned cache weights: requires a bound model source and records
 * WEIGHT_SPAN against it. Ordinary tensor_free releases the same charge.
 * Returns NULL for zero bytes, an unbound source, or unsupported backends. */
ds4_gpu_tensor *ds4_gpu_weight_alloc(const void *model_map, uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed(uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes);
/* R5 Inc1b: demand-mapped reserved tensors.  reserve() takes the full VIRTUAL
 * range (views and pointer arithmetic behave exactly like an eager alloc) but
 * maps no physical pages; ensure() maps the pages covering [offset, offset+
 * bytes) before a write -- pass ANY tensor (reserved base, view into one, or
 * an eager alloc: eager succeeds as a no-op, so call sites need no mode
 * checks).  resident() reports the mapped bytes overlapping the range (eager:
 * the range itself).  vmm_demand_page() returns the mapping granularity, 0
 * when the backend cannot demand-map (Metal; CUDA without VMM) -- reserve()
 * then returns NULL and callers fall back to eager allocation. */
ds4_gpu_tensor *ds4_gpu_tensor_reserve(uint64_t bytes);
int ds4_gpu_tensor_ensure(const ds4_gpu_tensor *tensor, uint64_t offset, uint64_t bytes);
/* The same with pinned host pages: host code and O_DIRECT reach them at the
 * tensor's address (CUDA). */
int ds4_gpu_tensor_ensure_host(const ds4_gpu_tensor *tensor, uint64_t offset, uint64_t bytes);
uint64_t ds4_gpu_tensor_resident(const ds4_gpu_tensor *tensor, uint64_t offset, uint64_t bytes);
uint64_t ds4_gpu_tensor_trim(const ds4_gpu_tensor *tensor, uint64_t offset, uint64_t bytes);
/* memgov D4-2: the exact preimage of ds4_gpu_tensor_trim -- mapped bytes of
 * the pages lying ENTIRELY inside [offset, offset+bytes), the same interior-
 * page math trim releases (edge pages shared with neighboring spans are
 * excluded on both sides: never quoted, never released).  Distinct from
 * ds4_gpu_tensor_resident, which counts every OVERLAPPING page.  Pure host
 * walk, no driver calls; 0 for eager tensors and trimless backends. */
uint64_t ds4_gpu_tensor_trim_estimate(const ds4_gpu_tensor *tensor, uint64_t offset, uint64_t bytes);
uint64_t ds4_gpu_vmm_demand_page(void);
void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor);
uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *tensor);
/* Step 6: opaque-pointer accessor for cache-key construction in ds4.c.
 * Returns the backend buffer base address (CUDA: cudaMalloc result;
 * Metal: id<MTLBuffer> contents).  Used only for pointer-identity
 * comparisons in the layer-graph cache key; never dereferenced from C. */
const void *ds4_gpu_tensor_ptr(const ds4_gpu_tensor *tensor);
void *ds4_gpu_tensor_contents(ds4_gpu_tensor *tensor);
int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *tensor, float value, uint64_t count);
int ds4_gpu_tensor_write(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes);
/* Bounded SSD uploads use an independent stream. A completed write releases
 * its host buffer without waiting for unrelated inference commands. */
typedef struct ds4_gpu_upload ds4_gpu_upload;
ds4_gpu_upload *ds4_gpu_upload_new(void);
int ds4_gpu_upload_write(ds4_gpu_upload *upload, ds4_gpu_tensor *dst,
                        uint64_t offset, const void *src, uint64_t bytes);
void ds4_gpu_upload_free(ds4_gpu_upload *upload);
/* Pinned host memory for a staging ring.  cudaHostAlloc, so a record staged here can be submitted with
 * cudaMemcpyAsync and the host is free to stage the next one; free with
 * ds4_gpu_host_pinned_free. */
void *ds4_gpu_host_pinned_alloc(uint64_t bytes);
void ds4_gpu_host_pinned_free(void *host);
/* Queued copy path over ds4_gpu_upload.  begin() orders the upload stream
 * after everything already queued on the caller's stream (a slot must not be
 * overwritten while a kernel still reads it), enqueue() submits one
 * host-to-device copy without waiting, publish() orders the caller's stream
 * after the copies (the next kernel sees the data), and sync() blocks until
 * they land, which is what makes reusing a ring slot safe.  The trio is
 * unusable while a CUDA graph capture is active: begin() then returns 0 and
 * the caller keeps the blocking ds4_gpu_tensor_write path. */
int ds4_gpu_upload_begin(ds4_gpu_upload *upload);
/* 1 while a CUDA graph capture is open on this thread; the queued upload
 * path and every blocking copy are illegal inside one, so callers consult
 * this before choosing the path. */
int ds4_gpu_capture_active(void);
int ds4_gpu_upload_enqueue(ds4_gpu_upload *upload, ds4_gpu_tensor *dst,
                           uint64_t offset, const void *src, uint64_t bytes);
int ds4_gpu_upload_publish(ds4_gpu_upload *upload);
int ds4_gpu_upload_sync(ds4_gpu_upload *upload);
int ds4_gpu_tensor_read(const ds4_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes);
int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t dst_offset,
                          const ds4_gpu_tensor *src, uint64_t src_offset,
                          uint64_t bytes);
int ds4_gpu_tensor_copy_f32_to_f16(ds4_gpu_tensor *dst, uint64_t dst_offset,
                                   const ds4_gpu_tensor *src, uint64_t src_offset,
                                   uint64_t count);

int ds4_gpu_begin_commands(void);
int ds4_gpu_flush_commands(void);
int ds4_gpu_end_commands(void);
/* 1 iff the backend batches GPU work into explicit command scopes, i.e.
 * begin/end_commands bracket real submission and begin returns 1 only when
 * THIS call opened the scope (Metal).  0 when submission is stream-ordered
 * and begin/end are compatibility stubs whose returns don't mean ownership
 * (CUDA: begin always 1, end is a heavyweight sync).  OPTIONAL bracketing
 * -- "open a scope iff none is open, close it iff I opened it" -- must be
 * gated on this; unconditional top-of-scope brackets need not check. */
int ds4_gpu_commands_scoped(void);
int ds4_gpu_synchronize(void);
int ds4_gpu_stream_synchronize(void);   /* task #22 diag: legacy-stream-only sync */

/* STAGE_PROF_LITE (env DS4_CUDA_STAGE_PROF_LITE): lazy-event GPU-span
 * measurement of whole forward stages, bracketed from ds4.c at the
 * CONT_PROFILE host-bracket points.  Same discipline as MOE_PROF_LITE
 * (per-call sync and CUDA_LAUNCH_BLOCKING both inflate GB10 spans 5-20x;
 * host wall brackets smear under async launch billing): a persistent event
 * ring brackets each stage dispatch on the current stream, pairs are
 * harvested non-blocking when the ring wraps.  begin() returns a slot or
 * UINT32_MAX (disabled / capture active / ring init failed); end() is a
 * no-op for UINT32_MAX.  Metal: stubs, always UINT32_MAX. */
enum ds4_stage_prof_id {
    DS4_SPROF_FWD = 0,   /* whole 43-layer batched forward (per decode step) */
    DS4_SPROF_EMBED,     /* token upload + HC embedding */
    DS4_SPROF_ATTN,      /* per-layer attention half (encloses the four below) */
    DS4_SPROF_ATTNCORE,  /* heads attention read (raw/mixed/indexed batch) */
    DS4_SPROF_IDXSCORE,  /* indexer scoring + top-k */
    DS4_SPROF_CUPD,      /* compressor update (inside EMIT) */
    DS4_SPROF_EMIT,      /* multiseq per-row compressor/indexer emit loop */
    DS4_SPROF_RBCP,      /* rollback-capture state snapshots (inside EMIT) */
    DS4_SPROF_FFN,       /* per-layer FFN half (encloses MOE) */
    DS4_SPROF_MOE,       /* routed-MoE section (host-side; cross-check MOE_PROF_LITE) */
    DS4_SPROF_HEAD,      /* output head + logits readback */
    DS4_SPROF_COUNT
};
uint32_t ds4_gpu_stage_prof_begin(uint32_t stage);
void     ds4_gpu_stage_prof_end(uint32_t slot);

/* =========================================================================
 * Decode-time position scalars (full-layer CUDA-graph capture, Step A).
 * =========================================================================
 *
 * Two parallel substrates carry position-derived scalars to position-
 * dependent kernels:
 *
 *   1. TOKEN-STABLE struct (ds4_decode_scalars, 40 B device-side).  Carries
 *      scalars whose value is constant across all 43 layers within a token:
 *      pos0, raw_row, raw_start, n_raw, emit_phase, flags, token.  Single pinned
 *      host buffer + single device address; one H2D memcpy per token,
 *      currently EAGER on ds4_current_stream() (outside any captured-graph
 *      scope).  Under Step 6's wider per-token graph the memcpy can become
 *      a captured node; the captured-memcpy semantic is probe-validated
 *      address-bound.  The struct's three per-layer fields (n_comp,
 *      comp_row, index_row) are LEGACY today and will be retired in
 *      Step 4c; see plan doc local/docs/ds4_full_layer_graph_capture_plan
 *      .html sec 4.2 (P1a) for why they cannot safely carry per-layer
 *      values through a single pinned buffer.
 *
 *   2. PER-LAYER ARRAY (ds4_layer_scalars[43], 688 B device-side, double-
 *      buffered pinned host).  Carries scalars that DIFFER across layers
 *      within a token: n_comp, comp_row, index_row, per-layer flag bits.
 *      Added in Step 4b after R6 proved a shared single-buffer substrate
 *      races the GPU.  See plan doc sec 15 for the full design.
 *
 * Backends other than CUDA may implement these as no-ops if they don't
 * use the graph-capture path.  On Metal the same scalars are passed via
 * a buffer-pointer kernel argument (see ds4_metal.m).
 *
 * Lifecycle:
 *   ds4_gpu_decode_scalars_init()             once per GPU session
 *   ds4_gpu_decode_scalars_set(pos, ...)      once per decode token
 *   ds4_gpu_decode_scalars_flush()            once per decode token
 *   ds4_gpu_decode_scalars_cleanup()          on teardown
 *
 * The opaque device pointer returned by *_device_ptr() is the value passed
 * to per-kernel shims that depend on the scalars.  It is session-stable
 * and may be cached by the caller after the first init. */
int   ds4_gpu_decode_scalars_init(void);
void  ds4_gpu_decode_scalars_cleanup(void);
const void *ds4_gpu_decode_scalars_device_ptr(void);
void  ds4_gpu_decode_scalars_set(
        uint32_t pos0,
        uint32_t raw_cap,
        uint32_t raw_window,
        uint32_t ratio,
        uint32_t n_comp,
        uint32_t flags,
        uint32_t token);
/* Push the most recent ds4_gpu_decode_scalars_set() values to the device-side
 * mirror.  Backends that don't use the graph-capture path implement this as
 * a no-op.  On CUDA this issues a single H2D memcpy on ds4_current_stream(),
 * eager (outside captured-graph scope) today; Step 6 may bring it inside a
 * wider per-token graph at which point the memcpy is captured into the
 * outer graph node list.  Returns 1 on success / no-op, 0 on infrastructure
 * failure. */
int   ds4_gpu_decode_scalars_flush(void);

/* C1 (cont capture): explicit-window variant of ds4_gpu_decode_scalars_set.
 * The batched multiseq step derives its raw read-window on the host via
 * metal_graph_raw_window_for_batch (ring-linearisation semantics that the
 * plain setter's internal formula only matches when raw_window <= raw_cap),
 * so the cont publish path passes the EXACT values the eager kernel args
 * would carry instead of re-deriving them.  emit_phase/comp_row/index_row
 * are left untouched (comp/index rows ride the per-layer substrate). */
void  ds4_gpu_decode_scalars_set_ext(
        uint32_t pos0,
        uint32_t raw_row,
        uint32_t raw_start,
        uint32_t n_raw,
        uint32_t n_comp,
        uint32_t emit_phase,
        uint32_t flags,
        uint32_t token);

/* UNSAFE pending removal in Step 4c (see plan doc sec 4.2 P1a).
 *
 * Per-emit setter for the row scalars used by the R1 row-variant shims.
 * Called from ds4.c at each per-layer emit step (compressor + indexer),
 * followed by ds4_gpu_decode_scalars_flush() so the new values reach the
 * device before the next kernel reads them.  Other scalar fields preserved.
 *
 * STRUCTURAL RACE: the host source (g_decode_host->comp_row/index_row) is
 * overwritten by the next layer's set_emit_rows() while the previous
 * layer's queued cudaMemcpyAsync may still be pending.  Bit-identical
 * parity holds today by accident only (all 43 compressed layers see
 * identical g->layer_n_comp[il] at any ratio-4 emit pos).  Do not call
 * from new code; Step 4c migrates the R1 row-view kernels to read row
 * scalars from the per-layer ds4_layer_scalars substrate and removes
 * these setters. */
void  ds4_gpu_decode_scalars_set_emit_rows(uint32_t comp_row,
                                             uint32_t index_row);

/* UNSAFE pending removal in Step 4c (see plan doc sec 4.2 P1a + R6).
 *
 * Per-layer setter for n_comp.  Same single-buffer race as set_emit_rows;
 * R6 was originally discovered via this setter.  No current callers (the
 * c587d96 fixup-2 attention path stopped using it).  Retained as a header
 * declaration only so existing code doesn't accidentally re-introduce the
 * race during the Step 4b/4c transition. */
void  ds4_gpu_decode_scalars_set_n_comp(uint32_t n_comp);

/* =========================================================================
 * Per-layer scalars substrate (Step 4b: R6 fix).
 * =========================================================================
 *
 * Carries scalars whose value DIFFERS across the 43 layers within a token:
 * n_comp, comp_row, index_row, plus per-layer flag bits.  See plan doc
 * sec 15 for the full design rationale; sec 15.3 for the ordering proof;
 * sec 15.8 for the cache-key invariant.
 *
 * Substrate is the array-of-43 + double-buffered host design empirically
 * validated by tests/cuda_graph_layer_array_probe.cu (PASS on PRO 6000
 * Blackwell sm_120).
 *
 * Lifecycle (will be wired in Step 4c):
 *   ds4_gpu_decode_layer_scalars_init()         once per GPU session
 *   ds4_gpu_decode_layer_scalars_host()         once per decode token: get
 *                                               the active host buffer
 *   <CPU writes all 43 entries>
 *   ds4_gpu_decode_layer_scalars_flush()        once per decode token: queue
 *                                               the H2D memcpy + rotate idx
 *   ds4_gpu_decode_layer_scalars_device_ptr()   pass to per-layer kernel shims
 *                                               (callers add `il * sizeof(...)`)
 *   ds4_gpu_decode_layer_scalars_cleanup()      at GPU teardown
 *
 * Layer-count discipline: the substrate is sized for V4 Flash's 43 layers
 * (DS4_LAYER_SCALARS_COUNT in ds4_cuda.cu).  The same constant lives at
 * DS4_N_LAYER in ds4.c; both must move together if the model topology
 * changes (same convention as DS4_N_HEAD_DIM / DS4_N_ROT).
 *
 * Backends other than CUDA implement these as no-ops; Metal stubs return
 * 1 from init/flush and NULL from device_ptr/host so shim signatures stay
 * uniform across backends.
 *
 * Symbol naming mirrors ds4_gpu_decode_scalars_* so the relationship is
 * obvious at the call site:
 *   decode_scalars       = token-stable (single struct, single buffer)
 *   decode_layer_scalars = per-layer (43-entry array, double-buffered host) */
int   ds4_gpu_decode_layer_scalars_init(void);
void  ds4_gpu_decode_layer_scalars_cleanup(void);
const void *ds4_gpu_decode_layer_scalars_device_ptr(void);
void *ds4_gpu_decode_layer_scalars_host(void);
int   ds4_gpu_decode_layer_scalars_flush(void);

/* Write all four per-layer scalar fields of the currently-active host
 * buffer for layer `il`.  Caller invokes this in a loop over 0..42 at
 * top of token (after ds4_gpu_decode_scalars_set / _flush) and then
 * calls ds4_gpu_decode_layer_scalars_flush() once so the H2D memcpy
 * fires before per-layer kernels read from the device side.
 *
 * Field semantics:
 *   n_comp     -- post-this-token's-emit visible-compressed count.
 *                 Read by attention's ls_override path (Step 4c A1).
 *   n_index_comp -- indexer compressed count, post-emit (PC3).  Equals
 *                 g->layer_n_index_comp[il] + (emit_il ? 1 : 0).
 *                 First consumer is PC5's I1/I2 max-grid + bounds-check
 *                 indexer kernel pilot.
 *   comp_row   -- pre-emit row index for fp8 row-kernel.  Equals
 *                 g->layer_n_comp[il] (pre-increment).
 *   index_row  -- pre-emit row index for indexer_qat row-kernel.  Equals
 *                 g->layer_n_index_comp[il] (pre-increment).
 *
 * Backends other than CUDA stub this as a no-op (Metal kernels read
 * inline args). */
void  ds4_gpu_decode_layer_scalars_set(
        uint32_t il,
        uint32_t n_comp,
        uint32_t n_index_comp,
        uint32_t comp_row,
        uint32_t index_row);

/* C2 Inc2: per-ROW emit-row table for cont capture steps (multi-live).
 * One {comp_row, index_row} entry per (batch row 0..7, layer 0..42): the
 * GLOBAL cache rows this row's emit writes, with the bank base AND the
 * within-step emit ordering already applied by the host at publish time
 * (this retired the C1b emit_row_delta scheme).  Published once per
 * capture step (set per emitting row+layer, then one flush); captured
 * kernels bake the table-entry ADDRESS and read the live value at
 * replay.  Same double-buffered pinned discipline as the per-layer
 * scalars above.  Metal stubs: init/flush return 0/1, set is a no-op.
 * The row bound mirrors the same constant in ds4_cuda.cu (which keeps
 * local decls; see the DS4_LAYER_SCALARS_COUNT precedent). */
#define DS4_ROW_SCALARS_MAX_ROWS 8u
int   ds4_gpu_decode_row_scalars_init(void);
void  ds4_gpu_decode_row_scalars_set(
        uint32_t row,
        uint32_t il,
        uint32_t comp_row,
        uint32_t index_row);
int   ds4_gpu_decode_row_scalars_flush(void);

/* =========================================================================
 * Step 5/6: per-layer cudaGraph capture-and-replay.
 *
 * Wraps each iteration of the per-layer decode loop in
 * cudaStreamBeginCapture / EndCapture / GraphInstantiate, then replays the
 * cached executable on subsequent tokens.  CUDA-only; Metal stubs all of
 * these as no-ops (begin returns -1, end is a no-op, enabled returns 0).
 *
 * On by default since Step 8 (determinism + perf gates passed on sm_120
 * and sm_121).  Set DS4_CUDA_LAYER_GRAPHS=0 to fall back to eager decode.
 *
 * Per-token scalars do NOT enter the key -- they ride on the token-stable
 * and per-layer scalar substrates (see ds4_gpu_decode_scalars_*) which
 * have stable device addresses baked into the captured kernel-node arg
 * lists.  See plan doc sec 4.2 / 15 / 16.
 * ========================================================================= */

struct ds4_layer_graph_key {
    uint32_t il;     /* layer index, 0..DS4_N_LAYER-1 */
    uint32_t n_tok;  /* 1 for normal decode; 2 for MTP decode2-exact */
    uint32_t flags;  /* bit 0: emit_this_step (ratio-4 emit token)
                      * bit 1: indexed_active (n_comp > decode_top_k)
                      * bit 2: compressed_layer (ratio != 0)
                      * bit 3: ratio4 vs ratio1
                      * bits 4..31: reserved */
    uint32_t _pad;   /* align to 8 for the pointer block below */
    /* Tensor base pointers referenced by the captured layer body.
     * Reallocation (KV-cache regrow) invalidates the cached graph
     * (eviction + recapture). */
    void    *cur_hc;
    void    *after_ffn_hc;
    void    *raw_cache;
    void    *comp_cache;
    void    *index_comp_cache;
    void    *q;
    void    *kv;
    void    *heads;
    void    *indexer_q;
    void    *indexer_weights;
    void    *indexer_scores;
    void    *comp_selected;
    void    *comp_kv_cur;
    void    *comp_sc_cur;
    void    *attn_state_kv;
    void    *attn_state_score;
    void    *index_state_kv;
    void    *index_state_score;
    /* Opp C Phase 1A: packed FP8 compressed-KV mirror buffers.  NULL
     * unless DS4_CUDA_FP8_KV is enabled; a stable NULL keeps the key
     * (hence the captured-graph cache) byte-identical when the feature
     * is off. */
    void    *comp_cache_fp8;
    void    *comp_scale;
    void    *indexer_qc;       /* the index query as codes, */
    void    *indexer_q_scale;  /* and their scales */
};

/* Returns 1 unless DS4_CUDA_LAYER_GRAPHS is set to a disable value
 * (0/off/no/false); default ON since Step 8.  Metal stub returns 0.
 * Callers use this to gate the per-token build_key cost and the R4
 * split-flush override. */
int  ds4_cuda_layer_graphs_enabled(void);

/* Opp C Phase 1A: returns 1 unless DS4_CUDA_FP8_KV is set to a disable
 * value (0/off/no/false); default ON since v0.2.4, and refused (0) when
 * the batch comp slabs cannot be VMM demand-mapped.  Gates allocation of
 * the packed FP8 compressed-KV mirror buffers and the FP8 emit /
 * attention-read paths.  Metal stub returns 0. */
int  ds4_cuda_fp8_kv_enabled(void);

/* begin_or_replay return values:
 *   1  -- cache hit; graph replayed; caller skips the layer body encoding.
 *   0  -- capturing; caller encodes the body; close with end_or_commit.
 *  -1  -- disabled / unavailable; caller proceeds eagerly.
 * Metal backend always returns -1. */
int  ds4_cuda_layer_graph_begin_or_replay(uint32_t il,
                                            const struct ds4_layer_graph_key *key);
void ds4_cuda_layer_graph_end_or_commit(uint32_t il);

/* Step 6 diagnostic: cudaPeekAtLastError check.  No-op unless
 * DS4_CUDA_LAYER_GRAPHS_DEBUG=1 AND a layer-graph capture is in flight.
 * Used to bisect capture-mode incompatibilities by call site. */
void ds4_cuda_layer_graph_debug_peek(const char *label);

/* =========================================================================
 * C1: continuous-batch per-layer cudaGraph capture-and-replay.
 * =========================================================================
 *
 * Same warm -> capture -> replay protocol as the serial trio above, with a
 * SEPARATE direct-mapped cache and a key shaped for the multiseq batched
 * decode step (width, bank, emit topology, n_comp band, plus the tensor
 * base pointers whose reallocation must invalidate cached execs).  Opt-in
 * via DS4_CONT_CAPTURE=1 (default OFF); enabled() reports the env gate so
 * ds4.c can skip key construction entirely when off.  Metal stubs: enabled
 * returns 0, begin returns -1, end is a no-op. */
struct ds4_cont_graph_key {
    uint32_t il;          /* layer index */
    uint32_t width;       /* batch rows (1 = cont decode, 5 = D=4 verify) */
    uint32_t row_bank_pattern; /* C2: per-row bank ORDINALS (4b/row, first-
                           * occurrence order).  Inc1: always 0 -- graphs are
                           * bank-agnostic for single-bank steps (state lanes +
                           * ckpts resolve the bank from the device seq_id
                           * array at the baked row index).  Inc2 fills it for
                           * multi-live shapes (segment boundaries implicit). */
    uint32_t flags;       /* bit 0: emit_this_step (any row crosses a ratio
                           *        boundary for this layer)
                           * bit 1: indexed_active (ratio4 && n_comp > top_k)
                           * bit 2: compressed_layer (ratio != 0)
                           * bit 3: ratio4
                           * bit 4: window_sliding (raw_start != 0 regime)
                           * bit 5: rollback_capture (verify step checkpoints)
                           * bits 8..15: emit row bitmask within the batch
                           * bits 16..31: reserved */
    uint32_t n_comp_band; /* indexer grid/stride ceiling (1024/2048/4096/8192);
                           * kernels bound-check against the live substrate
                           * counts, so only band CROSSINGS recapture */
    uint32_t _pad;
    /* Tensor base pointers baked into the captured bodies. */
    void    *cur_hc;          /* batch_cur_hc (ping-pong parity) */
    void    *next_hc;         /* batch_next_hc */
    void    *raw_cache;
    void    *comp_cache;
    void    *index_comp_cache;
    void    *comp_cache_fp8;
    void    *comp_scale;
    void    *index_fp4;
    void    *index_scale;
    void    *attn_state_kv;   /* slab bases (C2: lanes resolve from the device
                               * seq_id array at replay -- bank-agnostic; only
                               * slab regrow rekeys) */
    void    *attn_state_score;
    void    *index_state_kv;
    void    *index_state_score;
    void    *comp_emit_scratch;   /* sticky grow-realloc'd; grow must rekey */
    void    *index_emit_scratch;
    void    *positions;       /* batch_positions / batch_seq_id device arrays */
    void    *seq_id;
    void    *comp_selected;
    void    *indexer_scores;
    void    *batch_heads;
};

int  ds4_cuda_cont_graphs_enabled(void);
/* C3-Inc5: 1 = the batched embed gather (ds4_gpu_embed_tokens_hc_tensor) is a
 * cheap eager launch, so ds4.c uses it at EVERY batch width instead of the
 * host f16-dequant + replicated-HC H2D build.  CUDA returns 1; Metal returns 0
 * (a separate small command buffer costs more than the host write there). */
int  ds4_cuda_embed_gather_all_widths(void);
/* begin_or_replay: 1 = replayed (skip body; caller advances host counters),
 * 0 = capturing (encode body, then end_or_commit), -1 = eager. */
int  ds4_cuda_cont_graph_begin_or_replay(uint32_t il,
                                           const struct ds4_cont_graph_key *key);
void ds4_cuda_cont_graph_end_or_commit(uint32_t il);
/* One-line engagement stats (captures/replays/eager) under
 * DS4_CONT_CAPTURE_STATS=1; printed every `every` replays. */
void ds4_cuda_cont_graph_stats_maybe_print(uint32_t every);

/* C1: public wrapper for the captured-graph invalidation used by the
 * sticky-scratch growers that live in ds4.c (comp/index emit scratch).
 * No-op on Metal. */
void ds4_gpu_invalidate_captured_graphs(const char *why);

/* MT-6 (audit V9/V11): drop the SERIAL per-layer captured-exec pool.
 * Called by ds4_session_free -- every entry bakes the freed graph's
 * tensor pointers, so the pool is stale in whole.  Returns the count
 * dropped; no-op (0) on Metal. */
int ds4_cuda_layer_graphs_drop(void);

/* Captured-decode per-kernel hash dump (DS4_CUDA_LAYER_GRAPHS_HASH_DUMP=1).
 * Permanent, env-gated, no-op-when-off diagnostic for localizing a
 * captured-graph-vs-eager output divergence by hashing each shim's output
 * buffer and printing a per-token table. See the comment block above the
 * implementation in ds4_cuda.cu for the probe-placement recipe.
 * - dump_hash_reset:    clear the auto-slot counter; call once per token.
 * - dump_hash_after:    FNV-1a a tensor into the next auto slot + label it.
 * - dump_hash_at_slot:  same, into a caller-chosen fixed slot (use inside
 *                       captured regions to avoid auto-slot collisions).
 * - dump_hash_flush:    sync, copy hashes to host, print one line per used
 *                       slot ("DS4_HASH pos=N slot=I hexhash label").
 * Metal stubs all four as no-ops. */
void ds4_cuda_dump_hash_reset(void);
void ds4_cuda_dump_hash_after(const ds4_gpu_tensor *tensor,
                              uint64_t n_elem,
                              const char *label);
void ds4_cuda_dump_hash_at_slot(const ds4_gpu_tensor *tensor,
                                uint64_t n_elem,
                                const char *label,
                                uint32_t slot);
void ds4_cuda_dump_hash_flush(uint32_t pos);

/* Cross-TU one-shot probe-slot handoff for the hash dump. ds4.c sets the
 * current layer at the top of each layer body; a probe site in ds4_cuda.cu
 * arms a slot; the mmq TU (cuda/mmq) consumes it after an internal
 * computation and hashes that buffer via the raw helper. The raw helper
 * accepts a raw void* + n_floats for buffers with no ds4_gpu_tensor wrapper.
 * Metal stubs all five as no-ops. */
void     ds4_cuda_dump_set_current_layer(int il);
int      ds4_cuda_dump_get_current_layer(void);
void     ds4_cuda_dump_probe_slot_set(uint32_t slot);
uint32_t ds4_cuda_dump_probe_slot_consume(void);
void     ds4_cuda_dump_hash_raw_at_slot(const void *buf, uint64_t n_floats,
                                        const char *label, uint32_t slot);

/* TEMPORARY DIAGNOSTIC: captured-vs-eager substrate probe.  Launches a
 * tiny single-thread kernel on ds4_current_stream() that reads
 * g_layer_dev[il] (n_index_comp, n_comp) and writes the packed value into
 * g_dump_hashes_dev[slot].  No-op when the hash-dump env gate is off.
 * Used to detect a stale-substrate race in captured-graph replays. */
void     ds4_cuda_probe_layer_substrate_at_slot(uint32_t il,
                                                const char *label,
                                                uint32_t slot);
/* Same shape, but packs PRE-emit (comp_row << 32) | index_row instead of
 * POST-emit (n_index_comp, n_comp).  Complementary diagnostic. */
void     ds4_cuda_probe_layer_rows_at_slot(uint32_t il,
                                           const char *label,
                                           uint32_t slot);

int ds4_gpu_set_model_map(const void *model_map, uint64_t model_size);
int ds4_gpu_set_model_fd(int fd);
/* Parts of a split/named GGUF mapped back to back at page-aligned bases:
 * copied weight ranges leave the page cache through each part's fd. */
int ds4_gpu_set_model_shard_fds(const void *model_map, const int *fds, uint32_t count);
int ds4_gpu_set_model_map_range(const void *model_map, uint64_t model_size, uint64_t map_offset, uint64_t map_size, uint64_t max_tensor_bytes);
/* Add a secondary GGUF mapping without replacing the primary model mapping. */
int ds4_gpu_set_aux_model_map_range(const void *model_map,
                                    uint64_t model_size,
                                    uint64_t map_offset,
                                    uint64_t map_size);
int ds4_gpu_import_model_ipc_manifest(const void *model_map, uint64_t model_size, const char *manifest_path, const char *model_id);
/* Engine-owned GGUF catalog entry.  Split models use offsets in the merged
 * mapping, which no individual shard catalog can represent. */
typedef struct {
    const char *name;
    uint32_t name_len;
    uint32_t type;
    uint32_t ndim;
    uint64_t dims[8];
    uint64_t offset;
    uint64_t bytes;
    /* Above 0, this Q8_0 matrix runs on 8-bit codes that replace its blocks:
     * the largest activation the graph feeds it, or INFINITY where those bring
     * scales of their own. */
    float x_bound;
} ds4_gpu_tensor_record;

/* Self-load aligned artifacts: when BASE is not imported, build
 * the aligned-SoA repack artifacts in-process at load (shared layout library
 * cuda/mmq/ds4_repack.cu) so self-load boots ride the same fast dispatches as
 * manifest imports.  Call BEFORE ds4_gpu_set_model_map_range for the base
 * model.  Returns the number of artifacts built (0 = raw tier; boot goes on).
 * Opt-outs: DS4_CUDA_NO_DERIVED_WEIGHTS, DS4_CUDA_BUILD_ARTIFACTS=0. */
int ds4_gpu_build_derived_artifacts(const void *model_map, uint64_t model_size, const char *model_path);
/* Split-GGUF twin: consume the engine's merged catalog and mapping directly. */
int ds4_gpu_build_derived_artifacts_from_records(
        const void *model_map, uint64_t model_size,
        const ds4_gpu_tensor_record *records, uint32_t count);
/* Replacement residency queries used by the common startup cache planner. */
int ds4_gpu_model_map_replacements_complete(const void *model_map);
int ds4_gpu_model_range_replaced(const void *model_map, uint64_t offset,
                                 uint64_t bytes);
int ds4_gpu_model_map_needs_device_copy(const void *model_map);
/* Aligned-artifact tier: source 0=none 1=imported 2=built 3=built+imported.
 * Any out pointer may be NULL. */
void ds4_gpu_derived_artifact_stats(int *source, uint64_t *count, uint64_t *bytes, double *build_secs);
/* Print the canonical one-line boot banner for the artifact tier. */
void ds4_gpu_report_derived_artifacts(void);
int ds4_gpu_set_model_map_spans(const void *model_map, uint64_t model_size, const uint64_t *offsets, const uint64_t *sizes, uint32_t count, uint64_t max_tensor_bytes);
/* Bounded SSD source: coherent CUDA host page tables are required. It never
 * registers/copies the full mmap; the unit plan keeps routed experts cold. */
int ds4_gpu_set_stream_map(const void *model_map, uint64_t model_size,
        const uint64_t *offsets, const uint64_t *sizes, uint32_t count);
/* Gemma-4 arm of the same call (ds4_gemma4_map.inc). Coherent CUDA host page
 * tables take the shared function unchanged; a discrete card installs the
 * same stream state without the coherence gate and makes the mandatory
 * resident spans device-resident through the unit materializer, so the
 * resident tensors no longer need host mapping. */
int ds4_gpu_set_stream_map_gemma(const void *model_map, uint64_t model_size,
        const uint64_t *offsets, const uint64_t *sizes, uint32_t count);
/* True when that call installed the discrete plan (the Gemma binder then
 * presents the cold expert records header-sized for the bind). */
int ds4_gpu_g4_stream_discrete_plan(void);
/* The 128-byte GVQ header of every cold expert record, published as one
 * device range per record so the bind-time header gather can read it without
 * host mapping; `headers` is count * header_bytes, record order. */
int ds4_gpu_g4_stream_plan_cold(const void *model_map, uint64_t model_size,
        const uint64_t *offsets, const uint64_t *bytes, uint32_t count,
        const uint8_t *headers, uint64_t header_bytes);
/* Free the cold-header device ranges' backing buffer at engine close. */
void ds4_gpu_g4_stream_plan_release(void);
/* Retire the host registration for one mapping BEFORE its owner frees it.
   Required for map-swapping callers (kernel unit tests); a registration that
   outlives its allocation poisons later cudaMemcpy calls whose host buffers
   land on the recycled pages.  No-op when the base was never registered. */
void ds4_gpu_unregister_model_map(const void *base);
/* DFM aligned-mixed remainder walk: promote unreplaced expert/edge
 * spans when the replace set is complete.  Unit-table materialize
 * leaves those EXPERT_COLD.  0 = failure, 1 = populated, 2 = skipped. */
int ds4_gpu_cache_model_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, const char *label);
/* memgov D1b-1: the EAGER residency pass — materialize the map's funded
 * plan (its bound canonical-unit table) before serve.  Replaces the old
 * per-span walk (ds4_gpu_cache_model_range): the table IS the
 * enumeration, so slice boots promote exactly their plan.  Returns 0
 * only when a funded unit fails to materialize (callers abort engine
 * open, the old walk's failure contract); discrete devices and unbound
 * tables skip the pass (the lazy tier still promotes on demand).
 * populated_bytes (optional) reports bytes actually device-copied. */
int ds4_gpu_materialize_model_plan(const void *model_map, uint64_t model_size, uint64_t *populated_bytes);
/* memgov D2-2: freeze the residency plan at boot settle.  After freeze,
 * arena ranges may enter the publication funnel only through the unit
 * materializer (whose promotions carry governor claims); a bypass counts
 * a governor fault (loud once).  Metal/no-GPU: no plan, no-op. */
void ds4_gpu_model_plan_freeze(void);
int ds4_gpu_cache_q8_f16_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, uint64_t in_dim, uint64_t out_dim, const char *label);
int ds4_gpu_should_use_managed_kv_cache(uint64_t kv_cache_bytes, uint64_t context_bytes);
/* R5 Inc1a: device memory snapshot for budget-computed batch-bank sizing.
   Returns 0 and writes the allocator's current free/total bytes; nonzero when
   the backend cannot answer (Metal) -- callers fall back to try-and-reduce. */
int ds4_gpu_mem_info(uint64_t *free_bytes, uint64_t *total_bytes);
/* deepmem lite-3 (tripwire): bytes of base-map promotable weight spans the
   engine is still certain to device-promote after boot (the lazy fd-cache
   tier), i.e. walk-declared minus covered.  ~0 on eager boots (the standing
   assertion that eager promotion completed); ~8 GiB under
   DS4_CUDA_NO_HBM_CACHE.  Subtracted by the bank fit, ds4_mem_usable(), and
   the serial graph fit so plans and live verdicts charge deferred
   promotions before they land.  Always 0 on Metal / discrete CUDA /
   DS4_CUDA_DIRECT_MODEL. */
uint64_t ds4_gpu_substrate_outstanding(void);
/* inc-14b follow-up: release device reserves the boot prewarm accumulated but
   nothing references anymore (graph-pool slack), keeping warmed content
   resident.  No-op on backends without the concept. */
void ds4_gpu_boot_trim(void);
void ds4_gpu_set_quality(bool quality);
void ds4_gpu_print_memory_report(const char *label);
void ds4_gpu_set_attention_output_b_n2_q8_override(int enabled);

/* Bug 2 / Option D: force matmuls to legacy native kernels for the duration
 * of an MTP verifier call.  See local/docs/ds4_mmq_mtp_correctness_plan.html
 * in the auto-round companion repo for the full mechanism.  Call sites wrap
 * each metal_graph_verify_* (and the verifier-context callers of
 * metal_graph_eval_token_raw_swa_top) with set(1)/.../set(0).  Backends
 * other than CUDA implement these as no-ops. */
void ds4_gpu_set_mtp_verifier(int on);
int  ds4_gpu_in_mtp_verifier(void);

/* =========================================================================
 * Embeddings and Indexer Helpers.
 * =========================================================================
 *
 * These kernels seed HC state from token embeddings and implement the ratio-4
 * compressed-attention indexer that chooses visible compressed rows.
 */

int ds4_gpu_embed_token_hc_tensor(
        ds4_gpu_tensor *out_hc,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd,
        uint32_t          n_hc);

int ds4_gpu_embed_tokens_hc_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd,
        uint32_t                n_hc);

/* Batch embed straight from a Q8_0 row table (Motif-3 token embedding). */
int ds4_gpu_embed_tokens_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd);

/* Token-table gathers without hyper-connection replication. CUDA accepts
 * F32/F16/BF16, Q8_0/Q4_K/Q6_K and PQ2_0; writes F32 rows and zeroes invalid
 * token ids in the batched form. Metal has its own format capability gate. */
int ds4_gpu_embed_token_quant_tensor(
        ds4_gpu_tensor *out,
        const void       *model_map,
        uint64_t          model_size,
        uint64_t          weight_offset,
        uint32_t          weight_type,
        uint32_t          n_vocab,
        uint32_t          token,
        uint32_t          n_embd);

int ds4_gpu_embed_tokens_quant_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *tokens,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                weight_type,
        uint32_t                n_vocab,
        uint32_t                n_tokens,
        uint32_t                n_embd);

int ds4_gpu_indexer_score_one_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_head,
        uint32_t                head_dim,
        float                   scale,
        /* PC5 micro-pilot: max-grid + bounds-check substrate params.
         *   n_comp_max -- session-stable per-layer comp_cap (upper bound
         *                  on n_comp).  Pass 0 to opt out (legacy n_comp
         *                  grid; decode2-exact + Metal stub).
         *   il         -- layer index; pass UINT32_MAX for legacy path.
         * When both are set, the CUDA backend launches the _direct
         * kernel with grid = n_comp_max and the kernel reads the runtime
         * count from ls->n_index_comp (PC3 substrate field).  Set the
         * env var DS4_CUDA_PC5_LEGACY_GRID=1 to force the legacy path
         * for A/B perf measurement. */
        uint32_t                n_comp_max,
        uint32_t                il,
        /* P2 Inc3: optional packed FP4 indexer mirror (g->layer_index_comp_
         * cache_fp4[il] / layer_index_comp_scale[il]); the CUDA _direct kernel
         * reads it bit-identically and arms the read tripwire.  NULL = F32
         * (Metal accepts + ignores). */
        ds4_gpu_tensor       *index_fp4,
        ds4_gpu_tensor       *index_scale);

int ds4_gpu_indexer_scores_prefill_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale,
        /* P2 Inc3b: optional packed FP4 indexer mirror (NULL = F32; Metal
         * accepts + ignores).  Prefill uses the WMMA tile readers. */
        ds4_gpu_tensor       *index_fp4,
        ds4_gpu_tensor       *index_scale);

int ds4_gpu_indexer_scores_decode_batch_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        float                   scale,
        /* Phase 2 Step 4b: per-seq index_comp bank stride + optional
         * per-row positions[]/seq_id[] (NULL = single seq, bit-exact). */
        uint32_t                comp_cap,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id,
        /* FE1: bank id when the caller proves the batch is ONE bank's
         * consecutive-position run (admission chunks); the CUDA backend then
         * serves the scores on the serial WMMA path through a bank-offset
         * view.  UINT32_MAX = no claim (per-row kernel, bit-exact). */
        uint32_t                single_bank,
        /* P2 Inc3b: optional packed FP4 indexer mirror (NULL = F32; Metal
         * accepts + ignores).  multiseq + WMMA readers decode it. */
        ds4_gpu_tensor       *index_fp4,
        ds4_gpu_tensor       *index_scale,
        /* v0.3 V5D: indexer-Q QAT block scales ([n_tokens, 64, 4] F32 --
         * the scale-only emit of ds4_gpu_dsv4_indexer_qat_tensor).  Non-NULL
         * routes the CUDA multiseq scores onto the WMMA V5D tile kernel
         * (3.97x); NULL = legacy scalar per-row kernel.  Metal accepts +
         * ignores. */
        ds4_gpu_tensor       *q_block_scale);

int ds4_gpu_indexer_topk_tensor(
        ds4_gpu_tensor       *selected,
        const ds4_gpu_tensor *scores,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k,
        /* PC5: max-grid + substrate params for captured-decode safety.
         * When il_for_decode1 < DS4_LAYER_SCALARS_COUNT, the CUDA backend
         * picks kernel specialization by n_comp_max (capture-stable) and
         * the kernel reads the live count from g_layer_dev[il].n_index_comp
         * at execute time -- closes the "live score producer, stale top-k
         * consumer" capture bug.  Decode-body caller passes (g->layer_comp_cap[il],
         * il); every other caller (prefill, decode2-exact, output-head
         * vocab top-k, Metal stub) passes (0, UINT32_MAX) for legacy. */
        uint32_t                n_comp_max,
        uint32_t                il_for_decode1);

/* v0.5 inc-13a: combined score+select for eager prefill chunks at all
 * depths (exact CUDA mxf4 coarse + exact top-512 over f32 rows; the
 * inc-5/inc-7 pool+rescore chain is retired).  When it engages it writes
 * F32 score rows into the scores scratch plus the top-512 selected ids
 * (stream-tier byte order, 0xFFFFFFFF sentinels) and sets *engaged = 1;
 * the caller must then SKIP the classic scores+topk pair.  *engaged = 0
 * means fall through (scores scratch untouched).  Returns 0 only on a
 * launch error.  Never engages inside stream capture, without the FP4
 * indexer mirror, at n_comp < 1024 or n_tokens < 32, or on non-sm_121a
 * builds; escape hatch DS4_CUDA_NO_INDEXER_MXF4.  single_bank/comp_cap
 * mirror the FE1 bank-view convention of the scores entry (UINT32_MAX/0 =
 * no bank indirection).  v0.5 inc-13a.2: q_codes/q_scale4 carry the
 * producer-emitted QAT mirror of q (64 B nibble codes + 4 F32 pow2 block
 * scales per (token, head) row, the ds4_gpu_dsv4_indexer_qat_tensor
 * mirror layout); when both are present the chain stages Q straight from
 * the mirror and the internal re-quant launch (plus its full F32 re-read
 * of q) is skipped -- bit-identical coarse inputs by the QAT emit
 * construction.  NULL/NULL = internal re-quant (legacy); escape hatch
 * DS4_CUDA_NO_INDEXER_QMIRROR forces the legacy path for twin gates.
 * Metal: stub, never engages. */
int ds4_gpu_indexer_score_select_prefill_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                top_k,
        float                   scale,
        uint32_t                single_bank,
        uint32_t                comp_cap,
        ds4_gpu_tensor       *index_fp4,
        ds4_gpu_tensor       *index_scale,
        const ds4_gpu_tensor *q_codes,
        const ds4_gpu_tensor *q_scale4,
        int                    *engaged);

/* GPU argmax over n_vocab F32 logits. Writes the winning index as int32 at
 * out_idx[0]. Tie-break: lower index wins (matches host sample_argmax). */
int ds4_gpu_argmax_tensor(
        ds4_gpu_tensor       *out_idx,
        const ds4_gpu_tensor *logits,
        uint32_t                n_vocab);

/* Batched argmax: one winning index per row over a [n_rows x n_vocab] logits
 * tensor.  Writes n_rows int32 ids to out_idx[0..n_rows).  Same tie-break as
 * ds4_gpu_argmax_tensor (larger value, lower index).  Runs on the current
 * stream so it joins the draft command buffer (one end_commands sync covers
 * all rows). */
int ds4_gpu_argmax_rows_tensor(
        ds4_gpu_tensor       *out_idx,
        const ds4_gpu_tensor *logits,
        uint32_t                n_vocab,
        uint32_t                n_rows);

/* DSpark D4.5c on-device Markov refine step: per bank b (0..nb), argmax over
 * (base_logits[(b*B+blk_pos)*vocab + v] + bias[b*vocab + v]) -> cand_out[b].
 * bias = markov_w2 @ markov_w1[prev]; base_logits = the [nb*B, vocab] block output. */
int ds4_gpu_dspark_markov_step_tensor(
        ds4_gpu_tensor       *cand_out,
        const ds4_gpu_tensor *base_logits,
        uint32_t                blk_pos,
        uint32_t                B,
        const ds4_gpu_tensor *bias,
        uint32_t                vocab,
        uint32_t                nb);

/* Pack selected DSpark capture rows into a contiguous [n_rows x row_floats]
 * scratch tensor.  src_rows is an int32 device tensor of source row indices. */
int ds4_gpu_dspark_gather_concat_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *src,
        const ds4_gpu_tensor *src_rows,
        uint32_t                n_rows,
        uint32_t                row_floats);

int ds4_gpu_dsv4_topk_mask_tensor(
        ds4_gpu_tensor       *mask,
        const ds4_gpu_tensor *topk,
        uint32_t                n_comp,
        uint32_t                n_tokens,
        uint32_t                top_k);

/* =========================================================================
 * Dense Projections, Norms, RoPE, and KV Rounding.
 * =========================================================================
 *
 * The graph uses these primitives for Q/KV projections, HC/output projections,
 * attention output projections, and DS4's tail-only RoPE.
 */

int ds4_gpu_matmul_q8_0_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* The batch warp8 Q8_0 path for a K the shared dispatcher will not take
 * (Gemma's dense down, K = 2112). Same result class; the token sequence is
 * the gate. */
int ds4_gpu_matmul_q8_0_dense_batch(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_q4_K_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Prism PQ2_0 (ternary Bonsai): 128 values per block, one fp16 scale plus
 * 32 code bytes, levels -d/0/+d/+2d.  Every Bonsai matmul weight ships in
 * this type; in_dim must be a multiple of 256. */
int ds4_gpu_matmul_pq2_0_tensor(
        ds4_gpu_tensor       *out,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              in_dim,
        uint64_t              out_dim,
        const ds4_gpu_tensor *x,
        uint64_t              n_tok);

/* Folded-weight activation transform (Prism Bonsai).  A folded export stores
 * the matmul weights in the rotated basis, so the runtime rotates the
 * activation instead: a' = H_bs(s * a) on every folded matmul input, and
 * x = s * H_bs(z) when a token-embedding row is read back.  `gdn` applies the
 * tiled-to-grouped head reorder first (the ssm_out projection). */
int ds4_gpu_qwen35_fold_forward_tensor(
        ds4_gpu_tensor       *x,
        uint32_t              n,
        uint32_t              n_tok,
        uint32_t              block_size,
        const ds4_gpu_tensor *signs,
        uint32_t              gdn,
        uint32_t              hd,
        uint32_t              nk,
        uint32_t              rep);

int ds4_gpu_qwen35_fold_inverse_tensor(
        ds4_gpu_tensor       *x,
        uint32_t              n,
        uint32_t              n_tok,
        uint32_t              block_size,
        const ds4_gpu_tensor *signs);

/* bf16 weight against a float activation, f32 accumulation: the decode form
 * the two gated-delta-net scalars need (the tree's bf16 matmul rounds the
 * activation to bf16, which this family's checkpoint does not store). */
int ds4_gpu_qwen35_matvec_bf16_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              in_dim,
        uint32_t              out_dim,
        uint32_t              n_tokens);

/* Gated output norm of the linear (gdn) layer, silu-gated as this family
 * applies it; z holds n_tok rows of H*D and the gamma is lin_norm (D floats). */
int ds4_gpu_qwen35_gdn_out_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *z,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 eps);
/* Per-head q (+ raw gate) and k (norm + partial rope) prep with the v store;
 * the k/v caches are fp16 [cap][n_head_kv][head_dim].  pos3 holds four
 * positions per cached row, all the same value in a text-only model. */
int ds4_gpu_qwen35_attn_prep_tensor(
        ds4_gpu_tensor       *q,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *k_cache,
        ds4_gpu_tensor       *v_cache,
        const ds4_gpu_tensor *qg,
        const ds4_gpu_tensor *kp,
        const ds4_gpu_tensor *vp,
        const ds4_gpu_tensor *pos3,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              q_norm_offset,
        uint64_t              k_norm_offset,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim,
        uint32_t              n_rot,
        uint32_t              pos0,
        uint32_t              cache_cap,
        float                 rope_base,
        float                 eps);

/* Dense grouped-query attention and the gated delta-net stages, shared by the
 * Bonsai graph with the same kernels the sibling tree runs for its qwen4
 * family: qwen4* names are kept so the port and its tests stay hunk-for-hunk
 * with that source.  See cuda/qwen35_attn_gdn.cuh. */
int ds4_gpu_qwen4_conv_stream_tensor(
        ds4_gpu_tensor       *x,
        ds4_gpu_tensor       *history,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              n_chan,
        uint32_t              kernel,
        bool                  activate);
int ds4_gpu_qwen4_gdn_prep_tensor(
        ds4_gpu_tensor       *qkv,
        ds4_gpu_tensor       *a,
        ds4_gpu_tensor       *b,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              a_offset,
        uint64_t              bias_offset,
        uint32_t              n_tokens,
        uint32_t              n_k_head,
        uint32_t              n_v_head,
        uint32_t              head_dim);
int ds4_gpu_qwen4_gdn_scan_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        const ds4_gpu_tensor *qkv,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t              n_tokens,
        uint32_t              n_k_head,
        uint32_t              n_v_head,
        uint32_t              head_dim,
        ds4_gpu_tensor       *snap,
        uint32_t              snap_token,
        ds4_gpu_tensor       *snap2,
        uint32_t              snap2_token);
int ds4_gpu_qwen4_gdn_out_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *z,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              head_dim,
        float                 eps);
int ds4_gpu_qwen4_attn_decode_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *k_cache,
        const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *counts,
        ds4_gpu_tensor       *partial,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim,
        uint32_t              pos0,
        bool                  sparse,
        uint32_t              stride,
        float                 scale);
int ds4_gpu_qwen4_attn_tokentile_available(
        const ds4_gpu_tensor *k_cache,
        const ds4_gpu_tensor *v_cache,
        uint32_t              n_tokens,
        uint32_t              n_head,
        uint32_t              n_head_kv,
        uint32_t              head_dim);

int ds4_gpu_matmul_q8_0_top2_tensor(
        ds4_gpu_tensor       *top2,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x);

int ds4_gpu_matmul_q8_0_top2_and_logits_n2_tensor(
        ds4_gpu_tensor       *row0_top2,
        ds4_gpu_tensor       *row1_logits,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x2);

int ds4_gpu_matmul_q8_0_candidates_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *candidate_ids,
        uint32_t                candidate_count,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x);

int ds4_gpu_q8_0_row_group_norms_tensor(
        ds4_gpu_tensor       *row_group_norms,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        uint32_t                group_count);

ds4_gpu_tensor *ds4_gpu_imported_q8_0_row_group_norms_tensor(
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        uint32_t                group_count);

int ds4_gpu_matmul_q8_0_candidate_certify_tensor(
        ds4_gpu_tensor       *result,
        const ds4_gpu_tensor *row_group_norms,
        const ds4_gpu_tensor *candidate_ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint32_t                group_count);

int ds4_gpu_matmul_q8_0_pair_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight0_offset,
        uint64_t                weight1_offset,
        uint64_t                in_dim,
        uint64_t                out0_dim,
        uint64_t                out1_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Raw Q8 GLM shared decode only. 1=success, 0=refusal, -1=launch failure. */
int ds4_gpu_glm53_shared_q8(ds4_gpu_tensor *mid, const void *model_map,
        uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
        uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, float clamp);

int ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        float                   clamp);

int ds4_gpu_matmul_f16_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Motif mHC/control projections keep checkpoint BF16 weights and BF16
 * activations while accumulating the GEMM in FP32. */
int ds4_gpu_matmul_bf16_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* Native reduction used when recurrent decode must keep N=1 and N=2
 * arithmetic identical. */
/* Round n f32 values into BF16.  Used when several BF16 GEMMs share one
 * activation so the convert runs once. */
int ds4_gpu_f32_to_bf16(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *in,
        uint64_t                n);

/* BF16 GEMM over an activation already stored as BF16 (no conversion). */
int ds4_gpu_matmul_bf16_input_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x_bf16,
        uint64_t                n_tok);

int ds4_gpu_matmul_bf16_stable_rows_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_bf16_stable_rows_pair_tensor(
        ds4_gpu_tensor       *out_a,
        ds4_gpu_tensor       *out_b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_a_offset,
        uint64_t                weight_b_offset,
        uint64_t                in_dim,
        uint64_t                out_a_dim,
        uint64_t                out_b_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

/* P3-Inc1: f16 matmul with the input rms_norm folded into the activation
 * convert (f16 activations bit-identical to the unfused rms_norm_plain +
 * f32_to_f16 chain).  Returns 0 with `out` untouched on any precondition
 * miss (fold disabled, cuBLAS unavailable, n_tok at or below the native-f16
 * tier); the caller must then run the unfused chain. */
int ds4_gpu_matmul_f16_rms_fold_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        float                   norm_eps);

/* P3-Inc2: f16 matmul on pre-converted f16 activations (see
 * ds4_gpu_hc_expand_rmsf16_split_tensor, which emits them).  Returns 0 with
 * `out` untouched on any precondition miss. */
int ds4_gpu_matmul_f16_preconv_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *xh,
        uint64_t                n_tok);

/* v0.5 inc-11 F1: shared f16 activation mirror.  ..._preconv_ready says
 * whether the cublas f16 tier (the only tier that converts) would serve
 * n_tok -- fill a shared mirror only then.  ..._f32_to_f16_tensor fills it
 * with the SAME kernel the f16 helper uses per call (bit-identical values).
 * Both are CUDA-only; Metal returns 0 and callers keep the classic helper. */
int ds4_gpu_matmul_f16_preconv_ready(uint64_t n_tok);
int ds4_gpu_f32_to_f16_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *src,
        uint64_t                count);

int ds4_gpu_matmul_f16_pair_tensor(
        ds4_gpu_tensor       *out_a,
        ds4_gpu_tensor       *out_b,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_a_offset,
        uint64_t                weight_b_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_f32_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_matmul_f32_stable_rows_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_repeat_hc_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *row,
        uint32_t                n_embd,
        uint32_t                n_hc);

/* Batched repeat_hc: for each of n_rows embd-vectors in `rows` ([n_rows x
 * n_embd]), broadcast it into n_hc consecutive copies, writing
 * [n_rows x n_hc x n_embd] to `out` (row-major). */
int ds4_gpu_repeat_hc_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *rows,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_rows);

int ds4_gpu_rms_norm_plain_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t                n,
        float                   eps);

int ds4_gpu_rms_norm_plain_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

int ds4_gpu_rms_norm_weight_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        float                   eps);

int ds4_gpu_rms_norm_weight_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

/* Qwen3.8-Flash-Next uses a zero-centred RMSNorm: each hidden-size group is
 * normalized independently and multiplied by (1 + weight), not weight.
 * Checkpoint/converter policy keeps these numerical weights in F32 even when
 * the surrounding projections are BF16 or quantized. */
int ds4_gpu_qwen4exp_group_rms_norm_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                width,
        uint32_t                group_size,
        uint32_t                rows,
        float                   eps);

/* QSA head norms share one group_size-wide learned vector across every
 * query/key head, unlike hyper-connection norms whose learned vector spans
 * the full width. */
/* Grouped RMSNorm that also stores the BF16 copy its GEMM consumers read. */
int ds4_gpu_qwen4exp_group_rms_norm_rows_bf16_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *out_bf16,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                width,
        uint32_t                group_size,
        uint32_t                rows,
        float                   eps);

int ds4_gpu_qwen4exp_shared_group_rms_norm_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                width,
        uint32_t                group_size,
        uint32_t                rows,
        float                   eps);

/* Hyper-connection elementwise stages from Qwen4ExpTextGatedResidual.
 * Projection GEMMs stay on ds4_gpu_matmul_bf16_tensor; these entries preserve
 * the model-specific divisions, sigmoid/SiLU transforms, four-lane mean, and
 * residual injection without borrowing DeepSeek/Motif HC semantics. */
int ds4_gpu_qwen4exp_hc_down_silu_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *projected,
        uint64_t                count,
        uint32_t                hc_count);

int ds4_gpu_qwen4exp_hc_mix_inject_tensor(
        ds4_gpu_tensor       *mixed,
        ds4_gpu_tensor       *injection,
        const ds4_gpu_tensor *normed,
        const ds4_gpu_tensor *mix_logits,
        const ds4_gpu_tensor *inject_logits,
        uint32_t                rows,
        uint32_t                hidden_size,
        uint32_t                hc_count);

int ds4_gpu_qwen4exp_hc_residual_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *hyper_input,
        const ds4_gpu_tensor *block_output,
        const ds4_gpu_tensor *injection,
        uint32_t                rows,
        uint32_t                hidden_size,
        uint32_t                hc_count);

/* Fused batched hyper-connection mix (prefill rows).  The norm stores the
 * BF16 rows plus one scale per [row, lane]; the SiLU stores a BF16 twin of
 * the low-rank rows; the mix kernel forms the mix_up logits on the tensor
 * cores and applies the sigmoid mix on the normalised value recomputed from
 * the hyper input, so neither the F32 normalised rows nor the F32 logits
 * round-trip memory.  Kill switch: DS4_QWEN_HC_NO_FUSED_MIX. */
int ds4_gpu_qwen4exp_group_rms_norm_rows_bf16_scale_tensor(
        ds4_gpu_tensor       *out_bf16,
        ds4_gpu_tensor       *scales,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                width,
        uint32_t                group_size,
        uint32_t                rows,
        float                   eps);

/* Residual of one sub-layer fused with the next sub-layer's norm: writes
 * the new hyper state once and derives the BF16 rows + scales from the
 * values still in registers (bit-identical to residual then norm). */
int ds4_gpu_qwen4exp_hc_residual_norm_bf16_scale_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *out_bf16,
        ds4_gpu_tensor       *scales,
        const ds4_gpu_tensor *hyper_input,
        const ds4_gpu_tensor *block_output,
        const ds4_gpu_tensor *injection,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                width,
        uint32_t                group_size,
        uint32_t                rows,
        float                   eps);

int ds4_gpu_qwen4exp_hc_down_silu_bf16_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *out_bf16,
        const ds4_gpu_tensor *projected,
        uint64_t                count,
        uint32_t                hc_count);

int ds4_gpu_qwen4exp_hc_injection_tensor(
        ds4_gpu_tensor       *injection,
        const ds4_gpu_tensor *inject_logits,
        uint32_t                rows,
        uint32_t                hc_count);

void ds4_gpu_qwen4exp_hc_mix_fused_override(int mode);

int ds4_gpu_qwen4exp_hc_mix_fused_applies(
        uint32_t                hidden_size,
        uint32_t                hc_count,
        uint32_t                lowrank);

int ds4_gpu_qwen4exp_hc_mix_fused_tensor(
        ds4_gpu_tensor       *mixed,
        const ds4_gpu_tensor *hyper_input,
        const ds4_gpu_tensor *scales,
        const ds4_gpu_tensor *low_bf16,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                norm_offset,
        uint64_t                up_offset,
        uint32_t                rows,
        uint32_t                hidden_size,
        uint32_t                hc_count,
        uint32_t                lowrank);

/* SSD PLE compute stages. The gather subsystem writes raw BF16 rows into a
 * device tensor; the first entry promotes that bounded output to DS4's F32
 * activation representation. The gate implements Qwen's dot/sqrt/sigmoid
 * rule. The convolution owns a channel-major [width, state_len] F32 state and
 * updates it only after producing the complete causal chunk. */
int ds4_gpu_qwen4exp_bf16_to_f32_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *input_bf16,
        uint64_t                count);

int ds4_gpu_qwen4exp_ple_gate_tensor(
        ds4_gpu_tensor       *gated_value,
        ds4_gpu_tensor       *transformed_gate,
        const ds4_gpu_tensor *key_normed,
        const ds4_gpu_tensor *query_normed,
        const ds4_gpu_tensor *value,
        uint32_t                rows,
        uint32_t                hidden_size,
        uint32_t                hc_count);

int ds4_gpu_qwen4exp_ple_conv_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        const ds4_gpu_tensor *input,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                rows,
        uint32_t                width,
        uint32_t                kernel_size,
        uint32_t                dilation);

/* Qwen3.8 Gated DeltaNet stages. The convolution cache is channel-major
 * [conv_dim, kernel_size] (four slots in the production model), matching the
 * official cache representation. The recurrent state is F32
 * [value_heads, head_dim, head_dim] and is updated in place in token order.
 * Control conversion accepts beta==b and g==a for scratch reuse. */
int ds4_gpu_qwen4exp_gdn_conv_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        const ds4_gpu_tensor *input,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                rows,
        uint32_t                width,
        uint32_t                kernel_size);

int ds4_gpu_qwen4exp_gdn_controls_tensor(
        ds4_gpu_tensor       *beta,
        ds4_gpu_tensor       *g,
        const ds4_gpu_tensor *b,
        const ds4_gpu_tensor *a,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                a_log_offset,
        uint64_t                dt_bias_offset,
        uint32_t                rows,
        uint32_t                value_heads);

int ds4_gpu_qwen4exp_gdn_recurrent_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        const ds4_gpu_tensor *mixed_qkv,
        const ds4_gpu_tensor *beta,
        const ds4_gpu_tensor *g,
        uint32_t                rows,
        uint32_t                key_heads,
        uint32_t                value_heads,
        uint32_t                head_dim);

/* Two-row MTP verify support: the checkpoint variants also write the state
 * as it stands after checkpoint_row (recurrent) / checkpoint_rows rows
 * (convolutions) into a second buffer of the same shape. */
int ds4_gpu_qwen4exp_gdn_recurrent_checkpoint_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        ds4_gpu_tensor       *checkpoint,
        uint32_t                checkpoint_row,
        const ds4_gpu_tensor *mixed_qkv,
        const ds4_gpu_tensor *beta,
        const ds4_gpu_tensor *g,
        uint32_t                rows,
        uint32_t                key_heads,
        uint32_t                value_heads,
        uint32_t                head_dim);

int ds4_gpu_qwen4exp_gdn_conv_checkpoint_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        ds4_gpu_tensor       *checkpoint,
        uint32_t                checkpoint_rows,
        const ds4_gpu_tensor *input,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                rows,
        uint32_t                width,
        uint32_t                kernel_size);

int ds4_gpu_qwen4exp_ple_conv_checkpoint_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state,
        ds4_gpu_tensor       *checkpoint,
        uint32_t                checkpoint_rows,
        const ds4_gpu_tensor *input,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                rows,
        uint32_t                width,
        uint32_t                kernel_size,
        uint32_t                dilation);

int ds4_gpu_qwen4exp_gdn_recurrent_bank2_tensor(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *state0,
        const ds4_gpu_tensor *mixed_qkv0,
        const ds4_gpu_tensor *beta0,
        const ds4_gpu_tensor *g0,
        ds4_gpu_tensor       *out1,
        ds4_gpu_tensor       *state1,
        const ds4_gpu_tensor *mixed_qkv1,
        const ds4_gpu_tensor *beta1,
        const ds4_gpu_tensor *g1,
        uint32_t                rows,
        uint32_t                key_heads,
        uint32_t                value_heads,
        uint32_t                head_dim);

int ds4_gpu_qwen4exp_gdn_gated_rms_norm_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *core,
        const ds4_gpu_tensor *z,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                rows,
        uint32_t                value_heads,
        uint32_t                head_dim,
        float                   eps);

/* Qwen Sparse Attention (QSA) text path. These entries preserve the
 * reference's four-token index blocks, score-sorted selection converted back
 * to ascending token order, first-dimension half-split RoPE, GQA KV mapping,
 * and sigmoid output gate. Caches and activations are F32 in this
 * correctness-first implementation; packed storage is a later optimization. */
int ds4_gpu_qwen4exp_qsa_split_index_tensor(
        ds4_gpu_tensor       *query,
        ds4_gpu_tensor       *raw_key_cache,
        const ds4_gpu_tensor *qk,
        uint32_t                rows,
        uint32_t                pos0,
        uint32_t                cache_cap,
        uint32_t                q_heads,
        uint32_t                head_dim);

int ds4_gpu_qwen4exp_qsa_split_q_gate_tensor(
        ds4_gpu_tensor       *query,
        ds4_gpu_tensor       *gate,
        const ds4_gpu_tensor *projected,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                head_dim);

int ds4_gpu_qwen4exp_rope_tensor(
        ds4_gpu_tensor *x,
        uint32_t          rows,
        uint32_t          heads,
        uint32_t          head_dim,
        uint32_t          rotary_dim,
        uint32_t          pos0,
        float             freq_base,
        float             scale_factor,
        uint32_t          n_ctx_orig);

int ds4_gpu_qwen4exp_mrope_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *positions,
        uint32_t              rows,
        uint32_t              heads,
        uint32_t              head_dim,
        uint32_t              rotary_dim,
        uint32_t              pos0,
        float                 freq_base,
        float                 scale_factor,
        uint32_t              n_ctx_orig);

int ds4_gpu_qwen4exp_qsa_pool_blocks_tensor(
        ds4_gpu_tensor       *pooled_cache,
        const ds4_gpu_tensor *raw_key_cache,
        const ds4_gpu_tensor *positions,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                norm_weight_offset,
        uint32_t                first_block,
        uint32_t                raw_block0, /* block of raw_key_cache's first row */
        uint32_t                n_blocks,
        uint32_t                block_cap,
        uint32_t                ratio,
        uint32_t                head_dim,
        uint32_t                rotary_dim,
        float                   freq_base,
        float                   scale_factor,
        uint32_t                n_ctx_orig,
        float                   eps);

int ds4_gpu_qwen4exp_qsa_block_scores_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *pooled_cache,
        uint32_t                rows,
        uint32_t                pos0,
        uint32_t                max_blocks,
        uint32_t                q_heads,
        uint32_t                head_dim,
        uint32_t                ratio);

int ds4_gpu_qwen4exp_qsa_expand_selection_tensor(
        ds4_gpu_tensor       *tokens,
        ds4_gpu_tensor       *counts,
        const ds4_gpu_tensor *selected_blocks,
        uint32_t                rows,
        uint32_t                pos0,
        uint32_t                max_blocks,
        uint32_t                topk_blocks,
        uint32_t                ratio,
        uint32_t                token_budget);

int ds4_gpu_qwen4exp_qsa_store_kv_tensor(
        ds4_gpu_tensor       *k_cache,
        ds4_gpu_tensor       *v_cache,
        const ds4_gpu_tensor *key,
        const ds4_gpu_tensor *value,
        uint32_t                rows,
        uint32_t                pos0,
        uint32_t                cache_cap,
        uint32_t                kv_heads,
        uint32_t                head_dim);

int ds4_gpu_qwen4exp_qsa_attention_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *score_scratch,
        const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *k_cache,
        const ds4_gpu_tensor *v_cache,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *counts,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                kv_heads,
        uint32_t                head_dim,
        uint32_t                selected_cap,
        uint32_t                cache_cap);

/* Qwen4Exp embedded vision tower.  The public runtime keeps image decoding on
 * the host; these small entries cover only operations not already expressible
 * through the existing BF16/Q8 matrix helpers. */
int ds4_gpu_qwen4exp_vision_patch_position_tensor(
        ds4_gpu_tensor       *hidden,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              patch_bias_offset,
        uint64_t              position_weight_offset,
        uint32_t              position_type, /* GGUF Q8_0 or BF16 */
        const ds4_gpu_tensor *position_indices,
        const ds4_gpu_tensor *position_weights,
        uint32_t              rows,
        uint32_t              hidden_dim);
int ds4_gpu_qwen4exp_vision_layernorm_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *in,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint64_t              bias_offset,
        uint32_t              rows,
        uint32_t              dim,
        float                 eps);
int ds4_gpu_qwen4exp_vision_qkv_rope_tensor(
        ds4_gpu_tensor       *qkv,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              bias_offset,
        const ds4_gpu_tensor *height_positions,
        const ds4_gpu_tensor *width_positions,
        uint32_t              rows,
        uint32_t              heads,
        uint32_t              head_dim,
        float                 freq_base);
int ds4_gpu_qwen4exp_vision_attention_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *qkv,
        const ds4_gpu_tensor *segment_start,
        const ds4_gpu_tensor *segment_end,
        uint32_t              rows,
        uint32_t              heads,
        uint32_t              head_dim);
int ds4_gpu_qwen4exp_vision_bias_gelu_tensor(
        ds4_gpu_tensor *x,
        const void     *model_map,
        uint64_t        model_size,
        uint64_t        bias_offset,
        uint32_t        rows,
        uint32_t        dim,
        int             tanh_approx);
int ds4_gpu_qwen4exp_vision_bias_residual_tensor(
        ds4_gpu_tensor       *residual,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              bias_offset,
        uint32_t              rows,
        uint32_t              dim);
int ds4_gpu_qwen4exp_vision_bias_tensor(
        ds4_gpu_tensor *x,
        const void     *model_map,
        uint64_t        model_size,
        uint64_t        bias_offset,
        uint32_t        rows,
        uint32_t        dim);

/* CUDA prefill producer: writes the same f32 RMS-norm result as the classic
 * rows entry and, when profitable, also publishes its exact internal Q8_1
 * activation mirror for following dense/MoE consumers.  The optimization is
 * transparent: unsupported widths/backends and the runtime kill switch still
 * produce the classic f32 output. */
int ds4_gpu_rms_norm_weight_rows_q8_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

/* v0.5 inc-12c: dual-emit variant -- out gets the identical f32 result and
 * out_f16 the __float2half of the same value (bit-identical to running the
 * classic entry followed by a f32->f16 convert launch).  Returns 0 with both
 * outputs untouched on decline (Metal declines always); the caller falls
 * back to the classic entry + convert. */
int ds4_gpu_rms_norm_weight_rows_f16_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *out_f16,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                rows,
        float                   eps);

/* emit_q81 (M2-Inc2a, CUDA decode rows==1 only): nonzero additionally emits
 * q8_1 codes of the q row in-kernel and hands them to the next mmvq consumer
 * (q_b), eliding its quantize prelude; ignored elsewhere/on Metal. */
int ds4_gpu_dsv4_qkv_rms_norm_rows_tensor(
        ds4_gpu_tensor       *q_out,
        const ds4_gpu_tensor *q,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                q_weight_offset,
        uint32_t                q_n,
        ds4_gpu_tensor       *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t                kv_weight_offset,
        uint32_t                kv_n,
        uint32_t                rows,
        float                   eps,
        uint32_t                emit_q81);

int ds4_gpu_head_rms_norm_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        float             eps);

/* Opp C Phase 1A: batched form.  Same mirror semantics as the row variant
 * below -- pass codes_mirror / scale_mirror NULL on Metal and at sites
 * that do not feed the FP8 mirror (e.g. raw KV, working batch_kv,
 * indexer cache).  When non-NULL the kernel writes packed codes + scales
 * + FP32 rotary tail for rows [0..n_tok).  Callers that want to mirror
 * into the MIDDLE of the per-layer mirror buffer pass tensor views at
 * the matching row offsets. */
int ds4_gpu_dsv4_fp8_kv_quantize_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          head_dim,
        uint32_t          n_rot,
        ds4_gpu_tensor *codes_mirror,
        ds4_gpu_tensor *scale_mirror);

/* R1 row-variant (Step 4c R1' migration to layer-scalars substrate):
 * writes one row of `base` at the index taken from the per-layer device
 * array g_layer_dev[il].comp_row.  Replaces the (transient view, n_tok=1)
 * form used in the decode-time compressor emit path so the captured
 * kernel-node arg list bakes a stable base pointer + a per-layer baked
 * ls pointer, not a per-token row pointer.  The shim computes the
 * per-layer ls = &g_layer_dev[il] internally.  See plan doc R1 + sec
 * 15.4. */
/* Opp C Phase 1A: when DS4_CUDA_FP8_KV is enabled, `codes_mirror` and
 * `scale_mirror` are the per-layer packed FP8 mirror tensors
 * (g->layer_comp_cache_fp8[il] / g->layer_comp_scale[il]); the kernel
 * writes the 1-byte E4M3 codes + per-64-lane scales + FP32 rotary tail to
 * those buffers in addition to its existing in-place FP32 quantisation of
 * `base`.  Pass NULL for both when the feature is disabled; the buffers
 * stay NULL through the layer-graph key for stable capture/replay. */
/* C1 (cont capture): optional `src` override for the fp8/fp4-primary
 * continuous path, where the F32 emit lands in a shared scratch row 0
 * (the bank's F32 cache page is write-dead and never mapped).  When src
 * is non-NULL the kernel does its in-place F32 round-trip on src row 0
 * and writes the packed mirror rows at g_layer_dev[il].comp_row as
 * before -- base may then be NULL.  NULL src = row addressed inside
 * `base` (serial decode path, unchanged). */
int ds4_gpu_dsv4_fp8_kv_quantize_row_tensor(
        ds4_gpu_tensor *base,
        uint32_t          head_dim,
        uint32_t          n_rot,
        /* C2 Inc2: row source select.  row_table=0 -> the per-layer
         * substrate row &g_layer_dev[il].comp_row (serial captured decode;
         * row_idx ignored).  row_table=1 -> the per-ROW emit-row table
         * entry (row_idx, il), whose published value carries bank base +
         * within-step ordering (cont capture steps). */
        uint32_t          row_idx,
        uint32_t          il,
        int               row_table,
        ds4_gpu_tensor *codes_mirror,
        ds4_gpu_tensor *scale_mirror,
        ds4_gpu_tensor *src);

/* P2 Inc2b: expand packed FP8 rows back to FP32 -- the exact inverse of the
 * quantize encode (each lane reconstructs bit-identically to what the
 * attention-side fp8_kv_read returns).  `codes`/`scale` are views positioned
 * at the first row to expand; `dst` receives rows [0..n_rows) densely.  Used
 * by the fp8-primary paths that still need an F32 image of stored rows:
 * checkpoint save, the partial-fork boundary-row stash, and the MTP
 * committed-context host read.  CUDA only -- Metal never stores FP8 and its
 * stub fails loudly. */
int ds4_gpu_dsv4_fp8_kv_dequant_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *codes,
        const ds4_gpu_tensor *scale,
        uint32_t                n_rows,
        uint32_t                head_dim);

/* P2 Inc3: when DS4_CUDA_FP4_INDEX is enabled, `codes_mirror`/`scale_mirror`
 * are the per-layer packed FP4 indexer mirror tensors
 * (g->layer_index_comp_cache_fp4[il] / g->layer_index_comp_scale[il]); the QAT
 * kernel writes the 4-bit e2m1 codes (64 B/row) + per-32-lane block scales
 * (16 B/row) in addition to its in-place F32 quantisation.  Both NULL when the
 * feature is off (Metal always passes NULL). */
int ds4_gpu_dsv4_indexer_qat_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_rows,
        uint32_t          head_dim,
        ds4_gpu_tensor *codes_mirror,
        ds4_gpu_tensor *scale_mirror);

/* R1 row-variant (Step 4c R1' + C2 Inc2): writes one row of `base` at the
 * index taken from the per-ROW emit-row table entry (row_idx, il).
 * C1 (cont capture): `src` override mirrors fp8_kv_quantize_row_tensor --
 * non-NULL src = F32 work on src row 0, packed mirror rows at the table
 * row, base may be NULL. */
int ds4_gpu_dsv4_indexer_qat_row_tensor(
        ds4_gpu_tensor *base,
        uint32_t          head_dim,
        uint32_t          row_idx,
        uint32_t          il,
        int               row_table,
        ds4_gpu_tensor *codes_mirror,
        ds4_gpu_tensor *scale_mirror,
        ds4_gpu_tensor *src);

/* P2 Inc3: expand packed FP4 indexer rows back to F32 -- exact inverse of the
 * encode (bit-identical to indexer_fp4_read).  `codes`/`scale` are views at
 * the first row to expand; `dst` receives rows [0..n_rows) densely (head_dim
 * 128).  Used by the fp4-primary host paths (checkpoint save, partial-fork
 * boundary stash, MTP committed read).  CUDA only -- Metal stub fails loud. */
int ds4_gpu_dsv4_indexer_fp4_dequant_tensor(
        ds4_gpu_tensor       *dst,
        const ds4_gpu_tensor *codes,
        const ds4_gpu_tensor *scale,
        uint32_t                n_rows,
        uint32_t                head_dim);

/* P2 Inc3b: pack already-committed F32 index rows into the packed FP4 mirror
 * (no Hadamard -- the input is the post-QAT committed value).  Rewrites `x`
 * with the reconstructed value too, so F32 and codes stay consistent.  Used by
 * session load to refresh a stale mirror.  CUDA only -- Metal stub fails loud. */
int ds4_gpu_dsv4_indexer_fp4_encode_tensor(
        ds4_gpu_tensor       *x,
        ds4_gpu_tensor       *codes,
        ds4_gpu_tensor       *scale,
        uint32_t                n_rows,
        uint32_t                head_dim);

/* P2 Inc3: 1 when packed FP4 indexer storage is engaged (default ON since
 * v0.2.4; DS4_CUDA_FP4_INDEX=0 disables, VMM guard can refuse). */
int ds4_cuda_fp4_index_enabled(void);

int ds4_gpu_rope_tail_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        uint32_t          n_rot,
        uint32_t          pos0,
        /* Phase 2 Step 2: optional per-row absolute positions (int32 device
         * tensor, n_tok entries).  NULL -> scalar fast-path (pos0 + t). */
        const ds4_gpu_tensor *positions,
        uint32_t          n_ctx_orig,
        bool              inverse,
        float             freq_base,
        float             freq_scale,
        float             ext_factor,
        float             attn_factor,
        float             beta_fast,
        float             beta_slow);

/* Full-layer-graph-capture-compatible variant of the above (Step 3 pilot).
 * Reads pos0 from the device-side decode_scalars struct rather than baking
 * it into the kernel-node argument list.  `scalars` is the opaque pointer
 * returned by ds4_gpu_decode_scalars_device_ptr().  `pos_offset` is added
 * to s->pos0 at execution time (signed; pass 0 for plain decode, pass
 * 1-(int)ratio for the compressor-emit caller).  `pos_stride` matches the
 * inline-pos0 shim's hardcoded 1; pass higher values for batched prefill.
 *
 * Backends that don't implement layer-graph capture provide a stub that
 * still does the right thing numerically (Metal stub computes pos0 on the
 * CPU from the same struct fields).  Returns 1 on success, 0 on failure. */
int ds4_gpu_rope_tail_scalars_tensor(
        ds4_gpu_tensor *x,
        uint32_t          n_tok,
        uint32_t          n_head,
        uint32_t          head_dim,
        uint32_t          n_rot,
        const void       *scalars,
        int32_t           pos_offset,
        uint32_t          pos_stride,
        uint32_t          n_ctx_orig,
        bool              inverse,
        float             freq_base,
        float             freq_scale,
        float             ext_factor,
        float             attn_factor,
        float             beta_fast,
        float             beta_slow);

/* Release decode fused KV finalizer: after the standalone RoPE kernel, this
 * performs DS4's FP8 non-RoPE KV round trip and writes the F16-rounded raw
 * attention cache row in one dispatch. */
int ds4_gpu_kv_fp8_store_raw_tensor(
        ds4_gpu_tensor *kv,
        ds4_gpu_tensor *raw_cache,
        uint32_t          raw_cap,
        uint32_t          row,
        uint32_t          head_dim,
        uint32_t          n_rot,
        /* PC4 (K0): optional device-scalars override.  Decode-time caller
         * passes ds4_gpu_decode_scalars_device_ptr() so the raw-store
         * kernel reads raw_row from g_decode_dev at execution time --
         * capture-safe.  Decode2-exact path passes NULL (kernel uses
         * inline row).  Metal backend ignores the argument. */
        const void       *scalars);

/* Reference/raw-cache primitive kept for prefill and diagnostics.  Decode uses
 * ds4_gpu_kv_fp8_store_raw_tensor unless a diagnostic reference path is
 * explicitly selected by the graph driver. */
int ds4_gpu_store_raw_kv_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                row,
        uint32_t                head_dim,
        /* PC4 (K0): same semantics as the _fp8_store_raw variant above. */
        const void             *scalars);

int ds4_gpu_store_raw_kv_batch_tensor(
        ds4_gpu_tensor       *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t                raw_cap,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                head_dim,
        /* Phase 2 Step 3: optional per-row positions[]/seq_id[] (int32 device
         * tensors, n_tokens entries).  NULL = single-sequence scalar path. */
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id);

/* =========================================================================
 * KV Compression and Attention.
 * =========================================================================
 *
 * Compressed layers maintain rolling score/KV state and append pooled rows at
 * ratio boundaries.  Attention kernels consume raw SWA rows, compressed rows,
 * and optional indexer masks.
 */

/* PC2: row-field selector for ds4_gpu_compressor_update_tensor().  The
 * shim has two distinct callers in decode1 (primary compressor + indexer
 * compressor) which need to read different fields from the same per-layer
 * substrate entry.  Encoded as a tiny enum-like pair rather than packing
 * into the high bit of `il` (which complicates Step 5's cache-key
 * machinery).  Decode2-exact callers pass DS4_COMPRESSOR_ROW_COMP with
 * il = UINT32_MAX -- row_field is then ignored. */
#define DS4_COMPRESSOR_ROW_COMP   0
#define DS4_COMPRESSOR_ROW_INDEX  1
/* C1 (cont capture): fp8/fp4-primary emit into a shared scratch row 0.
 * Substrate mode for the store pos (kernel reads s->pos0) but the emit-tail
 * kernels write FIXED row 0 of the passed comp_cache (the scratch) instead
 * of dereferencing g_layer_dev[il].comp_row -- the packed-mirror row pack
 * that follows (fp8/fp4 row-variant with `src`) is what lands at the
 * substrate row.  Requires il < layer count (fails loud otherwise). */
#define DS4_COMPRESSOR_ROW_SCRATCH0 2
/* C2 Inc2 (cont capture): emit-tail row read from the per-ROW emit-row
 * table entry (row_idx, il) -- &g_row_dev[row_idx*COUNT+il].comp_row /
 * .index_row.  The published value already carries the bank base and the
 * within-step emit ordering, so ONE captured graph serves single-bank AND
 * multi-live shapes.  Requires il < layer count + a published table
 * (fails loud otherwise). */
#define DS4_COMPRESSOR_ROW_TABLE_COMP  3
#define DS4_COMPRESSOR_ROW_TABLE_INDEX 4

/* M2-Inc5 (CUDA): one decode compressor event -- BOTH pair f16 matmuls
 * (kv + gate, in_dim x width), their split-K combines, and the compressor
 * store -- as one cooperative kernel, bit-identical to the unfused
 * pair-matmul + store chain.  Returns 0 without touching any output when
 * the shape/mode is unsupported, an f16 dispatch env knob is set, the
 * cooperative launch is unavailable, or DS4_CUDA_NO_COMP_PAIR_FUSED=1; the
 * caller then runs the unfused chain.  On success the caller must follow
 * with ds4_gpu_compressor_update_tail_tensor (NOT the full update -- the
 * store has already run). */
int ds4_gpu_compressor_pair_store_fused_tensor(
        ds4_gpu_tensor       *kv_cur,
        ds4_gpu_tensor       *sc_cur,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                w_kv_offset,
        uint64_t                w_sc_offset,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos,
        uint64_t                in_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok,
        uint32_t                il);

/* C3-Inc2 (CUDA): batched-decode rows variant of the fused compressor pair --
 * BOTH bulk f16 matmuls over n_tok <= 8 x rows and their split-K combines as
 * one cooperative kernel, bit-identical to the two-bulk-matmul chain (at
 * n_tok <= the native-f16 cap each row runs the exact n=1 split-K+combine).
 * do_store != 0 additionally fuses the compressor store -- ONLY valid on the
 * single-row (n_tok == 1) multiseq emit shape, because at n > 1 the per-row
 * emit loop interleaves stores with pool reads (same-bank chains reuse ring
 * slots) and hoisted stores would reorder them.  positions/seq_id are the
 * per-step device substrates (per-row pos + bank lane on the FULL state
 * slabs, resolved at execution time -- bank-agnostic under capture; the
 * caller validates the lane extent).  Returns 0 without touching any output
 * on any precondition miss; the caller then runs the unfused chain.  On a
 * do_store success the caller must follow with
 * ds4_gpu_compressor_update_tail_tensor (NOT the full update). */
int ds4_gpu_compressor_pair_store_rows_fused_tensor(
        ds4_gpu_tensor       *kv_cur,
        ds4_gpu_tensor       *sc_cur,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                w_kv_offset,
        uint64_t                w_sc_offset,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint64_t                in_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id,
        uint32_t                n_tok,
        int                     do_store);

int ds4_gpu_compressor_update_tensor(
        const ds4_gpu_tensor *kv_cur,
        const ds4_gpu_tensor *sc_cur,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        ds4_gpu_tensor       *comp_cache,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos,
        uint32_t                comp_row,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps,
        /* Step 4c C2 + PC2: per-layer substrate selector.  Decode1 path
         * passes il (0..42) + DS4_COMPRESSOR_ROW_COMP (primary) or
         * DS4_COMPRESSOR_ROW_INDEX (indexer).  Decode2-exact + Metal
         * callers pass il = UINT32_MAX to signal "no substrate"; kernels
         * fall back to inline comp_row and row_field is ignored.  See
         * plan doc sec 16 commit C2 / sec 15.8. */
        uint32_t                il,
        int                     row_field,
        /* C2 (bank-agnostic + multi-live cont capture): per-row device
         * substrate.  positions non-NULL: store/rope position read at
         * execution time from positions[row_idx] (per-step device array).
         * seq_id non-NULL: state_kv/state_score are FULL multi-bank slabs,
         * kernels offset to lane seq_id[row_idx] (stride coff*ratio*width;
         * the CALLER validates the lane extent against the slab).
         * row_field TABLE_COMP/TABLE_INDEX read the emit row from the
         * per-ROW table entry (row_idx, il) -- published value carries the
         * bank base + within-step emit ordering.  NULL/NULL/0 for every
         * serial / eager caller; Metal backend rejects seq_id != NULL. */
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id,
        uint32_t                row_idx,
        /* 1 => comp_cache is an F16 buffer (the banked attn emit passes
         * layer_attn_comp_cache[il] direct): run pool/rms/rope in an F32
         * scratch then copy_f32_to_f16 into the row.  0 => F32 cache. */
        int                     output_is_f16);

/* M2-Inc5: emit tail of ds4_gpu_compressor_update_tensor only (pool + norm +
 * rope + ratio4 shift; no store) -- the follow-up call after a successful
 * ds4_gpu_compressor_pair_store_fused_tensor.  Same signature as the full
 * update. */
int ds4_gpu_compressor_update_tail_tensor(
        const ds4_gpu_tensor *kv_cur,
        const ds4_gpu_tensor *sc_cur,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        ds4_gpu_tensor       *comp_cache,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos,
        uint32_t                comp_row,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps,
        uint32_t                il,
        int                     row_field,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id,
        uint32_t                row_idx,
        int                     output_is_f16);

int ds4_gpu_compressor_store_batch_tensor(
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                n_tokens,
        /* Step 4c C1: optional device-scalars override.  Decode-time
         * caller passes ds4_gpu_decode_scalars_device_ptr(); prefill +
         * batch callers pass NULL (kernel uses inline pos0).  Metal
         * backend ignores the argument. */
        const void             *scalars,
        /* C2 Inc1: per-row device substrate (see the update shim above);
         * NULL/NULL/0 for every non-capture caller. */
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id,
        uint32_t                row_idx);

/* C2 Inc1: rollback-checkpoint lane copy for cont capture steps.  dst/src
 * are FULL multi-bank state slabs; the copied lane is resolved on device
 * from seq_id[row_idx] (so captured copy nodes are bank-agnostic).
 * lane_bytes = one bank's state stride; seq_check = the host's lane belief
 * (extent validation only).  Metal stub returns 0. */
int ds4_gpu_state_lane_copy_tensor(
        ds4_gpu_tensor       *dst_kv,
        ds4_gpu_tensor       *dst_sc,
        const ds4_gpu_tensor *src_kv,
        const ds4_gpu_tensor *src_sc,
        const ds4_gpu_tensor *seq_id,
        uint32_t                row_idx,
        uint64_t                lane_bytes,
        uint32_t                seq_check);

int ds4_gpu_compressor_prefill_tensor(
        ds4_gpu_tensor       *comp_cache,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                ratio,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        bool                    quantize_fp8,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps,
        /* Opp C Phase 1A: see the ds4_gpu_dsv4_fp8_kv_quantize_tensor comment. */
        ds4_gpu_tensor       *comp_cache_fp8,
        ds4_gpu_tensor       *comp_scale);

int ds4_gpu_compressor_prefill_ratio4_replay_tensor(
        ds4_gpu_tensor       *comp_cache,
        ds4_gpu_tensor       *state_kv,
        ds4_gpu_tensor       *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                ape_offset,
        uint32_t                ape_type,
        uint64_t                norm_offset,
        uint32_t                norm_type,
        uint32_t                head_dim,
        uint32_t                pos0,
        uint32_t                n_tokens,
        uint32_t                n_rot,
        uint32_t                n_ctx_orig,
        bool                    quantize_fp8,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   rms_eps,
        ds4_gpu_tensor       *comp_cache_fp8,
        ds4_gpu_tensor       *comp_scale);

/* Decode-time attention shim (n_tok=1).  `scalars` is the opaque device-side
 * decode_scalars pointer from ds4_gpu_decode_scalars_device_ptr(); when
 * non-NULL the kernel reads n_raw, raw_start, n_comp from the struct at
 * execution time instead of from the inline args (Step-4 / R5 invariant).
 * Pass NULL for callers that don't participate in graph capture. */
int ds4_gpu_attention_decode_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_comp,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_mask,
        uint32_t                n_head,
        uint32_t                head_dim,
        const void             *scalars,
        /* Step 4c A1: per-layer index for the ds4_layer_scalars substrate.
         * Decode1 passes il (0..42) to lift n_comp off the inline arg;
         * decode2-exact + batch callers pass UINT32_MAX (no substrate). */
        uint32_t                il_for_decode1,
        /* Opp C Phase 1A.3: optional packed FP8 mirror of the compressed
         * rows (g->layer_comp_cache_fp8[il] / g->layer_comp_scale[il]).
         * NULL/NULL when DS4_CUDA_FP8_KV is off; the dense kernel then
         * keeps reading the FP32 cache bit-identically.  Only consulted
         * by the gridX=1 dense decode branch -- the score-buffer / window
         * fallbacks ignore it. */
        const ds4_gpu_tensor *comp_fp8,
        const ds4_gpu_tensor *comp_scale);

int ds4_gpu_attention_prefill_raw_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim);

int ds4_gpu_attention_decode_raw_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                window,
        uint32_t                n_head,
        uint32_t                head_dim,
        /* Phase 2 Step 3: optional per-row positions[]/seq_id[] (NULL = single seq). */
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id,
        /* M4b Inc3: optional per-row raw-span override for the batched MTP draft
         * (NULL = bit-exact for the normal batched decode). */
        const ds4_gpu_tensor *draft_n_raw,
        /* FE2: caller opt-in for the per-seq heads8-online fast path (the
         * admission-chunk forward); 0 = pre-FE2 dispatch, bit-exact. */
        uint32_t                allow_mseq_heads8,
        /* C1 (cont capture): optional decode-scalars substrate + per-layer
         * index.  When scalars != NULL the kernel reads pos0/n_raw/raw_start
         * live from the device struct at execution time (capture-safe); when
         * il < layer count it reads n_comp from g_layer_dev[il] (raw layers
         * publish 0).  (NULL, UINT32_MAX) = inline args, bit-exact legacy. */
        const void             *scalars,
        uint32_t                il_for_decode1,
        /* Token-tile eligibility hint: see
         * ds4_gpu_attention_indexed_mixed_batch_heads_tensor. */
        uint32_t                tt_run_pos0);

int ds4_gpu_attention_decode_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                use_comp_mask,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        /* Phase 2 Step 4a: per-seq compressed-cache bank stride (rows); the
         * kernel reads row t's compressed rows from bank seq_id[t]*comp_cap.
         * Ignored when seq_id==NULL (single bank, bit-exact). */
        uint32_t                comp_cap,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim,
        /* Opp C Phase 1A.3: optional packed FP8 mirror; see
         * ds4_gpu_attention_decode_heads_tensor for semantics. */
        const ds4_gpu_tensor *comp_fp8,
        const ds4_gpu_tensor *comp_scale,
        /* Phase 2 Step 3: optional per-row positions[]/seq_id[] (NULL = single seq). */
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id,
        /* FB1: caller opt-in for the per-seq heads8-online fast path (the
         * admission-chunk forward; wide single-bank batches).  0 keeps every
         * per-seq caller on the generic kernel (pre-FB1 dispatch, bit-exact). */
        uint32_t                allow_mseq_heads8,
        /* C1 (cont capture): see ds4_gpu_attention_decode_raw_batch_heads_
         * tensor.  Substrate present forces the generic kernel (the heads8
         * online tier bakes inline window scalars). */
        const void             *scalars,
        uint32_t                il_for_decode1,
        /* Token-tile eligibility hint: see
         * ds4_gpu_attention_indexed_mixed_batch_heads_tensor. */
        uint32_t                tt_run_pos0);

/* Decode-time indexed-attention shim.  See ds4_gpu_attention_decode_heads_
 * tensor for the `scalars` semantics.  Pass NULL for the batched/prefill
 * callers; pass ds4_gpu_decode_scalars_device_ptr() for the in-decode-
 * body caller. */
int ds4_gpu_attention_indexed_mixed_batch_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *topk,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_raw,
        uint32_t                raw_cap,
        uint32_t                raw_start,
        uint32_t                n_comp,
        /* Phase 2 Step 4b: per-seq compressed-cache bank stride (rows). */
        uint32_t                comp_cap,
        uint32_t                top_k,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim,
        const void             *scalars,
        /* Step 4c A1: per-layer index for ds4_layer_scalars substrate.
         * UINT32_MAX = no substrate. */
        uint32_t                il_for_decode1,
        /* Opp C Phase 1A.4: optional packed FP8 mirror; see
         * ds4_gpu_attention_decode_heads_tensor for semantics.  Read by
         * the generic attention_indexed_mixed_kernel branch -- the one
         * that fires for all decode (n_tokens==1) and also for the
         * batch path (n_tokens>1) when DS4_CUDA_NO_INDEXED_HEADS8
         * disables the heads8 fast path.  The heads8 variants
         * themselves still read FP32. */
        const ds4_gpu_tensor *comp_fp8,
        const ds4_gpu_tensor *comp_scale,
        /* Phase 2 Step 3: optional per-row positions[]/seq_id[] (NULL = single seq). */
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id,
        /* FB1: caller opt-in for the per-seq heads8-online fast path; 0 =
         * pre-FB1 dispatch (per-seq always generic), bit-exact. */
        uint32_t                allow_mseq_heads8,
        /* Token-tile eligibility hint (2026-07-09): when the batch is one
         * sequence's consecutive-position run, the position of row 0
         * (host-verified against the ms_* mirrors); UINT32_MAX otherwise.
         * Consumed only by the CUDA token-tile prefill branch; every other
         * backend/branch ignores it. */
        uint32_t                tt_run_pos0);

int ds4_gpu_attention_prefill_static_mixed_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim,
        /* P2 Inc2b: optional packed FP8 mirror of the compressed rows
         * (CUDA only; NULL/NULL when DS4_CUDA_FP8_KV is off, ignored on
         * Metal).  Same row-0 base as comp_kv. */
        const ds4_gpu_tensor *comp_fp8,
        const ds4_gpu_tensor *comp_scale);

int ds4_gpu_attention_prefill_masked_mixed_heads_tensor(
        ds4_gpu_tensor       *heads,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t                comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t                n_tokens,
        uint32_t                n_comp,
        uint32_t                window,
        uint32_t                ratio,
        uint32_t                n_head,
        uint32_t                head_dim,
        /* P2 Inc2b: optional packed FP8 mirror (CUDA only, see above). */
        const ds4_gpu_tensor *comp_fp8,
        const ds4_gpu_tensor *comp_scale);

int ds4_gpu_attention_output_q8_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        ds4_gpu_tensor       *group_tmp,
        ds4_gpu_tensor       *low_tmp,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens);

/* v0.5 inc-10 F2: batch entry above with the attention-output inverse RoPE
 * tail folded into the f16 group pack of the cublas out_a branch (CUDA
 * only).  Returns 0 with every output untouched when that branch would not
 * be taken -- the caller must then run the classic
 * ds4_gpu_rope_tail_tensor(inverse) + ds4_gpu_attention_output_q8_batch_
 * tensor pair.  On success `heads` is left UN-rotated in f32; callers must
 * not read it expecting post-rope values.
 *
 * v0.5 flat-pool p1: on the wide batch path this entry now serves out_a
 * with ONE fused own kernel (f32 heads read direct, rope via a (c,s)
 * table companion, aligned-Q8_0 in-register dequant, interleaved f32 low
 * write) -- the f16 pack + cublas pair and the q8->f16 out_a cache are
 * retired on that path.  VALUE-parity vs the pair (HMMA k-order), staged
 * f16 inputs bit-identical by construction.  Kill switch
 * DS4_CUDA_NO_OUTA_OWN restores the pack+cublas pair (and the inc-12f
 * f16-cache boot prebuild) exactly. */
int ds4_gpu_attention_output_q8_batch_inverse_rope_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *low,
        ds4_gpu_tensor       *group_tmp,
        ds4_gpu_tensor       *low_tmp,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        uint64_t                out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens,
        uint32_t                head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        const ds4_gpu_tensor *positions,
        uint32_t                n_ctx_orig,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow);

/* The top-512 index rows of up to eight decoded tokens, in row order. Several
 * tokens need positions; il, where valid, reads that layer's live row count.
 * 0: not done here, and nothing written but scores. */
int ds4_gpu_flash_index_few_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q_codes,
        const ds4_gpu_tensor *q_scale,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_fp4,
        const ds4_gpu_tensor *index_scale,
        uint32_t                n_comp,
        uint32_t                comp_cap,
        uint32_t                ratio,
        uint32_t                n_tokens,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *seq_id,
        uint32_t                il);

int ds4_gpu_flash_attn_ready(uint32_t n_tokens);

/* Q as E4M3 codes, from the F32 input of the matrix at that offset. */
int ds4_gpu_flash_q_tensor(
        ds4_gpu_tensor       *q,
        const void             *model_map,
        uint64_t                q_b_offset,
        const ds4_gpu_tensor *x,
        uint32_t                n_tokens);

/* q: those codes, not normalised or turned. heads: turned back, in S8.
 * picks: 512 compressed rows a token, or NULL for all it may see. */
int ds4_gpu_flash_attn_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_fp8,
        const ds4_gpu_tensor *comp_scale,
        const ds4_gpu_tensor *picks,
        const void             *model_map,
        uint64_t                model_size,
        const ds4_gpu_flash_attn_run *run);

/* Output projection of those heads. */
int ds4_gpu_flash_attn_output_tensor(
        ds4_gpu_tensor       *out,
        ds4_flash_float         type,
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                out_a_offset,
        uint64_t                out_b_offset,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens);

/* A run whose hyper-connection state stays BF16 from layer to layer. */
int ds4_gpu_flash_hc_ready(void);
int ds4_gpu_flash_hc_tensor(const void *model_map, uint64_t model_size, const ds4_gpu_flash_hc *hc);

/* The products over the input it leaves: a dense matrix, F32 out; the shared
 * expert, BF16 out; the routed experts, by gate, up and down offset. */
int ds4_gpu_flash_dense_tensor(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                weight_offset,
        const ds4_gpu_tensor *codes,
        uint32_t                n_tokens);

int ds4_gpu_flash_shared_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        const void             *model_map,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        float                   clamp,
        const ds4_gpu_tensor *codes,
        uint32_t                n_tokens);

int ds4_gpu_flash_experts_tensor(
        const ds4_gpu_flash_experts *experts,
        const void             *model_map,
        uint64_t                model_size,
        const uint64_t          offset[3],
        float                   clamp,
        uint32_t                n_tokens);

int ds4_gpu_attention_output_low_q8_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads);

int ds4_gpu_attention_output_low_q8_batch_tensor(
        ds4_gpu_tensor       *low,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                out_a_offset,
        uint64_t                group_dim,
        uint64_t                rank,
        uint32_t                n_groups,
        const ds4_gpu_tensor *heads,
        uint32_t                n_tokens);

/* =========================================================================
 * Router, Shared Expert, and Routed MoE.
 * =========================================================================
 *
 * These kernels implement the FFN body: router probabilities/top-k or hash
 * routing, shared SwiGLU, and the IQ2_XXS/Q2_K/Q4_K routed experts.
 */

int ds4_gpu_swiglu_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        uint32_t                n,
        float                   clamp,
        float                   weight);

/* Inkling BF16 projection with the scale-one BF16 output boundary folded
 * into the store. Fixed warp reduction matches stable_rows + add_scale.
 * Returns 1 on success, 0 for an unsupported fast path (out untouched),
 * and -1 on invalid input or a CUDA error. Input/output may overlap: the
 * complete input is converted before projection starts. */
int ds4_gpu_inkling_linear(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t in_dim, uint32_t out_dim, uint32_t rows);

/* FP32 router logits. Aligned output rows use the linear tile's raw sum;
 * the remainder uses the stable warp reduction. Same codes as
 * ds4_gpu_inkling_linear. DS4_INKLING_NO_LOGIT_TILE returns 0. */
int ds4_gpu_inkling_logits(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t in_dim, uint32_t out_dim, uint32_t rows);

/* Inkling expert batching with decode-equivalent MMVQ reductions. Up uses
 * rows source tokens; down uses rows flattened assignments (used == 1).
 * Tensor spans must be disjoint. Returns 1 on success, 0 for an unsupported
 * path with out untouched, -1 on invalid input or a CUDA error. */
int ds4_gpu_inkling_routed(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint64_t weight_bytes, uint32_t type, uint32_t in_dim, uint32_t out_dim,
        uint32_t experts, uint32_t rows, uint32_t used);

/* Inkling dense Q8 prefill through the existing aligned 1..8-column kernels.
 * Requires an existing aligned artifact and disjoint tensor spans. Returns
 * 1 on success, 0 for an unsupported path (out untouched), -1 on error. */
int ds4_gpu_inkling_q8(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint64_t weight_bytes, uint32_t in_dim, uint32_t out_dim, uint32_t rows);

/* Inkling CUDA residual 4-tap convolution. F32 buffers carry BF16 values:
 * x/out [rows, channels], history/next [3, channels], oldest first. Inputs
 * are rounded to BF16; weights are native BF16 [channels, 1, 4]. History
 * must be zeroed for a new sequence. next == history is supported; all
 * other writable spans must be disjoint. Warm weight mapping before capture;
 * keep rows/channels and buffer addresses in the graph key. History values
 * remain live across replay; no position scalar is baked into the kernel. */
int ds4_gpu_inkling_sconv(
        ds4_gpu_tensor *out, ds4_gpu_tensor *next,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *history,
        const void *model_map, uint64_t model_size, uint64_t weight_offset,
        uint32_t channels, uint32_t rows);

/* Inkling top-6 over 256 sigmoid+bias scores, lower-ID ties. Logsigmoid
 * normalization includes both shared raw logits, then scales by 8*global.
 * logits is F32 [rows,stride>=258]; IDs/routed [rows,6], shared [rows,2].
 * Bias [256] and global scale [1] are native F32 weights. Outputs must be
 * disjoint from one another and logits. Warm mapping before graph capture. */
int ds4_gpu_inkling_route(
        ds4_gpu_tensor *ids, ds4_gpu_tensor *routed, ds4_gpu_tensor *shared,
        const ds4_gpu_tensor *logits, const void *model_map, uint64_t model_size,
        uint64_t bias_offset, uint64_t scale_offset, uint32_t rows, uint32_t stride);

/* F32 storage, BF16 projection/activation boundaries. Pairs are interleaved
 * [rows,2*width]. Optional F32 gamma [rows] is for shared experts, before the
 * final BF16 cast; dense/MTP and routed experts pass NULL. Routed weights are
 * applied AFTER down projection by combine. Output [rows,width] is disjoint. */
int ds4_gpu_inkling_swiglu(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *pairs, const ds4_gpu_tensor *gamma,
        uint32_t width, uint32_t rows);

/* Round down outputs to BF16 before FP32 accumulation. Routed [rows,6,width]
 * uses F32 weights [rows,6]; shared [rows,2,width] is already gamma-weighted.
 * Round both branch sums before their final BF16 addition. Disjoint output. */
int ds4_gpu_inkling_combine(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *routed, const ds4_gpu_tensor *shared,
        const ds4_gpu_tensor *weights, uint32_t width, uint32_t rows);

/* Relative attention preparation after Q RMSNorm and R projection. F32
 * buffers carry BF16 q [rows,32,128] and r [rows,32,16]. Native BF16 proj is
 * [16,extent], extent 512 (local) or 1024 (global). Outputs are BF16-valued
 * F32 q_out [rows,32,128], rel_out [rows,32,extent]. For global layers, apply
 * tau=1+0.1*log(max((position+1)/128000,1)) AFTER BF16 projection rounding.
 * Absolute U32 positions [rows] remain device-live across graph replay.
 * q_out==q is allowed; all other writable spans must be disjoint. */
int ds4_gpu_inkling_attn_prep(
        ds4_gpu_tensor *q_out, ds4_gpu_tensor *rel_out,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *r, const ds4_gpu_tensor *positions,
        const void *model_map, uint64_t model_size, uint64_t proj_offset,
        uint32_t rows, uint32_t extent);

/* Single-sequence GQA: 32 Q heads, 8 KV heads, width 128, scale 1/128.
 * F32 inputs carry BF16 q [rows,32,128], relative [rows,32,extent], and
 * current k/v [rows,8,128]. Cache is native BF16 [capacity,2,8,128], K then V,
 * addressed by absolute position modulo capacity. position is one live U32
 * device scalar: the committed prefix length, shared across captured calls.
 * Local extent 512 requires capacity>=512; global extent 1024 requires
 * position+rows<=capacity. Position+rows-1 must fit U32. Invalid device
 * positions produce NaN output. Host must keep prefix/cache state consistent.
 * Output [rows,32,128] is BF16-valued F32, disjoint from every input.
 * Forward reads current K/V directly and NEVER updates cache; arbitrary
 * prefill chunks therefore cannot overwrite a still-visible local prefix. */
int ds4_gpu_inkling_attention(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *relative,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v, const ds4_gpu_tensor *cache,
        const ds4_gpu_tensor *position, uint32_t rows, uint32_t capacity, uint32_t extent);

/* Commit only the accepted leading rows of current K/V after attention.
 * Same live position and cache layout. Zero rows is a no-op. For rows>capacity
 * store only the final capacity rows, avoiding duplicate concurrent ring
 * writes. Invalid U32 position spans leave cache unchanged. Cache must be
 * disjoint from inputs. Key rows/capacity and all addresses in captured graphs. */
int ds4_gpu_inkling_kv_store(
        ds4_gpu_tensor *cache, const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *position, uint32_t rows, uint32_t capacity);

/* Native BF16 RMS weight [width], epsilon 1e-6. F32 x/out [rows,width]
 * carry BF16 values: round x, reduce/multiply in FP32, round output once.
 * Exact in-place output is allowed; partial overlap is rejected. */
int ds4_gpu_inkling_norm(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t width, uint32_t rows);

/* BF16(BF16(a)*scale + BF16(b)); NULL b omits the addition. Use scale=1
 * for residuals or plain projection rounding, NULL b for dense/global or
 * logits-input scaling. Scale is a finite model constant, fixed in capture.
 * Exact out==a/out==b is supported; partial writable overlap is rejected. */
int ds4_gpu_inkling_add_scale(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        float scale, uint64_t count);

/* HMLP stages 0..3 fold BTHWC neighborhoods into channels in source order.
 * Input/output use F32 storage with BF16 rounding, disjoint spans. Stage
 * shapes are [2,40,40,3], [2,8,8,128], [2,4,4,320], [2,1,1,4800].
 * Capture keys must include stage, patch count and buffer addresses. */
int ds4_gpu_inkling_fold(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t patches, uint32_t stage);

/* Source exact (erf) GELU, with BF16 input/output boundaries in F32 storage.
 * Exact in-place output is supported; partial overlap is rejected. */
int ds4_gpu_inkling_gelu(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint64_t count);

/* Sum the 80 selected native BF16 codebook embeddings in FP32, then round
 * to BF16. IDs are device-live I32 [rows,80], each in [0,16). Invalid IDs
 * produce NaN for that row. Output F32 [rows,4096] is disjoint from IDs;
 * apply the separate audio RMSNorm before inserting features into text. */
int ds4_gpu_inkling_audio(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *ids, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t rows);

/* Model-family router semantics used by Solar Open 2 and EXAONE: sigmoid
 * probabilities, top-k selection on probability + optional bias, then
 * normalization of the selected UNBIASED probabilities and final scaling. */
int ds4_gpu_sigmoid_topk_router_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const ds4_gpu_tensor *logits,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        int                     have_bias,
        uint32_t                n_expert,
        uint32_t                n_used,
        uint32_t                n_tokens,
        float                   weight_scale);

/* Qwen4Exp router: float softmax, top-k, then normalization over the selected
 * experts (norm_topk_prob=true). Selection is deterministic on equal logits. */
int ds4_gpu_qwen4exp_softmax_topk_router_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const ds4_gpu_tensor *logits,
        uint32_t                n_expert,
        uint32_t                n_used,
        uint32_t                n_tokens);

/* Multiply the completed shared-expert output by sigmoid(shared gate logit),
 * one scalar gate per token. `out == shared` is supported. */
int ds4_gpu_qwen4exp_shared_expert_gate_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *shared,
        const ds4_gpu_tensor *gate_logits,
        uint32_t                rows,
        uint32_t                hidden_size);

/* out = sum over the n_used routed down rows of each token (non-finite
 * values dropped) + shared * sigmoid(gate_logit): moe_sum, the shared-expert
 * gate and the in-place add in one pass, bit-identical to the three. */
int ds4_gpu_qwen4exp_moe_sum_shared_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *down,
        const ds4_gpu_tensor *shared,
        const ds4_gpu_tensor *gate_logits,
        uint32_t                hidden_size,
        uint32_t                n_used,
        uint32_t                rows);

/* Qwen4Exp's expert-down activation is 640-wide but the recipe stores the
 * weights as a 512+128 split. Pack the contiguous main input for MMQ, then
 * accumulate the Q5_0 base or Q8_0 MTP tail directly into that MMQ output. */
int ds4_gpu_qwen4exp_pack_expert_down_main_tensor(
        ds4_gpu_tensor       *packed_main,
        const ds4_gpu_tensor *mid,
        uint64_t                assignments,
        uint32_t                mid_width,
        uint32_t                main_dim);

int ds4_gpu_qwen4exp_q5_0_tail_accum_tensor(
        ds4_gpu_tensor       *down,
        const ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                weight_bytes,
        uint64_t                assignments,
        uint32_t                mid_width,
        uint32_t                main_dim,
        uint32_t                tail_dim,
        uint32_t                out_dim,
        uint32_t                n_expert);

/* Fused expert-down: main (K-quant or Q8_0, main_dim columns of the packed
 * input) plus the 128-column tail read in place from mid, one MMQ launch and
 * one output store.  Returns 0 without launching when the shape or tier is
 * not covered, so callers keep the separate main + tail path. */
int ds4_gpu_qwen4exp_routed_down_fused_tensor(
        ds4_gpu_tensor       *down,
        const ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                main_offset,
        uint64_t                main_bytes,
        uint32_t                main_type,
        uint64_t                tail_offset,
        uint64_t                tail_bytes,
        uint32_t                tail_type,
        uint64_t                assignments,
        uint32_t                mid_width,
        uint32_t                main_dim,
        uint32_t                tail_dim,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                max_rows_per_expert);

/* Fused expert-down fed straight from the routed gate / up rows and the
 * per-assignment router weights (no F32 SwiGLU buffer); byte-identical to
 * ds4_gpu_swiglu_weighted_tensor + the entry above.  0 = declined. */
int ds4_gpu_qwen4exp_routed_down_fused_swiglu_tensor(
        ds4_gpu_tensor       *down,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                main_offset,
        uint64_t                main_bytes,
        uint32_t                main_type,
        uint64_t                tail_offset,
        uint64_t                tail_bytes,
        uint32_t                tail_type,
        uint64_t                assignments,
        uint32_t                mid_width,
        uint32_t                main_dim,
        uint32_t                tail_dim,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                max_rows_per_expert);

int ds4_gpu_qwen4exp_q5_0_tail_accum_bank2_tensor(
        ds4_gpu_tensor       *down0,
        const ds4_gpu_tensor *mid0,
        const ds4_gpu_tensor *ids0,
        ds4_gpu_tensor       *down1,
        const ds4_gpu_tensor *mid1,
        const ds4_gpu_tensor *ids1,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                weight_bytes,
        uint64_t                assignments,
        uint32_t                mid_width,
        uint32_t                main_dim,
        uint32_t                tail_dim,
        uint32_t                out_dim,
        uint32_t                n_expert);

int ds4_gpu_qwen4exp_q8_0_tail_accum_tensor(
        ds4_gpu_tensor       *down,
        const ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                weight_bytes,
        uint64_t                assignments,
        uint32_t                mid_width,
        uint32_t                main_dim,
        uint32_t                tail_dim,
        uint32_t                out_dim,
        uint32_t                n_expert);

/* silu(gate) * up * weights[flat_index / n_ff]. */
int ds4_gpu_swiglu_weighted_tensor(
        ds4_gpu_tensor       *mid,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        const ds4_gpu_tensor *weights,
        uint32_t                n_ff,
        uint64_t                count);

/* Quantized routed-expert matmul with the common [token, slot, row] output
 * contract. The executor selects mmvq for at most eight assignments and MMQ
 * above that; supported raw GGUF types are Q5_0, Q8_0, Q2_K, Q3_K, Q4_K,
 * Q5_K, Q6_K and IQ2_XXS. Router weighting is intentionally a separate
 * epilogue. */
int ds4_gpu_routed_matmul_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                weight_bytes,
        uint32_t                weight_type,
        uint32_t                in_dim,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                n_tokens,
        uint32_t                n_expert_used);

/* Bounded wide-prefill variant.  max_rows_per_expert must be a caller-proven
 * upper bound for the selected-id table; the GPU-generated expert bounds
 * remain authoritative.  The regular entry above preserves the generic ABI
 * and launch geometry for callers without that proof. */
int ds4_gpu_routed_matmul_bounded_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                weight_bytes,
        uint32_t                weight_type,
        uint32_t                in_dim,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                n_tokens,
        uint32_t                n_expert_used,
        uint32_t                max_rows_per_expert);

/* Same as the bounded entry for a caller whose consumer skips non-finite
 * values at read (moe_sum with guard_nonfinite): the routed IQ2 prefill
 * schedule then omits its standalone sanitize pass. */
int ds4_gpu_routed_matmul_guarded_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                weight_bytes,
        uint32_t                weight_type,
        uint32_t                in_dim,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                n_tokens,
        uint32_t                n_expert_used,
        uint32_t                max_rows_per_expert);

/* Paired routed gate/up projection.  The aligned IQ2 artifact tier shares
 * one activation quantization and one assignment schedule; other types use
 * the established single-projection fallback. */
int ds4_gpu_routed_gate_up_tensor(
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                gate_bytes,
        uint64_t                up_offset,
        uint64_t                up_bytes,
        uint32_t                weight_type,
        uint32_t                in_dim,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                n_tokens,
        uint32_t                n_expert_used);

/* n=1 Q4_K: one fused mmvq writes silu(gate)*up.  Returns 0 if the shape
 * misses (caller must run gate/up + SwiGLU).  DS4_LING3VL_NO_MOE_FUSE=1
 * disables it. */
int ds4_gpu_routed_silu_mid_tensor(
        ds4_gpu_tensor       *mid,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                gate_bytes,
        uint64_t                up_offset,
        uint64_t                up_bytes,
        uint32_t                weight_type,
        uint32_t                in_dim,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                n_tokens,
        uint32_t                n_expert_used);

/* Default-on wide-prefill handoff (n_tokens >= 512) for Solar's IQ2_XXS
 * gate/up + Q3_K down layers. The conservative floor keeps multi-sequence
 * decode batches (currently capped at 128 rows) on the established path.
 * DS4_CUDA_MOE_IQ2_Q3_HANDOFF=0 disables it; exactly 1 enables it explicitly,
 * while any other explicit value disables it conservatively. Returns 1 only
 * after the fused launch sequence is accepted, 0 when disabled or when the
 * complete shape/artifact contract is refused before launch, and -1 after any
 * launch-time failure (callers must not replay the classic chain after a
 * partial launch). */
int ds4_gpu_routed_iq2_q3_handoff_tensor(
        ds4_gpu_tensor       *down,
        ds4_gpu_tensor       *gate_scratch,
        ds4_gpu_tensor       *up_scratch,
        ds4_gpu_tensor       *q8_scratch,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        const ds4_gpu_tensor *router_weights,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                gate_bytes,
        uint64_t                up_offset,
        uint64_t                up_bytes,
        uint64_t                down_offset,
        uint64_t                down_bytes,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint32_t                in_dim,
        uint32_t                mid_dim,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                n_tokens,
        uint32_t                n_expert_used);

/* Test/diagnostic proof that the handoff launched. */
unsigned long long ds4_cuda_moe_iq2_q3_handoff_launches(void);

int ds4_gpu_swiglu_weighted_q8_d4_emit_test(
        ds4_gpu_tensor *q8_out, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up, const ds4_gpu_tensor *router_weights,
        const ds4_gpu_tensor *ids_dst, uint32_t mid_dim, uint32_t n_assign);
int ds4_gpu_q3_quantize_ref_test(
        ds4_gpu_tensor *q8_out, const ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *ids_dst, uint32_t mid_dim, uint32_t n_assign);
int ds4_gpu_q3_worklist_preflight_test(
        int32_t out_dim, int32_t mid_dim, int64_t n_assign,
        int32_t n_expert, int64_t stride_row, int64_t stride_expert);


int ds4_gpu_add_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t                n);

int ds4_gpu_directional_steering_project_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *directions,
        uint32_t                layer,
        uint32_t                width,
        uint32_t                rows,
        float                   scale);

/* M2-Inc3 (CUDA): the whole decode router stage -- f16 logits matmul
 * (in_dim x n_expert), split-K combine, and top-6 select -- as one
 * cooperative kernel, bit-identical to the unfused
 * matmul_f16 + router_select chain.  Returns 0 without touching any output
 * when the shape/mode is unsupported, a router/f16 bisect env knob is set,
 * the cooperative launch is unavailable, or DS4_CUDA_NO_ROUTER_FUSED=1;
 * the caller then runs the unfused chain. */
int ds4_gpu_router_fused_tensor(
        ds4_gpu_tensor       *logits,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                token,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *x,
        uint64_t                in_dim,
        uint64_t                n_tok);

/* C3-Inc1: batched fused router (n_tok <= 8 rows, one coop launch).  Bit-
 * exact twin of the batch unfused chain (per-row split-K matmul + combine +
 * router_select_warp_topk); returns 0 to fall back on any precondition miss.
 * tokens = device per-row token-id tensor (hash routing). */
int ds4_gpu_router_fused_batch_tensor(
        ds4_gpu_tensor       *logits,
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *tokens,
        uint64_t                in_dim,
        uint64_t                n_tok);

int ds4_gpu_router_select_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                token,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *logits);

int ds4_gpu_router_select_batch_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint64_t                hash_offset,
        uint32_t                hash_rows,
        uint32_t                n_expert_groups,
        uint32_t                n_group_used,
        bool                    has_bias,
        bool                    hash_mode,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *tokens,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   expert_weight_scale,
        uint32_t                n_tokens);

/* Motif-3 control-path primitives.  Inputs and outputs are F32 so routing,
 * PolyNorm coefficients/moments, and mHC mixing retain the official numeric
 * contract independently of the quantized expert GEMMs. */
int ds4_gpu_motif3_router_select_batch_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *bias,
        uint32_t                n_tokens,
        uint32_t                n_expert,
        uint32_t                n_expert_used,
        float                   route_scale);

int ds4_gpu_motif3_router_select_batch_model_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        ds4_gpu_tensor       *probs,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              bias_offset,
        const ds4_gpu_tensor *logits,
        uint32_t              n_tokens,
        uint32_t              n_expert,
        uint32_t              n_expert_used,
        float                 route_scale);

int ds4_gpu_motif3_polynorm_mul_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        const ds4_gpu_tensor *coeff,
        const ds4_gpu_tensor *bias,
        uint32_t                rows,
        uint32_t                width,
        float                   hidden_clamp,
        float                   bias_clamp,
        float                   output_scale,
        float                   eps);

int ds4_gpu_motif3_polynorm_mul_model_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              coeff_offset,
        uint64_t              bias_offset,
        uint32_t              rows,
        uint32_t              width,
        float                 hidden_clamp,
        float                 bias_clamp,
        float                 output_scale,
        float                 eps,
        bool                  round_bf16);

/* Native Motif-3 sparse expert path over the release MQ87 layout:
 * IQ2_XXS gate/up -> per-selected-expert PolyNorm -> Q2_K down ->
 * post-down router-weighted sum.  Unlike the generic ds4 routed path this
 * deliberately does not use SwiGLU or fold route weights into the input to
 * down_proj.  The coefficient tensors are resolved from the resident model
 * map and remain F32 throughout the PolyNorm calculation. */
int ds4_gpu_motif3_routed_moe_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *down,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              gate_offset,
        uint64_t              up_offset,
        uint64_t              down_offset,
        uint64_t              polynorm_weight_offset,
        uint64_t              polynorm_bias_offset,
        uint64_t              gate_expert_bytes,
        uint64_t              down_expert_bytes,
        uint32_t              expert_in_dim,
        uint32_t              expert_mid_dim,
        uint32_t              out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t              n_total_expert,
        uint32_t              n_expert_used,
        float                 hidden_clamp,
        float                 bias_clamp,
        float                 output_scale,
        float                 eps,
        const ds4_gpu_tensor *x,
        uint32_t              n_tokens);

int ds4_gpu_motif3_mhc_controls_tensor(
        ds4_gpu_tensor       *h_pre,
        ds4_gpu_tensor       *h_post,
        ds4_gpu_tensor       *h_res,
        const ds4_gpu_tensor *projected_pre,
        const ds4_gpu_tensor *projected_post,
        const ds4_gpu_tensor *projected_res,
        const ds4_gpu_tensor *alpha_pre,
        const ds4_gpu_tensor *alpha_post,
        const ds4_gpu_tensor *alpha_res,
        const ds4_gpu_tensor *bias_pre,
        const ds4_gpu_tensor *bias_post,
        const ds4_gpu_tensor *bias_res,
        uint32_t                rows,
        uint32_t                expansion,
        uint32_t                sinkhorn_iters,
        float                   post_coefficient);

int ds4_gpu_motif3_mhc_controls_model_tensor(
        ds4_gpu_tensor       *h_pre,
        ds4_gpu_tensor       *h_post,
        ds4_gpu_tensor       *h_res,
        const ds4_gpu_tensor *projected_pre,
        const ds4_gpu_tensor *projected_post,
        const ds4_gpu_tensor *projected_res,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              alpha_pre_offset,
        uint64_t              alpha_post_offset,
        uint64_t              alpha_res_offset,
        uint64_t              bias_pre_offset,
        uint64_t              bias_post_offset,
        uint64_t              bias_res_offset,
        uint32_t              rows,
        uint32_t              expansion,
        uint32_t              sinkhorn_iters,
        float                 post_coefficient);

int ds4_gpu_motif3_mhc_apply_pre_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *h_pre,
        uint32_t                rows,
        uint32_t                expansion,
        uint32_t                hidden_size,
        int                     round_bf16);

int ds4_gpu_motif3_mhc_apply_res_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *h_res,
        uint32_t                rows,
        uint32_t                expansion,
        uint32_t                hidden_size);

int ds4_gpu_motif3_mhc_combine_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *h_post,
        const ds4_gpu_tensor *h_res,
        uint32_t              rows,
        uint32_t              expansion,
        uint32_t              hidden_size,
        int                   round_bf16);

int ds4_gpu_motif3_mean_expansion_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *hidden,
        uint32_t              rows,
        uint32_t              expansion,
        uint32_t              hidden_size,
        int                   round_bf16);

int ds4_gpu_motif3_rms_norm_round_bf16_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n,
        uint32_t              rows,
        float                 eps);

int ds4_gpu_motif3_round_bf16_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *in,
        uint64_t              count);

int ds4_gpu_concat_rows_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t              rows,
        uint32_t              width);

int ds4_gpu_motif3_split_kv_latent_tensor(
        ds4_gpu_tensor       *kv_latent,
        const ds4_gpu_tensor *kv_raw,
        uint32_t              rows,
        uint32_t              kv_raw_dim,
        uint32_t              kv_latent_dim);

int ds4_gpu_motif3_prepare_qkv_tensor(
        ds4_gpu_tensor       *q_full,
        ds4_gpu_tensor       *k_full,
        ds4_gpu_tensor       *value,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *kv_proj,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t              rows,
        uint32_t              q_heads,
        uint32_t              kv_heads,
        uint32_t              key_dim,
        uint32_t              rope_dim,
        uint32_t              value_dim,
        uint32_t              kv_latent_dim,
        int                   round_bf16);

/* Production Motif-3 latent-cache path.  The cache stores normalized latent
 * KV and already-rotated k_pe in BF16; full-attention layers use a linear
 * cache while SWA layers use a fixed-size ring.  Historical expanded K/V is
 * never materialized persistently. */
int ds4_gpu_motif3_prepare_q_tensor(
        ds4_gpu_tensor       *q_full,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t              rows,
        uint32_t              q_heads,
        uint32_t              key_dim,
        uint32_t              rope_dim,
        int                   round_bf16);

int ds4_gpu_motif3_store_latent_kv_bf16_tensor(
        ds4_gpu_tensor       *kv_latent_cache,
        ds4_gpu_tensor       *k_pe_cache,
        const ds4_gpu_tensor *kv_norm,
        const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t              rows,
        uint32_t              cache_cap,
        uint32_t              kv_raw_dim,
        uint32_t              kv_latent_dim,
        uint32_t              rope_dim,
        bool                  ring);

int ds4_gpu_motif3_load_latent_kv_bf16_tensor(
        ds4_gpu_tensor       *kv_norm,
        const ds4_gpu_tensor *kv_latent_cache,
        uint32_t              cache_pos0,
        uint32_t              rows,
        uint32_t              cache_cap,
        uint32_t              kv_latent_dim);

int ds4_gpu_motif3_prepare_cached_kv_tensor(
        ds4_gpu_tensor       *k_full,
        ds4_gpu_tensor       *value,
        const ds4_gpu_tensor *kv_proj,
        const ds4_gpu_tensor *k_pe_cache,
        uint32_t              cache_pos0,
        uint32_t              rows,
        uint32_t              cache_cap,
        uint32_t              kv_heads,
        uint32_t              key_dim,
        uint32_t              rope_dim,
        uint32_t              value_dim);

int ds4_gpu_motif3_qk_absorb_q8_0_tensor(
        ds4_gpu_tensor       *q_absorbed,
        const ds4_gpu_tensor *q_full,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              kv_b_offset,
        uint32_t              rows,
        uint32_t              q_heads,
        uint32_t              kv_heads,
        uint32_t              group_size,
        uint32_t              kv_latent_dim,
        uint32_t              qk_nope,
        uint32_t              key_dim,
        uint32_t              value_dim);

int ds4_gpu_motif3_latent_attention_bf16_tensor(
        ds4_gpu_tensor       *latent_out,
        const ds4_gpu_tensor *q_full,
        const ds4_gpu_tensor *q_absorbed,
        const ds4_gpu_tensor *kv_latent_cache,
        const ds4_gpu_tensor *k_pe_cache,
        uint32_t              rows,
        uint32_t              pos0,
        uint32_t              cache_cap,
        uint32_t              window,
        uint32_t              q_heads,
        uint32_t              kv_latent_dim,
        uint32_t              qk_nope,
        uint32_t              qk_rope,
        float                 scale);

int ds4_gpu_motif3_value_project_q8_0_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *latent,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              kv_b_offset,
        uint32_t              rows,
        uint32_t              q_heads,
        uint32_t              kv_heads,
        uint32_t              group_size,
        uint32_t              kv_latent_dim,
        uint32_t              qk_nope,
        uint32_t              value_dim,
        int                   round_bf16);
/* dots3 value projection from the transposed Q8_0 artifact planes (scale:
 * [head][latent/32][128] half, code: [head][latent][128] int8). */
int ds4_gpu_dots3_value_project_planes_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *latent,
        const void           *scale,
        const void           *code,
        const ds4_gpu_tensor *gate_logits,
        uint32_t                rows,
        uint32_t                q_heads,
        uint32_t                latent_dim);
/* Fused dots3 launches (bit-identical to the separate kernels they replace). */
int ds4_gpu_dots3_kv_finish_tensor(
        ds4_gpu_tensor       *latent_cache,
        ds4_gpu_tensor       *k_pe_cache,
        const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *w_latent,
        const ds4_gpu_tensor *w_rope,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t                rows,
        uint32_t                kv_lora,
        uint32_t                rope_dim,
        uint32_t                cache_cap,
        bool                    ring,
        float                   eps);
int ds4_gpu_dots3_idx_k_finish_tensor(
        ds4_gpu_tensor       *cache,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *weight,
        const ds4_gpu_tensor *bias,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t                rows,
        uint32_t                cache_cap,
        float                   eps);
int ds4_gpu_dots3_idx_q_finish_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t                rows,
        uint32_t                heads);
int ds4_gpu_dots3_ffn_residual_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *routed,
        const ds4_gpu_tensor *shared,
        uint64_t                n);
int ds4_gpu_dots3_value_project_gated_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *latent,
        const void           *model_map,
        uint64_t                model_size,
        uint64_t                kv_b_offset,
        const ds4_gpu_tensor *gate_logits,
        uint32_t                rows,
        uint32_t                q_heads,
        uint32_t                kv_latent_dim,
        uint32_t                qk_nope,
        uint32_t                value_dim);

int ds4_gpu_motif3_rope_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *in,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                rope_dim);

int ds4_gpu_motif3_expanded_attention_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t                rows,
        uint32_t                q_heads,
        uint32_t                kv_heads,
        uint32_t                key_dim,
        uint32_t                value_dim,
        float                   scale,
        bool                    causal);

int ds4_gpu_motif3_expanded_attention_window_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t              rows,
        uint32_t              q_heads,
        uint32_t              kv_heads,
        uint32_t              key_dim,
        uint32_t              value_dim,
        float                 scale,
        bool                  causal,
        uint32_t              window);

int ds4_gpu_motif3_expanded_attention_range_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *lse,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t              n_query,
        uint32_t              query_pos0,
        uint32_t              n_kv,
        uint32_t              kv_pos0,
        uint32_t              q_heads,
        uint32_t              kv_heads,
        uint32_t              key_dim,
        uint32_t              value_dim,
        float                 scale,
        uint32_t              window);

int ds4_gpu_motif3_merge_attention_states_tensor(
        ds4_gpu_tensor       *attention,
        ds4_gpu_tensor       *lse,
        const ds4_gpu_tensor *prefix_attention,
        const ds4_gpu_tensor *prefix_lse,
        uint32_t              rows,
        uint32_t              q_heads,
        uint32_t              value_dim);

int ds4_gpu_motif3_differential_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *attention,
        const ds4_gpu_tensor *lambda,
        const ds4_gpu_tensor *gate,
        uint32_t                rows,
        uint32_t                kv_heads,
        uint32_t                group_size,
        uint32_t                value_dim,
        int                     round_bf16);

/* dots3-note: interleaved-rope dual-geometry latent MLA, headwise output
 * gate, official noaux_tc router, and the DSA lightning indexer (LayerNorm
 * with bias, FP8-E4M3 round trip, causal scores, shared top-k). */
int ds4_gpu_dots3_rms_norm_dev_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *in,
        const ds4_gpu_tensor *weight,
        uint32_t                dim,
        uint32_t                in_stride,
        uint32_t                in_off,
        uint32_t                rows,
        float                   eps);
int ds4_gpu_dots3_layernorm_dev_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *weight,
        const ds4_gpu_tensor *bias,
        uint32_t                dim,
        uint32_t                rows,
        float                   eps);
int ds4_gpu_dots3_rope_interleaved_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                head_dim,
        uint32_t                rot_dim,
        uint32_t                rot_off);
int ds4_gpu_dots3_store_latent_kpe_tensor(
        ds4_gpu_tensor       *latent_cache,
        ds4_gpu_tensor       *k_pe_cache,
        const ds4_gpu_tensor *latent,
        const ds4_gpu_tensor *k_pe,
        const ds4_gpu_tensor *positions,
        uint32_t                rows,
        uint32_t                cache_cap,
        uint32_t                latent_dim,
        uint32_t                rope_dim,
        bool                    ring);
int ds4_gpu_dots3_latent_attention_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *q_absorbed,
        const ds4_gpu_tensor *latent_cache,
        const ds4_gpu_tensor *k_pe_cache,
        const ds4_gpu_tensor *selected,
        uint32_t                sel_stride,
        uint32_t                rows,
        uint32_t                pos0,
        uint32_t                cache_cap,
        uint32_t                window,
        uint32_t                q_heads,
        uint32_t                latent_dim,
        uint32_t                qk_nope,
        uint32_t                qk_rope,
        float                   scale);
/* Decode widths: the same attention with the key list split across
 * DOTS3_ATTN_SPLITS blocks and merged through `partial` (rows x heads x
 * splits x (latent_dim + 4) floats); falls back to the serial kernel when
 * the split does not apply. */
int ds4_gpu_dots3_latent_attention_split_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *partial,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *q_absorbed,
        const ds4_gpu_tensor *latent_cache,
        const ds4_gpu_tensor *k_pe_cache,
        const ds4_gpu_tensor *selected,
        uint32_t                sel_stride,
        uint32_t                rows,
        uint32_t                pos0,
        uint32_t                cache_cap,
        uint32_t                window,
        uint32_t                q_heads,
        uint32_t                latent_dim,
        uint32_t                qk_nope,
        uint32_t                qk_rope,
        float                   scale);
int ds4_gpu_dots3_gate_mul_tensor(
        ds4_gpu_tensor       *attn,
        const ds4_gpu_tensor *gate_logits,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                value_dim);
int ds4_gpu_dots3_router_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const ds4_gpu_tensor *logits,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        uint32_t                n_expert,
        uint32_t                n_used,
        uint32_t                n_tokens);
int ds4_gpu_dots3_fp8_roundtrip_tensor(
        ds4_gpu_tensor       *x,
        uint32_t                n_blocks);
int ds4_gpu_dots3_idx_store_tensor(
        ds4_gpu_tensor       *cache,
        const ds4_gpu_tensor *rows_data,
        const ds4_gpu_tensor *positions,
        uint32_t                rows,
        uint32_t                cache_cap);
int ds4_gpu_dots3_idx_score_tensor(
        ds4_gpu_tensor       *scores,
        const ds4_gpu_tensor *q_idx,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *q_positions,
        uint32_t                n_queries,
        uint32_t                n_keys,
        uint32_t                key_cache_cap,
        float                   w_scale);
int ds4_gpu_dots3_scale_tensor(
        ds4_gpu_tensor       *x,
        float                   scale,
        uint64_t                n);
int ds4_gpu_routed_moe_one_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x);

/* Raw GLM expert weights owned by the bounded SSD cache. Slot strides include
 * padding; selected IDs index slots, preserving router order and weights. */
int ds4_gpu_glm53_moe_owned(
        ds4_gpu_tensor *out, ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid, ds4_gpu_tensor *down,
        const ds4_gpu_tensor *gate_w, const ds4_gpu_tensor *up_w,
        const ds4_gpu_tensor *down_w, uint32_t gate_type, uint32_t down_type,
        uint64_t gate_stride, uint64_t down_stride,
        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        uint32_t experts, uint32_t used, uint32_t tokens, float clamp,
        const ds4_gpu_tensor *x);

int ds4_gpu_routed_moe_batch_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        uint32_t                layer_index,
        uint32_t                n_tokens,
        bool                   *mid_is_f16);

/* v0.5 inc-8 F5: defer-sum sibling of the batch entry.  When it returns 1
 * with *out_sum_deferred = 1, `down` holds per-expert unsummed rows and
 * `out` is NOT written — consume via the moe-variant fused expand or
 * ds4_gpu_moe_sum_tensor.  Metal never defers (forwards + reports 0). */
int ds4_gpu_routed_moe_batch_defer_sum_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *gate,
        ds4_gpu_tensor       *up,
        ds4_gpu_tensor       *mid,
        ds4_gpu_tensor       *experts,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                gate_offset,
        uint64_t                up_offset,
        uint64_t                down_offset,
        uint32_t                gate_type,
        uint32_t                down_type,
        uint64_t                gate_expert_bytes,
        uint64_t                gate_row_bytes,
        uint64_t                down_expert_bytes,
        uint64_t                down_row_bytes,
        uint32_t                expert_in_dim,
        uint32_t                expert_mid_dim,
        uint32_t                out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t                n_total_expert,
        uint32_t                n_expert,
        float                   clamp,
        const ds4_gpu_tensor *x,
        uint32_t                layer_index,
        uint32_t                n_tokens,
        bool                   *mid_is_f16,
        int                    *out_sum_deferred);

/* =========================================================================
 * Hyper-Connection Kernels.
 * =========================================================================
 *
 * HC kernels reduce four residual streams before a sublayer and expand the
 * sublayer output back into four streams afterward.
 */

int ds4_gpu_hc_split_sinkhorn_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *mix,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps);

int ds4_gpu_hc_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint32_t                n_embd,
        uint32_t                n_hc);

/* DSpark D4.5c inline capture: mean over n_hc HC lanes of `hc` ([n_tokens x
 * n_hc x n_embd]) -> `concat` ([n_tokens x (n_slots*n_embd)]) at column
 * slot*n_embd.  Enqueue right after a layer's encode to snapshot its mean hidden
 * into the fusion concat without a readback. */
int ds4_gpu_dspark_capture_mean_tensor(
        ds4_gpu_tensor       *concat,
        const ds4_gpu_tensor *hc,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_tokens,
        uint32_t                slot,
        uint32_t                n_slots);

int ds4_gpu_hc_weighted_sum_split_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

/* Release decode fused HC pre-sublayer operation: split the HC mixer and
 * immediately reduce four HC streams into the active 4096-wide sublayer row. */
int ds4_gpu_hc_split_weighted_sum_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps);

int ds4_gpu_hc_split_weighted_sum_norm_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint64_t                norm_weight_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps,
        float                   norm_eps);

/* M2-Inc1: fused decode HC stage.  Drop-in for the three-call chain
 *   rms_norm_plain(flat_scratch, residual_hc) ->
 *   matmul_f16(mix, fn_weight, flat_scratch) ->
 *   hc_split_weighted_sum_norm(out, norm_out, split, mix, residual_hc).
 * CUDA runs one cooperative kernel when preconditions hold (n_hc==4, F16 fn
 * weights, decode single row); otherwise -- and always on Metal -- it
 * executes the unfused chain.  flat_scratch is only written on the fallback
 * path.  Kill switch: DS4_CUDA_NO_HC_STAGE_FUSED.
 * emit_q8 (M2-Inc1b, CUDA fused path only): bit 0 emits q8_0 codes of
 * norm_out in-kernel and hands them to the next consumer entry, eliding its
 * quantize prelude; pass 0 unless a q8_0 GEMV consumes norm_out next.  Fold
 * kill switch: DS4_CUDA_NO_HC_Q8_FOLD. */
int ds4_gpu_hc_stage_fused_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *norm_out,
        ds4_gpu_tensor       *split,
        ds4_gpu_tensor       *mix,
        ds4_gpu_tensor       *flat_scratch,
        const ds4_gpu_tensor *residual_hc,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                fn_weight_offset,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint64_t                norm_weight_offset,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                sinkhorn_iters,
        float                   eps,
        float                   norm_eps,
        uint32_t                emit_q8);

/* M2-Inc2b: fused head_rms_norm + q rope_tail with device-scalars pos
 * (capture-safe).  Returns 0 on any precondition miss and ALWAYS on Metal;
 * callers fall back to the separate head_rms_norm + rope_tail_scalars
 * chain, which is bit-exact to this kernel. */
/* v0.5 inc-8: fused per-head RMS-norm + q-rope tail for the eager batch
 * path (one read/write of the head row instead of two; math bit-exact vs
 * the head_rms_norm + rope_tail pair — the tail values get the rms scale
 * applied inline before rotation).  positions: optional per-row absolute
 * positions (n_tok int32), NULL = scalar pos0 + t.  Returns 0 when not
 * taken (shape mismatch or Metal) — callers fall back to the pair. */
int ds4_gpu_head_rms_norm_rope_tail_tensor(
        ds4_gpu_tensor       *x,
        uint32_t                n_tok,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        const ds4_gpu_tensor *positions,
        uint32_t                n_ctx_orig,
        bool                    inverse,
        float                   freq_base,
        float                   freq_scale,
        float                   ext_factor,
        float                   attn_factor,
        float                   beta_fast,
        float                   beta_slow,
        float                   eps);

int ds4_gpu_head_rms_norm_rope_tail_scalars_tensor(
        ds4_gpu_tensor *x, uint32_t n_tok, uint32_t n_head, uint32_t head_dim,
        uint32_t n_rot, const void *scalars, int32_t pos_offset, uint32_t pos_stride,
        uint32_t n_ctx_orig, bool inverse, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow,
        float eps);

/* M2-Inc2c: fused decode kv rope_tail + FP8 KV quantize + raw-cache store
 * (single row; pos and raw_row from the device scalars substrate).  Returns
 * 0 on any precondition miss and ALWAYS on Metal; callers fall back to the
 * rope_tail_scalars + fp8_kv_quantize + store_raw_kv chain (bit-exact). */
int ds4_gpu_kv_rope_fp8_store_scalars_tensor(
        ds4_gpu_tensor *kv, ds4_gpu_tensor *raw_cache, uint32_t raw_cap,
        uint32_t head_dim, uint32_t n_rot, const void *scalars, int32_t pos_offset,
        uint32_t n_ctx_orig, bool inverse, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow);

int ds4_gpu_output_hc_weights_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *pre,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                scale_offset,
        uint64_t                base_offset,
        uint32_t                n_hc,
        float                   eps);

int ds4_gpu_hc_expand_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_hc_expand_add_split_tensor(
        ds4_gpu_tensor       *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

/* P3-Inc2: fused batched hc_expand + next-HC-stage rms_norm f16 emission
 * (block_add == NULL -> plain expand, non-NULL -> add variant).  xh_out
 * receives the next mix GEMM's f16 activations.  1-ulp FMA-contraction
 * class vs the unfused expand + rms_norm_plain + f32_to_f16 chain (NOT
 * bit-exact; bounded-ulp selftest + quality battery gate it).  Returns 0
 * with all outputs untouched on any precondition miss. */
int ds4_gpu_hc_expand_rmsf16_split_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *xh_out,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc,
        float                   norm_eps);

/* v0.5 inc-8 F5: moe-variant of the fused expand — consumes the PER-EXPERT
 * UNSUMMED routed down output (from the defer-sum MoE entry) and folds the
 * guarded expert sum + shared add + HC expand + RMS + f16 emit into one
 * kernel.  Returns 0 when not taken; callers then run
 * ds4_gpu_moe_sum_tensor + the unfused expand. */
int ds4_gpu_hc_expand_rmsf16_split_moe_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *xh_out,
        const ds4_gpu_tensor *moe_down_unsummed,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc,
        uint32_t                n_expert_used,
        float                   norm_eps);

/* v0.5 inc-8 F5: guarded standalone expert sum (bit-identical to the MoE
 * path's internal sum) — the fallback consumer for a deferred sum. */
int ds4_gpu_moe_sum_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *down,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                n_tokens);

int ds4_gpu_hc_expand_add_split_n2_rows_tensor(
        ds4_gpu_tensor       *out0_hc,
        ds4_gpu_tensor       *out1_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_shared_down_hc_expand_q8_0_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *shared_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_matmul_q8_0_hc_expand_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_matmul_q8_0_hc_expand_n2_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

int ds4_gpu_matmul_q8_0_hc_expand_n2_split_residual_tensor(
        ds4_gpu_tensor       *out_hc,
        ds4_gpu_tensor       *block_out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual0_hc,
        const ds4_gpu_tensor *residual1_hc,
        const ds4_gpu_tensor *split,
        uint32_t                n_embd,
        uint32_t                n_hc);

/* Solar Open2 recurrent KDA. All tensors are f32 and device-resident. The
 * convolution states are [head, dim, conv_kernel], and recurrent_state is
 * [head, key_dim, value_dim]. A rewind must restore all four state tensors. */
int ds4_gpu_solar_kda_decode_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *recurrent_state,
        ds4_gpu_tensor       *q_conv_state,
        ds4_gpu_tensor       *k_conv_state,
        ds4_gpu_tensor       *v_conv_state,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *k_raw,
        const ds4_gpu_tensor *v_raw,
        const ds4_gpu_tensor *g_raw,
        const ds4_gpu_tensor *beta_logits,
        const ds4_gpu_tensor *q_conv_weight,
        const ds4_gpu_tensor *k_conv_weight,
        const ds4_gpu_tensor *v_conv_weight,
        const ds4_gpu_tensor *decay_scale,
        const ds4_gpu_tensor *dt_bias,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                conv_kernel,
        float                   gate_lower_bound);

/* GLM 5.3 shares Solar's KDA state layout but uses sigmoid beta and
 * sigmoid-bounded log decay. */
#ifndef DS4_GLM53_VISION_TYPES_DEFINED
#define DS4_GLM53_VISION_TYPES_DEFINED
#define DS4_GLM53_VISION_LAYERS 24u
typedef struct {
    uint64_t norm1;
    uint64_t qkv_weight;
    uint64_t qkv_bias;
    uint64_t q_norm;
    uint64_t k_norm;
    uint64_t attn_proj_weight;
    uint64_t attn_proj_bias;
    uint64_t norm2;
    uint64_t gate_weight;
    uint64_t gate_bias;
    uint64_t up_weight;
    uint64_t up_bias;
    uint64_t down_weight;
    uint64_t down_bias;
} ds4_glm53_vision_layer_weights;

typedef struct ds4_glm53_vision_weights {
    uint64_t patch_weight;
    uint64_t patch_bias;
    uint64_t post_norm;
    uint64_t downsample_weight;
    uint64_t downsample_bias;
    uint64_t merger_proj;
    uint64_t merger_norm;
    uint64_t merger_norm_bias;
    uint64_t merger_gate;
    uint64_t merger_up;
    uint64_t merger_down;
    uint32_t out_width;   /* the text hidden size */
    float clamp;          /* bound of the SwiGLU inputs, FLT_MAX for none */
    ds4_glm53_vision_layer_weights layer[DS4_GLM53_VISION_LAYERS];
} ds4_glm53_vision_weights;
#endif

int ds4_gpu_glm53_vision_encode(
        float                          *out,
        const float                    *patches,
        uint32_t                        grid_h,
        uint32_t                        grid_w,
        const void                     *model_map,
        uint64_t                        model_size,
        const ds4_glm53_vision_weights *weights);

int ds4_gpu_glm53_scatter_image_hc(
        ds4_gpu_tensor       *hc,
        const ds4_gpu_tensor *image,
        uint32_t              dst_row,
        uint32_t              image_row,
        uint32_t              rows,
        uint32_t              total_rows,
        uint32_t              n_embd,
        uint32_t              n_hc);

int ds4_gpu_glm53_kda_decode_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *recurrent_state,
        ds4_gpu_tensor       *q_conv_state,
        ds4_gpu_tensor       *k_conv_state,
        ds4_gpu_tensor       *v_conv_state,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *k_raw,
        const ds4_gpu_tensor *v_raw,
        const ds4_gpu_tensor *g_raw,
        const ds4_gpu_tensor *beta_logits,
        const ds4_gpu_tensor *q_conv_weight,
        const ds4_gpu_tensor *k_conv_weight,
        const ds4_gpu_tensor *v_conv_weight,
        const ds4_gpu_tensor *decay_scale,
        const ds4_gpu_tensor *dt_bias,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                conv_kernel,
        float                   gate_lower_bound);

/* Independent single-token rows backed by a bank-major Solar state slab.
 * Offsets are byte offsets inside one bank; bank_ids selects the bank owned
 * by each token row.  This is the continuous-batching decode primitive: unlike
 * prefill, rows do not share or advance one recurrent state in sequence. */
int ds4_gpu_solar_kda_decode_banks_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state_slab,
        uint64_t                state_bank_stride,
        uint64_t                recurrent_offset,
        uint64_t                q_conv_offset,
        uint64_t                k_conv_offset,
        uint64_t                v_conv_offset,
        const ds4_gpu_tensor *bank_ids,
        uint32_t                n_tokens,
        uint32_t                max_banks,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *k_raw,
        const ds4_gpu_tensor *v_raw,
        const ds4_gpu_tensor *g_raw,
        const ds4_gpu_tensor *beta_logits,
        const ds4_gpu_tensor *q_conv_weight,
        const ds4_gpu_tensor *k_conv_weight,
        const ds4_gpu_tensor *v_conv_weight,
        const ds4_gpu_tensor *decay_scale,
        const ds4_gpu_tensor *dt_bias,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                conv_kernel,
        float                   gate_lower_bound);

int ds4_gpu_glm53_kda_decode_banks_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state_slab,
        uint64_t                state_bank_stride,
        uint64_t                recurrent_offset,
        uint64_t                q_conv_offset,
        uint64_t                k_conv_offset,
        uint64_t                v_conv_offset,
        const ds4_gpu_tensor *bank_ids,
        uint32_t                n_tokens,
        uint32_t                max_banks,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *k_raw,
        const ds4_gpu_tensor *v_raw,
        const ds4_gpu_tensor *g_raw,
        const ds4_gpu_tensor *beta_logits,
        const ds4_gpu_tensor *q_conv_weight,
        const ds4_gpu_tensor *k_conv_weight,
        const ds4_gpu_tensor *v_conv_weight,
        const ds4_gpu_tensor *decay_scale,
        const ds4_gpu_tensor *dt_bias,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                conv_kernel,
        float                   gate_lower_bound);

/* Bytes needed by the production-width chunked prefill path.  Zero means the
 * shape or a sub-64-token short append uses the generic sequence path.  The
 * caller owns this workspace, so independent graphs/sessions never share
 * mutable CUDA scratch. */
static inline uint64_t ds4_gpu_solar_kda_prefill_scratch_bytes(
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t head_dim) {
    enum { chunk = 64u, dim = 128u };
    if (n_tokens < chunk || n_head == 0u || head_dim != dim) return 0u;
    const uint64_t vector_count = (uint64_t)n_head * dim;
    if (vector_count > UINT64_MAX / n_tokens / sizeof(float)) return 0u;
    const uint64_t plane_raw =
        (uint64_t)n_tokens * vector_count * sizeof(float);
    if (plane_raw > UINT64_MAX - 255u) return 0u;
    const uint64_t plane = (plane_raw + 255u) & ~UINT64_C(255);
    const uint64_t n_chunks = ((uint64_t)n_tokens - 1u) / chunk + 1u;
    const uint64_t mq_per =
        (uint64_t)chunk * chunk * sizeof(float);
    if (n_chunks > UINT64_MAX / n_head ||
        n_chunks * n_head > UINT64_MAX / mq_per) {
        return 0u;
    }
    const uint64_t mq_raw = n_chunks * n_head * mq_per;
    if (mq_raw > UINT64_MAX - 255u) return 0u;
    const uint64_t mq = (mq_raw + 255u) & ~UINT64_C(255);
    return plane <= (UINT64_MAX - mq) / 6u ? 6u * plane + mq : 0u;
}

/* Token-major KDA continuation.  At Solar's 128-wide production shape,
 * scratch selects the 64-token delta-rule transform; a NULL scratch retains
 * the exact-order sequence fallback.  Both paths carry recurrent and
 * convolution state across arbitrary caller chunks. */
int ds4_gpu_solar_kda_prefill_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scratch,
        ds4_gpu_tensor       *recurrent_state,
        ds4_gpu_tensor       *q_conv_state,
        ds4_gpu_tensor       *k_conv_state,
        ds4_gpu_tensor       *v_conv_state,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *k_raw,
        const ds4_gpu_tensor *v_raw,
        const ds4_gpu_tensor *g_raw,
        const ds4_gpu_tensor *beta_logits,
        const ds4_gpu_tensor *q_conv_weight,
        const ds4_gpu_tensor *k_conv_weight,
        const ds4_gpu_tensor *v_conv_weight,
        const ds4_gpu_tensor *decay_scale,
        const ds4_gpu_tensor *dt_bias,
        uint32_t                n_tokens,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                conv_kernel,
        float                   gate_lower_bound);

/* Ling-3.0-flash-VL.  The KDA recurrence, the latent MLA attention and the
 * routed-MoE operators are shared with Solar/GLM/Motif/Step; these entry
 * points cover what is specific to this family: group-limited sigmoid
 * routing, the VL M-RoPE and the BF16 MLA absorb pair. */
int ds4_gpu_ling3vl_kda_decode_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *recurrent_state,
        ds4_gpu_tensor       *q_conv_state,
        ds4_gpu_tensor       *k_conv_state,
        ds4_gpu_tensor       *v_conv_state,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *k_raw,
        const ds4_gpu_tensor *v_raw,
        const ds4_gpu_tensor *g_raw,
        const ds4_gpu_tensor *beta_logits,
        const ds4_gpu_tensor *q_conv_weight,
        const ds4_gpu_tensor *k_conv_weight,
        const ds4_gpu_tensor *v_conv_weight,
        const ds4_gpu_tensor *decay_scale,
        const ds4_gpu_tensor *dt_bias,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                conv_kernel,
        float                   gate_lower_bound);

int ds4_gpu_ling3vl_kda_decode_banks_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *state_slab,
        uint64_t                state_bank_stride,
        uint64_t                recurrent_offset,
        uint64_t                q_conv_offset,
        uint64_t                k_conv_offset,
        uint64_t                v_conv_offset,
        const ds4_gpu_tensor *bank_ids,
        uint32_t                n_tokens,
        uint32_t                max_banks,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *k_raw,
        const ds4_gpu_tensor *v_raw,
        const ds4_gpu_tensor *g_raw,
        const ds4_gpu_tensor *beta_logits,
        const ds4_gpu_tensor *q_conv_weight,
        const ds4_gpu_tensor *k_conv_weight,
        const ds4_gpu_tensor *v_conv_weight,
        const ds4_gpu_tensor *decay_scale,
        const ds4_gpu_tensor *dt_bias,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                conv_kernel,
        float                   gate_lower_bound);

int ds4_gpu_ling3vl_kda_prefill_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scratch,
        ds4_gpu_tensor       *recurrent_state,
        ds4_gpu_tensor       *q_conv_state,
        ds4_gpu_tensor       *k_conv_state,
        ds4_gpu_tensor       *v_conv_state,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *k_raw,
        const ds4_gpu_tensor *v_raw,
        const ds4_gpu_tensor *g_raw,
        const ds4_gpu_tensor *beta_logits,
        const ds4_gpu_tensor *q_conv_weight,
        const ds4_gpu_tensor *k_conv_weight,
        const ds4_gpu_tensor *v_conv_weight,
        const ds4_gpu_tensor *decay_scale,
        const ds4_gpu_tensor *dt_bias,
        uint32_t                n_tokens,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                conv_kernel,
        float                   gate_lower_bound);

int ds4_gpu_ling3vl_router(
        ds4_gpu_tensor       *ids,
        ds4_gpu_tensor       *weights,
        const ds4_gpu_tensor *logits,
        const void             *map,
        uint64_t                size,
        uint64_t                offset,
        uint32_t                rows,
        float                   weight_scale);

int ds4_gpu_ling3vl_mrope(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                head_stride,
        uint32_t                offset,
        uint32_t                rotary,
        uint32_t                section_t,
        uint32_t                section_h,
        uint32_t                hw_pairs,
        float                   attn_factor);
/* The same turn on BF16 rows, a block a row. */
int ds4_gpu_ling3vl_mrope_bf16(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *inv_freq,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                head_stride,
        uint32_t                offset,
        uint32_t                rotary,
        uint32_t                section_t,
        uint32_t                section_h,
        uint32_t                hw_pairs,
        float                   attn_factor);

int ds4_gpu_ling3vl_qk_absorb(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *q,
        const void             *map,
        uint64_t                size,
        uint64_t                k_b_offset,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                key_dim,
        uint32_t                qk_nope,
        uint32_t                latent_dim);

int ds4_gpu_ling3vl_value_project(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *latent,
        const void             *map,
        uint64_t                size,
        uint64_t                v_b_offset,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                latent_dim,
        uint32_t                value_dim);

/* 1 when both k_b and v_b resolve to device or managed memory; the expansion
 * GEMMs run cuBLAS TMA kernels, which fault on a mapped host weight. */
int ds4_gpu_ling3vl_expand_ready(
        const void             *map,
        uint64_t                size,
        uint64_t                k_b_offset,
        uint64_t                v_b_offset,
        uint32_t                heads,
        uint32_t                latent_dim,
        uint32_t                qk_nope,
        uint32_t                value_dim);

/* Expanded-MLA prefill: latent cache rows [slot0, slot0+rows) become per-head
 * K [rows][heads][qk_nope+qk_rope] and V [rows][heads][value_dim], BF16 when
 * kv_bf16 is set (the Ling range kernel) or FP32 (Motif's). */
int ds4_gpu_ling3vl_expand_kv(
        ds4_gpu_tensor       *k_full,
        ds4_gpu_tensor       *value,
        const ds4_gpu_tensor *latent_cache,
        const ds4_gpu_tensor *k_pe_cache,
        const void             *map,
        uint64_t                size,
        uint64_t                k_b_offset,
        uint64_t                v_b_offset,
        uint32_t                slot0,
        uint32_t                rows,
        uint32_t                heads,
        uint32_t                latent_dim,
        uint32_t                qk_nope,
        uint32_t                qk_rope,
        uint32_t                value_dim,
        int                     kv_bf16);

/* Attention of n_query rows at query_pos0 against one expanded segment of
 * n_kv keys at kv_pos0 (kv_pos0 <= query_pos0), with per-row/head LSE for
 * the segment merge.  kv_bf16 selects the matching kernel. */
int ds4_gpu_ling3vl_expanded_attn(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *lse,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k_full,
        const ds4_gpu_tensor *value,
        uint32_t                n_query,
        uint32_t                query_pos0,
        uint32_t                n_kv,
        uint32_t                kv_pos0,
        uint32_t                heads,
        uint32_t                key_dim,
        uint32_t                value_dim,
        float                   scale,
        int                     kv_bf16);

int ds4_gpu_ling3vl_vision_patch_position(
        ds4_gpu_tensor       *hidden,
        const void             *map,
        uint64_t                size,
        uint64_t                bias_offset,
        uint64_t                position_offset,
        const ds4_gpu_tensor *indices,
        const ds4_gpu_tensor *weights,
        uint32_t                rows,
        uint32_t                dim,
        uint32_t                positions);

int ds4_gpu_ling3vl_rms_norm(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *in,
        const void             *map,
        uint64_t                size,
        uint64_t                offset,
        uint32_t                dim,
        uint32_t                in_stride,
        uint32_t                rows,
        float                   eps);

int ds4_gpu_ling3vl_store_latent(
        ds4_gpu_tensor       *latent_cache,
        ds4_gpu_tensor       *k_pe_cache,
        const ds4_gpu_tensor *kv_norm,
        const ds4_gpu_tensor *kv_raw,
        uint32_t                rows,
        uint32_t                pos0,
        uint32_t                cache_cap,
        uint32_t                kv_raw_dim,
        uint32_t                latent_dim,
        uint32_t                rope_dim);

/* Decode n=1 uses the row-stable warp GEMV instead of cuBLAS.  Prefill
 * widths keep the existing BF16 GEMM.  DS4_LING3VL_NO_BF16_VEC=1 restores
 * cuBLAS for n=1.  Unset caches x in registers; kill
 * DS4_LING3VL_NO_GEMV_XREG=1 restores the streaming warp path. */
int ds4_gpu_ling3vl_matmul_bf16(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_ling3vl_matmul_f32(
        ds4_gpu_tensor       *out,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                in_dim,
        uint64_t                out_dim,
        const ds4_gpu_tensor *x,
        uint64_t                n_tok);

int ds4_gpu_ling3vl_gemv_pair(
        ds4_gpu_tensor       *out0,
        ds4_gpu_tensor       *out1,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                off0,
        uint64_t                off1,
        uint64_t                in_dim,
        uint64_t                out0_dim,
        uint64_t                out1_dim,
        const ds4_gpu_tensor *x);

/* Prefill widths (rows >= 8, 32-head groups, latent 512) use the dots3
 * tensor-core absorbed-MLA kernel.  Decode and DS4_LING3VL_NO_MLA_HMMA=1
 * keep Motif. */
int ds4_gpu_ling3vl_latent_attn(
        ds4_gpu_tensor       *latent_out,
        const ds4_gpu_tensor *q_full,
        const ds4_gpu_tensor *q_absorbed,
        const ds4_gpu_tensor *kv_latent_cache,
        const ds4_gpu_tensor *k_pe_cache,
        uint32_t                rows,
        uint32_t                pos0,
        uint32_t                cache_cap,
        uint32_t                window,
        uint32_t                q_heads,
        uint32_t                kv_latent_dim,
        uint32_t                qk_nope,
        uint32_t                qk_rope,
        float                   scale);

int ds4_gpu_glm53_kda_prefill_tensor(
        ds4_gpu_tensor       *out,
        ds4_gpu_tensor       *scratch,
        ds4_gpu_tensor       *recurrent_state,
        ds4_gpu_tensor       *q_conv_state,
        ds4_gpu_tensor       *k_conv_state,
        ds4_gpu_tensor       *v_conv_state,
        const ds4_gpu_tensor *q_raw,
        const ds4_gpu_tensor *k_raw,
        const ds4_gpu_tensor *v_raw,
        const ds4_gpu_tensor *g_raw,
        const ds4_gpu_tensor *beta_logits,
        const ds4_gpu_tensor *q_conv_weight,
        const ds4_gpu_tensor *k_conv_weight,
        const ds4_gpu_tensor *v_conv_weight,
        const ds4_gpu_tensor *decay_scale,
        const ds4_gpu_tensor *dt_bias,
        uint32_t                n_tokens,
        uint32_t                n_head,
        uint32_t                head_dim,
        uint32_t                conv_kernel,
        float                   gate_lower_bound);

/* GLM 5.3 DSA stores K-b as [head, lora, output] Q8_0 rather than the
 * ordinary dense-matrix layout. */
int ds4_gpu_glm53_k_b_project_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *kv_norm,
        const void           *model_map,
        uint64_t              model_size,
        uint64_t              weight_offset,
        uint32_t              n_tokens,
        uint32_t              kv_lora_dim,
        uint32_t              head_dim,
        uint32_t              n_head);

int ds4_gpu_solar_sigmoid_gate_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *gate,
        uint64_t                count);

/* x += (sum_e finite(down[token][e]) + shared), with the same slot order
 * and separate F32 additions as moe_sum + add + residual add. Inputs must
 * not overlap x. Returns 1 on success, 0 before launch (caller may fall
 * back), -1 after a failed launch (caller must fail, not add twice). */
int ds4_gpu_solar_moe_residual_tensor(
        ds4_gpu_tensor *x, const ds4_gpu_tensor *down,
        const ds4_gpu_tensor *shared, uint32_t hidden_size,
        uint32_t n_used, uint32_t rows);

int ds4_gpu_solar_head_rms_sigmoid_gate_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *weight,
        uint32_t                n_tokens,
        uint32_t                n_head,
        uint32_t                head_dim,
        float                   eps);

/* Solar Open2 full-attention KV formats. BF16 is the correctness oracle;
 * compressed rows keep one f16 scale per (position, K/V, KV head). */
#ifndef DS4_SOLAR_KV_FORMAT_DEFINED
#define DS4_SOLAR_KV_FORMAT_DEFINED
typedef enum {
    DS4_SOLAR_KV_BF16       = 0,
    DS4_SOLAR_KV_FP8        = 1,
    DS4_SOLAR_KV_FP4        = 2,
    DS4_SOLAR_KV_KFP8_VFP4 = 3,
} ds4_solar_kv_format;
#endif

uint64_t ds4_gpu_solar_kv_row_bytes(
        ds4_solar_kv_format format,
        uint32_t            n_head_kv,
        uint32_t            head_dim);

int ds4_gpu_solar_kv_store_tensor(
        ds4_gpu_tensor       *kv,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t                n_head_kv,
        uint32_t                head_dim,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                kv_cap,
        ds4_solar_kv_format     format);

/* One KV row per independent decode row.  kv_slab is bank-major, and each
 * row selects both its bank and absolute position through device u32 arrays. */
int ds4_gpu_solar_kv_store_banks_tensor(
        ds4_gpu_tensor       *kv_slab,
        const ds4_gpu_tensor *bank_ids,
        const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t                n_tokens,
        uint32_t                max_banks,
        uint64_t                bank_stride,
        uint32_t                n_head_kv,
        uint32_t                head_dim,
        uint32_t                kv_cap,
        ds4_solar_kv_format     format);

int ds4_gpu_solar_attention_decode_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv,
        uint32_t                n_head,
        uint32_t                n_head_kv,
        uint32_t                head_dim,
        uint32_t                kv_cap,
        uint32_t                pos,
        uint32_t                window,
        ds4_solar_kv_format     format);

int ds4_gpu_solar_attention_decode_split_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv,
        ds4_gpu_tensor       *partials,
        uint32_t                n_head,
        uint32_t                n_head_kv,
        uint32_t                head_dim,
        uint32_t                kv_cap,
        uint32_t                pos,
        uint32_t                window,
        uint32_t                chunk_len,
        ds4_solar_kv_format     format);

/* Split-KV decode for independent bank rows.  max_position is the largest
 * inclusive position in positions and bounds the launched split grid. */
int ds4_gpu_solar_attention_decode_banks_split_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv_slab,
        ds4_gpu_tensor       *partials,
        const ds4_gpu_tensor *bank_ids,
        const ds4_gpu_tensor *positions,
        uint32_t                n_tokens,
        uint32_t                max_banks,
        uint64_t                bank_stride,
        uint32_t                n_head,
        uint32_t                n_head_kv,
        uint32_t                head_dim,
        uint32_t                kv_cap,
        uint32_t                max_position,
        uint32_t                window,
        uint32_t                chunk_len,
        ds4_solar_kv_format     format);

int ds4_gpu_solar_attention_prefill_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_head,
        uint32_t                n_head_kv,
        uint32_t                head_dim,
        uint32_t                kv_cap,
        uint32_t                window,
        ds4_solar_kv_format     format);

/* =========================================================================
 * K-EXAONE (exaone-moe).
 * =========================================================================
 *
 * Plain GQA with per-head QK-norm and no attention sinks, so none of the
 * MLA/indexer entries above apply. See the block comment at the head of the
 * exaone section in ds4_cuda.cu for the KV row layout and the four
 * architecture details that are not in the GGUF metadata.
 */

int ds4_gpu_exaone_rms_norm_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                n_tokens,
        float                   eps);

/* The same RMSNorm over a BF16 weight (MiMo's VQ release). */
int ds4_gpu_exaone_rms_norm_bf16_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint32_t                n,
        uint32_t                n_tokens,
        float                   eps);

int ds4_gpu_exaone_add_tensor(
        ds4_gpu_tensor       *x,
        const ds4_gpu_tensor *y,
        uint64_t                count);

/* Per-head RMSNorm over head_dim then NeoX rotary, in place, for n_tokens
 * rows at absolute positions pos0 + t. do_rope is false on full-attention
 * layers: they carry no positional encoding at all. */
int ds4_gpu_exaone_qk_norm_rope_tensor(
        ds4_gpu_tensor       *v,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                norm_weight_offset,
        uint32_t                n_heads,
        uint32_t                head_dim,
        uint32_t                n_rot,
        uint32_t                pos0,
        uint32_t                n_tokens,
        float                   freq_base,
        float                   eps,
        int                     do_rope);

/* NeoX rotary without Q/K RMSNorm. K2-Horizon applies partial rotary on
 * every full-attention layer and has no q_norm/k_norm tensors. */
int ds4_gpu_exaone_rope_tensor(
        ds4_gpu_tensor *v,
        uint32_t        n_heads,
        uint32_t        head_dim,
        uint32_t        n_rot,
        uint32_t        pos0,
        uint32_t        n_tokens,
        float           freq_base);

/* Append n_tokens rows of K and V to the layer cache as f16. Slot is
 * position % kv_cap: a ring on sliding layers, the identity on full ones. */
int ds4_gpu_exaone_kv_store_tensor(
        ds4_gpu_tensor       *kv,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        uint32_t                kv_dim,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                kv_cap);

/* window == 0 means full attention. */
int ds4_gpu_exaone_attention_decode_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv,
        uint32_t                n_head,
        uint32_t                n_head_kv,
        uint32_t                head_dim,
        uint32_t                kv_cap,
        uint32_t                pos,
        uint32_t                window);

int ds4_gpu_exaone_attention_prefill_tensor(
        ds4_gpu_tensor       *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv,
        uint32_t                n_tokens,
        uint32_t                pos0,
        uint32_t                n_head,
        uint32_t                n_head_kv,
        uint32_t                head_dim,
        uint32_t                kv_cap,
        uint32_t                window);

/* sigmoid over the router logits, top-k on probs + exp_probs_b, weights read
 * back UNBIASED, normalized, then scaled by routed_scaling_factor. */
int ds4_gpu_exaone_router_tensor(
        ds4_gpu_tensor       *selected,
        ds4_gpu_tensor       *weights,
        const ds4_gpu_tensor *logits,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                bias_offset,
        int                     have_bias,
        uint32_t                n_expert,
        uint32_t                n_used,
        uint32_t                n_tokens,
        float                   weight_scale);

int ds4_gpu_exaone_swiglu_tensor(
        ds4_gpu_tensor       *mid,
        const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up,
        uint64_t                count);

/* Weighted sum over the routed slots plus the unweighted shared expert.
 * shared may be NULL. */
int ds4_gpu_exaone_moe_combine_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *down,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *shared,
        uint32_t                n_embd,
        uint32_t                n_used,
        uint32_t                n_tokens);

int ds4_gpu_exaone_moe_matmul_tensor(
        ds4_gpu_tensor       *out,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids,
        const void             *model_map,
        uint64_t                model_size,
        uint64_t                weight_offset,
        uint64_t                weight_bytes,
        uint32_t                weight_type,
        uint32_t                in_dim,
        uint32_t                out_dim,
        uint32_t                n_expert,
        uint32_t                n_tokens,
        uint32_t                n_expert_used);

/* Step 3.7 CUDA primitives. Frequencies contain the per-layer RoPE factors;
 * positions and the resulting cos/sin table remain on the execution stream. */
/* Step vision consumes one normalized 728/504 RGB crop at a time. */
int ds4_gpu_step37_columns(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
        uint32_t edge, uint32_t channels);
int ds4_gpu_step37_position(ds4_gpu_tensor *hidden,
        const void *map, uint64_t size, uint64_t offset, uint32_t edge);
int ds4_gpu_step37_vqkv(ds4_gpu_tensor *qkv,
        const void *map, uint64_t size, uint64_t offset, uint32_t edge);
int ds4_gpu_step37_vgelu(ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t offset, uint32_t rows);
int ds4_gpu_step37_vresidual(ds4_gpu_tensor *residual, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t bias, uint64_t scale, uint32_t rows);

/* Naive's pinned BF16 GQA and native E4M3 indexer. Buffers and positions
 * remain device-owned; the host does not inspect tensor internals. */
int ds4_gpu_naive_round(ds4_gpu_tensor *x, uint64_t count);
int ds4_gpu_naive_rope(ds4_gpu_tensor *x, const ds4_gpu_tensor *table,
        uint32_t heads, uint32_t width, uint32_t rows);
int ds4_gpu_naive_rms(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t offset, uint32_t rows);
int ds4_gpu_naive_key_norm(ds4_gpu_tensor *x, const void *map, uint64_t size,
        uint64_t weight, uint64_t bias, uint32_t rows);
int ds4_gpu_naive_kv_store(ds4_gpu_tensor *cache,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *positions, uint32_t heads, uint32_t rows, uint32_t capacity);
int ds4_gpu_naive_index_store(ds4_gpu_tensor *codes, ds4_gpu_tensor *scales,
        ds4_gpu_tensor *query, const ds4_gpu_tensor *key,
        const ds4_gpu_tensor *positions, uint32_t rows, uint32_t capacity);
int ds4_gpu_naive_select(ds4_gpu_tensor *ids, ds4_gpu_tensor *scores,
        ds4_gpu_tensor *a, ds4_gpu_tensor *b, const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *codes, const ds4_gpu_tensor *scales,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *positions,
        uint32_t history, uint32_t rows);
int ds4_gpu_naive_attention(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *cache, const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *ids, const void *map, uint64_t size, uint64_t sink,
        uint32_t heads, uint32_t capacity, uint32_t rows, uint32_t window);
int ds4_gpu_naive_router(ds4_gpu_tensor *ids, ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *logits, const void *map, uint64_t size,
        uint64_t offset, uint32_t rows);
int ds4_gpu_naive_swiglu(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up, uint64_t count);
/* BF16 SwiGLU directly into IQ2_XS Down. -1 declines before work,
 * 0 reports execution failure, and 1 means Down is already computed. */
int ds4_gpu_naive_down(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up, const ds4_gpu_tensor *ids,
        const void *map, uint64_t size, uint64_t offset, uint64_t bytes,
        uint32_t tokens);
int ds4_gpu_naive_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *down,
        const ds4_gpu_tensor *weights, uint32_t rows);
/* Optional ordered BF16 sum + in-place residual. All three F32 spans must
 * be disjoint. -1 declines before work, 0 fails, 1 means residual added. */
int ds4_gpu_naive_sum_add(ds4_gpu_tensor *cur, const ds4_gpu_tensor *down,
        const ds4_gpu_tensor *weights, uint32_t rows);
int ds4_gpu_naive_add(ds4_gpu_tensor *cur, const ds4_gpu_tensor *other, uint64_t count);
int ds4_gpu_naive_df_tap(ds4_gpu_tensor *out, const ds4_gpu_tensor *hidden,
        uint32_t first, uint32_t rows, uint32_t tap);
int ds4_gpu_naive_df_mask(ds4_gpu_tensor *hidden, const void *map,
        uint64_t size, uint64_t offset, uint32_t rows);
int ds4_gpu_naive_df_norm(ds4_gpu_tensor *x, const void *map, uint64_t size,
        uint64_t offset, uint32_t heads, uint32_t rows);
int ds4_gpu_naive_df_rope(ds4_gpu_tensor *x, const ds4_gpu_tensor *table,
        uint32_t heads, uint32_t rows);
int ds4_gpu_naive_df_store(ds4_gpu_tensor *cache, const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v, const ds4_gpu_tensor *positions, uint32_t rows);
int ds4_gpu_naive_df_attn(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *cache, const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        uint32_t first, uint32_t start, uint32_t rows);
int ds4_gpu_naive_df_conf(ds4_gpu_tensor *out, const ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *markov, const void *map, uint64_t size, uint64_t weight, uint64_t bias);
int ds4_gpu_naive_df_top2(ds4_gpu_tensor *out, const ds4_gpu_tensor *logits);

/* Fused unweighted SwiGLU + IQ2_XS expert down. Returns -1 for an
 * unsupported shape or the diagnostic fallback, 0 on failure, 1 on success. */
int ds4_gpu_mimo2_down(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up, const ds4_gpu_tensor *ids,
        const void *map, uint64_t size, uint64_t offset, uint64_t bytes,
        uint32_t tokens);
/* Optional routed sum + in-place residual. -1 declines before GPU work,
 * 0 reports failure, and 1 means the residual has already been added. */
int ds4_gpu_mimo2_sum_add(ds4_gpu_tensor *cur, const ds4_gpu_tensor *down,
        const ds4_gpu_tensor *weights, uint32_t rows);
/* Optional scale + residual; cur and attn must not overlap. The projection
 * is not modified. Returns -1 before work, 0 on failure, 1 after the add. */
int ds4_gpu_mimo2_attn_add(ds4_gpu_tensor *cur, const ds4_gpu_tensor *attn, uint32_t rows);
int ds4_gpu_mimo2_qkv(ds4_gpu_tensor *q, ds4_gpu_tensor *k, ds4_gpu_tensor *v,
        const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *table,
        uint32_t kv_heads, uint32_t rows);
int ds4_gpu_mimo2_kv_store(ds4_gpu_tensor *cache,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *positions, uint32_t kv_heads, uint32_t rows, uint32_t capacity);
/* 1 runs the host DFlash loops, 2 the device kernels, 0 a failed launch.
 * DS4_MIMO2_DFLASH_CPU=1 selects the host loops. */
int ds4_gpu_mimo2_dflash_attn(
        ds4_gpu_tensor *attn, ds4_gpu_tensor *q,
        ds4_gpu_tensor *k_ctx, ds4_gpu_tensor *k_noise,
        ds4_gpu_tensor *v_ctx, ds4_gpu_tensor *v_noise,
        const float *q_weight, const float *k_weight, const float *sinks,
        uint32_t q0, uint32_t n, uint32_t ctx);
int ds4_gpu_mimo2_attention(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *cache, const ds4_gpu_tensor *positions,
        const void *map, uint64_t size, uint64_t sink_offset,
        uint32_t kv_heads, uint32_t capacity, uint32_t rows, uint32_t window,
        uint32_t pos0);
/* ds4_gpu_mimo2_attention with the sinks of row `sink_row` of an F32
 * [layers][64] tensor (none when `sinks` is NULL). `fp8`: a full layer's
 * rows are the VQ release's E4M3 K/V with f16 head scales (1,296 B). */
int ds4_gpu_mimo2_attention_sinks(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *cache, const ds4_gpu_tensor *positions,
        const ds4_gpu_tensor *sinks, uint32_t sink_row,
        uint32_t kv_heads, uint32_t capacity, uint32_t rows, uint32_t window,
        uint32_t pos0, uint32_t fp8);
/* Store a full layer's K/V rows in that FP8 form (four KV heads). */
int ds4_gpu_mimo2_kv_store_fp8(ds4_gpu_tensor *cache,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *positions, uint32_t rows, uint32_t capacity);
int ds4_gpu_mimo2_router(ds4_gpu_tensor *ids, ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *logits, const void *map, uint64_t size,
        uint64_t offset, uint32_t rows);
int ds4_gpu_mimo2_patch(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
        const void *map, uint64_t size, uint64_t w0, uint64_t w1,
        uint32_t n, uint32_t oc, uint32_t ic, uint32_t kt, uint32_t patch);
int ds4_gpu_mimo2_rope(ds4_gpu_tensor *base, const ds4_gpu_tensor *cos,
        const ds4_gpu_tensor *sin, uint32_t n, uint32_t heads, uint32_t hd,
        uint32_t stride, uint32_t off);
int ds4_gpu_mimo2_attn(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const void *map, uint64_t size, uint64_t sink_off, int have_sink,
        uint32_t n, uint32_t q_heads, uint32_t kv_heads, uint32_t hd,
        uint32_t q_stride, uint32_t k_stride, uint32_t v_stride,
        uint32_t q_off, uint32_t k_off, uint32_t v_off,
        int window, int causal, int group);
int ds4_gpu_mimo2_bias(ds4_gpu_tensor *x, const void *map, uint64_t size,
        uint64_t offset, uint32_t n, uint32_t dim);
int ds4_gpu_mimo2_swiglu(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up, const void *map, uint64_t size,
        uint64_t gate_b, uint64_t up_b, int have_bias, uint32_t n, uint32_t dim);
int ds4_gpu_mimo2_gelu(ds4_gpu_tensor *x, uint32_t n);
int ds4_gpu_mimo2_ln(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t weight, uint64_t bias,
        int have_bias, uint32_t rows, uint32_t dim, float eps);
int ds4_gpu_mimo2_gather(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
        const ds4_gpu_tensor *index, uint32_t units, uint32_t width);
int ds4_gpu_mimo2_conv1d(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
        const void *map, uint64_t size, uint64_t weight, uint64_t bias, int have_bias,
        uint32_t n_in, uint32_t n_out, uint32_t cin, uint32_t cout,
        uint32_t k, uint32_t stride, uint32_t pad);
int ds4_gpu_mimo2_rvq(ds4_gpu_tensor *ids, ds4_gpu_tensor *residual,
        const void *map, uint64_t size, uint64_t offset,
        uint32_t n, uint32_t dim, uint32_t bins);
int ds4_gpu_mimo2_to_ctime(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
        uint32_t rows, uint32_t cols);
int ds4_gpu_mimo2_code_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *ids,
        const void *map, uint64_t size, uint64_t offset,
        uint32_t n, uint32_t dim, uint32_t vocab, uint32_t channels);

/* IQuest-Q1 primitives. These do not imply a qualified session graph.
 * Q/K RMS is per head; call it before partial NeoX RoPE. KV is Q8_0.
 * Caller admits monotonically contiguous live positions and ring retention. */
int ds4_gpu_iquest_rms(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t offset, uint32_t width, uint32_t rows);
int ds4_gpu_iquest_policy(void);
int ds4_gpu_iquest_rope(ds4_gpu_tensor *x, const ds4_gpu_tensor *positions,
        uint32_t heads, uint32_t rows, float theta);
int ds4_gpu_iquest_router(ds4_gpu_tensor *ids, ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *logits, uint32_t rows);
int ds4_gpu_iquest_kv(ds4_gpu_tensor *cache, const ds4_gpu_tensor *key,
        const ds4_gpu_tensor *value, const ds4_gpu_tensor *positions,
        uint32_t rows, uint32_t capacity);
int ds4_gpu_iquest_attn(ds4_gpu_tensor *out, const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *cache, const ds4_gpu_tensor *positions,
        const void *map, uint64_t size, uint64_t offset,
        uint32_t rows, uint32_t capacity, uint32_t window);
int ds4_gpu_iquest_add(ds4_gpu_tensor *out, const ds4_gpu_tensor *residual,
        const ds4_gpu_tensor *branch, uint32_t rows, float scale);
int ds4_gpu_iquest_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *experts,
        const ds4_gpu_tensor *weights, uint32_t rows);
int ds4_gpu_iquest_swiglu(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up, uint64_t count);
int ds4_gpu_iquest_expert(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids, const void *map, uint64_t size, uint64_t offset,
        uint32_t type, uint32_t in, uint32_t width, uint32_t rows,
        uint32_t used, uint32_t input_used);

int ds4_gpu_step37_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t offset,
        uint32_t width, uint32_t rows, float eps);
int ds4_gpu_step37_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *down,
                      const ds4_gpu_tensor *weights, uint32_t width, uint32_t rows);
int ds4_gpu_step37_swiglu(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate,
        const ds4_gpu_tensor *up, const ds4_gpu_tensor *weights,
        uint32_t width, uint32_t rows, float limit);
int ds4_gpu_step37_router(ds4_gpu_tensor *ids, ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *logits, const void *map, uint64_t size,
        uint64_t offset, uint32_t rows);
int ds4_gpu_step37_rope(ds4_gpu_tensor *table, const ds4_gpu_tensor *frequency,
        const ds4_gpu_tensor *positions, uint32_t rotary, uint32_t rows);
int ds4_gpu_step37_qk(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t offset,
        const ds4_gpu_tensor *table, uint32_t heads, uint32_t rotary, uint32_t rows);
int ds4_gpu_step37_gate(ds4_gpu_tensor *values, const ds4_gpu_tensor *gate,
        uint32_t heads, uint32_t rows);

/* DeepSeek V4.1 (ds41) VQ expert decode. All pointers are device pointers.
 * `ver`/`nc` come from the blob header and its payload (ds4vq_blob_ver, the
 * payload's u16 nc). The row probe is a diagnostic entry for the P4-1 gate:
 * it writes n raw row_dot results (gain included) for n consecutive rows
 * against one activation x of `cols` floats, so a one-hot x extracts the
 * decoded value at (row, c) exactly. Returns 1 on success. */
int ds4_gpu_v41_vq_row_probe(float *out, const uint8_t *blob, uint32_t ver, uint32_t nc,
        int32_t e, int which, uint32_t row, uint32_t rows, uint32_t cols,
        const float *x, uint32_t n);

/* DeepSeek V4.1 routed MoE, decode width (n_tok <= 8).  `model_map` is the
 * host mmap the blob lives in; the entry reads the version/codebook word
 * count from the host-side blob header, resolves the device pointer through
 * the native range resolver, and runs the fused VQ worker.  `out` receives
 * the f32 weighted sum (n_tok x out_dim) or may be NULL to leave the partial
 * sums for a tail.  `layer` is the gr (sidecar gain) slot, unused until the
 * sidecar store lands.  n_tok > 8 (the prefill GEMM) is not ported and is
 * refused by name.  Returns 1 on success. */
int ds4_gpu_v41_routed_moe_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t blob_offset, uint64_t blob_bytes,
        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
        uint32_t n_total_expert, uint32_t n_expert_used, float clamp,
        const ds4_gpu_tensor *x, uint32_t layer, uint32_t n_tok);
/* The decode-batch MoE tail (cuda_vq_decode.inc.cu:414): folds the routed
 * partial sums the out==NULL routed call left in the worker scratch and adds
 * the shared expert in one launch (the engine's tail==1 path). */
int ds4_gpu_v41_moe_tail_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *so, const ds4_gpu_tensor *weights,
        uint32_t n_tok, uint32_t n_used, uint32_t out_dim);

/* DeepSeek V4.1 fp8_32x32 (e4m3 plane + one ue8m0 per 32x32 tile; see
 * cuda/ds41_fp8blk.cuh).  `weight_offset` addresses the e4m3 plane in the
 * model map; the scale plane follows it.  n_tok <= 8 runs the fused GEMV;
 * the wkv entry's larger batches expand to bf16 + cuBLAS (in_dim % 512 == 0
 * chooses GEMV at n <= 8, cuda_v41_1.inc.cu:348).  round_out rounds the
 * whole output through bf16 once, the shared contract with the fp4 arm.
 * Returns 1 on success. */
int ds4_gpu_v41_matmul_fp8blk_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint32_t n_tok);
int ds4_gpu_v41_matmul_fp8blk_round_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint32_t n_tok, int round_out);
int ds4_gpu_v41_grouped_matmul_fp8blk_tensor(ds4_gpu_tensor *low, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t n_groups, uint64_t group_dim, uint64_t rank,
        const ds4_gpu_tensor *heads, uint32_t n_tok, int round_out);
/* The bf16 round-back (the fp4 arm folds it into its kernel; this is the fp8
 * side's own pass). */
int ds4_gpu_v41_round_bf16_tensor(ds4_gpu_tensor *x, uint64_t n);
/* Engram table rows: raw[rows][head_dim + head_dim/32] (e4m3 row + its ue8m0
 * tail) -> bf16 grid stored as f32, rows*head_dim values. */
int ds4_gpu_v41_engram_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *raw, uint32_t n_rows, uint32_t head_dim);

/* The engram gate (official Engram.forward): per (token, hc row) updates
 * hc in place from kv (the wkv output, [n_tok][n_hc+1][n_embd]) and the q/k
 * weights addressed by offset in the model map.  n_hc blocks per token. */
int ds4_gpu_v41_engram_gate_tensor(ds4_gpu_tensor *hc, const ds4_gpu_tensor *kv, const void *model_map, uint64_t model_size,
        uint64_t q_w_offset, uint64_t k_w_offset, uint32_t n_embd, uint32_t n_hc, uint32_t n_tok, float eps);

/* The engram read path's device side (the host half lives in Rust: shard
 * open, O_DIRECT pread, per-layer rounds).  Pinned mapped host memory; the
 * flag the graph's spin kernel waits on; the pinned->device zero-copy
 * upload.  See cuda/ds41_engram.cuh for the why of each. */
void *ds4_gpu_host_alloc(uint64_t bytes);
void ds4_gpu_host_free(void *p);
int ds4_gpu_host_flag_wait(const void *flag_pinned, const void *want_pinned, void *err_pinned);
int ds4_gpu_tensor_write_zerocopy(ds4_gpu_tensor *t, uint64_t offset, const void *pinned, uint64_t bytes);
/* device->pinned zero-copy readback (the graph's argmax landing; cuda_decode_graph.inc.cu:172-183) */
int ds4_gpu_tensor_read_zerocopy(void *pinned, const ds4_gpu_tensor *t, uint64_t offset, uint64_t bytes);

/* Decode-step CUDA graph primitives (cuda_decode_graph.inc.cu, cuda/ds41_graph.cuh).
 * capture_begin routes ds4_current_stream() onto the port's dedicated blocking
 * capture stream and returns 0 when another capture owns the routing;
 * capture_end restores the routing on every path and returns NULL when the
 * capture was voided (the caller must then run that step by direct dispatch).
 * The orchestration (buckets, device positions, accounting) lives in
 * ds4_ds41_graph.inc (the port of core_decode_graph.c). */
int ds4_gpu_decode_graph_capture_begin(void);
void *ds4_gpu_decode_graph_capture_end(void);
int ds4_gpu_decode_graph_launch(void *exec);
void ds4_gpu_decode_graph_free(void *exec);
/* The ds41 grow-only scratch generation (cuda/ds41_primitives.cuh): bumps
 * whenever a grow moves a pointer, so a captured graph can detect stale
 * addresses (the engine's ds4_gpu_v41_scratch_generation). */
uint64_t ds4_gpu_v41_scratch_generation(void);

/* Side-stream fork (the engine's cuda_lifecycle.inc.cu:332-388; the port's
 * implementation sits in ds4_cuda.cu next to the capture-stream routing).
 * mark records the fork event on the current main stream and returns 0 (the
 * caller falls back to serial) while a capture is active without a side
 * stream yet, or when DS41_NO_SIDE_STREAM is set (the kill switch); begin
 * waits the fork on the side stream and routes ds4_current_stream() onto it;
 * main switches back keeping the fork; join records the join event on the
 * side stream and waits it on the main.  Call sites: v41_moe and v41_attn_in
 * (ds4_ds41_forward.inc), the engine's conditions exactly. */
int ds4_gpu_side_mark(void);
int ds4_gpu_side_begin(void);
int ds4_gpu_side_main(void);
int ds4_gpu_side_join(void);

/* DeepSeek V4.1 forward primitives (P4-4).  The q4_K skeleton family
 * (cuda/ds41_q4k.cuh), the dense GEMVs and elementwise kernels
 * (cuda/ds41_dense.cuh), the hyper-connection family (cuda/ds41_hc.cuh) and
 * the attention primitives (cuda/ds41_attn.cuh).  All entries take n_tok <= 8
 * (the decode width); the n > 8 prefill arms are not ported yet and refuse by
 * name. */
int ds4_gpu_v41_matmul_q4k_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint32_t n_tok, int round_out);
/* Prefill (n > 8) q4p entries: 1 done, 0 failed, -1 not taken (run the
 * projections one by one).  The pair shares one prepared input; the output
 * pair runs attn_output_a and attn_output_b without materializing `low`. */
int ds4_gpu_v41_matmul_q4k_pair_tensor(ds4_gpu_tensor *out_a, uint64_t off_a, uint64_t dim_a,
        ds4_gpu_tensor *out_b, uint64_t off_b, uint64_t dim_b, const void *model_map, uint64_t model_size,
        uint64_t in_dim, const ds4_gpu_tensor *x, uint32_t n_tok);
int ds4_gpu_v41_out_proj_q4k_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t off_a, uint64_t off_b, uint32_t groups, uint64_t group_dim, uint64_t rank, uint64_t out_dim,
        const ds4_gpu_tensor *heads, uint32_t n_tok);
int ds4_gpu_v41_grouped_matmul_q4k_tensor(ds4_gpu_tensor *low, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint32_t n_groups, uint64_t group_dim, uint64_t rank,
        const ds4_gpu_tensor *heads, uint32_t n_tok, int round_out);
int ds4_gpu_v41_embed_q4k_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint64_t n_vocab, uint32_t n_tok, uint64_t dim);
int ds4_gpu_v41_matmul_f32_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint32_t n_tok);
int ds4_gpu_v41_matmul_bf16_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint32_t n_tok);
int ds4_gpu_v41_embed_fp4x32_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *tokens, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t n_vocab, uint32_t n_tok, uint32_t n_embd);
int ds4_gpu_v41_rms_norm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t dim, uint32_t n_tok, float eps);
/* Vision tower (DeepSeek-ViT + aligner; engine ds4_gpu_v41.h / cuda_v41_vision.inc.cu).
 * The two "dev_tensor" entries take their weights from a temporary device tensor
 * (the tower streams them off the --vision-gguf sidecar per block, core_v41_vision.c). */
int ds4_gpu_v41_matmul_bf16_dev_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *W,
        uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t n_tok);
int ds4_gpu_v41_rms_norm_dev_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const ds4_gpu_tensor *w,
        uint32_t dim, uint32_t n_tok, float eps);
int ds4_gpu_v41_vision_bias_add_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *bias, uint32_t n_tok, uint32_t dim);
int ds4_gpu_v41_vision_rope_tensor(ds4_gpu_tensor *qkv, uint32_t n_tok, uint32_t n_w, uint32_t n_head, uint32_t head_dim, float theta);
int ds4_gpu_v41_dense_attn_tensor(ds4_gpu_tensor *o, const ds4_gpu_tensor *qkv, uint32_t n_tok, uint32_t n_head, uint32_t head_dim);
int ds4_gpu_v41_swiglu_pair_tensor(ds4_gpu_tensor *h, const ds4_gpu_tensor *gu, uint32_t n_tok, uint32_t mid);
int ds4_gpu_v41_gelu_tensor(ds4_gpu_tensor *x, uint64_t n);
int ds4_gpu_v41_vision_unfold_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t n_h, uint32_t n_w, uint32_t dim, uint32_t r);
int ds4_gpu_v41_row_select_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *src, const ds4_gpu_tensor *rows, uint32_t n_tok, uint32_t dim);
int ds4_gpu_v41_rows_zero_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *rows, uint32_t n_tok, uint32_t dim);
int ds4_gpu_v41_add_tensor(ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint64_t n);
int ds4_gpu_v41_add_round_tensor(ds4_gpu_tensor *y, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, uint64_t n);
int ds4_gpu_v41_scale_round_tensor(ds4_gpu_tensor *x, uint64_t n, float s);
int ds4_gpu_v41_expand_hc_tensor(ds4_gpu_tensor *hc, const ds4_gpu_tensor *x, uint32_t n_embd, uint32_t n_hc, uint32_t n_tok);
int ds4_gpu_v41_hc_mix_tensor(ds4_gpu_tensor *mix, const ds4_gpu_tensor *hc, const void *model_map, uint64_t model_size,
        uint64_t fn_offset, uint32_t n_embd, uint32_t n_hc, uint32_t n_tok, float eps);
int ds4_gpu_v41_hc_split_tensor(ds4_gpu_tensor *pre, ds4_gpu_tensor *post, ds4_gpu_tensor *comb,
        const ds4_gpu_tensor *mix, const void *model_map, uint64_t model_size,
        uint64_t scale_offset, uint64_t base_offset, uint32_t n_hc, uint32_t iters, float eps, uint32_t n_tok);
int ds4_gpu_v41_hc_pre_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *hc, const ds4_gpu_tensor *pre,
        uint32_t n_embd, uint32_t n_hc, uint32_t n_tok);
int ds4_gpu_v41_hc_fused_tensor(ds4_gpu_tensor *pre, ds4_gpu_tensor *post, ds4_gpu_tensor *comb,
        ds4_gpu_tensor *x, ds4_gpu_tensor *xn, const ds4_gpu_tensor *mix, const ds4_gpu_tensor *hc,
        const ds4_gpu_tensor *pre_in, const void *model_map, uint64_t model_size,
        uint64_t scale_offset, uint64_t base_offset, uint64_t norm_offset,
        uint32_t n_embd, uint32_t n_hc, uint32_t iters, float hc_eps, float norm_eps, uint32_t n_tok);
int ds4_gpu_v41_hc_post_tensor(ds4_gpu_tensor *out_hc, const ds4_gpu_tensor *y, const ds4_gpu_tensor *res,
        const ds4_gpu_tensor *post, const ds4_gpu_tensor *comb, uint32_t n_embd, uint32_t n_hc, uint32_t n_tok);
int ds4_gpu_v41_rope_tensor(ds4_gpu_tensor *x, const ds4_gpu_tensor *pos, uint32_t n_tok, uint32_t n_head,
        uint32_t head_dim, uint32_t n_rot, float theta, uint32_t original_seq_len,
        float factor, float beta_fast, float beta_slow, bool inverse);
int ds4_gpu_v41_compress_pool_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *kv, const ds4_gpu_tensor *score,
        uint32_t n_tok, uint32_t ratio, uint32_t dim);
/* The graph route's compressor source step (cuda_v41_2.inc.cu:74-128): append
 * this batch's n rows after the pending rows at slot pos0%ratio, pool each
 * completed group (bit-identical arithmetic to the pool entry above), write
 * the new group positions g*ratio into posg, and (snap_kv non-NULL) store
 * [old pending rows | this batch's n rows] linearly for the spec rollback.
 * Position comes from the device slot posd; n <= 8. */
int ds4_gpu_v41_compress_step_n_tensor(ds4_gpu_tensor *pooled, ds4_gpu_tensor *posg, ds4_gpu_tensor *cpre_kv, ds4_gpu_tensor *cpre_sc,
        ds4_gpu_tensor *snap_kv, ds4_gpu_tensor *snap_sc, const ds4_gpu_tensor *ckv, const ds4_gpu_tensor *csc,
        const ds4_gpu_tensor *posd, uint32_t ratio, uint32_t dim, uint32_t n);
int ds4_gpu_v41_act_quant_fp8_tensor(ds4_gpu_tensor *x, uint32_t n_rows, uint32_t dim, uint32_t block);
int ds4_gpu_v41_act_quant_fp4_tensor(ds4_gpu_tensor *x, uint32_t n_rows, uint32_t dim, uint32_t block, bool e4m3_scale);
int ds4_gpu_v41_ckv_pack_tensor(ds4_gpu_tensor *cache, uint32_t g0, const ds4_gpu_tensor *rows, uint32_t n_rows,
        const ds4_gpu_tensor *posd, uint32_t ratio, uint32_t g_trash, uint32_t nbatch);
int ds4_gpu_v41_idxk_pack_tensor(ds4_gpu_tensor *cache, uint32_t g0, const ds4_gpu_tensor *rows, uint32_t n_rows,
        const ds4_gpu_tensor *posd, uint32_t ratio, uint32_t g_trash, uint32_t nbatch);
int ds4_gpu_v41_sparse_attn_tensor(ds4_gpu_tensor *o, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kv_win,
        const ds4_gpu_tensor *kv_comp, const ds4_gpu_tensor *idx,
        const void *model_map, uint64_t model_size, uint64_t sink_offset,
        uint32_t n_tok, uint32_t pos0, uint32_t window, uint32_t ng, uint32_t topk, uint32_t ratio,
        uint32_t n_head, uint32_t head_dim, float scale, int full_block, int ring,
        uint32_t win_lo, const ds4_gpu_tensor *posd, uint32_t pos_cap);
/* Call once before capturing a decode graph: grow the decode tensor-core
 * attention's local tiles to cap-segments x n_tok rows (no allocation is
 * allowed inside a capture).  n_tok is the graph's row count (1 for pure
 * decode, 1+k for the verify batch); one row short and the verify batch
 * re-grows inside the capture and voids the whole graph. */
int ds4_gpu_v41_attn_scratch_prepare(uint32_t n_tok, uint32_t n_head, uint32_t head_dim);
int ds4_gpu_v41_win_commit_tensor(ds4_gpu_tensor *win, uint32_t pos0, uint32_t n, uint32_t window, uint32_t head_dim,
        const ds4_gpu_tensor *posd);

/* Spec verify: save (back=0) / restore (back=1) the window-ring cells a verify
 * batch's commit overwrites (cuda/ds41_attn.cuh, engine cuda_kv_ring.inc.cu:34-68).
 * snap is indexed by batch row; the rollback restores the [keep, n) interval. */
int ds4_gpu_v41_win_ring_snap_tensor(ds4_gpu_tensor *win, ds4_gpu_tensor *snap, uint32_t pos0,
        uint32_t i0, uint32_t n, uint32_t window, uint32_t head_dim, int back,
        const ds4_gpu_tensor *posd);

/* DeepSeek V4.1 indexer (P4-4): score / candidate blocks / topk
 * (cuda/ds41_indexer.cuh, src/cuda/cuda_v41_indexer.inc.cu).  The candidate
 * list is the C2 compact form: [0] = selected block count, then ascending
 * block numbers; when a list is passed to score/topk, score rows are the
 * compact width ns = min(cand_cap*cand_bs, ng).  Eager prefill blocks score
 * on tensor cores (the engine's s8 mma variant, cuda/ds41_indexer_mma.cuh;
 * DS4_DS41_IDX_MMA=0 restores the scalar kernel);
 * ds4_gpu_v41_set_indexer_mma(1) is the engine's --idx-mma: every eager
 * width takes it.  Captured steps keep the scalar kernel. */
int ds4_gpu_v41_indexer_score_tensor(ds4_gpu_tensor *score, const ds4_gpu_tensor *q, const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *cand_list, uint32_t cand_bs, uint32_t cand_cap,
        uint32_t n_tok, uint32_t pos0, uint32_t ng, uint32_t n_head, uint32_t dk, uint32_t ratio,
        const ds4_gpu_tensor *posd);
int ds4_gpu_v41_candidate_blocks_tensor(ds4_gpu_tensor *cand_list, const ds4_gpu_tensor *score, uint32_t n_tok, uint32_t pos0,
        uint32_t ng, uint32_t ratio, uint32_t topk_blocks, uint32_t block_size,
        const ds4_gpu_tensor *posd);
int ds4_gpu_v41_candidate_scratch_prepare(uint32_t n_tok, uint32_t nb);
int ds4_gpu_v41_indexer_topk_tensor(ds4_gpu_tensor *idx, const ds4_gpu_tensor *score, uint32_t n_tok, uint32_t ng,
        uint32_t topk, uint32_t ratio, const ds4_gpu_tensor *posd,
        const ds4_gpu_tensor *cand_list, uint32_t cand_bs, uint32_t cand_cap);
void ds4_gpu_v41_set_indexer_mma(int on);

/* DeepSeek V4.1 router + SwiGLU (P4-4, cuda/ds41_router.cuh,
 * src/cuda/cuda_v41_3.inc.cu:8-107).  The route-bias override store
 * (ds4_gpu_v41_set_rb_override) is the zchain rb half; the router entry
 * consults its table by bias_offset when a layer is mounted. */
int ds4_gpu_v41_router_tensor(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, const ds4_gpu_tensor *logits,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        const ds4_gpu_tensor *bias_vl, const ds4_gpu_tensor *vl_rows,
        uint32_t n_tok, uint32_t n_expert, uint32_t topk, float route_scale);
int ds4_gpu_v41_swiglu_tensor(ds4_gpu_tensor *h, const ds4_gpu_tensor *gate, const ds4_gpu_tensor *up,
        uint32_t n_tok, uint32_t mid, float limit);
int ds4_gpu_v41_set_rb_override(const void *model_map, uint64_t model_size, uint64_t bias_offset,
        const float *host_delta, uint32_t n_expert);

/* The zchain gr half (cuda/ds41_vq_prefill.cuh, src/cuda/cuda_vq_prefill.inc.cu:246-258):
 * per-layer device table of [n_expert][out_dim] down-row gain overrides; host
 * NULL unloads the layer.  Both the VQ prefill and decode arms read g_v41_gr
 * (the engine's expression, cuda_v41_3.inc.cu:189-192). */
int ds4_gpu_v41_set_gr_override(uint32_t layer, const float *host, uint32_t n_expert, uint32_t out_dim);

/* Device argmax for the generate loop (ds4_ds41_gpu.cuh, the engine's
 * src/cuda/cuda_v41_4.inc.cu:349-365): index of the largest logit in
 * logits[row][0..n_vocab) to idx[0]; larger value wins, ties take the lower
 * index. */
int ds4_gpu_v41_argmax_tensor(ds4_gpu_tensor *idx, const ds4_gpu_tensor *logits, uint32_t row, uint32_t n_vocab);

/* The decode-sampling face the device kernel consumes (the engine's
 * ds4_gpu_v41.h:328).  `stream` separates the RNG streams: 0 = the verify /
 * pure-decode pick, 1 = the draft tower's own draw (core_v41_api.c:222). */
typedef struct {
    float temperature, top_p, min_p; int top_k; uint64_t seed; uint32_t stream;
} ds4_gpu_sample_params;

/* Device sampling kernel for the generate loop (cuda/ds41_sample.cuh, the
 * engine's src/cuda/cuda_v41_sample.inc.cu): one block per row, Gumbel-max
 * over the temperature/top_k/top_p/min_p kept set, each row's 16-byte slot
 * gets [full sample, accept flag, residual sample, kept-set size]; with
 * qlogits (the draft tower's rows) the accept/reject pair is the speculative
 * rejection sampling.  Row i's draft is tok[i+1]; the last row has none.
 * Returns 1 on success (launch only, no sync). */
int ds4_gpu_v41_sample_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *logits, uint32_t row0, uint32_t n_rows, uint32_t n_vocab,
                              const ds4_gpu_tensor *pos, const ds4_gpu_tensor *tok, const ds4_gpu_sample_params *sp, const ds4_gpu_tensor *qlogits);

/* ---- DSpark draft towers (cuda/ds41_draft.cuh, src/cuda/cuda_v41_draft.inc.cu) ---- */

/* The dense per-expert fp4x32 MoE (engine :101-141): out = sum_k rw_k *
 * down_e(x) with e from `selected`; used only by the per-expert tower form
 * (this artifact's towers carry one VQ blob and take the main fused decode
 * kernel with layer = DS4_N_LAYER + tower instead). */
int ds4_gpu_v41_mtp_moe_tensor(ds4_gpu_tensor *out, const void *model_map, uint32_t tower, const uint64_t *exp_off,
        uint32_t in_dim, uint32_t mid_dim, uint32_t out_dim, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights, uint32_t n_expert, uint32_t topk, float clamp,
        const ds4_gpu_tensor *x, uint32_t n_tok);

/* The main-hidden ring writer (engine :143-166): mean over the hc lanes of
 * n_rows rows -> slot `slot` of the [cap][n_slot][E] ring, row t at cell
 * (pos + t) % cap; posd (device int) overrides dst_pos0 for the graph path. */
int ds4_gpu_v41_hc_mean_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *hc, uint32_t n_embd, uint32_t n_hc,
        uint32_t n_rows, uint32_t src_row0, uint32_t slot, uint32_t n_slot, uint32_t dst_pos0, uint32_t cap,
        const ds4_gpu_tensor *posd);

/* Ring -> contiguous (engine :169-189): dst[t] = ring[(first_row + t) % cap]. */
int ds4_gpu_v41_ring_rows_tensor(ds4_gpu_tensor *dst, const ds4_gpu_tensor *ring, uint32_t row_floats, uint32_t cap,
        uint32_t first_row, uint32_t count, const ds4_gpu_tensor *firstd);

/* markov embed row gather by a device token id (engine :191-215); elem_bytes
 * from the GGUF type (2 = bf16, 4 = f32). */
int ds4_gpu_v41_row_gather_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t tab_offset, uint64_t n_rows, uint32_t dim, uint32_t elem_bytes,
        const ds4_gpu_tensor *ids, uint32_t which, uint32_t out_row);

/* logits row += bias row (engine :218-229). */
int ds4_gpu_v41_row_add_tensor(ds4_gpu_tensor *dst, uint64_t dst_row, const ds4_gpu_tensor *src, uint64_t n);

/* The markov bias cache (engine :232-267): lookup writes hit[0] = slot (>=0)
 * or -(slot)-2 on a miss (claiming the slot); add applies cache or bias+store. */
int ds4_gpu_v41_mkcache_lookup_tensor(ds4_gpu_tensor *hit, ds4_gpu_tensor *cache_ids, ds4_gpu_tensor *next,
        const ds4_gpu_tensor *ids, uint32_t which, uint32_t n_slots);
int ds4_gpu_v41_mkcache_add_tensor(ds4_gpu_tensor *logits, uint64_t row, const ds4_gpu_tensor *bias,
        ds4_gpu_tensor *cache, const ds4_gpu_tensor *hit, uint64_t n);

/* The decode bf16 GEMV with a device skip flag (cuda/ds41_dense.cuh, engine
 * cuda_v41_1.inc.cu:326-336): the markov cache hit returns the whole grid. */
int ds4_gpu_v41_matmul_bf16_skip_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint32_t n_tok,
        const ds4_gpu_tensor *skip);

#ifdef __cplusplus
}
#endif

#endif
