// SPDX-License-Identifier: MIT
// ds4_mmq.h - public C ABI for ds4's quantized matmul kernels.
//
// All functions are extern "C" so ds4.c / ds4_cuda.cu can call them
// without C++ compilation. Functions return 0 on success and non-zero on
// failure (with stderr error message). Device pointers are caller-owned.
//
// Phase 0: skeleton only. Q8_0 dense entry compiles and instantiates
// mul_mat_q_case<Q8_0> but is not yet wired into ds4_cuda.cu.
// Phase 1: Q8_1 activation quantizer wrapper added.
// Phase 2: Q8_0 dense entry verified against cublas+dequant baseline.
// Phase 3: Q2_K + IQ2_XXS dense entries.
// Phase 4: MoE _id variants of all three.

#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One-time init. Sets the current CUDA device and triggers lazy population
// of the device-info singleton. Safe to call repeatedly.
//
//   device: CUDA device ordinal (0 for the primary GPU).
// Returns 0 on success.
int ds4_mmq_init(int device);

// Query whether ds4_mmq is willing to handle a given matmul. Returns
//   1 if mmq is faster than dequant+cublas for this shape on this device,
//   0 otherwise (caller should fall back to its existing dequant+cublas path).
//
// Wraps ggml_cuda_should_use_mmq. type_x uses ds4 quant codes which match
// ggml's enum:
//   6  = Q5_0
//   8  = Q8_0
//   10 = Q2_K
//   11 = Q3_K
//   12 = Q4_K
//   13 = Q5_K
//   14 = Q6_K
//   16 = IQ2_XXS
//
//   ne11:      batch dimension (number of activation columns / tokens).
//   n_experts: 0 for dense matmul, >0 for MoE (e.g. 256 for V4 Flash).
int ds4_mmq_should_use(int type_x, int64_t ne11, int64_t n_experts);

// Inkling expert batches with canonical Q8_1 input and fixed MMVQ reductions.
// The byte query returns zero for unsupported types/shapes. All device spans
// are caller-owned and disjoint; the driver owns temporary stream-local work.
uint64_t ds4_mmq_inkling_wbytes(int type, int m, int k, int experts);
int ds4_mmq_inkling_moe(
        const void *weights, int type, const float *x, const int32_t *ids,
        float *out, int m, int k, int rows, int experts, int used,
        cudaStream_t stream);
int ds4_mmq_inkling_moe_iq2_aligned(
        const void *weights, const float *x, const int32_t *ids,
        float *out, int m, int k, int rows, int experts, int used,
        cudaStream_t stream);
int ds4_mmq_inkling_moe_iq2_xs_aligned(
        const void *weights, const float *x, const int32_t *ids,
        float *out, int m, int k, int rows, int experts, int used,
        cudaStream_t stream);
uint64_t ds4_mmq_iq2_xs_aligned_bytes(int M, int K, int n_experts);
int ds4_mmq_iq2_xs_aligned_derepack(
    const void *W_aligned, void *raw_out,
    int M, int K, int n_experts, cudaStream_t stream);

// Tensor-core prefill attention for the production 128-wide GQA head.
// The Solar entry decodes compressed K/V once per shared 16-key tile and
// reuses it across 64 query rows. Returns 0 on success and -1 when the
// shape or architecture is unsupported so callers can retain a fallback.
int ds4_mmq_exaone_prefill_attn_hmma(
        float *heads, const float *q, const void *kv,
        int n_tokens, int pos0, int n_head, int n_head_kv, int head_dim,
        int kv_cap, int window, float scale, cudaStream_t stream);

int ds4_mmq_solar_prefill_attn_hmma(
        float *heads, const float *q, const void *kv,
        int format, size_t row_bytes,
        int n_tokens, int pos0, int n_head, int n_head_kv, int head_dim,
        int kv_cap, int window, float scale, cudaStream_t stream);

// 1 when the warp-specialized kernel would run on this cache (copy
// alignment, device shared-memory opt-in); 0 when the pair kernel would
// run instead. DS4_SOLAR_FATTN_WS=0 forces the pair kernel.
int ds4_mmq_solar_prefill_attn_ws_available(const void *kv, size_t row_bytes);
// 1 when FP8 K/V rows (DS4_SOLAR_KV_FP8) can take the warp-specialized walk.
int ds4_mmq_fp8_prefill_attn_ws_available(const void *kv, size_t row_bytes);

// Inkling prefill attention on bf16 tensor cores: the current chunk's K/V
// rows are staged as bf16 into `stage` ([rows][2048] u16, the cache row
// layout), then 64-query x 2-head CTAs stream 64-key tiles through shared
// memory. Not byte-identical to the exact kernels (summation order and a
// bf16-pair probability). Returns 0 on success, -1 when unsupported (the
// caller keeps the exact kernels) and -2 on a launch error.
int ds4_mmq_inkling_prefill_attn_hmma(
        float *out, const float *q, const float *relative, const float *k, const float *v,
        uint16_t *stage, const uint16_t *cache, const uint32_t *position,
        uint32_t rows, uint32_t capacity, uint32_t extent, cudaStream_t stream);

// Motif-3 full-layer prefill in the compute-friendly MLA form used by the
// official vLLM port: expanded GQA Q/K (192) and V (128), while decode keeps
// the latent 512+64 MQA path.  One call attends a query chunk to one contiguous
// expanded KV range and optionally emits per-row/head log-sum-exp for merging
// chunked context ranges without materializing a full expanded KV cache.
int ds4_mmq_motif3_prefill_attn_hmma(
        float *heads, float *lse, const float *q,
        const float *k, const float *v,
        int n_query, int query_pos0, int n_kv, int kv_pos0,
        int n_head, int n_head_kv, int qk_dim, int v_dim,
        float scale, int window, cudaStream_t stream);

// Ling expanded-MLA prefill attention: the Motif 192/128 range kernel for
// BF16 K/V written by the expansion GEMMs, 64 query rows per block walking
// 64-key tiles (`tk` must be 64) with ldmatrix fragments. Same masks, online
// softmax, output and LSE as the Motif kernel.  Returns 0, -1 when the
// shape or tile is unsupported, -2 on a launch failure.
int ds4_mmq_ling3vl_prefill_attn_hmma(
        float *heads, float *lse, const float *q,
        const void *k, const void *v,
        int n_query, int query_pos0, int n_kv, int kv_pos0,
        int n_head, int qk_dim, int v_dim, float scale,
        int tk, cudaStream_t stream);
/* The same 192/128 BF16 range attention with a cp.async K/V ring and
 * 128-query tiles; bit-identical to the TK=64 kernel above.  `merge` folds
 * the segment into the running heads/lse in place, as the Motif-3 state
 * merge would. With pe, K holds 128 channels and pe points to the
 * segment's shared 64-channel BF16 rotary rows. */
int ds4_mmq_ling31_prefill_attn_pipe(
        float *heads, float *lse, const float *q,
        const void *k, const void *v, const void *pe,
        int n_query, int query_pos0, int n_kv, int kv_pos0,
        int n_head, int qk_dim, int v_dim, float scale, int merge, cudaStream_t stream);

// BF16 [K_nope,V] projections and shared rotary rows, optionally masked by DSA membership.
int ds4_mmq_xing_prefix_attn(float *out, const float *q, const void *joined, const void *latent,
        const uint32_t *mask, unsigned rows, unsigned pos, unsigned heads, float scale, cudaStream_t stream);

// dots3-note latent (absorbed-MLA) attention for prefill widths: one token's
// heads against that token's DSA top-k list (selected != NULL, gathered) or
// its causal / sliding-window range, both geometries (latent 512 / 1024,
// rope 64) over the BF16 latent + k_pe caches.  Q and P are rounded to
// BF16 for the MMA; the scalar kernel stays the decode path and the
// reference.  Returns 0, -1 when the shape is unsupported (caller keeps its
// fallback), -2 on a launch failure.
int ds4_mmq_dots3_prefill_attn_hmma(
        float *out, const float *q, const float *q_absorbed,
        const void *latent_cache, const void *k_pe_cache,
        const int32_t *selected, int sel_stride,
        int rows, int pos0, int cache_cap, int window,
        int q_heads, int latent_dim, int qk_nope, int qk_rope,
        float scale, cudaStream_t stream);

// dots3-note latent value projection (W_UV per head) for prefill widths on
// the owner's transposed Q8_0 artifact planes (scale: [head][j/32][128]
// half, code: [head][j][128] int8).  Activations rounded to BF16, int8
// codes exact, FP32 scales applied per 32-j block; gate_logits (optional,
// [rows][heads]) folds the headwise sigmoid gate into the epilogue.  Returns
// 0, -1 when the shape is unsupported (caller keeps its fallback), -2 on
// launch failure.
int ds4_mmq_dots3_value_project_hmma(
        float *heads, const float *latent, const void *scale,
        const void *code, const float *gate_logits, int rows, int q_heads,
        int latent_dim, cudaStream_t stream);

// dots3-note Q/K absorption (W_UK per head, raw Q8_0 attn_kv_b rows) for
// prefill widths.  Weights and activations rounded to BF16, FP32
// accumulate.  Returns 0, -1 when unsupported (caller keeps its fallback),
// -2 on launch failure.
int ds4_mmq_dots3_absorb_hmma(
        float *out, const float *q, const void *weight,
        int rows, int q_heads, int latent_dim, int qk_nope, int key_dim,
        int value_dim, size_t row_bytes, cudaStream_t stream);

// Dense matmul entry points. Per-type wrappers that all share the same
// underlying mul_mat_q template, parameterised by the weight quant type.
//
// All three variants compute:
//
//   out[col, row] = sum_k W[row, k] * X[k, col]      0 <= row < M, 0 <= col < N
//
// Layouts (matching ggml + llama.cpp mmq conventions, all on device):
//   W:       [M rows, K cols], row-major, packed in the type-specific block
//            format. K must be a multiple of 256.
//   X_f32:   [N rows, K cols] F32 row-major (logical [K, N] with K
//            innermost - i.e. for each "column" col of the logical [K, N]
//            matrix, K contiguous floats live at X[col*K .. col*K + K]).
//   out_f32: caller-allocated, M*N floats. mmq writes in column-major:
//            out[col*M + row]. Callers expecting row-major must transpose.
//
// Returns 0 on success, non-zero on validation or launch failure.

int ds4_mmq_q8_0_dense(
    const void  * W_q8_0,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

// Prism PQ2_0 (ternary Bonsai dense matmul weights): 128 values per block,
// one fp16 scale + 32 code bytes, levels -d/0/+d/+2d.  Same shape contract
// as the entries above; K must be a multiple of 256.
int ds4_mmq_pq2_0_dense(
    const void  * W_pq2_0,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

int ds4_mmq_pq2_0_dense_vec(
    const void  * W_pq2_0,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

// Row lookup (token embeddings): dequantize n_rows rows of a
// [n_rows, in_dim] PQ2_0 matrix to f32.  Rows are named by row0 + r when
// `tokens` is NULL, otherwise by the device-side token ids.  in_dim must be a
// multiple of 128.
int ds4_mmq_pq2_0_rows_f32(
    float        * out_f32,
    const void   * W_pq2_0,
    const int32_t* tokens,
    uint64_t       row0,
    uint32_t       n_rows,
    uint32_t       in_dim,
    cudaStream_t   stream);

// Two dense Q8_0 projections over the same activation. Quantizes X once;
// each output otherwise follows ds4_mmq_q8_0_dense exactly.
int ds4_mmq_q8_0_dense_pair(
    const void  * W0_q8_0,
    const void  * W1_q8_0,
    const float * X_f32,
    float       * out0_f32,
    float       * out1_f32,
    int           M0,
    int           M1,
    int           N,
    int           K,
    cudaStream_t  stream);

// v0.5 flat-pool p5a: same contract as ds4_mmq_q8_0_dense but the
// activation arrives PRE-QUANTIZED in the block_q8_1_mmq D4 layout
// (producer-emitted, op-for-op equal to quantize_mmq_q8_1<D4>; the fused
// own out_a kernel is the producer).  Y_q8_mmq must hold N*(K/128)
// 144-byte blocks (ib = kseg*N + row) plus mmq_x_max tail slack, which
// this entry zeroes.  Requires K such that GGML_PAD(K, MATRIX_ROW_PADDING)
// == K.  Returns 0 on success; callers fall back to the quantizing entry
// on any non-zero.
int ds4_mmq_q8_0_dense_preq(
    const void  * W_q8_0,
    const void  * Y_q8_mmq,
    size_t        y_bytes,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

// Same D4 operand and tail slack, with finite BF16 rounding in write-back.
int ds4_mmq_q8_0_bf16_preq(
    const void * W, const void * Y_q8_mmq, size_t y_bytes, float * out,
    int M, int N, int K, cudaStream_t stream);

// p5a verify instrument: reference quantize (dense_impl parameters) into a
// caller buffer, for byte-diffing producer emits.
int ds4_mmq_q8_0_quantize_ref(
    const float * X,
    void        * y,
    size_t        y_bytes,
    int           N,
    int           K,
    cudaStream_t  stream);

// Dense Q8_0 D2R on the kind-5 aligned artifact (weight server
// --repack-q8-aligned).  Same in/out contract as ds4_mmq_q8_0_dense but W is
// the ALIGNED artifact base ([half dq[nblk]][pad64][int8 qs]), and the shape
// must satisfy M % 128 == 0 && K % 128 == 0.  Callers gate on n_tok scale
// and K <= 4096 (o_proj's K=8192 measured faster on mmq).
enum {
    DS4_MMQ_Q8_0_D2R_DEFAULT_MIN_COLS = 512,
    DS4_MMQ_Q8_0_D2R_K128_DEFAULT_MIN_COLS = 4,
};

static inline int ds4_mmq_q8_0_dense_d2r_min_cols(
        uint64_t K, int general_min_cols, int k128_min_cols) {
    return K == 128u ? k128_min_cols : general_min_cols;
}

// Dense Q8_0 with K = 256n + 128 (K >= 384): the tensor's last four blocks
// run as the fused tail half-iteration, everything else as generic MMQ.
// Same in/out contract as ds4_mmq_q8_0_dense; -1 without launching when
// the shape is not covered.
int ds4_mmq_q8_0_dense_tail(
    const void  * W,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

int ds4_mmq_q8_0_dense_d2r(
    const void  * W_aligned,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

// flat-pool p5c: D2R dense over a producer-quantized token-major Y
// (block_q8_1_mmq D4, ib = kseg*N + row, requires GGML_PAD(K) == K).
// y_bytes must cover the payload plus max(mmq_x_max, 128) slack blocks;
// the slack is zeroed here each call (S1.1a).  Returns 0 on success;
// callers fall back to the quantizing entry on any non-zero.
int ds4_mmq_q8_0_dense_d2r_preq(
    const void  * W_aligned,
    const void  * Y_q8_mmq,
    size_t        y_bytes,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

int ds4_mmq_q2_K_dense(
    const void  * W_q2_K,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

int ds4_mmq_iq2_xxs_dense(
    const void  * W_iq2_xxs,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

// Q3_K is used by the Solar Open 2 and K-EXAONE mixed-quant recipes. The
// vendored mmq/mmvq templates already support it; expose the same contracts
// as the neighboring K-quants.
int ds4_mmq_q3_K_dense(
    const void  * W_q3_K,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

int ds4_mmq_q4_K_dense(
    const void  * W_q4_K,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

/* As ds4_mmq_q4_K_dense, with outputs rounded to BF16 in the sanitize pass. */
int ds4_mmq_q4_K_dense_bf16(
    const void  * W_q4_K,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

/* ds4_mmq_q8_0_dense for `count` matrices sharing X: one Q8_1 pass, then
 * no output scrub (Q8_0 x Q8_1 sums of finite scales and activations are
 * finite) or, with _bf16_many, every output rounded to BF16 in the same
 * pass that the scrub took. */
int ds4_mmq_q8_0_dense_raw_many(
    const void  * const * W_q8_0,
    float       * const * out_f32,
    const int   * M,
    int           count,
    const float * X_f32,
    int           N,
    int           K,
    cudaStream_t  stream);

int ds4_mmq_q8_0_dense_bf16_many(
    const void  * const * W_q8_0,
    float       * const * out_f32,
    const int   * M,
    int           count,
    const float * X_f32,
    int           N,
    int           K,
    cudaStream_t  stream);

/* ds4_mmq_q4_K_dense_raw for `count` matrices sharing X: one Q8_1 pass. */
int ds4_mmq_q4_K_dense_raw_many(
    const void  * const * W_q4_K,
    float       * const * out_f32,
    const int   * M,
    int           count,
    const float * X_f32,
    int           N,
    int           K,
    cudaStream_t  stream);

/* As ds4_mmq_q4_K_dense without the output pass: Q4_K x Q8_1 outputs of
 * finite activations are finite, and the caller keeps them in F32. */
int ds4_mmq_q4_K_dense_raw(
    const void  * W_q4_K,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

// MoE matmul entry points. For each (token, slot-within-token's-top-k) pair
// the kernel computes:
//
//   out[col, row] = sum_k W[ids[token, slot], row, k] * X[token, k]
//
// where col = token * n_expert_used + slot, row in [0, M).  The caller is
// responsible for any downstream sum-weighted-by-router-weights reduction
// across the n_expert_used dimension (Phase 5 wires this into ds4's
// existing moe_sum_kernel).
//
// Layouts:
//   W:       device pointer, [n_experts, M rows, K cols] in the
//            type-specific block format.  Per-expert slab is M*K/blck
//            blocks stored contiguously; experts are stacked.
//   X_f32:   device pointer, [n_tokens, K] F32 row-major (K innermost).
//   ids:     device pointer, [n_tokens, n_expert_used] int32_t row-major.
//            ids[t*n_expert_used + s] is the expert id for token t's
//            s-th routing slot.  Values must be in [0, n_experts).
//   out_f32: caller-allocated, M * n_tokens * n_expert_used floats.
//            Column-major: out[col*M + row].
//
// K must be a multiple of 256.  n_expert_used must be one of the values
// the vendored mm_ids_helper template specialises on: 2, 4, 6, 8, 16, 32
// (or any other value, which falls back to the generic path).  For V4
// Flash, n_expert_used = 6.
//
// Returns 0 on success, non-zero on validation or launch failure.

int ds4_mmq_q8_0_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q2_K_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_iq2_xxs_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// MiMo's unweighted SwiGLU + IQ2_XS down; rows are token/slot assignments.
int ds4_mmq_mimo2_down(const void *weights, const float *gate, const float *up,
        const int32_t *ids, float *out, int rows, cudaStream_t stream);

// Hy4's clamped SwiGLU + Q5_K down; rows are token/slot assignments.
int ds4_mmq_hy4_down(const void *weights, const float *gate, const float *up,
                     const int32_t *ids, float *out, int rows, int bound, cudaStream_t stream);

// Naive retains BF16 SiLU/product boundaries and the existing Down tile.
int ds4_mmq_naive_down(const void *weights, const float *gate, const float *up,
        const int32_t *ids, float *out, int rows, cudaStream_t stream);

int ds4_mmq_iq2_xs_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Routed down entries for a consumer that skips non-finite values at read
// (K2 moe_sum): same schedule, no standalone sanitize pass.
int ds4_mmq_iq2_xxs_moe_guarded(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_iq2_xs_moe_guarded(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_iq1_s_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_iq1_m_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q3_K_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Same result/layout as the unbounded entry, but the caller supplies a
// proven upper bound on rows routed to one expert.  Router-generated
// expert_bounds remains authoritative for every read and write; the bound
// only permits compact launch geometry.  A unique top-k router can safely
// use the unflattened forward-token count after [token, slot] is flattened.
int ds4_mmq_q3_K_moe_bounded(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

// ds4 (P4 Inc3): same contract as ds4_mmq_q2_K_moe but W_soa is the aligned
// row-pair-SoA artifact (weight server --repack-q2k-aligned, layout in
// ds4_mmq_q2_k_aligned_bytes' comment) instead of the raw block stream.  The
// tile loader reads the SoA sections directly -- bit-identical output to the
// raw path, no derepack scratch.
// CONTRACT DIFFERENCE (P3): unlike the raw entries, the output is NOT
// nonfinite-sanitized; the routed-MoE consumers (moe_mmq_swiglu / moe_sum
// with guard_nonfinite=1) sanitize at read, so the standalone whole-buffer
// pass is skipped.  New callers must sanitize at consumption.
int ds4_mmq_q2_K_moe_soa(
    const void    * W_soa,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             d2r_ncols_floor,   /* 0 = the shared d2r_min_cols policy */
    cudaStream_t    stream);

int ds4_mmq_q3_K_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q4_K_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Qwen3.8-Flash-Next high-precision routed experts. Q5_K/Q6_K cover
// gate/up and the 512-wide down segment. Q5_0 covers the 128-wide down tail,
// whose K dimension cannot be represented by a 256-value K-quant block.
int ds4_mmq_q5_K_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q5_K_moe_bounded(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

int ds4_mmq_q6_K_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q5_0_moe(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Expert-major Q5_0 path that keeps the activation in F32 and accumulates
// into out_f32. x_stride/x_offset select the tail inside each activation row.
int ds4_mmq_q5_0_f32_moe_accum(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             x_stride,
    int             x_offset,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Fused expert-down for the Qwen3.8 [main | tail] split: W is the K-wide
// K-quant (or Q8_0) main tensor read from the main activation X_f32 with
// x_stride floats between rows (K for a packed buffer, the full SwiGLU
// width to read the [main | tail] rows in place), W_tail the 128-wide Q5_0
// (or Q8_0) tail tensor read in place from X_tail_f32 with x_tail_stride
// floats between rows (both 16-byte aligned).  The
// tail runs as one extra MMQ half-iteration inside the compact worklist
// kernel, so out_f32 receives main + tail in a single store.  Returns -1
// without launching when the worklist cannot take the shape.
int ds4_mmq_q5_K_moe_bounded_q5_0_tail(
    const void    * W,
    const void    * W_tail,
    const float   * X_f32,
    int             x_stride,
    const float   * X_tail_f32,
    int             x_tail_stride,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

int ds4_mmq_q6_K_moe_bounded_q5_0_tail(
    const void    * W,
    const void    * W_tail,
    const float   * X_f32,
    int             x_stride,
    const float   * X_tail_f32,
    int             x_tail_stride,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

int ds4_mmq_q8_0_moe_bounded_q8_0_tail(
    const void    * W,
    const void    * W_tail,
    const float   * X_f32,
    int             x_stride,
    const float   * X_tail_f32,
    int             x_tail_stride,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

// Weighted-SwiGLU emit variants: gate / up are [n_tokens x width] F32 rows
// (width = K + 128) and router_weights one F32 per row; the fused entry
// quantizes SwiGLU(gate, up) * weight straight into its main and tail
// operands, byte-identical to the F32 mid + quantize path.
int ds4_mmq_q5_K_moe_bounded_q5_0_tail_swiglu(
    const void    * W,
    const void    * W_tail,
    const float   * gate,
    const float   * up,
    const float   * router_weights,
    int             width,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);
int ds4_mmq_q6_K_moe_bounded_q5_0_tail_swiglu(
    const void    * W,
    const void    * W_tail,
    const float   * gate,
    const float   * up,
    const float   * router_weights,
    int             width,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);
int ds4_mmq_q8_0_moe_bounded_q8_0_tail_swiglu(
    const void    * W,
    const void    * W_tail,
    const float   * gate,
    const float   * up,
    const float   * router_weights,
    int             width,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

int ds4_mmq_q4_K_moe_bounded(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

// Paired MoE entries. Compute gate AND up over the same activation in a
// single call so the Q8_1 quantize of X (and the mm_ids_helper bookkeeping)
// happens once instead of twice. Both weights must be the same quant type
// and the same shape (M, K, n_experts); out_a / out_b have the same layout
// as a single ds4_mmq_<type>_moe call. Saves one launch of
// quantize_mmq_q8_1_cuda and one ggml_cuda_launch_mm_ids_helper per MoE
// block. See ds4_mmq.cu / routed_moe_launch for the wiring.
//
// Returns 0 on success; on error neither output is guaranteed valid.

int ds4_mmq_iq2_xxs_moe_pair(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// ds4 (P4 Inc3): same contract as ds4_mmq_iq2_xxs_moe_pair but over the
// aligned-SoA artifacts (weight server --repack-iq2-aligned); see
// ds4_mmq_q2_K_moe_soa.
int ds4_mmq_iq2_xxs_moe_pair_soa(
    const void    * Wa_soa,
    const void    * Wb_soa,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             d2r_ncols_floor,   /* 0 = the shared d2r_min_cols policy */
    cudaStream_t    stream);

/* Experimental atomic IQ2->Q3 wide-prefill handoff (n_tokens >= 512). The
 * aligned IQ2 pair
 * producer remains unchanged and materializes its canonical F32 gate/up
 * outputs.  While that producer's expert map is still live, a separate
 * 128-thread epilogue emits weighted SwiGLU directly as D4 Q8_1 into
 * q8_scratch and the established Q3 compact worklist consumes the SAME
 * ids_dst/expert_bounds.  The caller owns all scratch; no persistent
 * allocation is made.  Returns -1 only for pre-launch refusal, and <= -2
 * for any failure after a launch has been queued. */
int ds4_mmq_iq2_xxs_q3_K_moe_handoff_soa(
    const void    * W_gate_soa,
    const void    * W_up_soa,
    const void    * W_down_q3,
    const float   * X_f32,
    const int32_t * ids,
    const float   * router_weights,
    float         * gate_f32,
    float         * up_f32,
    void          * q8_scratch,
    size_t          q8_scratch_bytes,
    float         * down_f32,
    int             expert_mid_dim,
    int             expert_in_dim,
    int             out_dim,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

/* Focused byte-parity test hooks for the handoff's D4 epilogue. */
int ds4_mmq_swiglu_weighted_q8_d4_emit_test(
    const float *gate, const float *up, const float *router_weights,
    const int32_t *ids_dst, void *q8_out, int K, int n_assign,
    cudaStream_t stream);
int ds4_mmq_q3_K_quantize_ref(
    const float *x, const int32_t *ids_dst, void *q8_out,
    int K, int n_assign, cudaStream_t stream);
int ds4_mmq_q3_K_worklist_preflight_test(
    int M, int K, int64_t ne_get_rows, int n_experts,
    int64_t stride_row_x, int64_t stride_channel_x);


/* v0.5 inc-9 (F7): fused target-prefill pipeline over the aligned-SoA
 * IQ2_XXS gate/up and Q2_K down artifacts.  Builds the expert-major
 * assignment map once, runs the paired gate/up MMQs, computes clamp +
 * SwiGLU + router weighting in mid_f32, then gathers and quantizes those
 * rows for the Q2_K down MMQ through the same ids_dst/expert_bounds.  No
 * second mm_ids_helper; gate/up/mid/down keep the pair-major layout. */
int ds4_mmq_iq2_xxs_q2_K_moe_fused_soa(
    const void    * W_gate_soa,
    const void    * W_up_soa,
    const void    * W_down_soa,
    const float   * X_f32,
    const int32_t * ids,
    const float   * router_weights,
    float         * gate_f32,
    float         * up_f32,
    float         * mid_f32,
    float         * down_f32,
    int             expert_mid_dim,
    int             expert_in_dim,
    int             out_dim,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    float           clamp,
    cudaStream_t    stream);

/* Aligned-artifact production fast path: gate/up stay in registers, weighted
 * SwiGLU is quantized directly into down_q8_scratch, and only the pair-major
 * down output is materialized.  Caller-owned scratch keeps this hot path free
 * of stream-ordered allocations; all three ranges must be distinct, remain
 * live until return, and be sized to their LOGICAL segments (never an owning
 * arena's capacity). */
/* flat-pool p5c: input_q8_ext, when non-NULL, is a producer-emitted
 * TOKEN-COMPACT block_q8_1_mmq buffer of X (ib = kseg*n_tokens + row,
 * n_tokens rows) and the internal activation quantize is skipped; the
 * gate/up D2R kernel reads it through the p5b ids_src indirection.
 * Ignored (classic gathered quantize) when DS4_MMQ_NO_YIND is set. */
int ds4_mmq_iq2_xxs_q2_K_moe_fused_direct_soa(
    const void    * W_gate_soa,
    const void    * W_up_soa,
    const void    * W_down_soa,
    const float   * X_f32,
    const int32_t * ids,
    const float   * router_weights,
    void          * input_q8_scratch,
    size_t          input_q8_scratch_bytes,
    void          * down_q8_scratch,
    size_t          down_q8_scratch_bytes,
    void          * work_scratch,
    size_t          work_scratch_bytes,
    const void    * input_q8_ext,
    size_t          input_q8_ext_bytes,
    float         * down_f32,
    int             expert_mid_dim,
    int             expert_in_dim,
    int             out_dim,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    float           clamp,
    cudaStream_t    stream);

int ds4_mmq_q4_K_moe_pair(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Paired Q4_K entry with a caller-proven expert-bucket bound.  The two
// weights share one expert map and Q8_1 activation, then run through the
// compact routed worklist.  Router ids remain authoritative.
// Q5_K / Q8_0 twins of the bounded Q4_K pair (Qwen edge layers, MTP block).
int ds4_mmq_q5_K_moe_pair_bounded(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

int ds4_mmq_q8_0_moe_pair_bounded(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

// K2 IQ1_S / IQ1_M gate/up pairs: one expert map and Q8_1 activation for
// both weights, compact worklist, consumers sanitize at read.
int ds4_mmq_iq1_s_moe_pair_bounded(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

int ds4_mmq_iq1_m_moe_pair_bounded(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

int ds4_mmq_q4_K_moe_pair_bounded(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    int             max_rows_per_expert,
    cudaStream_t    stream);

// MoE vector matmul entries (Step 6). Same signature and semantics as the
// ds4_mmq_<type>_moe entries above, but route through llama.cpp's mmvq
// kernels instead of mmq. mmvq is structurally optimised for small batch
// counts (single-token decode, short prefill), where mmq's tile-based
// approach wastes work on empty columns.
//
// Constraints:
//   - n_tokens * something must fit under mmvq's per-arch batch cap
//     (MMVQ_MAX_BATCH_SIZE = 8 on Blackwell). Specifically, ncols_dst as
//     computed by the wrapper must be <= 8. The wrapper rejects with -1
//     if the request is too large.
//   - K must be a multiple of 256 (same as the mmq path).
//
// Unlike the mmq path, mmvq consumes a CANONICAL block_q8_1 buffer (not
// the interleaved block_q8_1_mmq the mmq path uses). The wrapper builds
// the canonical buffer internally; callers cannot reuse a Q8_1 buffer
// previously built for the mmq path.
//
// Returns 0 on success, non-zero on validation or launch failure.

int ds4_mmq_q8_0_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q2_K_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_iq2_xxs_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_iq2_xs_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

/* GLM raw expert tables, including padded SSD-cache slots. Byte strides must
 * contain one full expert and align to the tensor's quant block size. */
int ds4_mmq_glm_moe(uint32_t type, const void *w, const float *x,
    const int32_t *ids, float *out, int m, int k, int tokens, int experts,
    int used, uint64_t expert_stride, cudaStream_t stream);

/* Same raw arithmetic; gate/up reuse one quantized input and expert map. */
int ds4_mmq_glm_pair(uint32_t type, const void *gate, const void *up,
    const float *x, const int32_t *ids, float *gate_out, float *up_out,
    int m, int k, int tokens, int experts, int used,
    uint64_t expert_stride, cudaStream_t stream);

int ds4_mmq_iq1_s_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_iq1_m_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q3_K_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q4_K_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q5_K_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q6_K_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q5_0_moe_vec(
    const void    * W,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Aligned-SoA IQ2_XXS decode matvec (megakernel program M1-Inc1).
//
// block_iq2_xxs is 66 bytes, so the raw expert stream is only 2-byte aligned
// and every 32-bit code word costs two 16-bit loads.  W_aligned is a repacked
// copy of the SAME bytes with the block scales split out and the code stream
// 64B-aligned:
//
//   [ __half dq[nblk] ][ pad to 64B ][ uint2 qs[nblk * 8] ]
//
// where nblk = n_experts * M * (K / 256) and block linear order matches the
// raw tensor byte order (expert-major, then row, then block).  The weight
// server builds this layout (--repack-iq2-aligned); use
// ds4_mmq_iq2_xxs_aligned_bytes to size or validate an artifact.
//
// Semantics and output layout are identical to ds4_mmq_iq2_xxs_moe_vec at
// n_tokens == 1 (the only supported width; other widths return non-zero so
// the caller can fall back).
uint64_t ds4_mmq_iq2_xxs_aligned_bytes(int M, int K, int n_experts);

// M1-Inc2b: exact inverse of the weight-server repack.  Fills raw_out
// (nblk * 66 bytes, raw block_iq2_xxs byte stream) from an aligned artifact,
// device->device on `stream`.  Lets the batched/mmq raw-layout consumers run
// from a device scratch instead of the client mmap when the raw spans were
// excluded from the upload.
int ds4_mmq_iq2_xxs_aligned_derepack(
    const void    * W_aligned,
    void          * raw_out,
    int             M,
    int             K,
    int             n_experts,
    cudaStream_t    stream);

// M2 moe-down: aligned row-pair-SoA Q2_K routed-expert decode matvec.  Twin
// of mul_mat_vec_q_moe<GGML_TYPE_Q2_K, 2> at the down-leg call shape
// (n_expert_used == 1: each (token, slot) assignment is its own "token") with
// bit-identical outputs; only the weight layout changes.  W_aligned is the
// weight-server --repack-q2k-aligned artifact (DERIVED_Q2_K_ALIGNED_MOE,
// REPLACES the raw range; byte-neutral):
//
//   npair = n_experts * (M/2) * (K/256)
//   [ uint2 dm2[npair] ][ pad 64B ][ int4 sc4[npair*2] ][ pad 64B ]
//   [ uint2 qs2[npair*16] ]
//
// keyed to the kernel's rows_per_block == 2 (see ds4_mmq.cu for the exact
// field packing).  Use ds4_mmq_q2_k_aligned_bytes to size or validate an
// artifact.  Unsupported shapes return non-zero so the caller can fall back.
uint64_t ds4_mmq_q2_k_aligned_bytes(int M, int K, int n_experts);

int ds4_mmq_q2_K_aligned_moe_vec(
    const void    * W_aligned,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Exact inverse of the weight-server repack: fills raw_out (nblk * 84 bytes,
// raw block_q2_K stream) from an aligned artifact, device->device on
// `stream`, for the batched/mmq raw-layout consumers (same role as
// ds4_mmq_iq2_xxs_aligned_derepack).
int ds4_mmq_q2_K_aligned_derepack(
    const void    * W_aligned,
    void          * raw_out,
    int             M,
    int             K,
    int             n_experts,
    cudaStream_t    stream);

// M1-Inc3: aligned-SoA Q8_0 dense decode matvec.  Artifact layout
// [__half dq[nblk]][pad to 64B][int8 qs[nblk*32]], nblk = M * (K/32), block
// order equal to the raw tensor byte order (weight server
// --repack-q8-aligned; raw spans stay served — dense artifacts duplicate,
// they do not replace).  n_tokens == 1 and K % 1024 == 0 only; other shapes
// return non-zero so the caller can fall back to ds4_mmq_q8_0_dense_vec.
uint64_t ds4_mmq_q8_0_aligned_bytes(int M, int K);

int ds4_mmq_q8_0_aligned_dense_vec(
    const void  * W_aligned,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

// Prefill tile over the same aligned artifact for 1..8192 rows at the
// Inkling dense MLP widths (K 4096 or 16384). Outputs are byte-identical to
// the eight-column vec path. Returns 1 for other shapes so the caller can
// keep its eight-column loop.
int ds4_mmq_q8_0_aligned_dense_batch(
    const void  * W_aligned,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

int ds4_mmq_iq2_xxs_aligned_moe_vec(
    const void    * W_aligned,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// M1-Inc2 variants over the same aligned artifacts (n_tokens == 1 only).
//
// _pair_vec: one activation quantize + one launch computes both raw gate and
// up outputs (nonfinite zeroed in-kernel; no sanitize pass needed).  The
// caller still runs its clamp-aware SwiGLU.
//
// _gate_up_mid_vec: additionally folds the clamp/SwiGLU/router-weight
// epilogue (the same clamp and router-weight semantics as ds4_cuda.cu) and
// writes mid[slot * M + row] directly.
int ds4_mmq_iq2_xxs_aligned_moe_pair_vec(
    const void    * W_gate_aligned,
    const void    * W_up_aligned,
    const float   * X_f32,
    const int32_t * ids,
    float         * gate_out,
    float         * up_out,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_iq2_xxs_aligned_moe_gate_up_mid_vec(
    const void    * W_gate_aligned,
    const void    * W_up_aligned,
    const float   * X_f32,
    const int32_t * ids,
    const float   * weights,
    float         * mid_f32,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    float           clamp,
    cudaStream_t    stream);

// Pair-fused MoE vector matmul entries (Step 6). Computes
//
//   out[col, row] = (W_a[ids, row, :] @ X[token, :])
//                 * silu(W_b[ids, row, :] @ X[token, :])
//
// in a SINGLE mmvq launch via mmvq's built-in fusion (fusion.gate = W_b,
// fusion.glu_op = GGML_GLU_OP_SWIGLU). The kernel applies silu to the
// fusion.gate matmul and multiplies into the main matmul: pass the
// SwiGLU "up" weights as W_a and the SwiGLU "gate" weights as W_b to
// match ds4's expected silu(gate)*up semantics. The DeepSeek V4 clamp
// and router-weight multiplication are NOT applied by the kernel - the
// caller is expected to apply them as a small post-process (or to skip
// clamp if clamp==0).
//
// Constraints:
//   - n_tokens = 1 ONLY. mmvq supports fusion only at ncols_dst = 1.
//   - K must be a multiple of 256.
//
// Returns 0 on success, non-zero on validation or launch failure.

int ds4_mmq_iq2_xxs_moe_pair_vec(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_silu,
    int             M,
    int             K,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q4_K_moe_pair_vec(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_silu,
    int             M,
    int             K,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Raw pair MoE vector entries. They quantize X to canonical Q8_1 once, then
// run the same mmvq matvec kernel twice to produce the unfused gate and up
// outputs. This preserves the caller's clamp-aware SwiGLU epilogue while
// avoiding the duplicate Q8_1 quantize/scratch setup of two separate
// ds4_mmq_*_moe_vec calls.
//
// Layout and constraints match ds4_mmq_*_moe_vec:
//   out_[token * n_expert_used + slot, row]
//   K must be a multiple of 256.

int ds4_mmq_iq2_xxs_moe_pair_raw_vec(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q4_K_moe_pair_raw_vec(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

int ds4_mmq_q5_K_moe_pair_raw_vec(
    const void    * W_a,
    const void    * W_b,
    const float   * X_f32,
    const int32_t * ids,
    float         * out_a,
    float         * out_b,
    int             M,
    int             K,
    int             n_tokens,
    int             n_experts,
    int             n_expert_used,
    cudaStream_t    stream);

// Dense vector matmul entry (Step 6). Same shape semantics as
// ds4_mmq_q8_0_dense but routed through mmvq for batch counts that
// favour the vec path (n_tokens <= 8 on Blackwell).
//
// Returns 0 on success, non-zero on validation or launch failure.

// Spark raw Q8 shared FFN, K4096/M2048/clamp10. 1=success, 0=refusal,
// -1=launch failure; no fallback after a partial launch.
int ds4_mmq_glm53_shared_q8(const void *gate, const void *up,
    const float *x, float *mid, cudaStream_t stream);

int ds4_mmq_q8_0_dense_vec(
    const void  * W_q8_0,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

/* ds4_mmq_q8_0_dense_vec for `count` matrices sharing X: one Q8_1 pass and
 * every output rounded to BF16 (non-finite to zero) in the MMVQ write.
 * DS4_MMQ_LAUNCH_PDL launches each MMVQ with programmatic dependence: its
 * first weight blocks load while the preceding kernel drains.
 * DS4_MMQ_ROWS_ONE gives each CTA one row for N = 2-4 instead of two, with
 * bit-identical rows. */
enum ds4_mmq_launch { DS4_MMQ_LAUNCH_PLAIN, DS4_MMQ_LAUNCH_PDL };
enum ds4_mmq_rows { DS4_MMQ_ROWS_PAIR, DS4_MMQ_ROWS_ONE };
int ds4_mmq_q8_0_dense_vec_bf16_many(
    const void  * const * W_q8_0,
    float       * const * out_f32,
    const int   * M,
    int           count,
    const float * X_f32,
    int           N,
    int           K,
    cudaStream_t  stream,
    enum ds4_mmq_launch launch,
    enum ds4_mmq_rows rows);

/* ds4_mmq_<type>_dense_vec for `count` matrices sharing X: one Q8_1 pass,
 * FP32 rows written by MMVQ alone (no memset or scrub pass). */
int ds4_mmq_q8_0_dense_vec_many(const void * const * W, float * const * out, const int * M, int count,
    const float * X, int N, int K, cudaStream_t stream);
int ds4_mmq_q4_K_dense_vec_many(const void * const * W, float * const * out, const int * M, int count,
    const float * X, int N, int K, cudaStream_t stream);

/* Q4_K MMVQ for decode rows (N <= MMVQ_MAX_BATCH_SIZE, K % 256 == 0). */
int ds4_mmq_q4_K_dense_vec(
    const void  * W_q4_K,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    cudaStream_t  stream);

// Set the thread-local stream that the internal cuda pool uses for
// cudaMallocAsync / cudaFreeAsync.  Defaults to cudaStreamPerThread.
// Step 8 (CUDA Graphs) calls this with the capture stream so pool
// allocations land on the captured stream and don't invalidate capture.
// Pass NULL to reset to cudaStreamPerThread.
void ds4_pool_set_stream(cudaStream_t stream);

#ifdef __cplusplus
} // extern "C"
#endif
