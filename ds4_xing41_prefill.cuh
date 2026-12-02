/* Xing layer-major prefill. Q8_0 or Q4_K weights feed the shared MMQ backend. Keys and
 * latent rows are appended chronologically to preserve causality across chunks. */
#include "cuda/xing41_fa8.cuh"
#include "cuda/xing41_spill.cuh"
#ifdef DS4_CUDA_HAVE_MXF4
#include "cuda/xing41_index4.cuh"
#endif
#include "native/mapped_rows.h"
#include "cuda/glm_vq_q4p.cuh"
#include "cuda/xing41_s8.cuh"
#include "cuda/minimax_rows.cuh"

// Index-score bytes a top-k tile keeps in GB10's 24 MiB L2 beside the keys.
static constexpr unsigned XING_SCORE_L2 = 12u << 20;

// Whether x's FP16 copy for q4p is still to be made or a norm already landed it.
enum class xing_q4p_x { raw, prepared };

static bool xing_q4p_wide(const xing_gpu_graph *g, uint32_t quant, unsigned n) {
    return quant == XING_Q4_K && g->q4p && n >= GLMVQ_Q4P_BN;
}

// Wide Q4_K chunks run glmvq_q4p: producer warps dequantize each weight once
// into FP16 fragments where MMQ scales every k32 integer partial. One FP16
// copy of x (in att, free around every projection) feeds all matrices.
// The 512 latent + 64 rotary projection shares q_a's prepared operand at wide widths.
static int xing_q4p_rows(xing_gpu_graph *g, const uint8_t *const *w, float *const *out, const int *m, int count,
                         const float *x, int n, int k, cudaStream_t st, int *rest, xing_q4p_x prep) {
    const auto in = glmvq_q4p_layout(xing_batch_view(g).att, n, k);
    static const bool kv_tail = !ax_env_off("DS4_XING41_Q4P_KV");
    bool prepared = prep == xing_q4p_x::prepared;
    int left = 0;
    for (int i = 0; i < count; i++) {
        const bool tail = kv_tail && m[i] == 576 && k == XING_H && n >= 768;
        if (!tail && !glmvq_q4p_fits(m[i], k)) {
            rest[left++] = i;
            continue;
        }
        if (!prepared && glmvq_q4p_prepare(in, x, n, k, st) != cudaSuccess) { return -1; }
        prepared = true;
        const auto gemm = tail ? glmvq_q4p_gemm<float, true> : glmvq_q4p_gemm<float>;
        if (gemm(w[i], in, out[i], m[i], k, n, st) != cudaSuccess) { return -1; }
    }
    return left;
}

// Matrices reading one activation share its Q8_1 copy. Products of finite
// Q8_1 activations are finite, so wide chunks skip the output scrub.
static bool xing_rows_many(xing_gpu_graph *g, const uint8_t *const *w, float *const *out, const int *m, int count,
                           uint32_t quant, const float *x, int n, int k, cudaStream_t st,
                           xing_q4p_x prep = xing_q4p_x::raw) {
    const bool q4k = quant == XING_Q4_K;
    const uint8_t *rest_w[2];
    float *rest_out[2];
    int rest_m[2], rest[2];
    if (xing_q4p_wide(g, quant, n) && count <= 2) {
        const int left = xing_q4p_rows(g, w, out, m, count, x, n, k, st, rest, prep);
        if (left <= 0) { return left == 0; }
        for (int i = 0; i < left; i++) {
            rest_w[i] = w[rest[i]];
            rest_out[i] = out[rest[i]];
            rest_m[i] = m[rest[i]];
        }
        w = rest_w;
        out = rest_out;
        m = rest_m;
        count = left;
    }
    const auto *weights = (const void *const *)w;
    if (g->batch_q8 && n > 4) {
        return !(q4k ? ds4_mmq_q4_K_dense_raw_many(weights, out, m, count, x, n, k, st)
                     : ds4_mmq_q8_0_dense_raw_many(weights, out, m, count, x, n, k, st));
    }
    if (g->batch_q8) {
        return !(q4k ? ds4_mmq_q4_K_dense_vec_many(weights, out, m, count, x, n, k, st)
                     : ds4_mmq_q8_0_dense_vec_many(weights, out, m, count, x, n, k, st));
    }
    for (int i = 0; i < count; i++) {
        xing41::matvec<<<dim3((m[i] + 7) / 8, n), 256, 0, st>>>(out[i], w[i], x, m[i], k, quant);
    }
    return cudaGetLastError() == cudaSuccess;
}
static bool xing_rows(xing_gpu_graph *g, float *out, const uint8_t *w, uint32_t quant, const float *x,
                      int m, int n, int k, cudaStream_t stream) {
    return xing_rows_many(g, &w, &out, &m, 1, quant, x, n, k, stream);
}

// Prefill norm of 4,096 or 1,536 columns (rms<bf>'s sums and products).
// With `branch`, h += branch first: the attention residual's add. With xh,
// the row also lands as q4p's prepared input, which saved glmvq_q4p_prep's
// pass re-reading each F32 row (72 ms per 2,048 rows at 64K); with xb, as
// BF16 for the index projections (ax_bf16_rows' pass).
template <unsigned COLS, bool S8 = false>
__global__ void __launch_bounds__(MM_ROW_THREADS) xing_rms_q4p(float *out, float *h, const float *branch,
        const xing41::bf *weight, float eps, glmvq_q4p_input prep, xing41::bf *xb,
        const float *ws = nullptr, const float *xs = nullptr) {
    constexpr unsigned V = COLS / MM_ROW_THREADS;
    __shared__ float sum[MM_ROW_THREADS];
    const unsigned i = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * COLS;
    float x[V], a = 0;
    #pragma unroll
    for (unsigned j = 0; j < V; j++) {
        const size_t at = base + i + j * MM_ROW_THREADS;
        x[j] = h[at];
        if (branch) {
            if constexpr (S8) { x[j] += float(((const int32_t *)branch)[at]) * (ws[i + j * MM_ROW_THREADS] * xs[blockIdx.x]); }
            else { x[j] += branch[at]; }
            h[at] = x[j];
        }
        a = fmaf(x[j], x[j], a);
    }
    sum[i] = a;
    __syncthreads();
    for (unsigned d = MM_ROW_THREADS / 2; d; d /= 2) {
        if (i < d) { sum[i] += sum[i + d]; }
        __syncthreads();
    }
    const float inv = rsqrtf(sum[0] / COLS + eps);
    __syncthreads();
    #pragma unroll
    for (unsigned j = 0; j < V; j++) {
        x[j] = x[j] * inv * float(weight[i + j * MM_ROW_THREADS]);
        out[base + i + j * MM_ROW_THREADS] = x[j];
        if (xb) { xb[base + i + j * MM_ROW_THREADS] = __float2bfloat16_rn(x[j]); }
    }
    if (prep.xh) { mm_row_q4p<V>(x, COLS, prep.xh, prep.xscale, sum); }
}

static bool xing_moe_ready() {
    static const bool ready = [] {
        if (!g_cuda_sm121) { return false; }
        const bool ok = cudaFuncSetAttribute(mw_kernel<GLMVQ_MMA_GATE, true, mw_device_count>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, mw_bytes<true>()) == cudaSuccess &&
                        cudaFuncSetAttribute(mw_kernel<GLMVQ_MMA_DOWN, true, mw_device_count>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, mw_bytes<true>()) == cudaSuccess;
        (void)cudaGetLastError();
        return ok;
    }();
    return ready;
}

__global__ void xing_moe_sum(float *h, const float *shared, const xing41::bf *down, const uint32_t *inverse,
                             const float *weights) {
    const unsigned t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.f;
    for (unsigned k = 0; k < XING_USED; k++) {
        unsigned pair = t * XING_USED + k;
        sum = fmaf(weights[pair], float(down[(size_t)inverse[pair] * XING_H + d]), sum);
    }
    h[t * XING_H + d] += sum + shared[t * XING_H + d];
}

// After attention the same scratch holds packed pairs and BF16 expert results.
static bool xing_moe_rows(const xing_gpu_layer &w, const xing_batch &b, unsigned n, cudaStream_t st) {
    constexpr unsigned ffn = 2048;
    const unsigned pairs = n * XING_USED, capacity = XING_EXPERTS + pairs / MW_BT;
    auto *items = (mw_item *)b.values;
    auto *count = (uint32_t *)b.kv, *ids = count + 1, *tokens = ids + pairs, *inverse = tokens + pairs;
    auto *act = (uint8_t *)b.q, *mid = act + n * XING_H;
    float *scales = b.iq, *midscales = scales + n * (XING_H / GLMVQ_MMA8_K);
    auto *gate = (xing41::bf *)b.gate, *up = gate + (size_t)pairs * ffn, *down = (xing41::bf *)b.up;
    xing41::route<<<n, XING_EXPERTS, 0, st>>>(ids, b.iw, b.router, (const float *)w.bias);
    mw_routed_items<XING_EXPERTS, XING_USED, XING_H, ffn><<<1, XING_EXPERTS, 0, st>>>(
        items, capacity, count, tokens, inverse, (const int *)ids, w.expert, pairs);
    mw_quant<<<n * 4, 256, 0, st>>>(act, scales, b.x, n * (XING_H / GLMVQ_MMA8_K));
    for (unsigned p = 0; p < 2; p++) {
        mw_kernel<GLMVQ_MMA_GATE, true, mw_device_count><<<g_cuda_sm_count, MW_THREADS, mw_bytes<true>(), st>>>(
            items + p * capacity, {count}, w.book, w.resbook, act, scales, tokens, p ? up : gate, nullptr, ffn, XING_H);
    }
    mw_swiglu_quant<GLMVQ_CLAMP_SILU><<<pairs * 2, 256, 0, st>>>(mid, midscales, gate, up, ffn, pairs, INFINITY);
    mw_kernel<GLMVQ_MMA_DOWN, true, mw_device_count><<<g_cuda_sm_count, MW_THREADS, mw_bytes<true>(), st>>>(
        items + 2 * capacity, {count}, w.book, w.resbook, mid, midscales, tokens, nullptr, down, XING_H, ffn);
    xing_moe_sum<<<dim3(XING_H / 256, n), 256, 0, st>>>(b.h, b.branch, down, inverse, b.iw);
    return cudaGetLastError() == cudaSuccess;
}

static bool xing_mla_ready() {
    static const bool ready = [] {
        if (!g_cuda_sm121) { return false; }
        const bool ok = cudaFuncSetAttribute(ax_fa_kernel<float, ax_fa_keys::xing>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_FA_SMEM) == cudaSuccess &&
                        cudaFuncSetAttribute(ax_fa_kernel<xing41::bf, ax_fa_keys::xing_bf16, xing41::bf>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_FA_SMEM) == cudaSuccess &&
                        cudaFuncSetAttribute(xing_fa8::kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             xing_fa8::SMEM) == cudaSuccess &&
                        cudaFuncSetAttribute(xing_fa8::kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             xing_fa8::SMEM) == cudaSuccess &&
                        cudaFuncSetAttribute(ernie_score_fp8<4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             ernie_score_smem<4>()) == cudaSuccess;
        (void)cudaGetLastError();
        return ok;
    }();
    return ready;
}

// Inside the dense causal prefix the same expanded K/V tiles serve every query.
static bool xing_dense_prefix(const xing_batch &b, const xing41::bf *weights, const uint8_t *lat,
                              const uint32_t *selected, unsigned pos, unsigned n, cudaStream_t st) {
    using namespace xing41;
    const unsigned keys = pos + n;
    auto *packed = (bf *)b.x, *joined = packed + (size_t)keys * 576;
    xing_expand_latent<<<keys, 32, 0, st>>>((byte *)packed, lat);
    const float one = 1.f, zero = 0.f;
    if (!cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, 128 * 256, keys, 512,
            &one, weights, CUDA_R_16BF, 512, packed, CUDA_R_16BF, 576,
            &zero, joined, CUDA_R_16BF, 128 * 256, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "Xing dense KV projection")) { return false; }
    uint32_t *bits = nullptr;
    if (selected) {
        bits = (uint32_t *)(joined + (size_t)keys * 128 * 256);
        selected_bits<<<n, 128, 0, st>>>(bits, selected, pos, (keys + 31) / 32);
    }
    return ds4_mmq_xing_prefix_attn(b.values, b.q, joined, packed, bits, n, pos, 128, mla_scale, st) == 0;
}

// Wkv_b stores [128 heads][128 key + 128 value][512 latent] in Q8_0 or Q4_K.
static bool xing_mla_rows(xing_gpu_graph *g, const xing_gpu_layer &w, const xing_batch &b,
                          unsigned il, unsigned pos, unsigned n, const float2 *phases, xing41::bf *nope, cudaStream_t st) {
    using namespace xing41;
    auto *keys = (byte *)g->keys->ptr + (size_t)il * g->ctx * XING_KEY;
    auto *latent = (byte *)g->pool->ptr + (size_t)il * g->hot * XING_LATENT;
    // Index queries, optional packed Q and selected key IDs share the value workspace.
    auto *selected = (uint32_t *)(b.values + (size_t)g->cap * (128 * 128 - XING_TOPK));
    index_pack<<<dim3(1, n), 128, 0, st>>>(keys + (size_t)pos * XING_KEY, b.ik);
    const unsigned extent = pos + n, oldest = extent > g->hot ? extent - g->hot : 0;
    if (oldest) {
        if (!xing_store_ring(g, il, pos, n, latent, b.kv, st)) { return false; }
    } else {
        latent_pack<<<dim3(4, n), 128, 0, st>>>(latent + (size_t)pos * XING_LATENT, b.kv);
    }
    if (pos + n > XING_TOPK) {
        auto *codes = (byte *)b.values;
        index_pack<true, true><<<dim3(64, n), 128, 0, st>>>(codes, b.iq, b.iw, phases, pos);
        const unsigned stride = pos + n;
        // Score tiles borrow FFN scratch, bounded independently of the context.
        // From 16K to 128K keys a tile stays in L2 for top-k, whose launch runs
        // one CTA per row: whole waves of SMs (32 rows left 16 of 48 idle).
        const unsigned room = std::max(1u, g->cap * 18432 / stride), sms = g_cuda_sm_count;
        const unsigned fit = XING_SCORE_L2 / (stride * (unsigned)sizeof(float));
        const unsigned rows = fit >= sms ? fit / sms * sms : 32u;
        const unsigned tile = stride >= 16384 && stride <= 131072 ? std::min(room, rows) : room;
#ifdef DS4_CUDA_HAVE_MXF4
        static const bool low = !ax_env_off("DS4_XING41_INDEX4");
        auto *keys4 = (xing_index4::row *)b.gate;
        auto *q4 = keys4 + stride;
        auto *list = (uint32_t *)(q4 + (size_t)n * 64);
        const size_t staging = (size_t)(stride + 64 * n) * sizeof(*keys4) +
                               (size_t)std::min(tile, n) * xing_index4::SHORTLIST * sizeof(*list);
        // FFN storage is dead while scoring. The canonical keys remain available to decode and snapshots.
        const bool fp4 = low && stride >= xing_index4::MIN_KEYS && n >= 128 && staging <= (size_t)(b.router - b.gate) * sizeof(float);
        if (fp4) {
            xing_index4::pack<true><<<(stride + 7) / 8, 256, 0, st>>>(keys4, keys, stride);
            xing_index4::pack<false><<<n * 8, 256, 0, st>>>(q4, codes, n * 64);
        }
#endif
        for (unsigned t = pos < XING_TOPK ? XING_TOPK - pos : 0; t < n; t += tile) {
            const unsigned count = std::min(tile, n - t), candidates = pos + t + count;
            cudaError_t rc;
#ifdef DS4_CUDA_HAVE_MXF4
            if (fp4) {
                rc = xing_index4::launch(b.up, q4 + (size_t)t * 64, b.iw + t * 64, keys4,
                                         count, pos + t, candidates, stride, sms, st);
            } else
#endif
            { rc = ernie_score_launch<4>(b.up, codes + (size_t)t * 8192, b.iw + t * 64,
                                            keys, count, pos + t, candidates, stride, sms, st); }
            if (!cuda_ok(rc, "Xing index scores")) { return false; }
            uint32_t *out = selected + (size_t)t * XING_TOPK;
#ifdef DS4_CUDA_HAVE_MXF4
            if (fp4) {
                if (xing_index4::refine(b.up, out, list, codes + (size_t)t * 8192, b.iw + t * 64,
                                        keys, count, candidates, stride, sms, st) != cudaSuccess) { return false; }
                continue;
            }
#endif
            axk2_topk_kernel<XING_TOPK><<<count, AXK2_TOPK_THREADS, 0, st>>>(out, b.up, candidates, stride);
        }
    }

    auto *weights = (bf *)b.up, *qb = nope ? nope : (bf *)b.values;
    xing41::bf16_weights<<<XING_MLA_WEIGHTS / 256, 256, 0, st>>>(weights, w.kb, w.quant);
    static const bool dense = !ax_env_off("DS4_XING41_DENSE_PREFIX");
    // E4M3 tensor cores read the FP8 cache rows as stored (DS4_XING41_FA8=0: BF16 tile).
    static const bool fa8 = !ax_env_off("DS4_XING41_FA8");
    static const bool masked = !ax_env_off("DS4_XING41_MASKED_PREFIX");
    // At 4K the 2,048 selected keys cover at least half the prefix. Expand once per layer;
    // every head and query then shares the same compact 192/128 K/V tiles.
    const uint64_t staging = (uint64_t)extent * (576 + 128 * 256) * sizeof(bf) +
                             (uint64_t)n * ((extent + 31) / 32) * sizeof(uint32_t);
    const bool indexed_prefix = masked && n >= XING_TOPK && extent > XING_TOPK && extent <= 2 * XING_TOPK &&
        staging <= (uint64_t)(b.phases - b.x) * sizeof(float);
    const bool prefix = !oldest && dense && ((n >= 512 && extent <= XING_TOPK && extent <= g->cap) || indexed_prefix);
    // The E4M3 tile turns Q's rope pairs itself.
    if (prefix || !fa8) { rope<<<dim3(128, n), 32, 0, st>>>(b.q + 128, 192, pos, false, 128 * 192, phases); }
    if (prefix) {
        return xing_dense_prefix(b, weights, latent, indexed_prefix ? selected : nullptr, pos, n, st);
    }
    if (!nope) { ax_bf16_rows<<<n * 64, 256, 0, st>>>(qb, b.q, 128, 192, (uint64_t)n * 128 * 128); }
    static const bool expand = !ax_env_off("DS4_XING41_MLA_EXPAND");
    // The live residual, Q, absorbed Q and selected rows sit outside [x, phases).
    // Packing once saves a per-CTA conversion of each of the 2,048 selected values.
    const auto packed_bytes = (size_t)(pos + n) * (GLMVQ_FA_ROW + L31_FA_PE_ROW);
    const bool expanded = !fa8 && expand && packed_bytes <= (size_t)(b.phases - b.x) * sizeof(float);
    auto *qabs = (bf *)b.att, *att = (bf *)b.x;
    const float one = 1.f, zero = 0.f;
    constexpr long long head_stride = 256 * 512;
    if (!cublas_ok(cublasGemmStridedBatchedEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, 512, n, 128,
             &one, weights, CUDA_R_16BF, 512, head_stride, qb, CUDA_R_16BF, 128 * 128, 128,
             &zero, b.att, fa8 || expanded ? CUDA_R_16BF : CUDA_R_32F, 128 * 512, 512, 128, CUBLAS_COMPUTE_32F,
             CUBLAS_GEMM_DEFAULT_TENSOR_OP), "Xing MLA key projection")) { return false; }

    if (fa8) {
        att = qabs + (size_t)g->cap * 128 * 512;
        static const bool common = !ax_env_off("DS4_XING41_FA8_COMMON");
        const auto bytes = (size_t)(pos + n) * xing_fa8::TILE_ROW;
        // Packing 64K rows costs 0.37 ms, recovered in about 320 queries on GB10.
        if (oldest) {
            auto *cold = (uint8_t *)b.x;
            if (!xing_load_cold(g, il, oldest, n, cold, (uint32_t *)b.values, selected, st)) { return false; }
            const unsigned wrap = extent - extent % g->hot;
            xing_fa8::kernel<false, true><<<dim3(n, 1, 2), GLMVQ_FA_THREADS, xing_fa8::SMEM, st>>>(
                att, b.q, qabs, latent, selected, pos, mla_scale, phases, 1.f, cold, oldest, g->hot, wrap);
        } else if (common && n >= 128 && pos + n <= 128 * n && bytes <= (size_t)(b.phases - b.x) * sizeof(float)) {
            auto *tile = (uint8_t *)b.x;
            xing_fa8::pack<<<(pos + n + 7) / 8, 256, 0, st>>>(tile, latent, pos + n, w.latent_unit);
            xing_fa8::kernel<true><<<dim3(n, 1, 2), GLMVQ_FA_THREADS, xing_fa8::SMEM, st>>>(
                att, b.q, qabs, tile, selected, pos, mla_scale, phases, w.latent_unit);
        } else {
            xing_fa8::kernel<false><<<dim3(n, 1, 2), GLMVQ_FA_THREADS, xing_fa8::SMEM, st>>>(
                att, b.q, qabs, latent, selected, pos, mla_scale, phases, 1.f);
        }
    } else if (expanded) {
        auto *kv = (uint8_t *)b.x;
        xing_expand_latent<<<pos + n, 32, 0, st>>>(kv, latent);
        att = qabs + (size_t)g->cap * 128 * 512;
        ax_fa_kernel<bf, ax_fa_keys::xing_bf16, bf><<<dim3(n, 1, 2), GLMVQ_FA_THREADS, ERNIE_FA_SMEM, st>>>(
            att, nullptr, nullptr, b.q, qabs, {kv, nullptr}, nullptr, nullptr, selected, pos, UINT32_MAX, mla_scale);
    } else {
        // Each CTA reads and writes its own 64 heads. x..phases holds the converted output.
        ax_fa_kernel<float, ax_fa_keys::xing><<<dim3(n, 1, 2), GLMVQ_FA_THREADS, ERNIE_FA_SMEM, st>>>(
            b.att, nullptr, nullptr, b.q, b.att, {latent, nullptr}, nullptr, nullptr, selected, pos, UINT32_MAX, mla_scale);
        ax_bf16_rows<<<n * 256, 256, 0, st>>>(att, b.att, 512, 512, (uint64_t)n * 128 * 512);
    }
    return cuda_ok(cudaGetLastError(), "Xing sparse MLA") &&
        cublas_ok(cublasGemmStridedBatchedEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, 128, n, 512,
            &one, weights + 128 * 512, CUDA_R_16BF, 512, head_stride,
            att, CUDA_R_16BF, 128 * 512, 512, &zero, b.values, CUDA_R_32F, 128 * 128, 128, 128,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "Xing MLA value projection");
}

// The same phases serve every trunk block, both rotary layouts and all heads.
static const float2 *xing_prepare_phases(const xing_batch &b, unsigned pos, unsigned n, cudaStream_t st) {
    static const bool enabled = !ax_env_off("DS4_XING41_PREFILL_PHASES");
    if (!enabled) { return nullptr; }
    auto *phases = (float2 *)b.phases;
    xing41::rope_phases<<<n, 32, 0, st>>>(phases, pos);
    return phases;
}

enum class xing_batch_mode { prefill, verify };

static bool xing_batch_block(xing_gpu_graph *g, const xing_gpu_layer &w, unsigned il, unsigned pos,
                             unsigned n, const xing_batch &b, const float2 *phases, cudaStream_t st,
                             xing_batch_mode mode = xing_batch_mode::prefill) {
    using namespace xing41;
    auto *s = (xing_work *)g->work->ptr;
    static const bool matrix = !ax_env_off("DS4_XING41_BATCH_LINEAR");
    const bool wide = matrix && n >= 128;
    auto *bx = (bf *)b.values;
    // Wide Q4_K chunks: the norms land q4p's FP16 inputs (in att) and x's BF16 copy for the index projections.
    const bool fused = xing_q4p_wide(g, w.quant, n);
    const auto prep = fused ? xing_q4p_x::prepared : xing_q4p_x::raw;
    const glmvq_q4p_input none{}, hidden = fused ? glmvq_q4p_layout(b.att, n, XING_H) : none;
    xing_rms_q4p<XING_H><<<n, MM_ROW_THREADS, 0, st>>>(b.x, b.h, nullptr, (const bf *)w.an, 1e-5f, hidden,
                                                       wide ? bx : nullptr);
    const uint8_t *down_w[] = {w.qa, w.ka};
    float *down_out[] = {b.qa, b.kv};
    const int down_m[] = {1536, 576};
    if (!xing_rows_many(g, down_w, down_out, down_m, 2, w.quant, b.x, n, XING_H, st, prep)) { return false; }
    xing_rms_q4p<1536><<<n, MM_ROW_THREADS, 0, st>>>(b.qa, b.qa, nullptr, (const bf *)w.qn, 1e-6f,
                                                     fused ? glmvq_q4p_layout(b.att, n, 1536) : none, nullptr);
    rms<<<n, 256, 0, st>>>(b.kv, b.kv, (const bf *)w.kn, 512, 1e-6f, 576, 576);
    // The indexer queries share the normalized q_a input once any row selects.
    const bool indexed = pos + n > XING_TOPK;
    // Batched prefill turns the rope pairs of Q and of the index queries where it reads them.
    const unsigned extent = pos + n;
    bool available = extent <= g->hot;
    if (!available && mode == xing_batch_mode::prefill && pos >= XING_TOPK && g->fd >= 0) {
        // The spill tile borrows dead projection storage. Smaller caps retain rowwise disk attention.
        static const bool enabled = !ax_env_off("DS4_XING41_FA8") && !ax_env_off("DS4_XING41_SPILL_BATCH");
        static const bool ready = cudaFuncSetAttribute(xing_fa8::kernel<false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, xing_fa8::SMEM) == cudaSuccess;
        available = enabled && ready && (size_t)(extent - g->hot) * XING_LATENT <= (size_t)(b.phases - b.x) * sizeof(float);
    }
    // Small Q8 appends share decode's row arithmetic across bank forks and continuations.
    static const bool stable_rows = !ax_env_off("DS4_XING41_MLA_NARROW");
    constexpr unsigned Q8_MIN_ROWS = 64;
    const unsigned min_rows = w.quant == XING_Q8_0 && stable_rows ? Q8_MIN_ROWS : unsigned(XING_MLA_MIN_ROWS);
    const bool batched = mode == xing_batch_mode::prefill && g->batch_mla && n >= min_rows &&
                         available && xing_mla_ready();
    static const bool split_q = !ax_env_off("DS4_XING41_SPLIT_Q");
    bf *nope = nullptr;
    const uint8_t *up_w[] = {w.qb, w.iq};
    float *up_out[] = {b.q, b.iq};
    const int up_m[] = {128 * 192, 64 * 128};
    if (split_q && fused && batched && extent > 2 * XING_TOPK && extent <= g->hot &&
        n >= XING_TOPK && n % GLMVQ_Q4P_BN == 0) {
        static const bool ready = cudaFuncSetAttribute(glmvq_q4p<false, float, GLMVQ_Q4P_XING_Q>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, GLMVQ_Q4P_SMEM) == cudaSuccess;
        if (ready) {
            // bx and the packed index queries each use the first 8 KiB per row.
            nope = (bf *)b.values + (size_t)g->cap * XING_H;
            const auto in = glmvq_q4p_layout(b.att, n, 1536);
            glmvq_q4p<false, float, GLMVQ_Q4P_XING_Q><<<g_cuda_sm_count, GLMVQ_Q4P_THREADS, GLMVQ_Q4P_SMEM, st>>>(
                w.qb, in.xh, in.xscale, b.q, up_m[0], 1536, n, nullptr, nope);
            if (cudaGetLastError() != cudaSuccess) { return false; }
        }
    }
    const unsigned skip = nope ? 1 : 0;
    if (!xing_rows_many(g, up_w + skip, up_out + skip, up_m + skip, (indexed ? 2 : 1) - skip,
                        w.quant, b.qa, n, 1536, st, prep)) { return false; }
    if (!batched) { rope<<<dim3(128, n), 32, 0, st>>>(b.q + 128, 192, pos, false, 128 * 192, phases); }
    rope<<<dim3(1, n), 32, 0, st>>>(b.kv + 512, 64, pos, false, 576, phases);
    const float one = 1.f, zero = 0.f;
    auto index_proj = [&](float *out, const uint8_t *weight, unsigned rows) {
        if (!wide) {
            matvec16<<<dim3(rows / 8, n), 256, 0, st>>>(out, (const bf *)weight, b.x, rows, XING_H);
            return cudaGetLastError() == cudaSuccess;
        }
        return cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, XING_H,
            &one, weight, CUDA_R_16BF, XING_H, bx, CUDA_R_16BF, XING_H, &zero, out, CUDA_R_32F, rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "Xing index projection") != 0;
    };
    if (!index_proj(b.ik, w.ik, 128)) { return false; }
    index_norm<<<n, 128, 0, st>>>(b.ik, (const float *)w.in, (const float *)w.ib);
    rope<<<dim3(1, n), 32, 0, st>>>(b.ik, 128, pos, true, 128, phases);
    if (indexed) {
        if (!batched) { rope<<<dim3(64, n), 32, 0, st>>>(b.iq, 128, pos, true, 64 * 128, phases); }
        if (!index_proj(b.iw, w.iw, 64)) { return false; }
    }
    if (batched) {
        if (!xing_mla_rows(g, w, b, il, pos, n, phases, nope, st)) { return false; }
    } else for (unsigned r = 0; r < n; r++) {
        xing_attn_row row{b.q + r * 128 * 192, b.kv + r * 576, b.iq + r * 64 * 128,
                          b.ik + r * 128, b.iw + r * 64, b.values + r * 128 * 128};
        const auto form = mode == xing_batch_mode::verify && g->decode_mla && xing_split_ready()
            ? xing_cache_form::indexed : xing_cache_form::gathered;
        if (!xing_attend_row(g, w, il, pos + r, s, row, st, form)) { return false; }
    }

    // The integer result lands directly in the residual input. Its scales stay above the next FP16 prep.
    static const bool s8_output = !ax_env_off("DS4_XING41_S8_OUTPUT");
    const unsigned cols = 128 * 128;
    const size_t s8_bytes = (size_t)(XING_H + n) * (cols + sizeof(float));
    const bool use_s8 = s8_output && fused && n >= 2048 && s8_bytes <= (size_t)(b.values - b.att) * sizeof(float);
    float *ws = nullptr, *xs = nullptr;
    if (use_s8 && !cublas_ok(xing_s8::project(g_cublas, b.att, (int32_t *)b.branch, w.o, b.values,
                                             XING_H, n, cols, ws, xs, st), "Xing S8 output")) { return false; }
    if (use_s8) {
        xing_rms_q4p<XING_H, true><<<n, MM_ROW_THREADS, 0, st>>>(b.x, b.h, b.branch, (const bf *)w.fn,
                                                                 1e-5f, hidden, nullptr, ws, xs);
    } else {
        if (!xing_rows(g, b.branch, w.o, w.quant, b.values, XING_H, n, cols, st)) { return false; }
        xing_rms_q4p<XING_H><<<n, MM_ROW_THREADS, 0, st>>>(b.x, b.h, b.branch, (const bf *)w.fn, 1e-5f, hidden, nullptr);
    }
    const unsigned width = il < 3 ? 18432 : 2048;
    const uint8_t *ffn_w[] = {il < 3 ? w.gate : w.shared_gate, il < 3 ? w.up : w.shared_up};
    float *ffn_out[] = {b.gate, b.up};
    const int ffn_m[] = {(int)width, (int)width};
    if (!xing_rows_many(g, ffn_w, ffn_out, ffn_m, 2, w.quant, b.x, n, XING_H, st, prep)) { return false; }
    swiglu<<<n * width / 256, 256, 0, st>>>(b.gate, b.up, n * width);
    if (!xing_rows(g, b.branch, il < 3 ? w.down : w.shared_down, w.quant, b.gate, XING_H, n, width, st)) { return false; }
    if (il < 3) {
        add<<<n * XING_H / 256, 256, 0, st>>>(b.h, b.branch, n * XING_H);
    } else {
        if (wide) {
            if (!cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, XING_EXPERTS, n, XING_H,
                &one, w.router, CUDA_R_32F, XING_H, b.x, CUDA_R_32F, XING_H, &zero, b.router, CUDA_R_32F,
                XING_EXPERTS, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT), "Xing router")) { return false; }
        } else {
            matvec16<<<dim3(32, n), 256, 0, st>>>(b.router, (const float *)w.router, b.x, XING_EXPERTS, XING_H);
        }
        if (g->batch_moe && n >= 2 && xing_moe_ready()) { return xing_moe_rows(w, b, n, st); }
        for (unsigned r = 0; r < n; r++) {
            xing_expert_row(w, s, b.x + r * XING_H, b.h + r * XING_H, b.branch + r * XING_H,
                            b.router + r * XING_EXPERTS, st);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool xing_batch_embed(xing_gpu_graph *g, const xing_batch &b, float *out, unsigned n, cudaStream_t st) {
    // Gate scratch is dead before the block's first embedding read.
    auto *packed = (xing41::bf *)b.gate;
    if (cudaMemcpyAsync(packed, g->host_embed, (size_t)n * XING_H * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) { return false; }
    xing41::embed<<<n * XING_H / 256, 256, 0, st>>>(out, packed, n * XING_H);
    return cudaGetLastError() == cudaSuccess;
}

static bool xing_batch_predict(xing_gpu_graph *g, const xing_gpu_weights *w, const xing_batch &b,
                               unsigned pos, unsigned n, bool logits, cudaStream_t st) {
    using namespace xing41;
    auto *m = (xing_mtp_work *)g->mtp_work->ptr;
    auto *s = (xing_work *)g->work->ptr;
    const auto &l = w->layer[XING_LAYERS];
    unsigned skip = (pos == 0 || g->resume_mtp) ? 1 : 0;
    unsigned rows = n - skip;
    size_t bytes = XING_H * sizeof(float);
    // [previous hidden, hidden[0], ...] spans the chunk boundary. The first
    // token of a fresh prompt has no preceding hidden and makes no MTP row.
    if (!skip && cudaMemcpyAsync(b.h, m->last_hidden, bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
    }
    if (n > 1 && cudaMemcpyAsync(b.h + (1 - skip) * XING_H, b.x, (n - 1) * bytes,
                                 cudaMemcpyDeviceToDevice, st) != cudaSuccess) { return false; }
    if (cudaMemcpyAsync(m->last_hidden, b.x + (n - 1) * XING_H, bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
    }
    if (!rows) { return true; }
    if (!xing_batch_embed(g, b, b.values, n, st)) { return false; }
    rms<<<rows, 256, 0, st>>>(b.q, b.values + skip * XING_H, (const float *)l.enorm, XING_H, 1e-5f, XING_H, 2 * XING_H);
    rms<<<rows, 256, 0, st>>>(b.q + XING_H, b.h, (const float *)l.hnorm, XING_H, 1e-5f, XING_H, 2 * XING_H);
    const auto *phases = xing_prepare_phases(b, pos + skip - 1, rows, st);
    if (!xing_rows(g, b.h, l.eh, l.quant, b.q, XING_H, rows, 2 * XING_H, st) ||
        !xing_batch_block(g, l, XING_LAYERS, pos + skip - 1, rows, b, phases, st)) { return false; }
    if (logits) {
        rms<<<1, 256, 0, st>>>(s->x, b.h + (rows - 1) * XING_H, (const float *)l.mtp_norm, XING_H, 1e-5f);
        if (!xing_output(s, w, s->x, g->mtp_logits, st)) { return false; }
        g->mtp_frontier = pos + n;
    }
    return true;
}

// glmvq_q4p folds 64 d sc and 64 dmin m into FP16; one scan of every trunk
// Q4_K matrix keeps MMQ when any leaves that range (DS4_XING41_Q4P=0: MMQ).
static bool xing_q4p_scan(const xing_gpu_weights *w, cudaStream_t st) {
    if (!g_cuda_sm121 || w->layer[0].quant != XING_Q4_K) { return false; }
    auto *bad = ds4_gpu_tensor_alloc(sizeof(uint32_t));
    if (!bad || glmvq_q4p_init() != cudaSuccess || glmvq_q4p_init_tail() != cudaSuccess ||
        cudaMemsetAsync(bad->ptr, 0, sizeof(uint32_t), st) != cudaSuccess) {
        ds4_gpu_tensor_free(bad);
        return false;
    }
    bool ok = true;
    for (unsigned il = 0; ok && il < XING_LAYERS; il++) {
        const auto &l = w->layer[il];
        ok = l.quant == XING_Q4_K;
        const bool dense = il < 3;
        const std::pair<const uint8_t *, uint64_t> mats[] = {
            {l.ka, 576ull * XING_H}, {l.qa, 1536ull * XING_H}, {l.qb, 24576ull * 1536}, {l.iq, 8192ull * 1536}, {l.o, 16384ull * XING_H},
            {dense ? l.gate : l.shared_gate, (dense ? 18432ull : 2048ull) * XING_H},
            {dense ? l.up : l.shared_up, (dense ? 18432ull : 2048ull) * XING_H},
            {dense ? l.down : l.shared_down, (dense ? 18432ull : 2048ull) * XING_H}};
        for (const auto &[ptr, weights] : mats) {
            if (!ok || !ptr) { ok = false; break; }
            const uint64_t blocks = weights / GLMVQ_Q4_BLOCK;
            glmvq_q4p_check<<<(unsigned)((blocks + 255) / 256), 256, 0, st>>>(ptr, blocks, (uint32_t *)bad->ptr);
        }
    }
    uint32_t flag = 1;
    ok = ok && cudaStreamSynchronize(st) == cudaSuccess && ds4_gpu_tensor_read(bad, 0, &flag, sizeof(flag));
    ds4_gpu_tensor_free(bad);
    if (ok && flag) { fprintf(stderr, "ds4: Xing Q4_K prefill keeps MMQ (scale range)\n"); }
    return ok && !flag;
}

extern "C" bool ds4_gpu_xing41_prefill(xing_gpu_graph *g, const xing_gpu_weights *w, uint32_t pos, const int *ids,
                                       uint32_t n, const uint16_t *embedding, float *logits) {
    if (!g || !w || !ids || !embedding || !g->batch || !n || n > g->cap || pos != g->position || n > g->ctx - pos) {
        return false;
    }
    static const bool prefetch = !ax_env_off("DS4_XING41_EMBED_PREFETCH");
    if (prefetch && n >= 128) { ds4_prefetch_rows(embedding, XING_H * sizeof(*embedding), XING_VOCAB, ids, n); }
    for (unsigned i = 0; i < n; i++) {
        if ((unsigned)ids[i] >= XING_VOCAB) { return false; }
        memcpy(g->host_embed + (size_t)i * XING_H, embedding + (size_t)ids[i] * XING_H, XING_H * sizeof(uint16_t));
    }
    auto st = ds4_current_stream();
    if (!cublas_ok(cublasSetStream(g_cublas, st), "Xing prefill stream")) { return false; }
    auto *s = (xing_work *)g->work->ptr;
    auto b = xing_batch_view(g);
    g->mtp_frontier = 0;
    static const bool q4p = !ax_env_off("DS4_XING41_Q4P");
    if (q4p) { std::call_once(w->q4p_once, [&] { w->q4p_fit = xing_q4p_scan(w, st); }); }
    g->q4p = q4p && w->q4p_fit;
    if (!xing_batch_embed(g, b, b.h, n, st)) { return false; }
    const auto *phases = xing_prepare_phases(b, pos, n, st);
    for (unsigned il = 0; il < XING_LAYERS; il++) {
        if (!xing_batch_block(g, w->layer[il], il, pos, n, b, phases, st)) { return false; }
    }
    if (logits || g->mtp_work) {
        xing41::rms<<<n, 256, 0, st>>>(b.x, b.h, w->norm, XING_H, 1e-5f, XING_H, XING_H);
    }
    if (logits && !xing_output(s, w, b.x + (n - 1) * XING_H, logits, st)) { return false; }
    if (g->mtp_work && !xing_batch_predict(g, w, b, pos, n, logits != NULL, st)) { return false; }
    if (cudaStreamSynchronize(st) != cudaSuccess) { return false; }
    if (g->mtp_frontier) {
        for (unsigned j = 0; j < XING_VOCAB; j++) {
            if (!std::isfinite(g->mtp_logits[j])) { return false; }
        }
    }
    unsigned cold = pos > g->hot ? pos - g->hot : 0;
    if (pos + n > g->hot && (pos + n - g->hot) / 256 > cold / 256) {
        if (fdatasync(g->fd) != 0) { return false; }
        (void)posix_fadvise(g->fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    g->position = pos + n;
    g->resume_mtp = false;
    return true;
}

// The proposal for token t+1 needs embed[t] and the hidden already committed at t-1.
extern "C" bool ds4_gpu_xing41_propose(xing_gpu_graph *g, const xing_gpu_weights *w, const uint16_t *embedding) {
    if (!g || !w || !embedding || !g->trial || !g->mtp_work || !g->position || g->resume_mtp) { return false; }
    auto st = ds4_current_stream();
    auto *s = (xing_work *)g->work->ptr;
    if (cudaMemcpyAsync(s->embedding, embedding, XING_H * sizeof(uint16_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    xing41::embed<<<XING_H / 256, 256, 0, st>>>(s->h, (const xing41::bf *)s->embedding);
    if (!xing_mtp_pair(g, w, s, g->position, true, st) || cudaStreamSynchronize(st) != cudaSuccess) { return false; }
    memcpy(g->trial->predictor, g->mtp_logits, sizeof(g->trial->predictor));
    return true;
}

extern "C" bool ds4_gpu_xing41_verify_pair(xing_gpu_graph *g, const xing_gpu_weights *w, const int *ids,
                                          const uint16_t *embedding) {
    if (!g || !w || !ids || !embedding || !g->trial || !g->batch || g->cap < 2 ||
        g->hot - g->position < 2 || g->position > g->hot || (unsigned)ids[0] >= XING_VOCAB ||
        (unsigned)ids[1] >= XING_VOCAB) { return false; }
    const size_t row_bytes = XING_H * sizeof(uint16_t), hidden_bytes = XING_H * sizeof(float);
    for (unsigned i = 0; i < 2; i++) {
        memcpy(g->host_embed + i * XING_H, embedding + (size_t)ids[i] * XING_H, row_bytes);
    }
    auto st = ds4_current_stream();
    const auto b = xing_batch_view(g);
    auto *s = (xing_work *)g->work->ptr;
    auto *m = (xing_mtp_work *)g->mtp_work->ptr;
    if (!cublas_ok(cublasSetStream(g_cublas, st), "Xing verify stream") || !xing_batch_embed(g, b, b.h, 2, st)) {
        return false;
    }
    const auto *phases = xing_prepare_phases(b, g->position, 2, st);
    for (unsigned il = 0; il < XING_LAYERS; il++) {
        if (!xing_batch_block(g, w->layer[il], il, g->position, 2, b, phases, st, xing_batch_mode::verify)) {
            return false;
        }
    }
    xing41::rms<<<2, 256, 0, st>>>(b.x, b.h, w->norm, XING_H, 1e-5f, XING_H, XING_H);
    // The last up buffer also covers the two 131,072-way frontier rows at a two-row cap.
    if (!xing_rows(g, b.up, w->lm, w->lm_quant, b.x, XING_VOCAB, 2, XING_H, st) ||
        cudaMemcpyAsync(g->trial->rows, b.up, sizeof(g->trial->rows), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(g->trial->hidden, b.x, hidden_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(m->last_hidden, b.x, hidden_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(s->embedding, g->host_embed + XING_H, row_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    // Only the second predictor row remains. Its cache position is the first target position.
    xing41::embed<<<XING_H / 256, 256, 0, st>>>(s->h, (const xing41::bf *)s->embedding);
    if (!xing_mtp_pair(g, w, s, g->position + 1, true, st) ||
        cudaMemcpyAsync(m->last_hidden, b.x + XING_H, hidden_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) { return false; }
    g->position += 2;
    g->mtp_frontier = g->position;
    return true;
}
