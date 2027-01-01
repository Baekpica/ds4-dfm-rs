// Agnes-3.1-Pro on the Qwen4Exp graph: FP8 K/V rows and HSS4 version 3 experts.
#include "ds4_agnes.h"
#include "cuda/agnes_attn.cuh"

enum { AGNES_HEADS = 24, AGNES_KV_HEADS = 2, AGNES_HEAD_DIM = 256, AGNES_KV_DIM = AGNES_KV_HEADS * AGNES_HEAD_DIM };

// DS4_AGNES_<NAME>=0 keeps the path a switch replaced.
static bool agnes_on(const char *name) {
    const char *env = getenv(name);
    return !(env && !strcmp(env, "0"));
}

static bool agnes_kv_bound(const ds4_agnes_kv *kv) {
    return kv && kv->k && kv->v && kv->exps && kv->k->bytes >= (uint64_t)kv->cap * AGNES_KV_DIM &&
           kv->v->bytes >= (uint64_t)kv->cap * AGNES_KV_DIM &&
           kv->exps->bytes >= (uint64_t)kv->cap * 2 * AGNES_KV_HEADS;
}

extern "C" int ds4_gpu_agnes_store_kv(const ds4_agnes_kv *kv, const ds4_gpu_tensor *key, const ds4_gpu_tensor *value,
                                      uint32_t rows, uint32_t pos0) {
    const uint64_t bytes = (uint64_t)rows * AGNES_KV_DIM * sizeof(float);
    if (!rows || !agnes_kv_bound(kv) || pos0 > kv->cap || rows > kv->cap - pos0 || key->bytes < bytes ||
        value->bytes < bytes) {
        return 0;
    }
    qsa_store_fp8_kernel<<<dim3(AGNES_KV_HEADS, rows), AGNES_HEAD_DIM, 0, ds4_current_stream()>>>(
        (uint8_t *)kv->k->ptr, (uint8_t *)kv->v->ptr, (int8_t *)kv->exps->ptr, (const float *)key->ptr,
        (const float *)value->ptr, pos0);
    return cuda_ok(cudaGetLastError(), "Agnes K/V store");
}

extern "C" int ds4_gpu_agnes_attention(ds4_gpu_tensor *out, ds4_gpu_tensor *scores, const ds4_gpu_tensor *query,
                                       const ds4_gpu_tensor *gate, const ds4_agnes_kv *kv,
                                       const ds4_gpu_tensor *selected, const ds4_gpu_tensor *counts, uint32_t rows,
                                       uint32_t selected_cap) {
    const uint64_t bytes = (uint64_t)rows * AGNES_HEADS * AGNES_HEAD_DIM * sizeof(float);
    const bool scored = !qsa_fused_applies(rows, AGNES_HEADS, AGNES_KV_HEADS, AGNES_HEAD_DIM);
    if (!rows || !selected_cap || !agnes_kv_bound(kv) || out->bytes < bytes || query->bytes < bytes ||
        gate->bytes < bytes || selected->bytes < (uint64_t)rows * selected_cap * sizeof(int32_t) ||
        counts->bytes < (uint64_t)rows * sizeof(uint32_t) ||
        (scored && scores->bytes < (uint64_t)rows * AGNES_HEADS * selected_cap * sizeof(float))) {
        return 0;
    }
    static const bool mma = agnes_on("DS4_AGNES_ATTN_MMA");
    if (mma && !scored) {
        agnes_attention_mma<<<(rows * AGNES_KV_HEADS + AGA_WARPS - 1) / AGA_WARPS, AGA_WARPS * 32, 0,
                              ds4_current_stream()>>>(
            (float *)out->ptr, (const float *)query->ptr, (const float *)gate->ptr, (const uint8_t *)kv->k->ptr,
            (const uint8_t *)kv->v->ptr, (const uint32_t *)kv->exps->ptr, (const int32_t *)selected->ptr,
            (const uint32_t *)counts->ptr, selected_cap, rows);
        return cuda_ok(cudaGetLastError(), "Agnes attention");
    }
    const int8_t *exps = (const int8_t *)kv->exps->ptr;
    return qsa_attention_gqa12(out, scores, query, gate, qsa_rows_fp8{(const uint8_t *)kv->k->ptr, exps},
                               qsa_rows_fp8{(const uint8_t *)kv->v->ptr, exps + AGNES_KV_HEADS}, selected, counts,
                               rows, selected_cap, kv->cap) == 1;
}

/* The experts run on the Hy4 tile kernel (cuda/hy4_moe.cuh, HY4M_HSS6): gate
 * and up fuse into the down's FP16 operand, and each down row carries its
 * route weight. */

extern "C" ds4_gpu_tensor *ds4_gpu_agnes_books(const uint8_t *const book[3], const uint8_t *const residual[3]) {
    return hy4m_books(book, residual, HY4M_HSS6_RES);
}

extern "C" int ds4_gpu_agnes_experts(ds4_gpu_tensor *down, ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
                                     const ds4_gpu_tensor *ids, const ds4_gpu_tensor *weights, const void *map,
                                     uint64_t size, const ds4_agnes_experts *w, uint32_t tokens) {
    enum { HIDDEN = HY4M_HSS6_HIDDEN, FF = HY4M_HSS6_FF, EXPERTS = 512, USED = 10 };
    const hy4m_hss_layout l = hy4m_hss6(FF, HIDDEN);
    const uint32_t rows = tokens * USED;
    const uint8_t *span = (const uint8_t *)cuda_model_range_ptr(map, w->offset, w->bytes, "Agnes experts");
    // Rust checked the span's 512 records; the kernel loads aligned words.
    if (!tokens || !span || (uintptr_t)span % sizeof(uint4) || !w->books || w->books->bytes < 3 * HY4M_HSS6_TABLE ||
        mid->bytes < (uint64_t)rows * FF * sizeof(__half) || down->bytes < (uint64_t)rows * HIDDEN * sizeof(float)) {
        fprintf(stderr, "ds4: Agnes expert span, books or outputs are not bound\n");
        return 0;
    }

    static const bool ready = [] {
        return cudaFuncSetAttribute(hy4m_gemm<HY4M_HSS6, HY4M_GLU>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    hy4m_smem(HY4M_HSS6, HY4M_GLU)) == cudaSuccess &&
               cudaFuncSetAttribute(hy4m_gemm<HY4M_HSS6, HY4M_F32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    hy4m_smem(HY4M_HSS6, HY4M_F32)) == cudaSuccess;
    }();
    int sms = 0;
    if (!ready || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) {
        return 0;
    }

    // Work lists: gate/up tiles cover 64 outputs of each, down tiles 128.
    constexpr uint32_t GLU_TILES = FF / (HY4M_BM / 2), DOWN_TILES = HIDDEN / HY4M_BM;
    const uint32_t cols = rows / HY4M_BN + EXPERTS;
    const uint64_t xh_bytes = ((uint64_t)tokens * HIDDEN * sizeof(__half) + 255) / 256 * 256;
    const uint64_t item_bytes = (uint64_t)(GLU_TILES + DOWN_TILES) * cols * sizeof(uint4);
    const uint64_t words = (uint64_t)tokens + 3u * EXPERTS + 3 + 5u * (uint64_t)rows;
    uint8_t *base = (uint8_t *)cuda_tmp_alloc(xh_bytes + item_bytes + words * 4, "Agnes experts");
    if (!base) {
        return 0;
    }
    __half *xh = (__half *)base;
    uint4 *glu_items = (uint4 *)(base + xh_bytes), *down_items = glu_items + (uint64_t)GLU_TILES * cols;
    float *xscale = (float *)(base + xh_bytes + item_bytes);
    uint32_t *count = (uint32_t *)(xscale + tokens), *bounds = count + EXPERTS, *cursor = bounds + EXPERTS + 1;
    uint32_t *n_glu = cursor + EXPERTS, *n_down = n_glu + 1, *sorted = n_down + 1, *src = sorted + rows;
    float *scale = (float *)(src + rows);
    uint32_t *mid_src = (uint32_t *)(scale + rows);
    float *mid_scale = (float *)(mid_src + rows);

    const cudaStream_t st = ds4_current_stream();
    const int32_t *route = (const int32_t *)ids->ptr;
    if (cudaMemsetAsync(count, 0, EXPERTS * 4, st) != cudaSuccess || cudaMemsetAsync(n_glu, 0, 8, st) != cudaSuccess) {
        return 0;
    }
    hy4m_count<<<(rows + 255) / 256, 256, 0, st>>>(count, route, rows);
    hy4m_scan<<<1, EXPERTS, 0, st>>>(bounds, cursor, count, EXPERTS);
    hy4m_scatter<<<(rows + 255) / 256, 256, 0, st>>>(sorted, cursor, route, rows);
    hy4m_items<<<EXPERTS, 128, 0, st>>>(glu_items, n_glu, bounds, GLU_TILES);
    hy4m_items<<<EXPERTS, 128, 0, st>>>(down_items, n_down, bounds, DOWN_TILES);
    glmvq_q4p_prep<float><<<tokens, GLMVQ_Q4P_PREP, 0, st>>>((const float *)x->ptr, xh, xscale, HIDDEN);
    hy4m_rows<<<(rows + 255) / 256, 256, 0, st>>>(src, scale, sorted, xscale, rows, USED);

    const uint32_t *tables = (const uint32_t *)w->books->ptr;
    __half *mh = (__half *)mid->ptr;
    hy4m_gemm<HY4M_HSS6, HY4M_GLU><<<sms, HY4M_THREADS, hy4m_smem(HY4M_HSS6, HY4M_GLU), st>>>(
        span, nullptr, xh, src, scale, mh, sorted, glu_items, n_glu, FF, HIDDEN, tables);
    // Undo the weights' 2^6 and the operand's 2^-4.
    const float fold = ldexpf(1.0f, HY4M_HSS6_SHIFT - GLMVQ_Q4P_SHIFT);
    hy4m_weighted_rows<<<(rows + 255) / 256, 256, 0, st>>>(mid_src, mid_scale, sorted, (const float *)weights->ptr,
                                                           rows, fold);
    hy4m_gemm<HY4M_HSS6, HY4M_F32><<<sms, HY4M_THREADS, hy4m_smem(HY4M_HSS6, HY4M_F32), st>>>(
        span + 2 * l.matrix, nullptr, mh, mid_src, mid_scale, down->ptr, sorted, down_items, n_down, HIDDEN, FF,
        tables + 2 * (HY4M_HSS6_TABLE / sizeof(uint32_t)));
    return cuda_ok(cudaGetLastError(), "Agnes experts");
}
