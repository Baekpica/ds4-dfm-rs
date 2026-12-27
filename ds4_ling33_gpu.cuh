/* Ling-3.3 compressed sparse attention; included once by ds4_cuda.cu after
 * ds4_ling31_gpu.cuh, whose latent rows and per-head maps it reads. */
#include "ds4_ling33.h"
#include "cuda/l33_fa8.cuh"

static bool l33_cache_ok(const ds4_l33_cache *c) {
    const uint64_t cap = c ? c->cap : 0;
    return cap && c->latent && c->k_pe && c->keys && c->recent &&
        c->latent->bytes >= ds4_l31_latent_bytes(c->layout, c->mode) &&
        c->k_pe->bytes >= (uint64_t)c->layout * DS4_L31_ROPE * sizeof(__nv_bfloat16) &&
        (!c->slots || c->slots->bytes >= cap / DS4_L33_POOL * sizeof(int32_t)) &&
        c->keys->bytes >= cap / DS4_L33_POOL * DS4_L33_KEY * sizeof(__nv_bfloat16) &&
        c->recent->bytes >= (uint64_t)DS4_L33_RECENT * DS4_L33_OPERANDS * sizeof(float);
}

extern "C" int ds4_gpu_l33_kv_b(ds4_gvq_ctx *ctx, ds4_gpu_tensor *k_b, ds4_gpu_tensor *v_b, uint32_t w_kc, uint32_t w_vc) {
    constexpr uint64_t count = (uint64_t)DS4_L31_HEADS * DS4_L31_LATENT * DS4_L31_NOPE;
    const auto *k = (const __nv_bfloat16 *)gvq_weight(ctx, w_kc, GVQ_TYPE_BF16, count);
    const auto *v = (const __nv_bfloat16 *)gvq_weight(ctx, w_vc, GVQ_TYPE_BF16, count);
    if (!k || !v || !k_b || !v_b || k_b->bytes < count * sizeof(*k) || v_b->bytes < count * sizeof(*v)) { return 0; }
    l33_kv_b<<<(uint32_t)((count + GLMVQ_THREADS - 1) / GLMVQ_THREADS), GLMVQ_THREADS, 0, ds4_current_stream()>>>(
        (__nv_bfloat16 *)k_b->ptr, (__nv_bfloat16 *)v_b->ptr, k, v);
    return cuda_ok(cudaGetLastError(), "Ling-3.3 key and value maps");
}

extern "C" int ds4_gpu_l33_pool(ds4_gvq_ctx *ctx, const ds4_l33_cache *cache, const ds4_gpu_tensor *raw,
        const ds4_gpu_tensor *gate, uint32_t ape, uint32_t norm, uint32_t bias, const ds4_gpu_tensor *inv_freq,
        const ds4_gpu_tensor *positions, const int32_t carried[3], uint32_t pos, uint32_t rows) {
    const uint64_t values = (uint64_t)rows * DS4_L33_KEY;
    const auto *a = (const __nv_bfloat16 *)gvq_weight(ctx, ape, GVQ_TYPE_BF16, DS4_L33_POOL * DS4_L33_KEY);
    const auto *n = (const __nv_bfloat16 *)gvq_weight(ctx, norm, GVQ_TYPE_BF16, DS4_L33_KEY);
    const auto *b = (const __nv_bfloat16 *)gvq_weight(ctx, bias, GVQ_TYPE_BF16, DS4_L33_KEY);
    if (!a || !n || !b || !rows || !l33_cache_ok(cache) || pos > cache->cap || rows > cache->cap - pos ||
        !gvq_floats(raw, values) || !gvq_floats(gate, values) || !gvq_floats(inv_freq, DS4_L31_ROPE / 2) ||
        !positions || positions->bytes < (uint64_t)rows * 3 * sizeof(int32_t) || !carried || !gvq_stream(ctx)) { return 0; }
    auto *recent = (float *)cache->recent->ptr;
    const uint32_t blocks = (pos + rows) / DS4_L33_POOL - pos / DS4_L33_POOL;
    if (blocks) {
        glmvq_launch_kernel(gvq_mode(rows), l33_pool, blocks, DS4_L33_KEY, 0, ctx->stream,
            (__nv_bfloat16 *)cache->keys->ptr, (const float *)recent, (const float *)raw->ptr, (const float *)gate->ptr,
            a, n, b, (const float *)inv_freq->ptr, (const int32_t *)positions->ptr,
            make_int3(carried[0], carried[1], carried[2]), pos);
    }
    glmvq_launch_kernel(gvq_mode(rows), l33_keep, min(rows, (uint32_t)DS4_L33_RECENT), DS4_L33_KEY, 0, ctx->stream,
        recent, (const float *)raw->ptr, (const float *)gate->ptr, pos, rows);
    return cuda_ok(cudaGetLastError(), "Ling-3.3 index keys");
}

#ifdef DS4_CUDA_HAVE_MXF4
// A few rows, each scored and picked on its own over the blocks it sees.
static bool l33_select_few(ds4_gvq_ctx *ctx, int32_t *picks, const float *query, const float *weights,
        const __nv_bfloat16 *keys, float *scores, uint32_t pos, uint32_t rows) {
    static const bool sized = cuda_ok(cudaFuncSetAttribute(flash_index::pick_one,
        cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(flash_index::pick_room)), "Ling-3.3 block picks");
    int device = 0, sms = 0;
    if (!sized || cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) { return false; }
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t seen = (pos + r + 1) / DS4_L33_POOL;
        const flash_index::keys k{nullptr, nullptr, seen, DS4_L33_POOL, 0};
        glmvq_launch_kernel(gvq_mode(rows), l33_score_one, sms, L33_ONE_WARPS * 32, 0, ctx->stream, scores,
            query + (uint64_t)r * DS4_L33_HEADS * DS4_L33_KEY, weights + (uint64_t)r * DS4_L33_HEADS, keys, seen);
        flash_index::pick_one<<<1, flash_index::PICKERS * 32, sizeof(flash_index::pick_room), ctx->stream>>>(
            picks + (uint64_t)r * DS4_L33_TOP, scores, k, flash_index::lone{});
    }
    return cuda_ok(cudaGetLastError(), "Ling-3.3 decode blocks");
}
static_assert((uint32_t)flash_index::TOP == (uint32_t)DS4_L33_TOP, "V4 Flash's picks");

// Many rows over many blocks, as many rows at a time as the scratch holds.
static bool l33_select_floor(ds4_gvq_ctx *ctx, int32_t *picks, const float *query, const float *weights,
        const __nv_bfloat16 *keys, ds4_gpu_tensor *scratch, uint32_t pos, uint32_t rows) {
    static const bool sized =
        cuda_ok(cudaFuncSetAttribute(l33_walk<flash_index::SAMPLE>, cudaFuncAttributeMaxDynamicSharedMemorySize, GLMVQ_IDW_SMEM),
            "Ling-3.3 block walk") &&
        cuda_ok(cudaFuncSetAttribute(l33_walk<flash_index::PICK>, cudaFuncAttributeMaxDynamicSharedMemorySize, GLMVQ_IDW_SMEM),
            "Ling-3.3 block walk");
    int device = 0, sms = 0;
    const uint32_t room = (uint32_t)min((uint64_t)rows, scratch->bytes / l33_floor_bytes((pos + rows) / DS4_L33_POOL));
    if (!sized || !room || cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) { return false; }
    const uint32_t parts = (rows + room - 1) / room, each = (rows + parts - 1) / parts;
    for (uint32_t done = 0; done < rows; done += each) {
        const uint32_t n = min(each, rows - done);
        if (!cuda_ok(l33_floor_picks(picks + (uint64_t)done * DS4_L33_TOP, scratch->ptr,
                query + (uint64_t)done * DS4_L33_HEADS * DS4_L33_KEY, weights + (uint64_t)done * DS4_L33_HEADS, keys, n,
                pos + done, (pos + done + n) / DS4_L33_POOL, (uint32_t)sms, ctx->stream), "Ling-3.3 blocks")) { return false; }
    }
    return true;
}
#endif

extern "C" int ds4_gpu_l33_select(ds4_gvq_ctx *ctx, ds4_gpu_tensor *blocks, const ds4_gpu_tensor *query,
        const ds4_gpu_tensor *weights, const ds4_l33_cache *cache, uint32_t pos, uint32_t rows, ds4_gpu_tensor *scratch) {
    const uint64_t channels = (uint64_t)DS4_L33_HEADS * DS4_L33_KEY;
    if (!rows || pos < DS4_L33_DENSE || !l33_cache_ok(cache) || rows > cache->cap || pos > cache->cap - rows ||
        !gvq_floats(query, rows * channels) || !gvq_floats(weights, (uint64_t)rows * DS4_L33_HEADS) ||
        !blocks || blocks->bytes < (uint64_t)rows * DS4_L33_TOP * sizeof(int32_t) || !scratch || !gvq_stream(ctx)) { return 0; }
    const uint32_t seen = (pos + rows) / DS4_L33_POOL;
#ifdef DS4_CUDA_HAVE_MXF4
    if (rows <= flash_index::FEW && scratch->bytes >= (uint64_t)(seen + flash_index::READ) * sizeof(float) &&
        seen <= flash_index::ONE_MOST) {
        return l33_select_few(ctx, (int32_t *)blocks->ptr, (const float *)query->ptr, (const float *)weights->ptr,
            (const __nv_bfloat16 *)cache->keys->ptr, (float *)scratch->ptr, pos, rows);
    }
    static const bool floors = !l31_env_off("DS4_LING33_FLOOR");
    if (floors && pos / DS4_L33_POOL > flash_index::CAP) {
        return l33_select_floor(ctx, (int32_t *)blocks->ptr, (const float *)query->ptr, (const float *)weights->ptr,
            (const __nv_bfloat16 *)cache->keys->ptr, scratch, pos, rows);
    }
#endif
    // As many score rows at a time as the scratch holds.
    const uint32_t tile = (uint32_t)min((uint64_t)rows, scratch->bytes / ((uint64_t)seen * sizeof(float)));
    bool ok = tile != 0;
    for (uint32_t done = 0; ok && done < rows; done += tile) {
        const uint32_t n = min(tile, rows - done), first = pos + done, pools = (first + n) / DS4_L33_POOL;
        ds4_gpu_tensor *q = ds4_gpu_tensor_view(query, done * channels * sizeof(float), n * channels * sizeof(float));
        ds4_gpu_tensor *w = ds4_gpu_tensor_view(weights, (uint64_t)done * DS4_L33_HEADS * sizeof(float),
            (uint64_t)n * DS4_L33_HEADS * sizeof(float));
        ds4_gpu_tensor *b = ds4_gpu_tensor_view(blocks, (uint64_t)done * DS4_L33_TOP * sizeof(int32_t),
            (uint64_t)n * DS4_L33_TOP * sizeof(int32_t));
        ok = q && w && b && ds4_gpu_gvq_index(ctx, scratch, q, w, cache->keys, pools, n, first) &&
            ds4_gpu_gvq_topk(ctx, b, scratch, pools, n);
        ds4_gpu_tensor_free(b);
        ds4_gpu_tensor_free(w);
        ds4_gpu_tensor_free(q);
    }
    return ok;
}

// Decode and verify rows split their keys over the SMs; wider calls give each row a block.
enum { L33_FEW_ROWS = 8 };

// FP8 rows feed E4M3 tensor cores as stored: 27.5 -> 11.4 ms for 4,096 rows of
// a layer. DS4_LING33_FA8=0 widens them to BF16 tiles.
static bool l33_fa8_on(ds4_l31_latent mode) {
#ifdef DS4_CUDA_HAVE_MXF4
    static const bool on = !l31_env_off("DS4_LING33_FA8");
#else
    static const bool on = false;   // the transposing byte load needs an sm_1xxa build
#endif
    return on && mode == DS4_L31_LATENT_FP8;
}

extern "C" int ds4_gpu_l33_compact(ds4_l31_latent mode, uint32_t rows) { return l33_fa8_on(mode) && rows > L33_FEW_ROWS; }

extern "C" int ds4_gpu_l33_gate(ds4_gpu_tensor *heads, const ds4_gpu_tensor *gate, uint32_t rows) {
    const uint64_t count = (uint64_t)rows * DS4_L31_HEADS * DS4_L31_VALUE / 8;
    if (!count || !heads || heads->bytes < count * sizeof(uint4) || !gvq_floats(gate, (uint64_t)rows * DS4_L31_HEADS)) { return 0; }
    l33_gate<<<(uint32_t)((count + GLMVQ_THREADS - 1) / GLMVQ_THREADS), GLMVQ_THREADS, 0, ds4_current_stream()>>>(
        (__nv_bfloat16 *)heads->ptr, (const float *)gate->ptr, count);
    return cuda_ok(cudaGetLastError(), "Ling-3.3 head gate");
}

extern "C" int ds4_gpu_l33_attend(ds4_gvq_ctx *ctx, ds4_gpu_tensor *heads, const ds4_gpu_tensor *q, ds4_gvq_rows q_rows,
        const ds4_gpu_tensor *blocks, const ds4_l33_cache *cache, const ds4_gpu_tensor *k_b,
        const ds4_gpu_tensor *v_b, uint32_t pos, uint32_t rows, float scale, const ds4_l33_scratch *scratch) {
    using bf16 = __nv_bfloat16;
    constexpr uint64_t H = DS4_L31_HEADS, R = DS4_L31_LATENT, D = DS4_L31_NOPE, K = L31_FA_KEY;
    static const bool sized = cuda_ok(cudaFuncSetAttribute(l33_fa_kernel<true, float>, cudaFuncAttributeMaxDynamicSharedMemorySize, L31_FA8_SMEM), "Ling-3.3 attention") &&
        cuda_ok(cudaFuncSetAttribute(l33_fa_kernel<true, bf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, L31_FA8_SMEM), "Ling-3.3 attention") &&
        cuda_ok(cudaFuncSetAttribute(l33_fa_kernel<false, float>, cudaFuncAttributeMaxDynamicSharedMemorySize, L31_FA_SMEM), "Ling-3.3 attention") &&
        cuda_ok(cudaFuncSetAttribute(l33_fa_kernel<false, bf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, L31_FA_SMEM), "Ling-3.3 attention");
    const bool compact = q_rows == DS4_GVQ_ROWS_BF16;
    const uint64_t half = compact ? 2 : 1;
    if (!sized || !rows || pos < DS4_L33_DENSE || !l33_cache_ok(cache) || rows > cache->cap || pos > cache->cap - rows ||
        (compact && !ds4_gpu_l33_compact(cache->mode, rows)) ||
        !gvq_floats(heads, rows * H * D / half) || !gvq_floats(q, rows * H * K / half) || !blocks ||
        blocks->bytes < (uint64_t)rows * DS4_L33_TOP * sizeof(int32_t) || !k_b || k_b->bytes < H * R * D * sizeof(bf16) ||
        !v_b || v_b->bytes < H * R * D * sizeof(bf16) || !scratch || !scratch->q_abs || !scratch->low || !gvq_stream(ctx)) { return 0; }
    const auto *exps = cache->mode == DS4_L31_LATENT_FP8
        ? (const int8_t *)cache->latent->ptr + (uint64_t)cache->layout * R : nullptr;
    const auto keys = [&](uint32_t first, const uint32_t *picked) {
        return l33_keys{first, picked, cache->mask, cache->cold, cache->stage,
            cache->slots ? (const int32_t *)cache->slots->ptr : nullptr};
    };
    const auto *rope = (const bf16 *)cache->k_pe->ptr;
    const auto *picks = (const uint32_t *)blocks->ptr;
    if (rows <= L33_FEW_ROWS) {
        return ctx->scratch->bytes >= l31_fa_scratch_bytes() && ds4_gpu_l31_absorb(scratch->q_abs, q, k_b, rows) &&
            gvq_floats(scratch->low, rows * H * R) &&
            cuda_ok(l33_fa_launch<float>((float *)scratch->low->ptr, ctx->scratch->ptr, (const float *)q->ptr,
                (const float *)scratch->q_abs->ptr, cache->latent->ptr, exps, rope, keys(pos, picks), rows, scale,
                gvq_mode(rows), ctx->stream), "Ling-3.3 decode attention") &&
            ds4_gpu_l31_value(heads, scratch->low, v_b, rows);
    }

    // A tile's BF16 queries, then its values, share `work`.
    const uint64_t room = min(min(scratch->q_abs->bytes, scratch->low->bytes) / (H * R * sizeof(bf16)),
        (scratch->work ? scratch->work->bytes : 0) / (H * K * sizeof(bf16)));
    if (!room) { return 0; }
    const uint32_t parts = (uint32_t)((rows + room - 1) / room), each = (rows + parts - 1) / parts;
    auto *work = (bf16 *)scratch->work->ptr, *q_abs = (bf16 *)scratch->q_abs->ptr, *low = (bf16 *)scratch->low->ptr;
    const float one = 1.0f, zero = 0.0f;
    const auto project = [&](int out, int in, uint32_t n, const ds4_gpu_tensor *w, const bf16 *x, uint64_t stride, bf16 *y) {
        return cublas_ok(cublasGemmStridedBatchedEx(ctx->handle, CUBLAS_OP_T, CUBLAS_OP_N, out, (int)n, in, &one,
            w->ptr, CUDA_R_16BF, in, (long long)R * D, x, CUDA_R_16BF, (int)(H * stride), (long long)stride, &zero,
            y, CUDA_R_16BF, (int)(H * out), (long long)out, (int)H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "Ling-3.3 head maps");
    };
    const bool fa8 = l33_fa8_on(cache->mode);
    const auto attend = [&](const auto *rows_q, uint32_t first, uint32_t n) {
        const l33_keys picked = keys(pos + first, picks + (uint64_t)first * DS4_L33_TOP);
        if (fa8) { return l33_fa8::launch(low, rows_q, q_abs, cache->latent->ptr, exps, rope, picked, n, scale, ctx->stream); }
        return l33_fa_launch<bf16>(low, nullptr, (const float *)rows_q, q_abs, cache->latent->ptr, exps, rope, picked, n,
            scale, GLMVQ_LAUNCH_PLAIN, ctx->stream);
    };
    for (uint32_t done = 0; done < rows; done += each) {
        const uint32_t n = min(each, rows - done);
        const uint64_t nq = n * H * K, nv = n * H * D;
        if (compact) {
            // BF16 queries and heads need no copy on either side of the maps.
            const bf16 *rows_q = (const bf16 *)q->ptr + done * H * K;
            if (!project(R, D, n, k_b, rows_q, K, q_abs) || !cuda_ok(attend(rows_q, done, n), "Ling-3.3 attention") ||
                !project(D, R, n, v_b, low, R, (bf16 *)heads->ptr + done * H * D)) { return 0; }
            continue;
        }
        const float *rows_q = (const float *)q->ptr + done * H * K;
        glmvq_convert<<<(uint32_t)((nq + GLMVQ_THREADS - 1) / GLMVQ_THREADS), GLMVQ_THREADS, 0, ctx->stream>>>(rows_q, work, nq);
        if (!project(R, D, n, k_b, work, K, q_abs) ||
            !cuda_ok(attend(rows_q, done, n), "Ling-3.3 attention") ||
            !project(D, R, n, v_b, low, R, work)) { return 0; }
        glmvq_convert<<<(uint32_t)((nv + GLMVQ_THREADS - 1) / GLMVQ_THREADS), GLMVQ_THREADS, 0, ctx->stream>>>(
            (const bf16 *)work, (float *)heads->ptr + done * H * D, nv);
    }
    return cuda_ok(cudaGetLastError(), "Ling-3.3 attention rows");
}
