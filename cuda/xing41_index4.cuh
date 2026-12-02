#pragma once
#include <cuda_fp4.h>
#include "nvfp4_mma.cuh"

namespace xing_index4 {
// Independent 16-channel UE4M3 scales retain the canonical row scale outside the dot.
struct alignas(16) row {
    uint32_t data[16], scales[2];
    float outer;
    uint32_t pad;
};
template<bool KEY>
__global__ void pack(row *out, const uint8_t *in, unsigned rows) {
    const unsigned id = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (id >= rows) { return; }
    const uint8_t *src = in + (size_t)id * (KEY ? 132 : 128);
    const uint32_t raw = ((const uint32_t *)src)[lane];
    float v[4], peak = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        v[i] = xing41::f8(raw >> (8 * i));
        peak = fmaxf(peak, fabsf(v[i]));
    }
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 2));
    const uint8_t code = __nv_cvt_float_to_fp8(fmaxf(peak / 6.f, 0x1p-9f), __NV_SATFINITE, __NV_E4M3);
    const float inv = 1.f / xing41::f8(code);
    auto *dst = (uint8_t *)out[id].data;
    dst[lane * 2] = __nv_cvt_float2_to_fp4x2(make_float2(v[0] * inv, v[1] * inv), __NV_E2M1, cudaRoundNearest);
    dst[lane * 2 + 1] = __nv_cvt_float2_to_fp4x2(make_float2(v[2] * inv, v[3] * inv), __NV_E2M1, cudaRoundNearest);
    if (!(lane & 3)) { ((uint8_t *)out[id].scales)[lane / 4] = code; }
    if (!lane) { out[id].outer = KEY ? *(const float *)(src + 128) : 1.f; out[id].pad = 0; }
}
template <uint32_t ROWS>
__global__ void __launch_bounds__(ERNIE_SC_WARPS * 32)
    score(float *scores, const row *codes, const float *wq, const row *cache, uint32_t rows,
                    uint32_t pos0, uint32_t keys, uint32_t stride) {
    __shared__ row sq[ROWS * 64];
    __shared__ float ws[ROWS * 64];
    glmvq_pdl_open();
    glmvq_pdl_wait();
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
    const uint32_t r0 = blockIdx.x * ROWS, nrows = min(ROWS, rows - r0);

    for (unsigned i = tid; i < ROWS * 64 * 5; i += blockDim.x) {
        const unsigned h = i / 5, v = i % 5;
        ((uint4 *)sq)[h * 5 + v] = h / 64 < nrows ? ((const uint4 *)(codes + (size_t)r0 * 64))[i] : make_uint4(0,0,0,0);
    }
    for (uint32_t i = tid; i < ROWS * 64; i += ERNIE_SC_WARPS * 32) {
        ws[i] = i / 64 < nrows ? wq[(size_t)r0 * 64 + i] : 0.f;
    }
    __syncthreads();

    const uint32_t last = pos0 + r0 + nrows - 1;   // the group's highest causal key
    const uint32_t tiles = (keys + ERNIE_SC_KEYS - 1) / ERNIE_SC_KEYS;
    for (uint32_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
        const uint32_t key0 = tile * ERNIE_SC_KEYS + warp * 16;
        if (key0 >= keys) {
            continue;
        }
        if (key0 > last) {
            for (uint32_t i = lane; i < 16 * nrows; i += 32) {
                const uint32_t key = key0 + i % 16;
                if (key < keys) {
                    scores[(size_t)(r0 + i / 16) * stride + key] = -INFINITY;
                }
            }
            continue;
        }

        const row &lo_row = cache[min(key0 + g, keys - 1)];
        const row &hi_row = cache[min(key0 + g + 8, keys - 1)];
        uint32_t a[2][4], as[2];
        #pragma unroll
        for (uint32_t k = 0; k < 2; k++) {
            a[k][0] = lo_row.data[k * 8 + qd]; a[k][1] = hi_row.data[k * 8 + qd];
            a[k][2] = lo_row.data[k * 8 + 4 + qd]; a[k][3] = hi_row.data[k * 8 + 4 + qd];
            as[k] = (qd & 1u) ? hi_row.scales[k] : lo_row.scales[k];
        }
        const float s_lo = lo_row.outer, s_hi = hi_row.outer;
        for (uint32_t r = 0; r < nrows; r++) {
            float c[8][4] = {};
            #pragma unroll
            for (uint32_t k = 0; k < 2; k++) {
                #pragma unroll
                for (uint32_t j = 0; j < 8; j++) {
                    const row &q = sq[r * 64 + 8 * j + g];
                    mm_mma_nvfp4(c[j], a[k], q.data[k * 8 + qd], q.data[k * 8 + 4 + qd], as[k], q.scales[k]);
                }
            }
            ernie_score_store(scores + (size_t)(r0 + r) * stride, ws + r * 64 + 2 * qd, c,
                              s_lo, s_hi, key0, pos0 + r0 + r, keys);
        }
    }
}

static cudaError_t launch(float *scores, const row *q, const float *weights, const row *keys,
                          unsigned n, unsigned pos, unsigned candidates, unsigned stride, unsigned sms, cudaStream_t st) {
    const unsigned groups = (n + 3) / 4, tiles = (candidates + ERNIE_SC_KEYS - 1) / ERNIE_SC_KEYS;
    const unsigned across = min(tiles, (4 * sms + groups - 1) / groups);
    score<4><<<dim3(groups, across), ERNIE_SC_WARPS * 32, 0, st>>>(scores, q, weights, keys, n, pos, candidates, stride);
    return cudaGetLastError();
}
// FP4 screens twice the final K. The original FP8 dot determines the final ordered IDs.
static constexpr unsigned SHORTLIST = 2 * XING_TOPK;
// On GB10 the FP8 rescore costs more than it saves through 40,960 keys.
static constexpr unsigned MIN_KEYS = 11 * SHORTLIST;
__global__ void physical_ids(uint32_t *out, const uint32_t *ids, unsigned count, unsigned width) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { out[i] = ids[(size_t)(i / XING_TOPK) * width + out[i]]; }
}

static cudaError_t refine(float *scores, uint32_t *out, uint32_t *list, const uint8_t *queries,
                          const float *weights, const uint8_t *keys, unsigned rows, unsigned count,
                          unsigned stride, unsigned sms, cudaStream_t st) {
    axk2_topk_kernel<SHORTLIST, true><<<rows, AXK2_TOPK_THREADS, 0, st>>>(list, scores, count, stride);
    const unsigned across = min((SHORTLIST + ERNIE_SC_KEYS - 1) / ERNIE_SC_KEYS, (4 * sms + rows - 1) / rows);
    // All listed IDs survived causal masking. Rescore their slots in the same F32 order as the full FP8 selector.
    ernie_score_fp8<1, true><<<dim3(rows, across), ERNIE_SC_WARPS * 32, ernie_score_smem<1>(), st>>>(
        scores, queries, weights, keys, rows, SHORTLIST - 1, SHORTLIST, SHORTLIST, list);
    axk2_topk_kernel<XING_TOPK><<<rows, AXK2_TOPK_THREADS, 0, st>>>(out, scores, SHORTLIST, SHORTLIST);
    physical_ids<<<(rows * XING_TOPK + 255) / 256, 256, 0, st>>>(out, list, rows * XING_TOPK, SHORTLIST);
    return cudaGetLastError();
}
} // namespace xing_index4
