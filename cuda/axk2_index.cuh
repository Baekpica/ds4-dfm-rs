#ifndef DS4_AXK2_INDEX_CUH
#define DS4_AXK2_INDEX_CUH

#include "../ds4_axk2.h"
#include "l31_flash.cuh"

/* Indexer scores on BF16 tensor cores. A CTA of 4 warps keeps ROWS query
 * rows (64 heads x 128 dims, BF16) in shared memory and walks 64-key tiles;
 * warp w converts keys 16w..16w+15 of a tile into its own BF16 A tile (E4M3
 * x 2^e is an exact BF16) and runs C[16 keys][8 heads] for the 8 head
 * groups of each row: s_h = relu(C x 128^-0.5), score = sum_h w_h s_h. The
 * products are exact (BF16 operands), only the F32 accumulation order
 * differs from the reference's einsum. */
enum { AX_SC_WARPS = 4, AX_SC_KEYS = 16 * AX_SC_WARPS, AX_SC_QLD = DS4_AXK2_INDEX_DIM + 8, AX_SC_KLD = DS4_AXK2_INDEX_DIM + 8 };

template <uint32_t ROWS>
static constexpr uint32_t ax_score_smem() {
    return ROWS * DS4_AXK2_INDEX_HEADS * AX_SC_QLD * 2 + ROWS * DS4_AXK2_INDEX_HEADS * 4 + AX_SC_WARPS * 16 * AX_SC_KLD * 2;
}

template <uint32_t ROWS, bool BF16_KEYS, bool INLINE_SCALE = false>
__global__ void __launch_bounds__(AX_SC_WARPS * 32) ax_score_kernel(float *scores, const float *q, const float *w,
        const uint8_t *cache, uint32_t rows, uint32_t pos0, uint32_t keys, uint32_t stride, uint32_t cap) {
    extern __shared__ __align__(16) uint8_t sc_shared[];
    auto *qs = (__nv_bfloat16 *)sc_shared;
    auto *ws = (float *)(sc_shared + ROWS * DS4_AXK2_INDEX_HEADS * AX_SC_QLD * 2);
    auto *kt = (__nv_bfloat16 *)(sc_shared + ROWS * DS4_AXK2_INDEX_HEADS * (AX_SC_QLD * 2 + 4));
    glmvq_pdl_open();
    glmvq_pdl_wait();
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
    const uint32_t r0 = blockIdx.y * ROWS, nrows = min(ROWS, rows - r0);
    for (uint32_t i = tid; i < ROWS * DS4_AXK2_INDEX_HEADS * DS4_AXK2_INDEX_DIM; i += AX_SC_WARPS * 32) {
        const uint32_t r = i / (DS4_AXK2_INDEX_HEADS * DS4_AXK2_INDEX_DIM), hd = i % (DS4_AXK2_INDEX_HEADS * DS4_AXK2_INDEX_DIM);
        const float v = r < nrows ? q[(uint64_t)(r0 + r) * DS4_AXK2_INDEX_HEADS * DS4_AXK2_INDEX_DIM + hd] : 0.0f;
        qs[(r * DS4_AXK2_INDEX_HEADS + hd / DS4_AXK2_INDEX_DIM) * AX_SC_QLD + hd % DS4_AXK2_INDEX_DIM] = __float2bfloat16_rn(v);
    }
    for (uint32_t i = tid; i < ROWS * DS4_AXK2_INDEX_HEADS; i += AX_SC_WARPS * 32) {
        ws[i] = i / DS4_AXK2_INDEX_HEADS < nrows ? w[(uint64_t)r0 * DS4_AXK2_INDEX_HEADS + i] : 0.0f;
    }
    __syncthreads();
    const float scale = INLINE_SCALE ? 0.011048543456039806f : 0.08838834764831845f;
    __nv_bfloat16 *mine = kt + warp * 16 * AX_SC_KLD;
    const uint32_t last = pos0 + r0 + nrows - 1;   // the CTA's highest causal key
    const uint32_t tiles = (keys + AX_SC_KEYS - 1) / AX_SC_KEYS;
    for (uint32_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const uint32_t key0 = tile * AX_SC_KEYS + warp * 16;
        if (key0 >= keys) { continue; }
        if (key0 > last) {
            // Every row of the CTA is below these keys.
            for (uint32_t i = lane; i < 16 * nrows; i += 32) {
                const uint32_t key = key0 + i % 16;
                if (key < keys) { scores[(uint64_t)(r0 + i / 16) * stride + key] = -INFINITY; }
            }
            continue;
        }
        // The warp's 16 keys as BF16 rows (lane: half a key row).
        {
            const uint32_t k = lane >> 1, part = lane & 1, key = min(key0 + k, keys - 1);
            if constexpr (BF16_KEYS) {
                const uint4 *src = (const uint4 *)(cache + (uint64_t)key * DS4_AXK2_INDEX_DIM * 2) + part * 8;
                #pragma unroll
                for (uint32_t c = 0; c < 8; c++) { *(uint4 *)(mine + k * AX_SC_KLD + part * 64 + c * 8) = src[c]; }
            } else {
                const uint8_t *row = cache + (uint64_t)key * (DS4_AXK2_INDEX_DIM + (INLINE_SCALE ? 4 : 0));
                const float s = INLINE_SCALE ? *(const float *)(row + DS4_AXK2_INDEX_DIM)
                                             : l31_pow2(((const int8_t *)(cache + (uint64_t)cap * DS4_AXK2_INDEX_DIM))[key]);
                #pragma unroll
                for (uint32_t c = 0; c < 4; c++) {
                    uint4 lo, hi;
                    uint4 raw;
                    if constexpr (INLINE_SCALE) {
                        // Preview's 132-byte index row is only four-byte aligned.
                        const uint32_t *v = (const uint32_t *)(row + part * 64 + c * 16);
                        raw = make_uint4(v[0], v[1], v[2], v[3]);
                    } else {
                        raw = ((const uint4 *)row)[part * 4 + c];
                    }
                    l31_latent_bf16x16(raw, s, &lo, &hi);
                    *(uint4 *)(mine + k * AX_SC_KLD + part * 64 + c * 16) = lo;
                    *(uint4 *)(mine + k * AX_SC_KLD + part * 64 + c * 16 + 8) = hi;
                }
            }
        }
        __syncwarp();
        uint32_t a[8][4];
        #pragma unroll
        for (uint32_t kk = 0; kk < 8; kk++) {
            const uint32_t col = kk * 16 + 2 * qd;
            a[kk][0] = *(const uint32_t *)(mine + g * AX_SC_KLD + col);
            a[kk][1] = *(const uint32_t *)(mine + (g + 8) * AX_SC_KLD + col);
            a[kk][2] = *(const uint32_t *)(mine + g * AX_SC_KLD + col + 8);
            a[kk][3] = *(const uint32_t *)(mine + (g + 8) * AX_SC_KLD + col + 8);
        }
        __syncwarp();
        for (uint32_t r = 0; r < nrows; r++) {
            float lo = 0.0f, hi = 0.0f;     // keys g and g + 8
            #pragma unroll
            for (uint32_t nt = 0; nt < DS4_AXK2_INDEX_HEADS / 8; nt++) {
                float c[4] = {};
                const __nv_bfloat16 *qrow = qs + (r * DS4_AXK2_INDEX_HEADS + nt * 8 + g) * AX_SC_QLD;
                #pragma unroll
                for (uint32_t kk = 0; kk < 8; kk++) {
                    const uint32_t col = kk * 16 + 2 * qd;
                    glmvq_fa_mma(c, a[kk], *(const uint32_t *)(qrow + col), *(const uint32_t *)(qrow + col + 8));
                }
                const float w0 = ws[r * DS4_AXK2_INDEX_HEADS + nt * 8 + 2 * qd], w1 = ws[r * DS4_AXK2_INDEX_HEADS + nt * 8 + 2 * qd + 1];
                lo = fmaf(w0, fmaxf(glmvq_mul(c[0], scale), 0.0f), lo);
                lo = fmaf(w1, fmaxf(glmvq_mul(c[1], scale), 0.0f), lo);
                hi = fmaf(w0, fmaxf(glmvq_mul(c[2], scale), 0.0f), hi);
                hi = fmaf(w1, fmaxf(glmvq_mul(c[3], scale), 0.0f), hi);
            }
            for (uint32_t s = 1; s < 4; s <<= 1) {
                lo += __shfl_xor_sync(0xffffffffu, lo, s);
                hi += __shfl_xor_sync(0xffffffffu, hi, s);
            }
            if (qd == 0) {
                const uint32_t position = pos0 + r0 + r;
                float *dst = scores + (uint64_t)(r0 + r) * stride;
                if (key0 + g < keys) { dst[key0 + g] = key0 + g <= position ? lo : -INFINITY; }
                if (key0 + g + 8 < keys) { dst[key0 + g + 8] = key0 + g + 8 <= position ? hi : -INFINITY; }
            }
        }
    }
}

template <uint32_t ROWS, bool INLINE_SCALE = false>
static cudaError_t ax_score_launch(float *scores, const float *q, const float *w, const uint8_t *cache, uint32_t rows,
        uint32_t pos0, uint32_t keys, uint32_t stride, uint32_t cap, bool bf16, uint32_t sms, cudaStream_t stream) {
    constexpr uint32_t smem = ax_score_smem<ROWS>();
    auto kernel = bf16 ? ax_score_kernel<ROWS, true> : ax_score_kernel<ROWS, false, INLINE_SCALE>;
    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (err != cudaSuccess) { return err; }
    // Enough CTAs to fill the GPU; each walks tiles, so its query rows stage once.
    const uint32_t groups = (rows + ROWS - 1) / ROWS, tiles = (keys + AX_SC_KEYS - 1) / AX_SC_KEYS;
    const uint32_t across = max(1u, min(tiles, (8u * sms + groups - 1) / groups));
    kernel<<<dim3(across, groups), AX_SC_WARPS * 32, smem, stream>>>(scores, q, w, cache, rows, pos0, keys, stride,
        cap);
    return cudaGetLastError();
}

#endif
