#ifndef DS4_GEMMA4_HEAD_CUH
#define DS4_GEMMA4_HEAD_CUH

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include "gemma4_primitives.cuh"

/* Gemma-4 vocabulary head, batch 1. The tied token table is BF16
 * (ds4_gemma4_bind.inc: token_embd is DS4_TENSOR_BF16), so the head is a
 * 262144 x 2816 BF16 GEMV. The arithmetic is the shared runtime's
 * glmvq_bf16_dot split==1 sequence (cuda/glm_vq_gemv.cuh:34-80), which
 * measures about 466 GB/s on this card: each lane owns the columns
 * lane*8 + k*256, accumulates the same eight products per uint4 in the same
 * order, reduces through the same XOR tree and rounds once. This file is the
 * family's own copy so the head does not run sibling code; the input row is
 * staged once per block in shared and the softcap is fused into the epilogue.
 *
 * g4_bf16_lo/hi are the half-word widenings the shared kernel calls
 * glmvq_bf16_lo/hi (cuda/glm_vq_gemv.cuh:17-18). */

/* One warp per row, eight warps per block, a persistent grid over the rows:
 * the block stages the input row once and every warp then streams its rows'
 * weights. SOFTCAP applies g4_softcap_kernel's exact three roundings to the
 * bf16-rounded sum before the store. */
template <uint32_t COLS, bool SOFTCAP>
__global__ void __launch_bounds__(256, 4) g4_head_gemv_kernel(
        const __nv_bfloat16 *__restrict__ weight, const float *__restrict__ input,
        float *__restrict__ output, uint32_t rows, float cap) {
    static_assert(COLS % 256u == 0u, "the lane stride covers 256 columns per step");
    __shared__ __align__(16) float sx[COLS];
    for (uint32_t c = threadIdx.x; c < COLS; c += 256u) { sx[c] = g4_round(input[c]); }
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t base = lane * 8u;
    const uint32_t step = gridDim.x * 8u;
    for (uint32_t row = blockIdx.x * 8u + warp; row < rows; row += step) {
        const __nv_bfloat16 *w = weight + (uint64_t)row * COLS + base;
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < COLS / 256u; k++) {
            const uint4 wv = __ldcs((const uint4 *)(w + k * 256u));
            const float4 a = *(const float4 *)(sx + base + k * 256u);
            const float4 b = *(const float4 *)(sx + base + k * 256u + 4u);
            sum = fmaf(g4_bf16_lo(wv.x), a.x, sum);
            sum = fmaf(g4_bf16_hi(wv.x), a.y, sum);
            sum = fmaf(g4_bf16_lo(wv.y), a.z, sum);
            sum = fmaf(g4_bf16_hi(wv.y), a.w, sum);
            sum = fmaf(g4_bf16_lo(wv.z), b.x, sum);
            sum = fmaf(g4_bf16_hi(wv.z), b.y, sum);
            sum = fmaf(g4_bf16_lo(wv.w), b.z, sum);
            sum = fmaf(g4_bf16_hi(wv.w), b.w, sum);
        }
        #pragma unroll
        for (unsigned s = 16u; s; s >>= 1u) { sum += __shfl_xor_sync(0xffffffffu, sum, s); }
        if (lane == 0u) {
            float y = g4_round(sum);
            if constexpr (SOFTCAP) {
                const float divided = g4_round(y / cap);
                const float squashed = g4_round((float)tanh((double)divided));
                y = g4_round(squashed * cap);
            }
            output[row] = y;
        }
    }
}

/* The verify head: NT input rows against the same tied table in one pass.
 * Each warp owns one vocabulary row and loads every weight uint4 once,
 * accumulating NT sums in the same eight-FMA sequence and the same XOR
 * reduction as the one-row kernel above; row t writes output[t * rows + row].
 * The staged inputs are the one-row kernel's g4_round values held as their
 * bf16 bits (a g4_round value is exactly representable in bf16), so every row
 * is bit-identical to the single-row call it replaces. NT <= 8 keeps the
 * staging under the 48 KiB static shared limit (8 * 2816 * 2 = 45,056 B). */
template <uint32_t COLS, uint32_t NT, bool SOFTCAP>
__global__ void __launch_bounds__(256) g4_head_gemv_rows_kernel(
        const __nv_bfloat16 *__restrict__ weight, const float *__restrict__ input,
        float *__restrict__ output, uint32_t rows, float cap) {
    static_assert(COLS % 256u == 0u, "the lane stride covers 256 columns per step");
    __shared__ __align__(16) __nv_bfloat16 sx[NT][COLS];
    for (uint32_t t = 0; t < NT; t++) {
        for (uint32_t c = threadIdx.x; c < COLS; c += 256u) {
            sx[t][c] = __float2bfloat16_rn(input[(uint64_t)t * COLS + c]);
        }
    }
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t base = lane * 8u;
    const uint32_t step = gridDim.x * 8u;
    for (uint32_t row = blockIdx.x * 8u + warp; row < rows; row += step) {
        const __nv_bfloat16 *w = weight + (uint64_t)row * COLS + base;
        float sum[NT];
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) { sum[t] = 0.0f; }
        #pragma unroll
        for (uint32_t k = 0; k < COLS / 256u; k++) {
            const uint4 wv = __ldcs((const uint4 *)(w + k * 256u));
            #pragma unroll
            for (uint32_t t = 0; t < NT; t++) {
                const uint4 av = *(const uint4 *)(sx[t] + base + k * 256u);
                float s = sum[t];
                s = fmaf(g4_bf16_lo(wv.x), g4_bf16_lo(av.x), s);
                s = fmaf(g4_bf16_hi(wv.x), g4_bf16_hi(av.x), s);
                s = fmaf(g4_bf16_lo(wv.y), g4_bf16_lo(av.y), s);
                s = fmaf(g4_bf16_hi(wv.y), g4_bf16_hi(av.y), s);
                s = fmaf(g4_bf16_lo(wv.z), g4_bf16_lo(av.z), s);
                s = fmaf(g4_bf16_hi(wv.z), g4_bf16_hi(av.z), s);
                s = fmaf(g4_bf16_lo(wv.w), g4_bf16_lo(av.w), s);
                s = fmaf(g4_bf16_hi(wv.w), g4_bf16_hi(av.w), s);
                sum[t] = s;
            }
        }
        #pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
            float s = sum[t];
            #pragma unroll
            for (unsigned o = 16u; o; o >>= 1u) { s += __shfl_xor_sync(0xffffffffu, s, o); }
            if (lane == 0u) {
                float y = g4_round(s);
                if constexpr (SOFTCAP) {
                    const float divided = g4_round(y / cap);
                    const float squashed = g4_round((float)tanh((double)divided));
                    y = g4_round(squashed * cap);
                }
                output[(uint64_t)t * rows + row] = y;
            }
        }
    }
}

/* Fused unwrapped vocabulary head + argmax (used by the drafter, COLS = 1024):
 * avoids streaming 262144 F32 logits out to DRAM and avoids a 1-CTA argmax pass.
 * Keeps the exact FMA chain, XOR reduction, g4_round, and lowest-index tie-break. */
template <uint32_t COLS>
__global__ void __launch_bounds__(256, 4) g4_head_argmax_stage1_kernel(
        const __nv_bfloat16 *__restrict__ weight, const float *__restrict__ input,
        float *__restrict__ scratch, uint32_t rows) {
    static_assert(COLS % 256u == 0u, "the lane stride covers 256 columns per step");
    __shared__ __align__(16) float sx[COLS];
    for (uint32_t c = threadIdx.x; c < COLS; c += 256u) { sx[c] = g4_round(input[c]); }
    __syncthreads();
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t base = lane * 8u;
    const uint32_t step = gridDim.x * 8u;
    float best_val = -INFINITY;
    int32_t best_row = 0x7fffffff;
    for (uint32_t row = blockIdx.x * 8u + warp; row < rows; row += step) {
        const __nv_bfloat16 *w = weight + (uint64_t)row * COLS + base;
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < COLS / 256u; k++) {
            const uint4 wv = __ldcs((const uint4 *)(w + k * 256u));
            const float4 a = *(const float4 *)(sx + base + k * 256u);
            const float4 b = *(const float4 *)(sx + base + k * 256u + 4u);
            sum = fmaf(g4_bf16_lo(wv.x), a.x, sum);
            sum = fmaf(g4_bf16_hi(wv.x), a.y, sum);
            sum = fmaf(g4_bf16_lo(wv.y), a.z, sum);
            sum = fmaf(g4_bf16_hi(wv.y), a.w, sum);
            sum = fmaf(g4_bf16_lo(wv.z), b.x, sum);
            sum = fmaf(g4_bf16_hi(wv.z), b.y, sum);
            sum = fmaf(g4_bf16_lo(wv.w), b.z, sum);
            sum = fmaf(g4_bf16_hi(wv.w), b.w, sum);
        }
        #pragma unroll
        for (unsigned s = 16u; s; s >>= 1u) { sum += __shfl_xor_sync(0xffffffffu, sum, s); }
        if (lane == 0u) {
            const float y = g4_round(sum);
            if (y > best_val || (y == best_val && (int32_t)row < best_row)) {
                best_val = y;
                best_row = (int32_t)row;
            }
        }
    }
    __shared__ float sval[8];
    __shared__ int32_t sidx[8];
    if (lane == 0u) {
        sval[warp] = best_val;
        sidx[warp] = best_row;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        #pragma unroll
        for (uint32_t w = 0; w < 8u; w++) {
            const float v = sval[w];
            const int32_t idx = sidx[w];
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
        scratch[blockIdx.x] = bv;
        ((int32_t *)(scratch + gridDim.x))[blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(256) g4_head_argmax_stage2_kernel(
        int32_t *__restrict__ out_id, const float *__restrict__ scratch, uint32_t blocks) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const int32_t *p_idx = (const int32_t *)(scratch + blocks);
    float bv = tid < blocks ? scratch[tid] : -INFINITY;
    int32_t bi = tid < blocks ? p_idx[tid] : 0x7fffffff;
    #pragma unroll
    for (unsigned s = 16u; s; s >>= 1u) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, s);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, s);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sval[8];
    __shared__ int32_t sidx[8];
    if (lane == 0u) {
        sval[warp] = bv;
        sidx[warp] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float best_v = -INFINITY;
        int32_t best_i = 0;
        #pragma unroll
        for (uint32_t w = 0; w < 8u; w++) {
            const float v = sval[w];
            const int32_t idx = sidx[w];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        *out_id = best_i;
    }
}

#endif
