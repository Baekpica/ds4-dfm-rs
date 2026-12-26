#ifndef DS4_L31_RESIDUAL_CUH
#define DS4_L31_RESIDUAL_CUH

#include "glm_vq_ops.cuh"
#include "../ds4_ling31.h"

/* Residual at the BF16 boundary and the next weighted RMS norm in one pass:
 * cur = bf16(cur + branch) (add_kernel, glmvq_round_rows), then glmvq_rms's
 * lanes, load batch and reduction tree over the rounded row held in
 * registers, so cur and norm equal the three separate kernels bit for bit.
 * A decode row is latency-bound: the weights load before the PDL wait, and
 * the tree's last five levels run as warp-0 shuffles (same pairs and order)
 * instead of five more block barriers. N is F32 or BF16 norm rows (the
 * values are BF16 either way). C/R select the residual input/output type;
 * compact rows occupy the first half of each original F32 row. B is the
 * branch's: a producer that rounds its rows to BF16 moves half the bytes. */
template <typename N, typename C = float, typename R = C, typename B = float>
__global__ void l31_residual_rms(float *cur, const B *branch, const __nv_bfloat16 *weight,
        N *norm, uint32_t width, float eps) {
    glmvq_pdl_open();
    const uint64_t base = (uint64_t)blockIdx.x * width;
    const uint32_t lane = threadIdx.x;
    __nv_bfloat16 w[GLMVQ_RMS_BATCH];
    #pragma unroll
    for (uint32_t j = 0; j < GLMVQ_RMS_BATCH; j++) {
        const uint32_t col = lane + j * blockDim.x;
        w[j] = col < width ? weight[col] : __float2bfloat16_rn(0.0f);
    }
    glmvq_pdl_wait();
    float x[GLMVQ_RMS_BATCH], sum = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < GLMVQ_RMS_BATCH; j++) {
        const uint32_t col = lane + j * blockDim.x;
        x[j] = col < width ? glmvq_round(
            glmvq_value(((const C *)cur)[base * (sizeof(float) / sizeof(C)) + col]) + glmvq_value(branch[base + col])) : 0.0f;
    }
    // Packing aliases another thread's input within this row.
    if constexpr (sizeof(C) != sizeof(R)) { __syncthreads(); }
    #pragma unroll
    for (uint32_t j = 0; j < GLMVQ_RMS_BATCH; j++) {
        const uint32_t col = lane + j * blockDim.x;
        if (col < width) {
            if constexpr (sizeof(R) == sizeof(float)) { ((R *)cur)[base + col] = x[j]; }
            else { ((R *)cur)[base * 2 + col] = __float2bfloat16_rn(x[j]); }
            sum = glmvq_add(sum, glmvq_mul(x[j], x[j]));
        }
    }
    __shared__ float partial[GLMVQ_THREADS];
    partial[lane] = sum;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride >= 32; stride /= 2) {
        if (lane < stride) { partial[lane] = glmvq_add(partial[lane], partial[lane + stride]); }
        __syncthreads();
    }
    if (lane < 32) {
        float total = partial[lane];
        for (uint32_t stride = 16; stride; stride /= 2) {
            total = glmvq_add(total, __shfl_down_sync(0xffffffffu, total, stride));
        }
        if (!lane) { partial[0] = total; }
    }
    __syncthreads();
    const float variance = glmvq_add(__fdiv_rn(partial[0], (float)width), eps);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(variance));
    #pragma unroll
    for (uint32_t j = 0; j < GLMVQ_RMS_BATCH; j++) {
        const uint32_t col = lane + j * blockDim.x;
        // glmvq_rms_value's weighted form: round, weight, round.
        if (col < width) {
            const float value = glmvq_mul(glmvq_round(glmvq_mul(x[j], inv)), __bfloat162float(w[j]));
            norm[base + col] = glmvq_cast<N>(glmvq_round(value));
        }
    }
}

/* A wide chunk's routed outputs, the shared expert's, the residual and the
 * next norm in one pass over each row, where glmvq_mma_reduce and
 * l31_residual_rms write a F32 row and read it back. `experts` holds the
 * pairs' BF16 rows, `order` a token's pairs in ascending expert order. The
 * sum stays F32 and rounds once, then the shared row and the residual each
 * round to BF16; only the squares add in another order. `cur` holds compact
 * rows. A thread owns eight neighbouring columns of each 2,048. */
template <typename N>
__global__ void __launch_bounds__(GLMVQ_THREADS) l31_moe_residual(float *cur, const __nv_bfloat16 *experts,
        const float *weights, const uint32_t *pairs, const uint32_t *order, const __nv_bfloat16 *shared,
        const __nv_bfloat16 *weight, N *norm, float eps) {
    constexpr uint32_t W = DS4_L31_HIDDEN, USED = 8, RUN = 8, RUNS = W / (GLMVQ_THREADS * RUN);
    __shared__ float part[GLMVQ_THREADS / 32];
    const uint64_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const auto lo = [](uint32_t v) { return __uint_as_float(v << 16); };
    const auto hi = [](uint32_t v) { return __uint_as_float(v & 0xffff0000u); };
    const auto load = [&](const __nv_bfloat16 *x, uint32_t run) { return *(const uint4 *)(x + run * (W / RUNS) + t * RUN); };

    float x[RUNS][RUN] = {};
    #pragma unroll
    for (uint32_t k = 0; k < USED; k++) {
        const uint32_t at = order[row * USED + k];
        const float scale = weights[pairs[at]];
        #pragma unroll
        for (uint32_t r = 0; r < RUNS; r++) {
            const uint4 raw = load(experts + (uint64_t)at * W, r);
            const uint32_t v[RUN / 2] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (uint32_t i = 0; i < RUN / 2; i++) {
                x[r][2 * i] = fmaf(lo(v[i]), scale, x[r][2 * i]);
                x[r][2 * i + 1] = fmaf(hi(v[i]), scale, x[r][2 * i + 1]);
            }
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t r = 0; r < RUNS; r++) {
        const uint4 s = load(shared + row * W, r), c = load((const __nv_bfloat16 *)cur + row * 2 * W, r);
        const uint32_t sv[RUN / 2] = {s.x, s.y, s.z, s.w}, cv[RUN / 2] = {c.x, c.y, c.z, c.w};
        #pragma unroll
        for (uint32_t i = 0; i < RUN / 2; i++) {
            x[r][2 * i] = glmvq_round(lo(cv[i]) + glmvq_round(glmvq_add(glmvq_round(x[r][2 * i]), lo(sv[i]))));
            x[r][2 * i + 1] = glmvq_round(hi(cv[i]) + glmvq_round(glmvq_add(glmvq_round(x[r][2 * i + 1]), hi(sv[i]))));
            sum += x[r][2 * i] * x[r][2 * i] + x[r][2 * i + 1] * x[r][2 * i + 1];
        }
    }
    for (uint32_t s = 16; s; s >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, s); }
    if (!(t & 31u)) { part[t / 32] = sum; }
    __syncthreads();
    sum = 0.0f;
    #pragma unroll
    for (uint32_t w = 0; w < GLMVQ_THREADS / 32; w++) { sum += part[w]; }
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(glmvq_add(__fdiv_rn(sum, (float)W), eps)));

    const auto pack = [](const float *v) {
        const auto two = [](float a, float b) { const __nv_bfloat162_raw p = __floats2bfloat162_rn(a, b); return (uint32_t)p.x | (uint32_t)p.y << 16; };
        return make_uint4(two(v[0], v[1]), two(v[2], v[3]), two(v[4], v[5]), two(v[6], v[7]));
    };
    #pragma unroll
    for (uint32_t r = 0; r < RUNS; r++) {
        const uint32_t col = r * (W / RUNS) + t * RUN;
        *(uint4 *)((__nv_bfloat16 *)cur + row * 2 * W + col) = pack(x[r]);
        const uint4 raw = load(weight, r);
        const uint32_t v[RUN / 2] = {raw.x, raw.y, raw.z, raw.w};
        float y[RUN];
        #pragma unroll
        for (uint32_t i = 0; i < RUN / 2; i++) {
            y[2 * i] = glmvq_mul(glmvq_round(glmvq_mul(x[r][2 * i], inv)), lo(v[i]));
            y[2 * i + 1] = glmvq_mul(glmvq_round(glmvq_mul(x[r][2 * i + 1], inv)), hi(v[i]));
        }
        if constexpr (sizeof(N) == sizeof(__nv_bfloat16)) { *(uint4 *)(norm + row * W + col) = pack(y); }
        else {
            #pragma unroll
            for (uint32_t i = 0; i < RUN; i++) { norm[row * W + col + i] = glmvq_round(y[i]); }
        }
    }
}

// The trunk's last residual restores the external F32 layout in place.
__global__ void l31_residual_unpack(float *cur, const float *branch, uint32_t width) {
    const uint64_t base = (uint64_t)blockIdx.x * width;
    const auto *packed = (const __nv_bfloat16 *)cur + base * 2;
    float x[GLMVQ_RMS_BATCH];
    #pragma unroll
    for (uint32_t j = 0; j < GLMVQ_RMS_BATCH; j++) {
        const uint32_t col = threadIdx.x + j * blockDim.x;
        x[j] = col < width ? glmvq_round(__bfloat162float(packed[col]) + branch[base + col]) : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t j = 0; j < GLMVQ_RMS_BATCH; j++) {
        const uint32_t col = threadIdx.x + j * blockDim.x;
        if (col < width) { cur[base + col] = x[j]; }
    }
}

#endif
