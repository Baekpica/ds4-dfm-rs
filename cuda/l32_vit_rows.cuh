/* Ling-3.2's tower between its products (Ling-3.3 runs the same tower). Each
 * pass reads its F32 rows once and writes the next product's BF16 input:
 *
 *   norm   hidden += x + bias, then LayerNorm(hidden)
 *   qkv    bias, 2-D RoPE of q and k, one plane each for q, k and v
 *   gelu   bias, GELU
 *
 * One pass per step instead moved 175 KB a patch and layer, a third of the
 * encode at 10,752 patches; these move 79 KB. The operations and their order
 * are the separate steps' own; the width is a constant here, which moves the
 * last bit of an F32 quotient.
 * Standalone: tests/test_ling32_vit.cu includes it. */
#pragma once

#include "inkling2_vit_attn.cuh"

enum { L32_VIT_LN_THREADS = 256, L32_VIT_HALF = L32_VIT_HEAD / 2, L32_VIT_LANES = 4 };

__device__ __forceinline__ float l32_vit_sum(float *lanes, float v) {
    lanes[threadIdx.x] = v;
    __syncthreads();
    for (uint32_t off = L32_VIT_LN_THREADS / 2; off; off >>= 1) {
        if (threadIdx.x < off) { lanes[threadIdx.x] += lanes[threadIdx.x + off]; }
        __syncthreads();
    }
    const float sum = lanes[0];
    // The lanes take the next sum's partials.
    __syncthreads();
    return sum;
}

// One row a block. `x` NULL norms the rows as they are.
__global__ void __launch_bounds__(L32_VIT_LN_THREADS) l32_vit_norm(__nv_bfloat16 *out, float *hidden, const float *x,
        const float *bias, const float *gain, const float *shift, float eps) {
    constexpr uint32_t most = (L32_VIT_WIDTH + L32_VIT_LN_THREADS - 1) / L32_VIT_LN_THREADS;
    __shared__ float lanes[L32_VIT_LN_THREADS];
    const uint64_t row = (uint64_t)blockIdx.x * L32_VIT_WIDTH;
    float v[most], sum = 0.0f, square = 0.0f;
    for (uint32_t k = 0, d = threadIdx.x; d < L32_VIT_WIDTH; k++, d += L32_VIT_LN_THREADS) {
        v[k] = hidden[row + d];
        if (x) {
            v[k] += x[row + d] + bias[d];
            hidden[row + d] = v[k];
        }
        sum += v[k];
    }
    const float mean = l32_vit_sum(lanes, sum) / (float)L32_VIT_WIDTH;
    for (uint32_t k = 0, d = threadIdx.x; d < L32_VIT_WIDTH; k++, d += L32_VIT_LN_THREADS) {
        const float c = v[k] - mean;
        square += c * c;
    }
    const float inv = rsqrtf(l32_vit_sum(lanes, square) / (float)L32_VIT_WIDTH + eps);
    for (uint32_t k = 0, d = threadIdx.x; d < L32_VIT_WIDTH; k++, d += L32_VIT_LN_THREADS) {
        out[row + d] = __float2bfloat16_rn((v[k] - mean) * inv * gain[d] + shift[d]);
    }
}

// One row a block: a thread turns one pair of every fourth head, so a pair's
// angle is worked out four times, not sixteen.
__global__ void __launch_bounds__(L32_VIT_LANES * L32_VIT_HALF) l32_vit_qkv(__nv_bfloat16 *q, __nv_bfloat16 *kv,
        const float *qkv, const float *bias, const int32_t *height, const int32_t *width, uint32_t n, float base) {
    constexpr uint32_t axis = L32_VIT_HALF / 2;
    const uint32_t row = blockIdx.x, f = threadIdx.x % L32_VIT_HALF;
    const int32_t pos = f < axis ? height[row] : width[row];
    const uint32_t fi = f < axis ? f : f - axis;
    const float angle = (float)pos * powf(base, -(2.0f * (float)fi) / (float)L32_VIT_HALF);
    float sine, cosine;
    sincosf(angle, &sine, &cosine);

    const float *src = qkv + (uint64_t)row * 3 * L32_VIT_WIDTH;
    __nv_bfloat16 *planes[2] = {q + (uint64_t)row * L32_VIT_WIDTH, kv + (uint64_t)row * L32_VIT_WIDTH};
    __nv_bfloat16 *value = kv + ((uint64_t)n + row) * L32_VIT_WIDTH;
    for (uint32_t head = threadIdx.x / L32_VIT_HALF; head < INK2_FA_HEADS; head += L32_VIT_LANES) {
        const uint32_t lo = head * L32_VIT_HEAD + f, hi = lo + L32_VIT_HALF;
        for (uint32_t p = 0; p < 2; p++) {
            // The bias rounds before the rotation, as on its own.
            const float a = __fadd_rn(src[p * L32_VIT_WIDTH + lo], bias[p * L32_VIT_WIDTH + lo]);
            const float b = __fadd_rn(src[p * L32_VIT_WIDTH + hi], bias[p * L32_VIT_WIDTH + hi]);
            planes[p][lo] = __float2bfloat16_rn(a * cosine - b * sine);
            planes[p][hi] = __float2bfloat16_rn(b * cosine + a * sine);
        }
        value[lo] = __float2bfloat16_rn(__fadd_rn(src[2 * L32_VIT_WIDTH + lo], bias[2 * L32_VIT_WIDTH + lo]));
        value[hi] = __float2bfloat16_rn(__fadd_rn(src[2 * L32_VIT_WIDTH + hi], bias[2 * L32_VIT_WIDTH + hi]));
    }
}

// The MLP's GELU is the tanh form, the projector's the exact one.
template<bool exact>
__global__ void l32_vit_gelu(__nv_bfloat16 *out, const float *x, const float *bias, uint64_t count, uint32_t dim) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    float v = x[i] + bias[i % dim];
    if constexpr (exact) {
        v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    } else {
        v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
    out[i] = __float2bfloat16_rn(v);
}
