#pragma once
#include "glm_vq_flash.cuh"

namespace nemo {
// Each warp takes one half of 16 heads. The two halves meet on 32 scores.
// Each selected FP8 row expands to one swizzled BF16 K|V row in shared memory.
__device__ __forceinline__ uint32_t fa_decode(uint16_t code, float scale) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(code, __NV_E4M3);
    const float2 f = __half22float2((__half2)h);
    return glmvq_fa_pack(f.x * scale, f.y * scale);
}

__device__ __forceinline__ uint4 fa_expand(uint2 v, float scale) {
    return make_uint4(fa_decode(v.x, scale), fa_decode(v.x >> 16, scale),
                      fa_decode(v.y, scale), fa_decode(v.y >> 16, scale));
}

// RING: rows below `oldest` left the ring for `cold`, indexed by position.
template <bool RING>
__global__ void __launch_bounds__(128, 2)
flash(float *partial, const uint8_t *pool, const uint32_t *chosen, const bf *q, unsigned splits, const uint8_t *cold,
      unsigned hot, unsigned oldest) {
    __shared__ __align__(16) uint8_t kv[GLMVQ_FA_TILE];
    __shared__ float4 dots[4][4][32];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const unsigned g = lane / 4, pair = lane % 4, mat = lane / 8;
    const unsigned head = (warp / 2) * 16, side = warp & 1;
    const unsigned row = blockIdx.y, split = blockIdx.x;
    const unsigned span = TOPK / splits;
    const bf *base = q + row * DSA_Q + (head + g) * DSA_D + side * 128 + pair * 2;
    uint32_t qa[8][4];
    #pragma unroll
    for (unsigned j = 0; j < 8; j++) {
        const bf *p = base + j * 16;
        qa[j][0] = *(const uint32_t *)p;
        qa[j][1] = *(const uint32_t *)(p + 8 * DSA_D);
        qa[j][2] = *(const uint32_t *)(p + 8);
        qa[j][3] = *(const uint32_t *)(p + 8 * DSA_D + 8);
    }

    float out[16][4] = {}, m[2] = {-INFINITY, -INFINITY}, den[2] = {};
    const uint32_t *ids = chosen + row * TOPK + split * span;
    for (unsigned tile = 0; tile < span; tile += 32) {
        #pragma unroll 4
        for (unsigned j = warp; j < 32; j += 4) {
            const unsigned id = ids[tile + j];
            const uint8_t *src = pool + (size_t)id * KV_ROW;
            if constexpr (RING) { src = id < oldest ? cold + (size_t)id * KV_ROW : pool + (size_t)(id % hot) * KV_ROW; }
            const uint4 codes = ((const uint4 *)src)[lane];
            const float scale = ((const float *)(src + KV_CODES))[mat];
            *(uint4 *)(kv + glmvq_fa_swz(j, lane * 2)) = fa_expand(make_uint2(codes.x, codes.y), scale);
            *(uint4 *)(kv + glmvq_fa_swz(j, lane * 2 + 1)) = fa_expand(make_uint2(codes.z, codes.w), scale);
        }
        __syncthreads();
        float s[4][4] = {};
        #pragma unroll
        for (unsigned k = 0; k < 8; k++) {
            #pragma unroll
            for (unsigned j = 0; j < 4; j += 2) {
                uint32_t b[4];
                const unsigned key = (j + mat / 2) * 8 + lane % 8;
                glmvq_fa_ldsm4(b, kv + glmvq_fa_swz(key, side * 16 + k * 2 + mat % 2), false);
                glmvq_fa_mma(s[j], qa[k], b[0], b[1]);
                glmvq_fa_mma(s[j + 1], qa[k], b[2], b[3]);
            }
        }
        #pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            dots[warp][j][lane] = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            float4 other = dots[warp ^ 1][j][lane];
            #pragma unroll
            for (unsigned k = 0; k < 4; k++) { s[j][k] = (s[j][k] + ((float *)&other)[k]) * (1.44269504f / 16.f); }
        }
        #pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            float peak = m[h], sum = 0.f;
            #pragma unroll
            for (unsigned j = 0; j < 4; j++) { peak = fmaxf(peak, fmaxf(s[j][2*h], s[j][2*h+1])); }
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
            const float alpha = exp2f(m[h] - peak);
            m[h] = peak;
            #pragma unroll
            for (unsigned j = 0; j < 4; j++) {
                s[j][2*h] = exp2f(s[j][2*h] - peak);
                s[j][2*h+1] = exp2f(s[j][2*h+1] - peak);
                sum += s[j][2*h] + s[j][2*h+1];
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            den[h] = den[h] * alpha + sum;
            #pragma unroll
            for (unsigned j = 0; j < 16; j++) {
                out[j][2*h] *= alpha;
                out[j][2*h+1] *= alpha;
            }
        }
        #pragma unroll
        for (unsigned k = 0; k < 2; k++) {
            const uint32_t a[4] = {glmvq_fa_pack(s[2*k][0], s[2*k][1]), glmvq_fa_pack(s[2*k][2], s[2*k][3]),
                glmvq_fa_pack(s[2*k+1][0], s[2*k+1][1]), glmvq_fa_pack(s[2*k+1][2], s[2*k+1][3])};
            #pragma unroll
            for (unsigned j = 0; j < 16; j += 2) {
                uint32_t b[4];
                const unsigned key = k * 16 + (mat % 2) * 8 + lane % 8;
                glmvq_fa_ldsm4(b, kv + glmvq_fa_swz(key, 32 + side * 16 + j + mat / 2), true);
                glmvq_fa_mma(out[j], a, b[0], b[1]);
                glmvq_fa_mma(out[j+1], a, b[2], b[3]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned h = 0; h < 2; h++) {
        const unsigned i = ((row * DSA_HEADS + head + g + h * 8) * splits + split) * (DSA_D + 2);
        float *dst = partial + i;
        if (!pair && !side) { dst[DSA_D] = m[h]; dst[DSA_D+1] = den[h]; }
        #pragma unroll
        for (unsigned j = 0; j < 16; j++) {
            *(float2 *)(dst + side * 128 + j * 8 + pair * 2) = make_float2(out[j][2*h], out[j][2*h+1]);
        }
    }
}

__global__ void flash_merge(float *out, const float *partial, unsigned splits) {
    const float *src = partial + blockIdx.x * splits * (DSA_D + 2);
    float peak = -INFINITY, sum = 0.f, acc = 0.f;
    for (unsigned i = 0; i < splits; i++) { peak = fmaxf(peak, src[i * (DSA_D+2) + DSA_D]); }
    for (unsigned i = 0; i < splits; i++) {
        const float *p = src + i * (DSA_D + 2);
        const float alpha = exp2f(p[DSA_D] - peak);
        acc += p[threadIdx.x] * alpha;
        sum += p[DSA_D+1] * alpha;
    }
    out[blockIdx.x * DSA_D + threadIdx.x] = acc / sum;
}
} // namespace nemo
