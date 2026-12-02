#pragma once
#include <cublas_v2.h>
#include "glm_vq_q4p.cuh"

namespace xing_s8 {
static constexpr unsigned THREADS = 256;

__device__ __forceinline__ uint32_t signed_four(float a, float b, float c, float d) {
    auto byte = [](float v) { return (signed char)max(-127, min(127, __float2int_rn(v))); };
    const char4 packed = make_char4(byte(a), byte(b), byte(c), byte(d));
    return reinterpret_cast<const uint32_t &>(packed);
}

__device__ __forceinline__ float row_unit(float peak, float *warps) {
    const unsigned lane = threadIdx.x % 32;
    for (unsigned step = 16; step; step /= 2) { peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, step)); }
    if (!lane) { warps[threadIdx.x / 32] = peak; }
    __syncthreads();
    peak = warps[lane % (THREADS / 32)];
    for (unsigned step = THREADS / 64; step; step /= 2) { peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, step)); }
    return peak > 0 ? peak / 127.f : 1.f;
}

// Bound each output row using both affine Q4_K endpoints. One unit applies to all its K blocks.
__global__ void weights(uint32_t *dst, float *units, const uint8_t *src, unsigned k) {
    const unsigned row = blockIdx.x, tid = threadIdx.x, lane = tid % 32, blocks = k / 256;
    src += (size_t)row * blocks * DS4_Q4_K_BYTES;
    float peak = 0;
    for (unsigned g = tid; g < blocks * 8; g += THREADS) {
        const uint4 h = *(const uint4 *)(src + (size_t)(g / 8) * DS4_Q4_K_BYTES);
        float s, m;
        glmvq_q4_scales(h, g % 8, &s, &m);
        s *= __half2float(__ushort_as_half(h.x));
        m *= __half2float(__ushort_as_half(h.x >> 16));
        peak = fmaxf(peak, fmaxf(fabsf(m), fabsf(fmaf(15.f, s, -m))));
    }
    __shared__ float warps[THREADS / 32];
    const float unit = row_unit(peak, warps), mul = 1.f / unit;
    if (!tid) { units[row] = unit; }
    for (unsigned b = tid / 32; b < blocks; b += THREADS / 32) {
        const auto *p = src + b * DS4_Q4_K_BYTES;
        const uint4 h = *(const uint4 *)p;
        const uint32_t word = ((const uint32_t *)(p + 16))[lane];
        const unsigned g = 2 * (lane / 8);
        float sl, ml, sh, mh;
        glmvq_q4_scales(h, g, &sl, &ml);
        glmvq_q4_scales(h, g + 1, &sh, &mh);
        const float scale = __half2float(__ushort_as_half(h.x)), bias = __half2float(__ushort_as_half(h.x >> 16));
        sl *= scale * mul; sh *= scale * mul; ml *= bias * mul; mh *= bias * mul;
        float lo[4], hi[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned v = (word >> (8 * i)) & 255;
            lo[i] = fmaf(float(v & 15), sl, -ml);
            hi[i] = fmaf(float(v >> 4), sh, -mh);
        }
        uint32_t *out = dst + ((size_t)row * blocks + b) * 64 + (lane / 8) * 16 + lane % 8;
        out[0] = signed_four(lo[0], lo[1], lo[2], lo[3]);
        out[8] = signed_four(hi[0], hi[1], hi[2], hi[3]);
    }
}

// A fixed-width O row fits in per-thread registers until the shared maximum is ready.
template <unsigned KEEP = 0>
__global__ void inputs(uint32_t *dst, float *units, const float4 *src, unsigned quads) {
    const size_t base = (size_t)blockIdx.x * quads + threadIdx.x;
    const unsigned span = KEEP ? KEEP * THREADS : quads;
    float4 cached[KEEP ? KEEP : 1];
    float peak = 0;
    #pragma unroll
    for (unsigned offset = 0; offset < span; offset += THREADS) {
        if (!KEEP && offset + threadIdx.x >= quads) { break; }
        const float4 v = src[base + offset];
        if constexpr (KEEP) { cached[offset / THREADS] = v; }
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    __shared__ float warps[THREADS / 32];
    const float unit = row_unit(peak, warps), mul = 1.f / unit;
    if (!threadIdx.x) { units[blockIdx.x] = unit; }
    #pragma unroll
    for (unsigned offset = 0; offset < span; offset += THREADS) {
        if (!KEEP && offset + threadIdx.x >= quads) { break; }
        const float4 v = KEEP ? cached[offset / THREADS] : src[base + offset];
        dst[base + offset] = signed_four(v.x * mul, v.y * mul, v.z * mul, v.w * mul);
    }
}

static cublasStatus_t project(cublasHandle_t blas, void *storage, int32_t *out, const uint8_t *w,
                             const float *x, unsigned m, unsigned n, unsigned k,
                             float *&ws, float *&xs, cudaStream_t stream) {
    auto *packed = (uint8_t *)storage, *rows = packed + (size_t)m * k;
    ws = (float *)(rows + (size_t)n * k); xs = ws + m;
    weights<<<m, THREADS, 0, stream>>>((uint32_t *)packed, ws, w, k);
    constexpr unsigned columns = 128 * 128;
    if (k == columns) {
        inputs<columns / (4 * THREADS)><<<n, THREADS, 0, stream>>>((uint32_t *)rows, xs, (const float4 *)x, k / 4);
    } else {
        inputs<><<<n, THREADS, 0, stream>>>((uint32_t *)rows, xs, (const float4 *)x, k / 4);
    }
    if (cudaGetLastError() != cudaSuccess) { return CUBLAS_STATUS_EXECUTION_FAILED; }
    const int one = 1, zero = 0;
    return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, packed, CUDA_R_8I, k,
                        rows, CUDA_R_8I, k, &zero, out, CUDA_R_32I, m, CUBLAS_COMPUTE_32I,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
} // namespace xing_s8
