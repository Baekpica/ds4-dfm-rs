#ifndef DS4_FLASH_DENSE_CUH
#define DS4_FLASH_DENSE_CUH

#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include <map>
#include <tuple>

/* DeepSeek V4 Flash's dense matrices in the release's own format, E4M3.
 *
 * The checkpoint keeps q_a, q_b, kv, out_b and the shared expert in E4M3 at a
 * power of two per 32 columns; the GGUF carries them as Q8_0. Rounding Q8_0
 * values to E4M3 gives the release's code back wherever E4M3 is the coarser
 * grid, nine values in ten; only the smallest stay off. That leaves 0.25% of
 * the release's norm where Q8_0 is 0.55% away. E4M3 spans fifteen binades at
 * full precision, so one scale serves every matrix.
 *
 *   one to eight tokens   `rows`: a warp per output row, F32 activations
 *   more                  cuBLASLt on the FP8 tensor cores, E4M3 activations */
namespace flash_dense {

enum : uint32_t { THREADS = 256, ROWS = THREADS / 32, FEW = 8, STEP = 16 };

static constexpr float SCALE = 64.0f;            // code value = SCALE x weight: |weight| <= 7
static constexpr float E4M3_TOP = 448.0f;

// The largest power of two that keeps values up to `bound` in range.
static inline float fit(float bound) { return exp2f(floorf(log2f(E4M3_TOP / bound))); }

__device__ __forceinline__ uint32_t code2(float a, float b) {
    return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float2 wide2(uint32_t two) {
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)two, __NV_E4M3)));
}

// 34-byte Q8_0 blocks -> codes. miss[0] sums the squared distance, miss[1] the squares, both in F32 per launch block.
static __global__ void recode(uint8_t *codes, const uint8_t *blocks, uint64_t count, float *miss) {
    const uint64_t b = (uint64_t)blockIdx.x * ROWS + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    float far = 0.0f, all = 0.0f;
    if (b < count) {
        const uint8_t *from = blocks + b * 34;
        const float scale = __half2float(*(const __half *)from);
        const float v = scale * (float)((const int8_t *)from)[2 + lane];
        __nv_fp8_e4m3 e(v * SCALE);
        codes[b * 32 + lane] = e.__x;
        const float d = (float)e / SCALE - v;
        far = d * d;
        all = v * v;
    }
    for (uint32_t s = 16; s; s >>= 1) {
        far += __shfl_xor_sync(~0u, far, s);
        all += __shfl_xor_sync(~0u, all, s);
    }
    __shared__ float part[ROWS][2];
    if (lane == 0) { part[threadIdx.x >> 5][0] = far; part[threadIdx.x >> 5][1] = all; }
    __syncthreads();
    if (threadIdx.x) { return; }
    for (uint32_t w = 1; w < ROWS; w++) { part[0][0] += part[w][0]; part[0][1] += part[w][1]; }
    atomicAdd(miss, part[0][0]);
    atomicAdd(miss + 1, part[0][1]);
}

// Activations at one power of two, F32 or BF16 in.
template <typename T>
__global__ void encode(uint8_t *codes, const T *x, uint64_t quads, float scale) {
    const uint64_t i = (uint64_t)blockIdx.x * THREADS + threadIdx.x;
    if (i >= quads) { return; }
    float v[4];
    if constexpr (sizeof(T) == 4) {
        const float4 r = ((const float4 *)x)[i];
        v[0] = r.x; v[1] = r.y; v[2] = r.z; v[3] = r.w;
    } else {
        const uint2 r = ((const uint2 *)x)[i];
        v[0] = __uint_as_float(r.x << 16); v[1] = __uint_as_float(r.x & 0xffff0000u);
        v[2] = __uint_as_float(r.y << 16); v[3] = __uint_as_float(r.y & 0xffff0000u);
    }
    ((uint32_t *)codes)[i] = code2(v[0] * scale, v[1] * scale) | code2(v[2] * scale, v[3] * scale) << 16;
}

// A shared expert's gate and up as the E4M3 input of its down matrix.
static __global__ void swiglu(uint8_t *codes, const __nv_bfloat16 *gate, const __nv_bfloat16 *up, uint64_t quads,
        float clamp, float scale) {
    const uint64_t i = (uint64_t)blockIdx.x * THREADS + threadIdx.x;
    if (i >= quads) { return; }
    const __nv_bfloat162 *g2 = (const __nv_bfloat162 *)gate + 2 * i, *u2 = (const __nv_bfloat162 *)up + 2 * i;
    float v[4];
    #pragma unroll
    for (uint32_t k = 0; k < 4; k += 2) {
        const float2 g = __bfloat1622float2(g2[k / 2]), u = __bfloat1622float2(u2[k / 2]);
        const float a = fminf(g.x, clamp), b = fminf(g.y, clamp);
        v[k] = a / (1.0f + expf(-a)) * fminf(fmaxf(u.x, -clamp), clamp);
        v[k + 1] = b / (1.0f + expf(-b)) * fminf(fmaxf(u.y, -clamp), clamp);
    }
    ((uint32_t *)codes)[i] = code2(v[0] * scale, v[1] * scale) | code2(v[2] * scale, v[3] * scale) << 16;
}

// One matrix of a `rows` launch: tokens x cols in, tokens x rows out.
struct product {
    const uint8_t *w;
    float *y;
    uint32_t rows;
};

// What a decode step still does with its output row: next to it lie the state and the mixes that place it.
struct place {
    float *state;             // 4 x rows out, or null
    const float *was, *mixes; // 4 x rows in; pre[4], post[4], comb[4][4]
    const float *add;         // the routed experts' sum, or null
};

/* y = W x for a few tokens, one or two matrices under one activation. A warp
 * reads a row in 512-byte steps and sums in F32; the weights stream once
 * whatever the number of tokens. */
template <uint32_t TOKENS>
__global__ void __launch_bounds__(THREADS) rows(product a, product b, const float *x, uint32_t cols, place to) {
    const uint32_t r = blockIdx.x * ROWS + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (r >= a.rows + b.rows) { return; }
    const product &m = r < a.rows ? a : b;
    const uint32_t at = r < a.rows ? r : r - a.rows;
    const uint8_t *w = m.w + (uint64_t)at * cols;
    float sum[TOKENS] = {};
    for (uint32_t c = lane * STEP; c < cols; c += 32 * STEP) {
        const uint4 code = *(const uint4 *)(w + c);
        float v[STEP];
        #pragma unroll
        for (uint32_t i = 0; i < STEP; i += 4) {
            const uint32_t four = ((const uint32_t *)&code)[i / 4];
            const float2 lo = wide2(four);
            const float2 hi = wide2(four >> 16);
            v[i] = lo.x; v[i + 1] = lo.y; v[i + 2] = hi.x; v[i + 3] = hi.y;
        }
        #pragma unroll
        for (uint32_t t = 0; t < TOKENS; t++) {
            #pragma unroll
            for (uint32_t i = 0; i < STEP; i += 4) {
                const float4 u = *(const float4 *)(x + (uint64_t)t * cols + c + i);
                sum[t] = fmaf(v[i], u.x, sum[t]);
                sum[t] = fmaf(v[i + 1], u.y, sum[t]);
                sum[t] = fmaf(v[i + 2], u.z, sum[t]);
                sum[t] = fmaf(v[i + 3], u.w, sum[t]);
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TOKENS; t++) {
        float v = sum[t] * (1.0f / SCALE);
        #pragma unroll
        for (uint32_t s = 16; s; s >>= 1) { v += __shfl_xor_sync(~0u, v, s); }
        if (lane) { continue; }
        m.y[(uint64_t)t * m.rows + at] = v;
        if (!to.state) { continue; }
        const uint64_t hc = (uint64_t)t * 4 * m.rows;
        const float *mixes = to.mixes + t * 24;
        if (to.add) { v += to.add[(uint64_t)t * m.rows + at]; }
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            float s = v * mixes[4 + k];
            #pragma unroll
            for (uint32_t j = 0; j < 4; j++) { s = fmaf(mixes[8 + j * 4 + k], to.was[hc + j * m.rows + at], s); }
            to.state[hc + k * m.rows + at] = s;
        }
    }
}

// `rows` for a token count known at run time.
template <uint32_t N = 1>
static void few(uint32_t tokens, product a, product b, const float *x, uint32_t cols, place to, cudaStream_t st) {
    if (tokens == N) {
        rows<N><<<(a.rows + b.rows + ROWS - 1) / ROWS, THREADS, 0, st>>>(a, b, x, cols, to);
        return;
    }
    if constexpr (N < FEW) { few<N + 1>(tokens, a, b, x, cols, to, st); }
}

// tokens x cols codes times (rows x cols codes)^T -> tokens x rows, BF16 or F32.
struct lt {
    cublasLtHandle_t handle = nullptr;
    struct plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t w, x, y; cublasLtMatmulAlgo_t algo; bool ok; };
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, int>, plan> plans;

    const plan &find(uint32_t tokens, uint32_t cols, uint32_t rows, cudaDataType_t out) {
        const auto key = std::make_tuple(tokens, cols, rows, (int)out);
        const auto at = plans.find(key);
        if (at != plans.end()) { return at->second; }
        plan p{};
        const cublasOperation_t turned = CUBLAS_OP_T;
        const size_t workspace = 0;
        cublasLtMatmulPreference_t prefer = nullptr;
        cublasLtMatmulHeuristicResult_t best{};
        int found = 0;
        p.ok = (handle || cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS) &&
            cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &turned, sizeof turned) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&p.w, CUDA_R_8F_E4M3, cols, rows, cols) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&p.x, CUDA_R_8F_E4M3, cols, tokens, cols) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&p.y, out, rows, tokens, rows) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&prefer) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(prefer, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof workspace) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoGetHeuristic(handle, p.op, p.w, p.x, p.y, p.y, prefer, 1, &best, &found) == CUBLAS_STATUS_SUCCESS && found;
        p.algo = best.algo;
        if (prefer) { cublasLtMatmulPreferenceDestroy(prefer); }
        return plans.emplace(key, p).first->second;
    }

    bool mul(void *y, cudaDataType_t out, const uint8_t *w, const uint8_t *x, float x_scale, uint32_t tokens, uint32_t cols, uint32_t rows, cudaStream_t st) {
        const plan &p = find(tokens, cols, rows, out);
        const float alpha = 1.0f / (SCALE * x_scale), none = 0.0f;
        return p.ok && cublasLtMatmul(handle, p.op, &alpha, w, p.w, x, p.x, &none, y, p.y, y, p.y, &p.algo, nullptr, 0, st) == CUBLAS_STATUS_SUCCESS;
    }
};

}  // namespace flash_dense

#endif
