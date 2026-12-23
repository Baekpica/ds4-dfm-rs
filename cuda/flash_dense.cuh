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
 * The release keeps out_a in BF16, 2.2% from any E4M3 and 1.2% from S8 at a
 * scale per row, which it takes here. Its rows read one group of heads each.
 * The compressors and the index query, BF16 there and F16 in the GGUF, take
 * E4M3 all the same: what they make is rounded to E4M3 or E2M1 next.
 *
 *   one to eight tokens   `rows`: up to eight warps per output row, F32 activations
 *   more                  cuBLASLt on the FP8 tensor cores, E4M3 activations;
 *                         out_a in cuda/flash_out.cuh */
namespace flash_dense {

enum : uint32_t { THREADS = 256, ROWS = THREADS / 32, FEW = 8, STEP = 16 };

static constexpr float SCALE = 64.0f;            // code value = SCALE x weight: |weight| <= 7
static constexpr float E4M3_TOP = 448.0f, S8_TOP = 127.0f;
/* Rows of 4,096 values this long in codes stay under 2^11 once rounded, and the
 * product of two within 2^22, where flash_out::project can keep it in an F32. */
static constexpr float S8_NORM = 2000.0f;

// The largest power of two that keeps values up to `bound` in range.
static inline float fit(float bound) { return exp2f(floorf(log2f(E4M3_TOP / bound))); }

__device__ __forceinline__ uint32_t code2(float a, float b) {
    return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float2 wide2(uint32_t two) {
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)two, __NV_E4M3)));
}

// What the blocks of a matrix held: the squared distance to its codes, its squares, and the most of them in one span.
struct sums { float far, all, span; };
enum : uint32_t { Q8_BLOCK = 34, Q8_COLS = 32, SPAN = 1024, S8_COLS = 4096 };  // bytes and columns of a block; columns of a span, of an S8 row

__device__ __forceinline__ float2 q8_pair(const uint8_t *block, uint32_t i) {
    const float scale = __half2float(*(const __half *)block);
    const int8_t *q = (const int8_t *)block + 2 + i;
    return make_float2(scale * (float)q[0], scale * (float)q[1]);
}

// Two weights of a GGUF matrix from value `at`: Q8_0 blocks or F16.
__device__ __forceinline__ float2 pair_at(const uint8_t *blocks, uint64_t at) {
    return q8_pair(blocks + at / Q8_COLS * Q8_BLOCK, at % Q8_COLS);
}

__device__ __forceinline__ float2 pair_at(const __half *values, uint64_t at) {
    return __half22float2(*(const __half2 *)(values + at));
}

// A value per thread -> its sum over the block, or its maximum, for every thread.
template <bool MOST> __device__ __forceinline__ float over_block(float v) {
    static __shared__ float part[ROWS];
    #pragma unroll
    for (uint32_t s = 16; s; s >>= 1) {
        const float u = __shfl_xor_sync(~0u, v, s);
        v = MOST ? fmaxf(v, u) : v + u;
    }
    if (!(threadIdx.x & 31u)) { part[threadIdx.x >> 5] = v; }
    __syncthreads();
    v = part[0];
    #pragma unroll
    for (uint32_t w = 1; w < ROWS; w++) { v = MOST ? fmaxf(v, part[w]) : v + part[w]; }
    __syncthreads();
    return v;
}

__device__ __forceinline__ void note(sums *seen, float far, float all) {
    far = over_block<false>(far);
    if (threadIdx.x) { return; }
    atomicAdd(&seen->far, far);
    atomicAdd(&seen->all, all);
    atomicMax((int *)&seen->span, __float_as_int(all));
}

// Q8_0 blocks or F16 -> E4M3 codes, a span per launch block.
template <typename T> __global__ void recode(uint8_t *codes, const T *from, sums *seen) {
    constexpr uint32_t PAIRS = SPAN / THREADS / 2;
    float far = 0.0f, all = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < PAIRS; i++) {
        const uint64_t at = (uint64_t)blockIdx.x * SPAN + (threadIdx.x * PAIRS + i) * 2;
        const float2 v = pair_at(from, at);
        const uint32_t two = code2(v.x * SCALE, v.y * SCALE);
        const float2 e = wide2(two);
        const float x = e.x / SCALE - v.x, y = e.y / SCALE - v.y;
        *(uint16_t *)(codes + at) = (uint16_t)two;
        far = fmaf(x, x, fmaf(y, y, far));
        all = fmaf(v.x, v.x, fmaf(v.y, v.y, all));
    }
    note(seen, far, over_block<false>(all));
}

// Q8_0 blocks -> S8 codes, a row per launch block; scales[row] is the value of a code of 1.
static __global__ void recode_rows(int8_t *codes, float *scales, const uint8_t *blocks, sums *seen) {
    constexpr uint32_t PAIRS = S8_COLS / THREADS / 2;
    const uint64_t first = (uint64_t)blockIdx.x * S8_COLS + threadIdx.x * PAIRS * 2;
    const uint8_t *from = blocks + first / Q8_COLS * Q8_BLOCK;
    float2 v[PAIRS];
    float top = 0.0f, all = 0.0f, far = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < PAIRS; i++) {
        v[i] = q8_pair(from, first % Q8_COLS + 2 * i);
        top = fmaxf(top, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
        all = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, all));
    }
    all = over_block<false>(all);
    const float unit = fmaxf(fmaxf(over_block<true>(top) / S8_TOP, sqrtf(all) / S8_NORM), 1e-20f);
    #pragma unroll
    for (uint32_t i = 0; i < PAIRS; i++) {
        const int a = (int)rintf(v[i].x / unit), b = (int)rintf(v[i].y / unit);
        const float x = a * unit - v[i].x, y = b * unit - v[i].y;
        *(char2 *)(codes + first + 2 * i) = make_char2((signed char)a, (signed char)b);
        far = fmaf(x, x, fmaf(y, y, far));
    }
    if (!threadIdx.x) { scales[blockIdx.x] = unit; }
    note(seen, far, all);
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
    const float *scales;      // of its rows, in S8, or null: E4M3
};
enum code { E4M3, S8 };

// What a decode step still does with its output row: next to it lie the state and the mixes that place it.
struct place {
    float *state;             // 4 x rows out, or null
    const float *was, *mixes; // 4 x rows in; pre[4], post[4], comb[4][4]
    const float *add;         // the routed experts' sum, or null
};

// Warps to a row: the pages of a launch's weights are cold, and short pieces keep every SM busy to the end.
static __host__ __device__ __forceinline__ uint32_t parts(uint32_t cols) {
    const uint32_t steps = cols / (32 * STEP);
    return steps <= 2 ? 1 : steps < ROWS ? steps : (uint32_t)ROWS;
}

/* y = W x for a few tokens, one or two matrices under one activation. A warp
 * reads its part of a row in 512-byte steps and sums in F32; the weights
 * stream once whatever the number of tokens. Of `groups`, each takes its share
 * of the rows and cols activations of its own. */
template <uint32_t TOKENS, code FORM>
__global__ void __launch_bounds__(THREADS) rows(product a, product b, const float *x, uint32_t cols, uint32_t groups, place to) {
    static __shared__ float part[TOKENS][ROWS];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t split = parts(cols), span = cols / split, first = warp % split * span;
    const uint32_t r = (blockIdx.x * ROWS + warp) / split;
    if (r >= a.rows + b.rows) { return; }
    const product &m = r < a.rows ? a : b;
    const uint32_t at = r < a.rows ? r : r - a.rows;
    const uint8_t *w = m.w + (uint64_t)at * cols;
    x += (uint64_t)(at / (m.rows / groups)) * cols;
    // What the sums meet is as cold as the weights. Asked for afterwards, it costs a tenth of a launch.
    const bool ends = !first && lane < 4;
    float scale = 1.0f / SCALE, add[TOKENS] = {};
    float4 was[TOKENS] = {};
    if (ends && FORM == S8) { scale = m.scales[at]; }
    if (ends && to.state) {
        #pragma unroll
        for (uint32_t t = 0; t < TOKENS; t++) {
            const float *from = to.was + (uint64_t)t * 4 * m.rows + at;
            was[t] = make_float4(from[0], from[m.rows], from[2 * m.rows], from[3 * m.rows]);
            if (to.add) { add[t] = to.add[(uint64_t)t * m.rows + at]; }
        }
    }
    float sum[TOKENS] = {};
    for (uint32_t c = first + lane * STEP; c < first + span; c += 32 * STEP) {
        const uint4 code = *(const uint4 *)(w + c);
        float v[STEP];
        #pragma unroll
        for (uint32_t i = 0; i < STEP; i += 4) {
            const uint32_t four = ((const uint32_t *)&code)[i / 4];
            if (FORM == S8) {
                #pragma unroll
                for (uint32_t k = 0; k < 4; k++) { v[i + k] = (float)(int8_t)(four >> 8 * k); }
                continue;
            }
            const float2 lo = wide2(four);
            const float2 hi = wide2(four >> 16);
            v[i] = lo.x; v[i + 1] = lo.y; v[i + 2] = hi.x; v[i + 3] = hi.y;
        }
        #pragma unroll
        for (uint32_t t = 0; t < TOKENS; t++) {
            #pragma unroll
            for (uint32_t i = 0; i < STEP; i += 4) {
                const float4 u = *(const float4 *)(x + (uint64_t)t * groups * cols + c + i);
                sum[t] = fmaf(v[i], u.x, sum[t]);
                sum[t] = fmaf(v[i + 1], u.y, sum[t]);
                sum[t] = fmaf(v[i + 2], u.z, sum[t]);
                sum[t] = fmaf(v[i + 3], u.w, sum[t]);
            }
        }
    }
    #pragma unroll
    for (uint32_t t = 0; t < TOKENS; t++) {
        #pragma unroll
        for (uint32_t s = 16; s; s >>= 1) { sum[t] += __shfl_xor_sync(~0u, sum[t], s); }
        if (!lane) { part[t][warp] = sum[t]; }
    }
    if (split > 1) { __syncthreads(); }
    else { __syncwarp(); }
    if (!ends) { return; }
    #pragma unroll
    for (uint32_t t = 0; t < TOKENS; t++) {
        float v = 0.0f;
        for (uint32_t p = 0; p < split; p++) { v += part[t][warp + p]; }
        v *= scale;
        if (!lane) { m.y[(uint64_t)t * m.rows + at] = v; }
        if (!to.state) { continue; }
        // A lane for each of the state's four rows.
        const float *mixes = to.mixes + t * 24;
        v = (v + add[t]) * mixes[4 + lane];
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) { v = fmaf(mixes[8 + j * 4 + lane], ((const float *)&was[t])[j], v); }
        to.state[((uint64_t)t * 4 + lane) * m.rows + at] = v;
    }
}

// `rows` for a token count known at run time.
template <code FORM = E4M3, uint32_t N = 1>
static void few(uint32_t tokens, product a, product b, const float *x, uint32_t cols, uint32_t groups, place to, cudaStream_t st) {
    if (tokens == N) {
        rows<N, FORM><<<((a.rows + b.rows) * parts(cols) + ROWS - 1) / ROWS, THREADS, 0, st>>>(a, b, x, cols, groups, to);
        return;
    }
    if constexpr (N < FEW) { few<FORM, N + 1>(tokens, a, b, x, cols, groups, to, st); }
}

// tokens x cols codes times (rows x cols codes)^T -> tokens x rows, in BF16, F32, or E4M3 codes of y_scale times the value.
struct lt {
    cublasLtHandle_t handle = nullptr;
    struct plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t w, x, c, y; cublasLtMatmulAlgo_t algo; bool ok; };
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
            // The addend, which beta 0 drops: BF16 is the one E4M3 out goes with.
            cublasLtMatrixLayoutCreate(&p.c, out == CUDA_R_8F_E4M3 ? CUDA_R_16BF : out, rows, tokens, rows) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&p.y, out, rows, tokens, rows) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&prefer) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(prefer, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof workspace) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoGetHeuristic(handle, p.op, p.w, p.x, p.c, p.y, prefer, 1, &best, &found) == CUBLAS_STATUS_SUCCESS && found;
        p.algo = best.algo;
        if (prefer) { cublasLtMatmulPreferenceDestroy(prefer); }
        return plans.emplace(key, p).first->second;
    }

    bool mul(void *y, cudaDataType_t out, const uint8_t *w, const uint8_t *x, float x_scale, uint32_t tokens, uint32_t cols, uint32_t rows, cudaStream_t st,
            float y_scale = 1.0f) {
        const plan &p = find(tokens, cols, rows, out);
        const float alpha = y_scale / (SCALE * x_scale), none = 0.0f;
        return p.ok && cublasLtMatmul(handle, p.op, &alpha, w, p.w, x, p.x, &none, nullptr, p.c, y, p.y, &p.algo, nullptr, 0, st) == CUBLAS_STATUS_SUCCESS;
    }
};

}  // namespace flash_dense

#endif
