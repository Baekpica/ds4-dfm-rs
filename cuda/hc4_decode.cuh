#ifndef DS4_HC4_DECODE_CUH
#define DS4_HC4_DECODE_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "hc4_split.cuh"

/* DeepSeek V4's hyper-connections ahead of a block, for one decoded token:
 *
 *   mix    = fn . x / rms(x)               24 values from four rows of DIM
 *   split  = pre[4], post[4], comb[4][4]   sigmoid, sigmoid, Sinkhorn of mix
 *   mixed  = sum_h pre[h] x[h]
 *   normed = norm . mixed / rms(mixed)
 *
 * fn is 786 KB on Flash and the state 64, so round trips make the time, not
 * bytes. Forty-eight blocks sum half a mix row each and post the value. The
 * last block, the whole state in its registers by then, waits for the posts
 * and finishes alone. Nothing else waits, so the launch needs no cooperation
 * between blocks; meeting three times in a cooperative grid took twice as
 * long. Nor is the arithmetic order that of the separate kernels. */
namespace hc4_decode {

enum : uint32_t {
    THREADS = 256,
    WARPS = THREADS / 32,
    HC = 4,
    MIXES = 24,
    POSTS = 2 * MIXES,
    BLOCKS = POSTS + 1,
    EMPTY = 0xffffffffu,              // a post not made yet
};

// block_q8_1 of cuda/mmq: scale and sum of 32 codes, then the codes.
struct q8_1 { __half2 ds; int8_t qs[32]; };

struct input {
    const float *x;                   // 4 x DIM
    const __half *fn;                 // 24 x 4 DIM
    const float *scale, *base, *norm;
    uint32_t sinkhorn;
    float hc_eps, eps;
};

struct output {
    float *mixed, *normed, *split, *mix;
    int8_t *q8_0;                     // normed as codes with a scale per 32, or null
    float *q8_0_scale;
    q8_1 *blocks;                     // the same with a sum, or null
};

struct room { float part[WARPS], posts[POSTS], mix[MIXES], split[MIXES]; };

// A value per thread -> its sum over the block, for every thread.
__device__ __forceinline__ float sum_block(float v, float *part) {
    #pragma unroll
    for (uint32_t s = 16; s; s >>= 1) { v += __shfl_xor_sync(~0u, v, s); }
    if (!(threadIdx.x & 31u)) { part[threadIdx.x >> 5] = v; }
    __syncthreads();
    v = part[0];
    #pragma unroll
    for (uint32_t w = 1; w < WARPS; w++) { v += part[w]; }
    __syncthreads();
    return v;
}

// What turns a lane's gate and its element of comb: loaded with the state, for it is as cold.
struct turn { float gate[2], comb[2]; };

__device__ __forceinline__ turn ask(const input &in) {
    const uint32_t lane = threadIdx.x;
    turn t = {};
    if (lane < 2 * HC) { t.gate[0] = in.scale[lane / HC]; t.gate[1] = in.base[lane]; }
    if (lane < HC * HC) { t.comb[0] = in.scale[2]; t.comb[1] = in.base[2 * HC + lane]; }
    return t;
}

// hc4_split_one over sixteen lanes, one per element of comb.
__device__ static void split_warp(float *out, const float *mix, const turn &t, uint32_t sinkhorn, float eps) {
    const uint32_t lane = threadIdx.x & 31u;
    const auto over = [](float v, uint32_t near) {
        v += __shfl_xor_sync(0xffffu, v, near, 16);
        return v + __shfl_xor_sync(0xffffu, v, 2 * near, 16);
    };
    if (lane < 2 * HC) {
        const float z = mix[lane] * t.gate[0] + t.gate[1];
        out[lane] = lane < HC ? 1.0f / (1.0f + expf(-z)) + eps : 2.0f / (1.0f + expf(-z));
    }
    const float v = mix[2 * HC + lane] * t.comb[0] + t.comb[1];
    float top = fmaxf(v, __shfl_xor_sync(0xffffu, v, 1, 16));
    top = fmaxf(top, __shfl_xor_sync(0xffffu, top, 2, 16));
    float c = expf(v - top);
    c = c / over(c, 1) + eps;
    c /= over(c, 4) + eps;
    for (uint32_t i = 1; i < sinkhorn; i++) {
        c /= over(c, 1) + eps;
        c /= over(c, 4) + eps;
    }
    out[2 * HC + lane] = c;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) { return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w))); }

// normed's codes for the Q8_0 products to come, as the quantize kernels make them; eight lanes hold a group of 32.
__device__ __forceinline__ void encode(const output &to, uint32_t at, const float (&v)[4]) {
    const uint32_t group = at / 32, lane = threadIdx.x & 7u;
    float top = 0.0f, sum = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 4; k++) { top = fmaxf(top, fabsf(v[k])); sum += v[k]; }
    #pragma unroll
    for (uint32_t s = 4; s; s >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(~0u, top, s));
        sum += __shfl_xor_sync(~0u, sum, s);
    }
    const float unit = top / 127.0f, inverse = unit != 0.0f ? 1.0f / unit : 0.0f;
    if (to.q8_0) {
        int8_t q[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) { q[k] = (int8_t)max(-128, min(127, (int)lrintf(v[k] * inverse))); }
        *(char4 *)(to.q8_0 + at) = make_char4(q[0], q[1], q[2], q[3]);
        if (!lane) { to.q8_0_scale[group] = unit; }
    }
    if (to.blocks) {
        int8_t q[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) { q[k] = top == 0.0f ? (int8_t)0 : (int8_t)roundf(v[k] / unit); }
        *(char4 *)(to.blocks[group].qs + 4 * lane) = make_char4(q[0], q[1], q[2], q[3]);
        if (!lane) { to.blocks[group].ds = __floats2half2_rn(unit, sum); }
    }
}

template <uint32_t DIM>
__global__ void __launch_bounds__(THREADS) step(input in, output to, uint32_t *posts) {
    __shared__ room s;
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x < POSTS) {
        constexpr uint32_t STEPS = HC * DIM / 2 / THREADS / 8;
        const uint32_t from = blockIdx.x % 2 * (HC * DIM / 2);
        const __half *fn = in.fn + (uint64_t)(blockIdx.x / 2) * HC * DIM;
        uint4 w[STEPS];
        float4 x[STEPS][2];
        #pragma unroll
        for (uint32_t i = 0; i < STEPS; i++) {
            const uint32_t at = from + (tid + i * THREADS) * 8;
            w[i] = *(const uint4 *)(fn + at);
            x[i][0] = *(const float4 *)(in.x + at);
            x[i][1] = *(const float4 *)(in.x + at + 4);
        }
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < STEPS; i++) {
            const __half2 *h = (const __half2 *)&w[i];
            #pragma unroll
            for (uint32_t k = 0; k < 2; k++) {
                const float2 a = __half22float2(h[2 * k]), b = __half22float2(h[2 * k + 1]);
                sum += dot4(make_float4(a.x, a.y, b.x, b.y), x[i][k]);
            }
        }
        sum = sum_block(sum, s.part);
        // One NaN stands for "not made yet"; the others pass.
        if (!tid) { *(volatile uint32_t *)(posts + blockIdx.x) = min(__float_as_uint(sum), (uint32_t)EMPTY - 1); }
        return;
    }

    // Four neighbouring channels of every row to a thread and step.
    constexpr uint32_t STEPS = DIM / THREADS / 4;
    const turn turns = ask(in);
    float4 x[STEPS][HC], norm[STEPS];
    #pragma unroll
    for (uint32_t i = 0; i < STEPS; i++) {
        #pragma unroll
        for (uint32_t h = 0; h < HC; h++) { x[i][h] = ((const float4 *)(in.x + h * DIM))[tid + i * THREADS]; }
        norm[i] = ((const float4 *)in.norm)[tid + i * THREADS];
    }
    float square = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < STEPS; i++) {
        #pragma unroll
        for (uint32_t h = 0; h < HC; h++) { square += dot4(x[i][h], x[i][h]); }
    }
    square = sum_block(square, s.part);
    if (tid < POSTS) {
        uint32_t post;
        do { post = *(volatile uint32_t *)(posts + tid); } while (post == EMPTY);
        s.posts[tid] = __uint_as_float(post);
        posts[tid] = EMPTY;
    }
    __syncthreads();
    if (tid < MIXES) { to.mix[tid] = s.mix[tid] = (s.posts[2 * tid] + s.posts[2 * tid + 1]) * rsqrtf(square / (HC * DIM) + in.eps); }
    __syncthreads();
    if (tid < HC * HC) { split_warp(s.split, s.mix, turns, in.sinkhorn, in.hc_eps); }
    __syncthreads();
    if (tid < MIXES) { to.split[tid] = s.split[tid]; }

    float v[STEPS][4];
    square = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < STEPS; i++) {
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            v[i][k] = 0.0f;
            #pragma unroll
            for (uint32_t h = 0; h < HC; h++) { v[i][k] = fmaf(s.split[h], ((const float *)&x[i][h])[k], v[i][k]); }
            square = fmaf(v[i][k], v[i][k], square);
        }
    }
    const float unit = rsqrtf(sum_block(square, s.part) / DIM + in.eps);
    #pragma unroll
    for (uint32_t i = 0; i < STEPS; i++) {
        const uint32_t at = (tid + i * THREADS) * 4;
        *(float4 *)(to.mixed + at) = make_float4(v[i][0], v[i][1], v[i][2], v[i][3]);
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) { v[i][k] *= unit * ((const float *)&norm[i])[k]; }
        *(float4 *)(to.normed + at) = make_float4(v[i][0], v[i][1], v[i][2], v[i][3]);
        if (to.q8_0 || to.blocks) { encode(to, at, v[i]); }
    }
}

// `posts` for POSTS words, EMPTY before the first launch; the kernel leaves them that way.
static cudaError_t clear(uint32_t *posts) { return cudaMemset(posts, 0xff, POSTS * sizeof(*posts)); }

static bool fits(uint32_t dim) { return dim == 4096 || dim == 7168; }  // V4 Flash and Pro

static cudaError_t run(uint32_t dim, const input &in, const output &to, uint32_t *posts, cudaStream_t st) {
    if (dim == 4096) { step<4096><<<BLOCKS, THREADS, 0, st>>>(in, to, posts); }
    else { step<7168><<<BLOCKS, THREADS, 0, st>>>(in, to, posts); }
    return cudaGetLastError();
}

}  // namespace hc4_decode

#endif
