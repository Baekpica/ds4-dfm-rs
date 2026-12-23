#ifndef DS4_FLASH_HC_CUH
#define DS4_FLASH_HC_CUH

#include "flash_tiles.cuh"
#include "hc4_split.cuh"

/* DeepSeek V4 Flash's hyper-connections over a long run, one visit per step.
 *
 * Four residual rows S[k] of 4,096 channels run beside the blocks (attention,
 * experts). Between two blocks a token needs
 *
 *   S'[k] = post[k] f + sum_j comb[j][k] S[j]      f: the output of the last block
 *   m     = fn . norm(S')                          24 mixes over all 16,384 values
 *   pre, post, comb = sigmoid, sigmoid, Sinkhorn of m
 *   x     = norm(sum_h pre[h] S'[h]) * w           the input of the next block
 *
 * As separate kernels over an F32 state that is 1.4 GB of traffic for 4,096
 * tokens, twice a layer. Here the state is BF16, rewritten in place:
 *
 *   pass 1  S -> S', summing fn . S' on the tensor cores and the products
 *           G[j][k] = S'[j] . S'[k]; both norms follow from G
 *   pass 2  S' again, from L2, -> x in the formats its readers take; the
 *           expert tiles' S8 waits in shared memory for the row's peak
 *
 * A block takes eight tokens, the n of an m16n8k8 product: 48 blocks keep
 * 13 MB of state live, so pass 2 hits L2 (sixteen tokens overflow it). */
namespace flash_hc {

enum : uint32_t {
    HC = 4,
    DIM = 4096,
    TOKENS = 8,
    WARPS = 12,                       // sixteen spill
    THREADS = WARPS * 32,
    MIXES = 24,                       // pre[4], post[4], comb[4][4]
    PAIRS = HC * (HC + 1) / 2,
    SUMS = MIXES + PAIRS,
    RUN = 8,                          // channels per lane and step
    SPAN = 4 * RUN,                   // per warp and step
    BLOCK = 128,                      // channels a warp of pass 2 takes at a time
    USED = 6,                         // experts per token
};

// The state as F16 for the tensor cores: up to a million, exact from a thousandth on.
static constexpr float FIT = 1.0f / 16.0f;

struct shared {
    uint4 x[TOKENS][DIM / RUN];       // F16, for the expert tiles
    float peak[WARPS][TOKENS];        // of x
    float part[WARPS][TOKENS * SUMS];
    float gain[TOKENS][HC];           // pre[h] / rms(sum_h pre[h] S'[h])
};
static_assert(sizeof(shared) <= 101376, "one block per SM");

// The block that ran; `routed` adds a token's experts, still apart.
struct block_out {
    const __nv_bfloat16 *f;
    const __nv_bfloat16 *routed;      // by place, or null
    const uint32_t *place;            // rows x 6
    const float *weights;             // rows x 6
};

// The block to come: its mixing weights and where its input goes.
struct block_in {
    const __half *fn;                 // 24 x 16,384
    const float *scale, *base, *norm;
    uint32_t sinkhorn;
    float hc_eps, eps;
    __half *half;                     // rows x 4096, or null
    uint8_t *codes;                   // rows x 4096 E4M3 for cuBLASLt
    uint8_t *tiles;                   // rows x 4096 S8 in the expert tiles' channel order, or null
    float *tiles_scale;               // by row: value of a code of 1
    float scale8;                     // code value over x
};

enum stage { OPEN, STEP, CLOSE };     // F32 state in; between blocks; F32 state out

__device__ __forceinline__ void mma16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float2 wide(uint32_t bf16x2) {
    return make_float2(__uint_as_float(bf16x2 << 16), __uint_as_float(bf16x2 & 0xffff0000u));
}

__device__ __forceinline__ uint32_t half_pair(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *(const uint32_t *)&v;
}

__device__ __forceinline__ uint32_t code4(const float *v, float scale) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * scale, v[1] * scale), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * scale, v[3] * scale), __NV_SATFINITE, __NV_E4M3);
    return lo | hi << 16;
}

__device__ __forceinline__ uint32_t narrow(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *(const uint32_t *)&v;
}

template <stage AT>
__global__ void __launch_bounds__(THREADS, 1) step(
        __nv_bfloat16 *state, const float *open, float *close, block_out out, block_in in, float *split, uint32_t rows) {
    extern __shared__ __align__(16) uint8_t memory[];
    shared &s = *reinterpret_cast<shared *>(memory);

    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t n = lane >> 2, q = lane & 3u;       // token of the block, quarter of a span
    const uint64_t row = (uint64_t)blockIdx.x * TOKENS + n;
    const bool live = row < rows;
    __nv_bfloat16 *const mine = state + row * HC * DIM;

    // The last block's mixes: post[k], comb[j][k].
    float post[HC] = {}, comb[HC][HC] = {}, weight[USED] = {};
    const __nv_bfloat16 *expert[USED] = {};
    if constexpr (AT != OPEN) {
        if (live) {
            const float *m = split + row * MIXES;
            #pragma unroll
            for (uint32_t k = 0; k < HC; k++) {
                post[k] = m[HC + k];
                #pragma unroll
                for (uint32_t j = 0; j < HC; j++) { comb[j][k] = m[2 * HC + j * HC + k]; }
            }
            #pragma unroll
            for (uint32_t e = 0; e < USED && out.routed; e++) {
                weight[e] = out.weights[row * USED + e];
                expert[e] = out.routed + (uint64_t)out.place[row * USED + e] * DIM;
            }
        }
    }

    float mix[2][4] = {}, gram[PAIRS] = {};
    for (uint32_t c0 = warp * SPAN; c0 < DIM; c0 += WARPS * SPAN) {
        const uint32_t c = c0 + q * RUN;
        float now[HC][RUN] = {};
        uint4 fn[HC][3];
        if constexpr (AT != CLOSE) {
            #pragma unroll
            for (uint32_t k = 0; k < HC; k++) {
                #pragma unroll
                for (uint32_t r = 0; r < 3; r++) { fn[k][r] = *(const uint4 *)(in.fn + ((uint64_t)(n + 8 * r) * HC + k) * DIM + c); }
            }
        }
        if (live) {
            if constexpr (AT == OPEN) {
                #pragma unroll
                for (uint32_t k = 0; k < HC; k++) {
                    #pragma unroll
                    for (uint32_t i = 0; i < RUN; i += 4) {
                        const float4 v = *(const float4 *)(open + row * HC * DIM + k * DIM + c + i);
                        now[k][i] = v.x; now[k][i + 1] = v.y; now[k][i + 2] = v.z; now[k][i + 3] = v.w;
                    }
                }
            } else {
                uint4 old[HC], add[USED];
                float f[RUN];
                #pragma unroll
                for (uint32_t j = 0; j < HC; j++) { old[j] = *(const uint4 *)(mine + j * DIM + c); }
                const uint4 last = *(const uint4 *)(out.f + row * DIM + c);
                #pragma unroll
                for (uint32_t i = 0; i < RUN; i += 2) {
                    const float2 v = wide(((const uint32_t *)&last)[i / 2]);
                    f[i] = v.x; f[i + 1] = v.y;
                }
                if (out.routed) {
                    #pragma unroll
                    for (uint32_t e = 0; e < USED; e++) { add[e] = *(const uint4 *)(expert[e] + c); }
                    #pragma unroll
                    for (uint32_t i = 0; i < RUN; i += 2) {
                        #pragma unroll
                        for (uint32_t e = 0; e < USED; e++) {
                            const float2 v = wide(((const uint32_t *)&add[e])[i / 2]);
                            f[i] = fmaf(weight[e], v.x, f[i]);
                            f[i + 1] = fmaf(weight[e], v.y, f[i + 1]);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t i = 0; i < RUN; i += 2) {
                    float2 was[HC];
                    #pragma unroll
                    for (uint32_t j = 0; j < HC; j++) { was[j] = wide(((const uint32_t *)&old[j])[i / 2]); }
                    #pragma unroll
                    for (uint32_t k = 0; k < HC; k++) {
                        float a = post[k] * f[i], b = post[k] * f[i + 1];
                        #pragma unroll
                        for (uint32_t j = 0; j < HC; j++) {
                            a = fmaf(comb[j][k], was[j].x, a);
                            b = fmaf(comb[j][k], was[j].y, b);
                        }
                        now[k][i] = a;
                        now[k][i + 1] = b;
                    }
                }
            }
            if constexpr (AT == CLOSE) {
                #pragma unroll
                for (uint32_t k = 0; k < HC; k++) {
                    #pragma unroll
                    for (uint32_t i = 0; i < RUN; i += 4) {
                        *(float4 *)(close + row * HC * DIM + k * DIM + c + i) =
                            make_float4(now[k][i], now[k][i + 1], now[k][i + 2], now[k][i + 3]);
                    }
                }
                continue;
            }
            #pragma unroll
            for (uint32_t k = 0; k < HC; k++) {
                uint4 word;
                #pragma unroll
                for (uint32_t i = 0; i < RUN; i += 2) {
                    const uint32_t v = narrow(now[k][i], now[k][i + 1]);
                    const float2 back = wide(v);
                    ((uint32_t *)&word)[i / 2] = v;
                    now[k][i] = back.x;
                    now[k][i + 1] = back.y;
                }
                *(uint4 *)(mine + k * DIM + c) = word;
            }
        }
        if constexpr (AT == CLOSE) { continue; }

        // Mix rows n, n + 8 and n + 16 at this lane's channels, four to a product.
        #pragma unroll
        for (uint32_t k = 0; k < HC; k++) {
            const uint4 *const w = fn[k];
            #pragma unroll
            for (uint32_t i = 0; i < RUN; i += 4) {
                const uint32_t *a = (const uint32_t *)&w[0] + i / 2, *b = (const uint32_t *)&w[1] + i / 2, *d = (const uint32_t *)&w[2] + i / 2;
                const uint32_t lo = half_pair(now[k][i] * FIT, now[k][i + 1] * FIT);
                const uint32_t hi = half_pair(now[k][i + 2] * FIT, now[k][i + 3] * FIT);
                mma16(mix[0], a[0], b[0], a[1], b[1], lo, hi);
                mma16(mix[1], d[0], 0, d[1], 0, lo, hi);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < RUN; i++) {
            uint32_t p = 0;
            #pragma unroll
            for (uint32_t j = 0; j < HC; j++) {
                #pragma unroll
                for (uint32_t k = j; k < HC; k++, p++) { gram[p] = fmaf(now[j][i], now[k][i], gram[p]); }
            }
        }
    }
    if constexpr (AT == CLOSE) { return; }

    // part[warp][token][24 mixes, 10 products]
    #pragma unroll
    for (uint32_t i = 0; i < 2; i++) {
        s.part[warp][(2 * q + i) * SUMS + n] = mix[0][i];
        s.part[warp][(2 * q + i) * SUMS + n + 8] = mix[0][2 + i];
        s.part[warp][(2 * q + i) * SUMS + n + 16] = mix[1][i];
    }
    #pragma unroll
    for (uint32_t p = 0; p < PAIRS; p++) {
        float v = gram[p];
        v += __shfl_xor_sync(~0u, v, 1);
        v += __shfl_xor_sync(~0u, v, 2);
        if (q == 0) { s.part[warp][n * SUMS + MIXES + p] = v; }
    }
    __syncthreads();
    for (uint32_t i = tid; i < TOKENS * SUMS; i += THREADS) {
        float v = s.part[0][i];
        #pragma unroll
        for (uint32_t w = 1; w < WARPS; w++) { v += s.part[w][i]; }
        s.part[0][i] = v;
    }
    __syncthreads();
    if (tid < TOKENS && (uint64_t)blockIdx.x * TOKENS + tid < rows) {
        float *sum = s.part[0] + tid * SUMS, *g = sum + MIXES, m[MIXES];
        const float flat = rsqrtf((g[0] + g[4] + g[7] + g[9]) / (HC * DIM) + in.eps) / FIT;
        #pragma unroll
        for (uint32_t i = 0; i < MIXES; i++) { m[i] = sum[i] * flat; }
        float *to = split + ((uint64_t)blockIdx.x * TOKENS + tid) * MIXES;
        hc4_split_one(to, m, in.scale, in.base, in.sinkhorn, in.hc_eps);
        float square = 0.0f;
        uint32_t p = 0;
        #pragma unroll
        for (uint32_t j = 0; j < HC; j++) {
            #pragma unroll
            for (uint32_t k = j; k < HC; k++, p++) { square += (j == k ? 1.0f : 2.0f) * to[j] * to[k] * g[p]; }
        }
        const float unit = rsqrtf(square / DIM + in.eps);
        #pragma unroll
        for (uint32_t h = 0; h < HC; h++) { s.gain[tid][h] = to[h] * unit; }
    }
    __syncthreads();

    float gain[HC], peak = flash_tiles::TINY;
    #pragma unroll
    for (uint32_t h = 0; h < HC; h++) { gain[h] = s.gain[n][h]; }
    for (uint32_t b = warp; live && b < DIM / BLOCK; b += WARPS) {
        uint4 v[BLOCK / SPAN][HC];
        #pragma unroll
        for (uint32_t t = 0; t < BLOCK / SPAN; t++) {
            #pragma unroll
            for (uint32_t h = 0; h < HC; h++) { v[t][h] = *(const uint4 *)(mine + h * DIM + b * BLOCK + t * SPAN + q * RUN); }
        }
        #pragma unroll
        for (uint32_t t = 0; t < BLOCK / SPAN; t++) {
            const uint32_t c = b * BLOCK + t * SPAN + q * RUN;
            float x[RUN];
            uint4 word;
            #pragma unroll
            for (uint32_t i = 0; i < RUN; i += 2) {
                float2 a = make_float2(0.0f, 0.0f);
                #pragma unroll
                for (uint32_t h = 0; h < HC; h++) {
                    const float2 u = wide(((const uint32_t *)&v[t][h])[i / 2]);
                    a.x = fmaf(gain[h], u.x, a.x);
                    a.y = fmaf(gain[h], u.y, a.y);
                }
                const float2 w = *(const float2 *)(in.norm + c + i);
                x[i] = a.x * w.x;
                x[i + 1] = a.y * w.y;
                const __half2 y = __floats2half2_rn(x[i], x[i + 1]);
                ((uint32_t *)&word)[i / 2] = *(const uint32_t *)&y;
            }
            if (in.half) { *(uint4 *)(in.half + row * DIM + c) = word; }
            *(uint2 *)(in.codes + row * DIM + c) = make_uint2(code4(x, in.scale8), code4(x + 4, in.scale8));
            if (!in.tiles) { continue; }
            s.x[n][c / RUN] = word;
            #pragma unroll
            for (uint32_t i = 0; i < RUN; i++) { peak = fmaxf(peak, fabsf(x[i])); }
        }
    }
    if (!in.tiles) { return; }

    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 2));
    if (q == 0) { s.peak[warp][n] = peak; }
    __syncthreads();
    if (!live) { return; }
    #pragma unroll
    for (uint32_t w = 0; w < WARPS; w++) { peak = fmaxf(peak, s.peak[w][n]); }
    const float inverse = flash_tiles::S8_MAX / peak;
    for (uint32_t c = (warp * 4 + q) * RUN; c < DIM; c += WARPS * SPAN) {
        const uint4 word = s.x[n][c / RUN];
        float x[2][4];
        #pragma unroll
        for (uint32_t i = 0; i < RUN; i += 2) {
            const float2 v = __half22float2(*((const __half2 *)&word + i / 2));
            x[i / 4][i % 4] = v.x;
            x[i / 4][i % 4 + 1] = v.y;
        }
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            *(uint32_t *)(in.tiles + row * DIM + beam_w_perm(c + 4 * i)) = flash_tiles::code4(x[i], inverse);
        }
    }
    if (q == 0 && warp == 0) { in.tiles_scale[row] = peak / flash_tiles::S8_MAX; }
}

}  // namespace flash_hc

#endif
