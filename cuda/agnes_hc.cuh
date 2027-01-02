#ifndef DS4_AGNES_HC_CUH
#define DS4_AGNES_HC_CUH

#include "beam_mma8w.cuh"

/* Agnes-3.1-Pro's hyper-connections over a run of tokens.
 *
 * Four streams S[h] of 2,560 channels run beside the blocks. Between two
 * blocks a token needs
 *
 *   S'[h]  = S[h] + inject[h] y                       y: the last block's output
 *   N[h]   = S'[h] / rms(S'[h]) * (1 + w[h])
 *   low    = silu(down . N / 4)                       320 values over all streams
 *   inject = 2 sigmoid(out . N / 4)                   for the block to come
 *   x      = sum_h sigmoid(up[h] . low) * N[h] / 4    the input of that block
 *
 * As separate kernels over F32 streams that took 840 MB of traffic for 4,096
 * tokens. Here the streams are FP16: they peak near 5 with an rms above 1e-3,
 * and 112 visits round them, which in BF16 cost 0.005 nats of NLL.
 *
 *   fold    a stream by 64 tokens: S', and down and out times S' (1 + w). The
 *           rms is known at the end and scales the products instead.
 *   squash  adds the four streams' products up to low and inject
 *   mix     64 tokens by 64 channels: up . low on the tensor cores, then x */
namespace agh {

typedef __nv_bfloat16 bf16;
typedef __half cell;                              // of a stream at rest

enum : uint32_t {
    HC = 4, DIM = 2560, WIDTH = HC * DIM, LOW = 320,
    SUMS = LOW + HC,                              // rows of down, then of out
    TOKENS = 64, GROUPS = TOKENS / 16,            // of a block; sixteen a warp
    WARPS = 2 * GROUPS, THREADS = (WARPS + 1) * 32,
    SPAN = 32, LINE = 128,
};

// One visit's matrices in the release; the head's visit has no `out`.
struct weights { const float *norm; const bf16 *down, *out, *up; };

// Streams on the way in: a token's row and stream h in it, in values of T.
template <class T> struct streams { const T *at; uint32_t row, stream; };

__device__ __forceinline__ float2 wide(uint32_t v) { return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)); }
__device__ __forceinline__ uint32_t narrow(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ float2 open_cells(uint32_t v) { return __half22float2(*(const __half2 *)&v); }
__device__ __forceinline__ uint32_t cells(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ uint32_t part(const uint4 &v, uint32_t i) { return i < 2 ? (i ? v.y : v.x) : (i == 2 ? v.z : v.w); }

__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void copy16(void *to, const void *from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(beam_w_smem(to)), "l"(from) : "memory");
}
__device__ __forceinline__ void ahead(const void *p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }

// Stages of a ring: one warp fills them, WARPS warps read them.
template <uint32_t STAGES> struct ring_bars {
    uint64_t full[STAGES], empty[STAGES];
    __device__ __forceinline__ void init() {
        for (uint32_t s = 0; s < STAGES; s++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(full + s)), "r"(32u) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(empty + s)), "r"((uint32_t)WARPS) : "memory");
        }
    }
    __device__ __forceinline__ void claim(uint32_t i) {
        if (i >= STAGES) { beam_w_wait(empty + i % STAGES, (i / STAGES - 1) & 1u); }
    }
    __device__ __forceinline__ void filled(uint32_t i) {
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(beam_w_smem(full + i % STAGES)) : "memory");
    }
    __device__ __forceinline__ void await(uint32_t i) { beam_w_wait(full + i % STAGES, i / STAGES & 1u); }
    __device__ __forceinline__ void release(uint32_t i, uint32_t lane) {
        __syncwarp();
        if (!lane) { beam_w_arrive(empty + i % STAGES); }
    }
};

enum : uint32_t { FOLD_STAGES = 4, SIDE = 168, SIDE_FRAGS = SIDE / 8 };
struct fold_room {
    bf16 rows[FOLD_STAGES][SUMS][SPAN];
    bf16 n[FOLD_STAGES][TOKENS][SPAN];
    ring_bars<FOLD_STAGES> bars;
    uint64_t ready[FOLD_STAGES];                  // n's stages, filled by the first side
};
static_assert(sizeof(fold_room) <= 101376);

/* Warps (side, group): sixteen tokens by half of the 324 rows. Lane (g, c)
 * holds tokens g and g + 8 at channels 8c .. 8c + 7 of a span, for both
 * operands. The first side reads and rewrites the streams and shares N.
 * y may be null. */
template <class IN>
__global__ void __launch_bounds__(THREADS, 1) fold(cell *to, streams<IN> from, const bf16 *y, const float *inject, weights w,
                                                   float *products, float *scales, uint32_t rows, float eps) {
    extern __shared__ __align__(16) uint8_t memory[];
    fold_room &m = *(fold_room *)memory;
    constexpr uint32_t SPANS = DIM / SPAN, IN_LINE = LINE / sizeof(IN) / SPAN, AHEAD = 6;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, h = blockIdx.x;
    if (!threadIdx.x) {
        m.bars.init();
        for (uint32_t s = 0; s < FOLD_STAGES; s++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(m.ready + s)), "r"((uint32_t)GROUPS) : "memory");
        }
    }
    __syncthreads();

    if (warp == WARPS) {
        // Without `out` its four rows repeat down's first.
        const auto row = [&](uint32_t r) { return (r < LOW ? w.down + (uint64_t)r * WIDTH : (w.out ? w.out : w.down) + (uint64_t)(r - LOW) * WIDTH) + h * DIM; };
        for (uint32_t r = lane; r < SUMS; r += 32) { glmvq_mma_prefetch(row(r), DIM * sizeof(bf16)); }
        for (uint32_t s = 0; s < SPANS; s++) {
            m.bars.claim(s);
            for (uint32_t i = lane; i < SUMS * 4; i += 32) { copy16(m.rows[s % FOLD_STAGES][i / 4] + i % 4 * 8, row(i / 4) + s * SPAN + i % 4 * 8); }
            m.bars.filled(s);
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        return;
    }

    const uint32_t side = warp & 1u, group = warp >> 1, g = lane >> 2, c = lane & 3u, t0 = blockIdx.y * TOKENS + group * 16 + g;
    const uint32_t t[2] = {t0, t0 + 8};
    const bool live[2] = {t[0] < rows, t[1] < rows};
    float add[2];
    #pragma unroll
    for (uint32_t i = 0; i < 2; i++) { add[i] = y && live[i] ? inject[(uint64_t)t[i] * HC + h] : 0.0f; }

    struct { uint4 s[2][sizeof(IN) / 2], y[2]; float4 w[2]; } v;
    const auto load = [&](uint32_t s) {
        const uint32_t at = s * SPAN + c * 8;
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            v.w[i] = *(const float4 *)(w.norm + h * DIM + at + 4 * i);
            if (!live[i]) { continue; }
            const IN *row = from.at + (uint64_t)t[i] * from.row + h * from.stream;
            #pragma unroll
            for (uint32_t k = 0; k < sizeof(IN) / 2; k++) { v.s[i][k] = *(const uint4 *)((const uint8_t *)(row + at) + 16 * k); }
            if (!c && s % IN_LINE == 0 && s + AHEAD < SPANS) { ahead(row + (s + AHEAD) * SPAN); }
            if (!y) { continue; }
            const bf16 *out = y + (uint64_t)t[i] * DIM;
            v.y[i] = *(const uint4 *)(out + at);
            if (!c && s % (LINE / sizeof(bf16) / SPAN) == 0 && s + AHEAD < SPANS) { ahead(out + (s + AHEAD) * SPAN); }
        }
    };

    float acc[SIDE_FRAGS][4], square[2] = {};
    #pragma unroll
    for (uint32_t f = 0; f < SIDE_FRAGS; f++) { acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.0f; }
    if (!side) { load(0); }
    for (uint32_t s = 0; s < SPANS; s++) {
        const uint32_t stage = s % FOLD_STAGES;
        uint4 a[2] = {};                              // N without its scale
        if (!side) {
            #pragma unroll
            for (uint32_t i = 0; i < 2; i++) {
                if (!live[i]) { continue; }
                uint32_t kept[4], n[4];
                #pragma unroll
                for (uint32_t k = 0; k < 4; k++) {
                    float2 u;
                    if constexpr (sizeof(IN) == 2) { u = open_cells(part(v.s[i][0], k)); }
                    else { u = make_float2(__uint_as_float(part(v.s[i][k / 2], 2 * (k % 2))), __uint_as_float(part(v.s[i][k / 2], 2 * (k % 2) + 1))); }
                    if (y) {
                        const float2 o = wide(part(v.y[i], k));
                        u.x = fmaf(o.x, add[i], u.x);
                        u.y = fmaf(o.y, add[i], u.y);
                    }
                    kept[k] = cells(u.x, u.y);
                    square[i] = fmaf(u.x, u.x, fmaf(u.y, u.y, square[i]));
                    const float4 by = v.w[k / 2];
                    n[k] = narrow(fmaf(u.x, k % 2 ? by.z : by.x, u.x), fmaf(u.y, k % 2 ? by.w : by.y, u.y));
                }
                *(uint4 *)(to + (uint64_t)t[i] * WIDTH + h * DIM + s * SPAN + c * 8) = make_uint4(kept[0], kept[1], kept[2], kept[3]);
                a[i] = make_uint4(n[0], n[1], n[2], n[3]);
            }
            m.bars.claim(s);
            #pragma unroll
            for (uint32_t i = 0; i < 2; i++) { *(uint4 *)(m.n[stage][group * 16 + 8 * i + g] + c * 8) = a[i]; }
            __syncwarp();
            if (!lane) { beam_w_arrive(m.ready + stage); }
            if (s + 1 < SPANS) { load(s + 1); }
        } else {
            beam_w_wait(m.ready + stage, s / FOLD_STAGES & 1u);
            #pragma unroll
            for (uint32_t i = 0; i < 2; i++) { a[i] = *(const uint4 *)(m.n[stage][group * 16 + 8 * i + g] + c * 8); }
        }

        m.bars.await(s);
        #pragma unroll
        for (uint32_t f = 0; f < SIDE_FRAGS; f++) {
            // The last fragment is half empty: its spare sums are not read.
            const uint32_t r = side * SIDE + 8 * f + g;
            const uint4 b = *(const uint4 *)(m.rows[stage][f + 1 < SIDE_FRAGS ? r : min(r, SUMS - 1)] + c * 8);
            mma(acc[f], a[0].x, a[1].x, a[0].y, a[1].y, b.x, b.y);
            mma(acc[f], a[0].z, a[1].z, a[0].w, a[1].w, b.z, b.w);
        }
        m.bars.release(s, lane);
    }

    // Both sides scale their products: the first posts the scale as one more stage.
    #pragma unroll
    for (uint32_t i = 0; i < 2; i++) {
        if (!side) {
            square[i] += __shfl_xor_sync(~0u, square[i], 1);
            square[i] += __shfl_xor_sync(~0u, square[i], 2);
            square[i] = rsqrtf(square[i] / DIM + eps);
            if (!c && live[i]) { scales[(uint64_t)t[i] * HC + h] = square[i]; }
        }
    }
    float *shared = (float *)m.n[SPANS % FOLD_STAGES][group * 16];
    if (!side) {
        m.bars.claim(SPANS);
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) { if (!c) { shared[8 * i + g] = square[i]; } }
        __syncwarp();
        if (!lane) { beam_w_arrive(m.ready + SPANS % FOLD_STAGES); }
    } else {
        beam_w_wait(m.ready + SPANS % FOLD_STAGES, SPANS / FOLD_STAGES & 1u);
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) { square[i] = shared[8 * i + g]; }
    }
    #pragma unroll
    for (uint32_t i = 0; i < 2; i++) {
        if (!live[i]) { continue; }
        float *row = products + ((uint64_t)t[i] * HC + h) * SUMS;
        #pragma unroll
        for (uint32_t f = 0; f < SIDE_FRAGS; f++) {
            const uint32_t r = side * SIDE + 8 * f + 2 * c;
            if (r < SUMS) { *(float2 *)(row + r) = make_float2(acc[f][2 * i] * square[i], acc[f][2 * i + 1] * square[i]); }
        }
    }
}

__global__ void squash(bf16 *low, float *inject, const float *products) {
    const uint32_t t = blockIdx.x, r = threadIdx.x;
    const float *p = products + (uint64_t)t * HC * SUMS + r;
    const float v = (p[0] + p[SUMS] + p[2 * SUMS] + p[3 * SUMS]) / HC, open = 1.0f / (1.0f + expf(-v));
    if (r < LOW) { low[(uint64_t)t * LOW + r] = __float2bfloat16_rn(v * open); }
    else { inject[(uint64_t)t * HC + r - LOW] = 2.0f * open; }
}

enum : uint32_t { MIX_CHANNELS = 64, MIX_FRAGS = HC * SPAN / 8, MIX_STAGES = 3, MIX_K = 32 };
struct mix_room {
    bf16 low[TOKENS][LOW];
    bf16 up[MIX_STAGES][HC * MIX_CHANNELS][MIX_K];
    ring_bars<MIX_STAGES> bars;
};
static_assert(sizeof(mix_room) <= 101376);

/* Warps (side, group): sixteen tokens by 32 channels of the four streams. Row
 * n of up's fragment q is channel 8 (n / 2) + 2 q + n % 2, so that lane (g, c)
 * ends with channels 8c .. 8c + 7. Writes x in F32 and in BF16. */
__global__ void __launch_bounds__(THREADS, 1) mix(float *x, bf16 *x16, const cell *state, const bf16 *low, const float *scales, weights w, uint32_t rows) {
    extern __shared__ __align__(16) uint8_t memory[];
    mix_room &m = *(mix_room *)memory;
    constexpr uint32_t STEPS = LOW / MIX_K;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, first = blockIdx.y * TOKENS, d0 = blockIdx.x * MIX_CHANNELS;
    if (!threadIdx.x) { m.bars.init(); }
    for (uint32_t i = threadIdx.x; i < TOKENS * LOW / 8; i += THREADS) {
        const uint32_t t = i / (LOW / 8), k = i % (LOW / 8) * 8;
        *(uint4 *)(m.low[t] + k) = first + t < rows ? *(const uint4 *)(low + (uint64_t)(first + t) * LOW + k) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    if (warp == WARPS) {
        for (uint32_t s = 0; s < STEPS; s++) {
            m.bars.claim(s);
            for (uint32_t i = lane; i < HC * MIX_CHANNELS * 4; i += 32) {
                const uint32_t r = i / 4;
                copy16(m.up[s % MIX_STAGES][r] + i % 4 * 8, w.up + (uint64_t)(r / MIX_CHANNELS * DIM + d0 + r % MIX_CHANNELS) * LOW + s * MIX_K + i % 4 * 8);
            }
            m.bars.filled(s);
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        return;
    }

    const uint32_t side = warp & 1u, group = warp >> 1, g = lane >> 2, c = lane & 3u, d = d0 + side * SPAN + c * 8;
    const uint32_t t[2] = {first + group * 16 + g, first + group * 16 + g + 8};
    uint4 s[2][HC];
    float4 by[HC][2];
    #pragma unroll
    for (uint32_t h = 0; h < HC; h++) {
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            if (t[i] < rows) { s[i][h] = *(const uint4 *)(state + (uint64_t)t[i] * WIDTH + h * DIM + d); }
            by[h][i] = *(const float4 *)(w.norm + h * DIM + d + 4 * i);
        }
    }

    float acc[MIX_FRAGS][4];
    #pragma unroll
    for (uint32_t f = 0; f < MIX_FRAGS; f++) { acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.0f; }
    for (uint32_t k = 0; k < STEPS; k++) {
        uint4 a[2];
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) { a[i] = *(const uint4 *)(m.low[group * 16 + 8 * i + g] + k * MIX_K + c * 8); }
        m.bars.await(k);
        #pragma unroll
        for (uint32_t f = 0; f < MIX_FRAGS; f++) {
            const uint32_t h = f / (SPAN / 8), q = f % (SPAN / 8), row = h * MIX_CHANNELS + side * SPAN + g / 2 * 8 + 2 * q + g % 2;
            const uint4 b = *(const uint4 *)(m.up[k % MIX_STAGES][row] + c * 8);
            mma(acc[f], a[0].x, a[1].x, a[0].y, a[1].y, b.x, b.y);
            mma(acc[f], a[0].z, a[1].z, a[0].w, a[1].w, b.z, b.w);
        }
        m.bars.release(k, lane);
    }

    #pragma unroll
    for (uint32_t i = 0; i < 2; i++) {
        if (t[i] >= rows) { continue; }
        float v[8] = {};
        #pragma unroll
        for (uint32_t h = 0; h < HC; h++) {
            const float scale = scales[(uint64_t)t[i] * HC + h] / HC;
            #pragma unroll
            for (uint32_t q = 0; q < 4; q++) {
                const float2 n = open_cells(part(s[i][h], q));
                const float4 u = by[h][q / 2];
                const float *logit = acc[h * (SPAN / 8) + q] + 2 * i;
                v[2 * q] += n.x * (1.0f + (q % 2 ? u.z : u.x)) * scale / (1.0f + expf(-logit[0]));
                v[2 * q + 1] += n.y * (1.0f + (q % 2 ? u.w : u.y)) * scale / (1.0f + expf(-logit[1]));
            }
        }
        float4 *out = (float4 *)(x + (uint64_t)t[i] * DIM + d);
        out[0] = make_float4(v[0], v[1], v[2], v[3]);
        out[1] = make_float4(v[4], v[5], v[6], v[7]);
        *(uint4 *)(x16 + (uint64_t)t[i] * DIM + d) =
            make_uint4(narrow(v[0], v[1]), narrow(v[2], v[3]), narrow(v[4], v[5]), narrow(v[6], v[7]));
    }
}

// S' in F32, for a reader outside the visits.
__global__ void unfold(float *to, const cell *from, const bf16 *y, const float *inject) {
    const uint32_t t = blockIdx.y, d = (blockIdx.x * blockDim.x + threadIdx.x) * 4, h = d / DIM;
    const uint2 v = *(const uint2 *)(from + (uint64_t)t * WIDTH + d);
    const uint2 out = *(const uint2 *)(y + (uint64_t)t * DIM + d % DIM);
    const float2 a = open_cells(v.x), b = open_cells(v.y), p = wide(out.x), q = wide(out.y);
    const float by = inject[(uint64_t)t * HC + h];
    *(float4 *)(to + (uint64_t)t * WIDTH + d) = make_float4(fmaf(p.x, by, a.x), fmaf(p.y, by, a.y), fmaf(q.x, by, b.x), fmaf(q.y, by, b.y));
}

}  // namespace agh

#endif
