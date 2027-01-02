#ifndef DS4_AGNES_HC_CUH
#define DS4_AGNES_HC_CUH

#include "agnes_dense.cuh"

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
 * The release keeps down, out and up in BF16. Loading packs them as S8 with a
 * scale for 64 columns, 1 + w and the quarter inside down and out:
 *
 *   down  [160 spans of 64 channels]  336 rows: 320 of down, 4 of out, 12 idle
 *   up    [20 groups of 128 channels][5 spans of low]  512 rows, in lane order
 *
 * Streams are FP16: 112 visits round them, which in BF16 cost 0.005 nats.
 *
 * Wide passes go through 512 tokens at a time, so that mix still finds in L2
 * the streams that fold wrote. Such a part lies as [40 spans][8 tiles of 64
 * tokens][4 streams][64 tokens][64 channels]: the blocks of a pass walk it
 * side by side, where DRAM updates 220 GB/s in place; with a region a block
 * it is 167.
 *
 *   fold    a stream by 64 tokens: S', and down and out times its codes. The
 *           rms is known at the end and scales the products instead.
 *   squash  adds the four streams' products up to low and inject
 *   mix     64 tokens by 128 channels: up . low, then x
 *
 * Up to eight rows wait for the matrices alone (gather, reduce, blend). */
namespace agh {

typedef __nv_bfloat16 bf16;
typedef __half cell;                              // of a stream at rest

enum : uint32_t {
    HC = 4, DIM = 2560, WIDTH = HC * DIM, LOW = 320,
    SPAN = 64, SPANS = DIM / SPAN, LOW_SPANS = LOW / SPAN,
    SUMS = 336, GATES = LOW + HC,                 // rows of down with out's and idle ones; those in use
    GROUP = 128, CHANNEL_GROUPS = DIM / GROUP, UPS = HC * GROUP,
    TOKENS = 64, TOKEN_GROUPS = TOKENS / 16,      // of a block; sixteen a warp
    PART = 512,                                   // tokens whose streams stay in L2 from fold to mix
    WARPS = 2 * TOKEN_GROUPS, THREADS = WARPS * 32, TURN = 4,
    FEW = agn::FEW,
};

// 64 columns of a matrix.
template <uint32_t ROWS> struct span_of { int8_t code[ROWS][SPAN]; float scale[ROWS]; };
typedef span_of<SUMS> down_span;
typedef span_of<UPS> up_span;
struct weights {
    down_span down[HC * SPANS];
    up_span up[CHANNEL_GROUPS][LOW_SPANS];
    __half gain[WIDTH];                           // (1 + w) / 4
};

// A token's low values, and the inverse rms of its streams.
struct low_row { int8_t code[LOW]; float scale[LOW_SPANS], by[HC], pad[3]; };
static_assert(sizeof(low_row) % 16 == 0, "copied in sixteens of bytes");

__device__ __forceinline__ cell *cell_at(cell *state, uint32_t token, uint32_t h, uint32_t channel) {
    const uint32_t run = token % PART, span = channel / SPAN;
    return state + (uint64_t)(token / PART) * PART * WIDTH + (((span * (PART / TOKENS) + run / TOKENS) * HC + h) * TOKENS + run % TOKENS) * SPAN + channel % SPAN;
}
__device__ __forceinline__ float2 open2(uint32_t v) { return __half22float2(*(const __half2 *)&v); }
__device__ __forceinline__ uint32_t close2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ uint32_t narrow2(const float *v) {
    const __nv_bfloat162 w = __floats2bfloat162_rn(v[0], v[1]);
    return *(const uint32_t *)&w;
}
__device__ __forceinline__ uint32_t part(const uint4 &v, uint32_t i) { return i < 2 ? (i ? v.y : v.x) : (i == 2 ? v.z : v.w); }
__device__ __forceinline__ void ahead(const void *p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }

// Values stay as loaded until they are needed, so that other work covers the wait.
typedef uint2 four;
__device__ __forceinline__ float4 open4(const four &v) {
    const float2 a = open2(v.x), b = open2(v.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 wide4(const uint2 &v) {     // BF16
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}

/* Row r of up's groups, rows of stream r / 128: fragment q of a half holds
 * channels 16 (n / 2) + 2 q + n % 2, so that the lanes of its products end
 * with sixteen neighbours each. */
__host__ __device__ __forceinline__ uint32_t up_channel(uint32_t r) {
    const uint32_t q = r / 8 % 8, n = r % 8;
    return r / 64 % 2 * 64 + n / 2 * 16 + 2 * q + n % 2;
}

template <uint32_t ROWS> __device__ __forceinline__ void pack_row(span_of<ROWS> &to, uint32_t r, const float (&v)[SPAN], float by) {
    float most = agn::TINY;
    for (uint32_t i = 0; i < SPAN; i++) { most = fmaxf(most, fabsf(v[i])); }
    for (uint32_t i = 0; i < SPAN; i++) { to.code[r][i] = (int8_t)__float2int_rn(v[i] * (127.0f / most)); }
    to.scale[r] = most / 127.0f * by;
}
// A span a block, a row a thread. `out` is null at the head.
__global__ void pack_down(weights *to, const bf16 *down, const bf16 *out, const float *norm) {
    const uint32_t s = blockIdx.x, r = threadIdx.x;
    const bf16 *row = r < LOW ? down + (uint64_t)r * WIDTH : (r < GATES && out ? out + (uint64_t)(r - LOW) * WIDTH : nullptr);
    float v[SPAN];
    for (uint32_t i = 0; i < SPAN; i++) { v[i] = row ? __bfloat162float(row[s * SPAN + i]) * (1.0f + norm[s * SPAN + i]) : 0.0f; }
    pack_row(to->down[s], r, v, 1.0f / HC);
}
__global__ void pack_up(weights *to, const bf16 *up, const float *norm) {
    const uint32_t d = blockIdx.x, s = blockIdx.y, r = threadIdx.x, channel = r / GROUP * DIM + d * GROUP + up_channel(r);
    float v[SPAN];
    for (uint32_t i = 0; i < SPAN; i++) { v[i] = __bfloat162float(up[(uint64_t)channel * LOW + s * SPAN + i]); }
    pack_row(to->up[d][s], r, v, 1.0f);
    if (!s) { to->gain[channel] = __float2half((1.0f + norm[channel]) / HC); }
}

// Bulk copies, in sixteens of bytes: into shared memory, counted by a barrier, or into L2 alone.
__device__ __forceinline__ void expect(uint64_t *bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(beam_w_smem(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk(void *to, const void *from, uint32_t bytes, uint64_t *bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
        "r"(beam_w_smem(to)), "l"(from), "r"(bytes), "r"(beam_w_smem(bar)) : "memory");
}
__device__ __forceinline__ void bulk_ahead(const void *from, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(from), "r"(bytes));
}
__device__ __forceinline__ void init(uint64_t *bar, uint32_t arrivals) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(bar)), "r"(arrivals) : "memory");
}

/* A ring READERS warps read, filled by one lane's bulk copies or by warps;
 * stages count from the start of the kernel. */
template <class T, uint32_t STAGES, uint32_t READERS = WARPS> struct ring {
    T at[STAGES];
    uint64_t full[STAGES], empty[STAGES];
    __device__ __forceinline__ void open(uint32_t writers) {
        for (uint32_t s = 0; s < STAGES; s++) {
            init(full + s, writers);
            init(empty + s, READERS);
        }
    }
    // The place of stage i once its readers have left.
    __device__ __forceinline__ T &vacant(uint32_t i) {
        if (i >= STAGES) { beam_w_wait(empty + i % STAGES, (i / STAGES - 1) & 1u); }
        return at[i % STAGES];
    }
    __device__ __forceinline__ void post(uint32_t i, uint32_t lane) {
        __syncwarp();
        if (!lane) { beam_w_arrive(full + i % STAGES); }
    }
    __device__ __forceinline__ void fill(uint32_t i, const void *from, uint32_t bytes = sizeof(T)) {
        T &to = vacant(i);
        expect(full + i % STAGES, bytes);
        bulk(&to, from, bytes, full + i % STAGES);
    }
    __device__ __forceinline__ const T &await(uint32_t i) const {
        beam_w_wait(full + i % STAGES, i / STAGES & 1u);
        return at[i % STAGES];
    }
    __device__ __forceinline__ void release(uint32_t i, uint32_t lane) {
        __syncwarp();
        if (!lane) { beam_w_arrive(empty + i % STAGES); }
    }
};
// A span of a tile of the streams.
struct cells { cell at[TOKENS][SPAN]; };

enum : uint32_t {
    SIDE = SUMS / 2, SIDE_FRAGS = SIDE / 8, FOLD_TURN = 3,
    FOLD_THREADS = THREADS + TOKEN_GROUPS * 32,   // sixteen tokens' codes a warp beside the products
    RING = 3, CODE_RING = 5, AHEAD = 6,
};
struct code_span { int8_t code[TOKENS][SPAN]; float scale[TOKENS]; };
struct fold_room {
    ring<down_span, RING> w;
    ring<code_span, CODE_RING> n;                 // of S'; one more stage than spans: the inverse rms
};
static_assert(sizeof(fold_room) <= 101376);

/* S' of sixteen tokens and one stream, and its codes. Lane (g, c) holds
 * tokens g and g + 8 at channels 16c .. 16c + 15 of a span. */
__device__ __forceinline__ void fold_codes(fold_room &m, cell *state, const bf16 *y, const float *inject, uint32_t h, uint32_t tile, uint32_t end, uint32_t group, float eps) {
    const uint32_t lane = threadIdx.x & 31u, g = lane >> 2, c = lane & 3u;
    const uint32_t own[2] = {group * 16 + g, group * 16 + g + 8}, t[2] = {tile + own[0], tile + own[1]};
    const bool live[2] = {t[0] < end, t[1] < end};
    float add[2], square[2] = {};
    #pragma unroll
    for (uint32_t i = 0; i < 2; i++) { add[i] = y && live[i] ? inject[(uint64_t)t[i] * HC + h] : 0.0f; }

    struct span { four s[2][4]; uint2 y[2][4]; } now = {}, next = {};
    const auto load = [&](uint32_t s) {
        const uint32_t channel = s * SPAN + c * 16;
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            if (!live[i]) { continue; }
            const four *x = (const four *)cell_at(state, t[i], h, channel);
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) { next.s[i][k] = x[k]; }
            if (!c && s + AHEAD < SPANS) { ahead(cell_at(state, t[i], h, (s + AHEAD) * SPAN)); }
            if (!y) { continue; }
            const bf16 *out = y + (uint64_t)t[i] * DIM;
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) { next.y[i][k] = ((const uint2 *)(out + channel))[k]; }
            if (!c && s + AHEAD < SPANS) { ahead(out + (s + AHEAD) * SPAN); }
        }
    };
    load(0);
    for (uint32_t s = 0; s < SPANS; s++) {
        now = next;
        if (s + 1 < SPANS) { load(s + 1); }
        uint4 a[2];
        float by[2];
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            float u[16], most = agn::TINY;
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) {
                const float4 was = open4(now.s[i][k]), out = wide4(now.y[i][k]);
                u[4 * k] = y ? fmaf(out.x, add[i], was.x) : was.x;
                u[4 * k + 1] = y ? fmaf(out.y, add[i], was.y) : was.y;
                u[4 * k + 2] = y ? fmaf(out.z, add[i], was.z) : was.z;
                u[4 * k + 3] = y ? fmaf(out.w, add[i], was.w) : was.w;
            }
            #pragma unroll
            for (uint32_t k = 0; k < 16; k++) {
                square[i] = fmaf(u[k], u[k], square[i]);
                most = fmaxf(most, fabsf(u[k]));
            }
            most = fmaxf(most, __shfl_xor_sync(~0u, most, 1));
            most = fmaxf(most, __shfl_xor_sync(~0u, most, 2));
            if (live[i]) {
                uint4 *to = (uint4 *)cell_at(state, t[i], h, s * SPAN + c * 16);
                to[0] = make_uint4(close2(u[0], u[1]), close2(u[2], u[3]), close2(u[4], u[5]), close2(u[6], u[7]));
                to[1] = make_uint4(close2(u[8], u[9]), close2(u[10], u[11]), close2(u[12], u[13]), close2(u[14], u[15]));
            }
            const float code = 127.0f / most;
            a[i] = make_uint4(agn::four_codes(u, code), agn::four_codes(u + 4, code), agn::four_codes(u + 8, code), agn::four_codes(u + 12, code));
            by[i] = most / 127.0f;
        }
        code_span &n = m.n.vacant(s);
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            *(uint4 *)(n.code[own[i]] + c * 16) = a[i];
            if (!c) { n.scale[own[i]] = by[i]; }
        }
        m.n.post(s, lane);
    }
    code_span &n = m.n.vacant(SPANS);
    #pragma unroll
    for (uint32_t i = 0; i < 2; i++) {
        square[i] += __shfl_xor_sync(~0u, square[i], 1);
        square[i] += __shfl_xor_sync(~0u, square[i], 2);
        if (!c) { n.scale[own[i]] = rsqrtf(square[i] / DIM + eps); }
    }
    m.n.post(SPANS, lane);
}

/* A stream by 64 tokens: S' and its products with the 336 rows of down, half
 * of them by sixteen tokens a warp. y may be null; `first` is a tile's.
 * products: [token of the run][stream][SUMS], the stream's inverse rms last. */
__global__ void __launch_bounds__(FOLD_THREADS, 1) fold(cell *state, const bf16 *y, const float *inject, const weights *w,
                                                        float *products, uint32_t first, uint32_t rows, float eps) {
#if __CUDA_ARCH__ >= 900
    extern __shared__ __align__(16) uint8_t memory[];
    fold_room &m = *(fold_room *)memory;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, h = blockIdx.x, run = blockIdx.y * TOKENS;
    if (!threadIdx.x) {
        m.w.open(1);
        m.n.open(TOKEN_GROUPS);
    }
    __syncthreads();
    if (warp >= WARPS) {
        fold_codes(m, state, y, inject, h, first + run, first + rows, warp - WARPS, eps);
        return;
    }

    const auto fetch = [&](uint32_t s) { if (!threadIdx.x && s < SPANS) { m.w.fill(s, w->down + h * SPANS + s); } };
    for (uint32_t s = 0; s < RING; s++) { fetch(s); }
    const uint32_t side = warp & 1u, group = warp >> 1, g = lane >> 2, c = lane & 3u;
    const uint32_t own[2] = {group * 16 + g, group * 16 + g + 8};
    float acc[SIDE_FRAGS][4];
    #pragma unroll
    for (uint32_t f = 0; f < SIDE_FRAGS; f++) { acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.0f; }
    for (uint32_t s = 0; s < SPANS; s++) {
        const code_span &n = m.n.await(s);
        const uint4 a[2] = {*(const uint4 *)(n.code[own[0]] + c * 16), *(const uint4 *)(n.code[own[1]] + c * 16)};
        const float by[2] = {n.scale[own[0]], n.scale[own[1]]};
        m.n.release(s, lane);
        const down_span &matrix = m.w.await(s);
        #pragma unroll
        for (uint32_t f = 0; f < SIDE_FRAGS; f += FOLD_TURN) {
            uint32_t sum[FOLD_TURN][4];
            uint4 b[FOLD_TURN];
            #pragma unroll
            for (uint32_t j = 0; j < FOLD_TURN; j++) {
                sum[j][0] = sum[j][1] = sum[j][2] = sum[j][3] = agn::ZERO;
                b[j] = *(const uint4 *)(matrix.code[side * SIDE + 8 * (f + j) + g] + c * 16);
            }
            #pragma unroll
            for (uint32_t j = 0; j < FOLD_TURN; j++) { agn::mma(sum[j], a[0].x, a[1].x, a[0].y, a[1].y, b[j].x, b[j].y); }
            #pragma unroll
            for (uint32_t j = 0; j < FOLD_TURN; j++) { agn::mma(sum[j], a[0].z, a[1].z, a[0].w, a[1].w, b[j].z, b[j].w); }
            #pragma unroll
            for (uint32_t j = 0; j < FOLD_TURN; j++) {
                const float2 row = *(const float2 *)(matrix.scale + side * SIDE + 8 * (f + j) + 2 * c);
                #pragma unroll
                for (uint32_t e = 0; e < 4; e++) { acc[f + j][e] = fmaf(agn::value(sum[j][e]), by[e / 2] * (e % 2 ? row.y : row.x), acc[f + j][e]); }
            }
        }
        m.w.release(s, lane);
        fetch(s + RING);
    }

    const float *scale = m.n.await(SPANS).scale;
    #pragma unroll
    for (uint32_t i = 0; i < 2; i++) {
        if (run + own[i] >= rows) { continue; }
        const float by = scale[own[i]];
        float *row = products + ((uint64_t)(run + own[i]) * HC + h) * SUMS;
        #pragma unroll
        for (uint32_t f = 0; f < SIDE_FRAGS; f++) {
            const uint32_t r = side * SIDE + 8 * f + 2 * c;
            if (r < GATES) { *(float2 *)(row + r) = make_float2(acc[f][2 * i] * by, acc[f][2 * i + 1] * by); }
        }
        if (side && !c) { row[SUMS - 1] = by; }
    }
#else
    __trap();                                     // bulk copies need sm_90
#endif
}

// A token a block.
enum : uint32_t { SQUASH_THREADS = 352 };
__global__ void __launch_bounds__(SQUASH_THREADS) squash(low_row *low, float *inject, const float *products, uint32_t first) {
    __shared__ float peak[2 * LOW_SPANS];
    __shared__ __align__(16) int8_t code[LOW];
    const uint32_t run = blockIdx.x, r = threadIdx.x, warp = r / 32, span = min(warp / 2, LOW_SPANS - 1);
    const float *p = products + (uint64_t)run * HC * SUMS;
    float v = 0.0f;
    if (r < GATES) {
        const float all = p[r] + p[SUMS + r] + p[2 * SUMS + r] + p[3 * SUMS + r], open = 1.0f / (1.0f + expf(-all));
        v = all * open;
        if (r >= LOW) { inject[(uint64_t)(first + run) * HC + r - LOW] = 2.0f * open; }
    }
    float most = fabsf(v);
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, i)); }
    if (r < LOW && r % 32 == 0) { peak[warp] = most; }
    __syncthreads();
    most = fmaxf(fmaxf(peak[2 * span], peak[2 * span + 1]), agn::TINY);
    if (r < LOW) { code[r] = (int8_t)__float2int_rn(v * (127.0f / most)); }
    __syncthreads();
    low_row &to = low[run];
    if (r < LOW / 16) { *(uint4 *)(to.code + 16 * r) = *(const uint4 *)(code + 16 * r); }
    if (r < LOW && r % SPAN == 0) { to.scale[span] = most / 127.0f; }
    if (r < HC) { to.by[r] = p[r * SUMS + SUMS - 1]; }
}

// Where a visit leaves the next block's input: BF16 rows, and S8 tiles.
struct input_of {
    bf16 *rows;
    agn::stage *codes;
};

__device__ __forceinline__ float sigmoid(float v) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * v));
    return fmaf(0.5f, t, 0.5f);
}

// Stages of a group of channels: up's five spans, then the streams' two.
enum : uint32_t { MIX_FRAGS = UPS / 2 / 8, MIX_STAGES = LOW_SPANS + 2, MIX_RING = 2 };
union mix_stage {
    up_span up;
    cells s[HC];
};
struct mix_room {
    ring<mix_stage, MIX_RING> in;
    low_row low[TOKENS];
    uint64_t low_full;
    float peak[2][TOKENS];
};
static_assert(sizeof(mix_room) <= 101376);

/* A block has 64 tokens and takes every gridDim.x-th group of channels. Warps
 * (side, group): sixteen tokens by 64 channels of the four streams; lane
 * (g, c) has tokens g and g + 8 at channels 16c .. 16c + 15. */
__global__ void __launch_bounds__(THREADS, 1) mix(input_of to, cell *state, const low_row *low, const weights *w, uint32_t first, uint32_t rows) {
#if __CUDA_ARCH__ >= 900
    extern __shared__ __align__(16) uint8_t memory[];
    mix_room &m = *(mix_room *)memory;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, t0 = blockIdx.y * TOKENS;
    const auto fetch = [&](uint32_t i) {
        const uint32_t d = blockIdx.x + i / MIX_STAGES * gridDim.x, s = i % MIX_STAGES;
        if (threadIdx.x || d >= CHANNEL_GROUPS) { return; }
        if (s < LOW_SPANS) { m.in.fill(i, w->up[d] + s, sizeof(up_span)); }
        else { m.in.fill(i, cell_at(state, first + t0, 0, d * GROUP + (s - LOW_SPANS) * SPAN), HC * sizeof(cells)); }
    };
    if (!threadIdx.x) {
        m.in.open(1);
        init(&m.low_full, 1);
        expect(&m.low_full, sizeof(m.low));
        bulk(m.low, low + t0, sizeof(m.low), &m.low_full);
    }
    __syncthreads();
    for (uint32_t i = 0; i < MIX_RING; i++) { fetch(i); }

    const uint32_t side = warp & 1u, group = warp >> 1, g = lane >> 2, c = lane & 3u;
    const uint32_t row[2] = {group * 16 + g, group * 16 + g + 8};
    const bool live[2] = {t0 + row[0] < rows, t0 + row[1] < rows};
    beam_w_wait(&m.low_full, 0u);
    uint32_t stage = 0;
    for (uint32_t d = blockIdx.x; d < CHANNEL_GROUPS; d += gridDim.x) {
        const uint32_t channel = side * 64 + c * 16;
        uint4 gain[HC][2];
        #pragma unroll
        for (uint32_t h = 0; h < HC; h++) {
            #pragma unroll
            for (uint32_t k = 0; k < 2; k++) { gain[h][k] = ((const uint4 *)(w->gain + h * DIM + d * GROUP + channel))[k]; }
        }

        float acc[MIX_FRAGS][4];
        #pragma unroll
        for (uint32_t f = 0; f < MIX_FRAGS; f++) { acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.0f; }
        for (uint32_t s = 0; s < LOW_SPANS; s++, stage++) {
            const uint4 a[2] = {*(const uint4 *)(m.low[row[0]].code + s * SPAN + c * 16), *(const uint4 *)(m.low[row[1]].code + s * SPAN + c * 16)};
            const float by[2] = {m.low[row[0]].scale[s], m.low[row[1]].scale[s]};
            const up_span &matrix = m.in.await(stage).up;
            #pragma unroll
            for (uint32_t f = 0; f < MIX_FRAGS; f += TURN) {
                uint32_t sum[TURN][4], r[TURN];
                uint4 b[TURN];
                #pragma unroll
                for (uint32_t j = 0; j < TURN; j++) {
                    r[j] = (f + j) / 8 * GROUP + side * 64 + (f + j) % 8 * 8;
                    sum[j][0] = sum[j][1] = sum[j][2] = sum[j][3] = agn::ZERO;
                    b[j] = *(const uint4 *)(matrix.code[r[j] + g] + c * 16);
                }
                #pragma unroll
                for (uint32_t j = 0; j < TURN; j++) { agn::mma(sum[j], a[0].x, a[1].x, a[0].y, a[1].y, b[j].x, b[j].y); }
                #pragma unroll
                for (uint32_t j = 0; j < TURN; j++) { agn::mma(sum[j], a[0].z, a[1].z, a[0].w, a[1].w, b[j].z, b[j].w); }
                #pragma unroll
                for (uint32_t j = 0; j < TURN; j++) {
                    const float2 up = *(const float2 *)(matrix.scale + r[j] + 2 * c);
                    #pragma unroll
                    for (uint32_t e = 0; e < 4; e++) { acc[f + j][e] = fmaf(agn::value(sum[j][e]), by[e / 2] * (e % 2 ? up.y : up.x), acc[f + j][e]); }
                }
            }
            m.in.release(stage, lane);
            fetch(stage + MIX_RING);
        }

        // Stream by stream; a warp passes the other half's stage on.
        if (side) {
            m.in.await(stage);
            m.in.release(stage, lane);
        }
        const mix_stage &streams = m.in.await(stage + side);
        float x[2][16], most[2];
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            #pragma unroll
            for (uint32_t k = 0; k < 16; k++) { x[i][k] = 0.0f; }
            #pragma unroll
            for (uint32_t h = 0; h < HC; h++) {
                const float by = m.low[row[i]].by[h];
                #pragma unroll
                for (uint32_t k = 0; k < 2; k++) {
                    const uint4 v = ((const uint4 *)(streams.s[h].at[row[i]] + c * 16))[k];
                    #pragma unroll
                    for (uint32_t q = 0; q < 4; q++) {
                        const float2 n = open2(part(v, q)), u = open2(part(gain[h][k], q));
                        const float *logit = acc[h * 8 + 4 * k + q] + 2 * i;
                        x[i][8 * k + 2 * q] = fmaf(n.x * by, u.x * sigmoid(logit[0]), x[i][8 * k + 2 * q]);
                        x[i][8 * k + 2 * q + 1] = fmaf(n.y * by, u.y * sigmoid(logit[1]), x[i][8 * k + 2 * q + 1]);
                    }
                }
            }
        }
        m.in.release(stage + side, lane);
        if (!side) {
            fetch(stage + MIX_RING);
            m.in.await(stage + 1);
            m.in.release(stage + 1, lane);
            fetch(stage + 1 + MIX_RING);
        }
        stage += 2;

        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            most[i] = agn::TINY;
            #pragma unroll
            for (uint32_t k = 0; k < 16; k++) { most[i] = fmaxf(most[i], fabsf(x[i][k])); }
            most[i] = fmaxf(most[i], __shfl_xor_sync(~0u, most[i], 1));
            most[i] = fmaxf(most[i], __shfl_xor_sync(~0u, most[i], 2));
            if (!c) { m.peak[side][row[i]] = most[i]; }
        }
        beam_w_consumers_sync();
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            const float peak = fmaxf(m.peak[0][row[i]], m.peak[1][row[i]]), code = 127.0f / peak;
            if (!live[i]) { continue; }
            const uint32_t token = first + t0 + row[i];
            const agn::slot at(to.codes, DIM, token, d);
            at.put(channel, make_uint4(agn::four_codes(x[i], code), agn::four_codes(x[i] + 4, code), agn::four_codes(x[i] + 8, code), agn::four_codes(x[i] + 12, code)));
            if (!side && !c) { at.scale(peak / 127.0f); }
            uint4 *out = (uint4 *)(to.rows + (uint64_t)token * DIM + d * GROUP + channel);
            #pragma unroll
            for (uint32_t k = 0; k < 2; k++) { out[k] = make_uint4(narrow2(x[i] + 8 * k), narrow2(x[i] + 8 * k + 2), narrow2(x[i] + 8 * k + 4), narrow2(x[i] + 8 * k + 6)); }
        }
        beam_w_consumers_sync();                  // peaks are read before the next group's
    }
#else
    __trap();
#endif
}

// Up to FEW rows: the codes of S' with their scales over the rms.
struct few_rows {
    int8_t code[FEW][HC * SPANS][SPAN];
    float scale[FEW][HC * SPANS], by[FEW][HC], low[FEW][LOW];
};

// A row and stream a block.
enum : uint32_t { GATHER_WARPS = DIM / 128 };
__global__ void gather(few_rows *few, cell *state, const bf16 *y, const float *inject, uint32_t first, float eps) {
    __shared__ float squares[GATHER_WARPS];
    const uint32_t i = blockIdx.y, h = blockIdx.x, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, channel = threadIdx.x * 4, token = first + i;
    const float4 was = open4(*(const four *)cell_at(state, token, h, channel));
    float u[4] = {was.x, was.y, was.z, was.w}, square = 0.0f, most = agn::TINY;
    if (y) {
        const float add = inject[(uint64_t)token * HC + h];
        const float4 v = agn::four(y + (uint64_t)token * DIM + channel);
        u[0] += v.x * add, u[1] += v.y * add, u[2] += v.z * add, u[3] += v.w * add;
    }
    *(uint2 *)cell_at(state, token, h, channel) = make_uint2(close2(u[0], u[1]), close2(u[2], u[3]));
    #pragma unroll
    for (uint32_t k = 0; k < 4; k++) {
        square += u[k] * u[k];
        most = fmaxf(most, fabsf(u[k]));
    }
    #pragma unroll
    for (uint32_t k = 8; k; k >>= 1) { most = fmaxf(most, __shfl_xor_sync(lane < 16 ? 0xffffu : 0xffff0000u, most, k)); }
    #pragma unroll
    for (uint32_t k = 16; k; k >>= 1) { square += __shfl_xor_sync(~0u, square, k); }
    const uint32_t span = h * SPANS + channel / SPAN;
    *(uint32_t *)(few->code[i][span] + channel % SPAN) = agn::four_codes(u, 127.0f / most);
    if (!lane) { squares[warp] = square; }
    __syncthreads();
    if (lane % 16) { return; }
    square = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < GATHER_WARPS; k++) { square += squares[k]; }
    const float by = rsqrtf(square / DIM + eps);
    few->scale[i][span] = most / 127.0f * by;
    if (!threadIdx.x) { few->by[i][h] = by; }
}

// Sixteen rows of down a block, its warps a share of the spans each: low, and the injection.
enum : uint32_t { STRIP = 16, FEW_WARPS = 8, AT_ONCE = 4 };   // spans a warp has in flight
__global__ void __launch_bounds__(FEW_WARPS * 32) reduce(few_rows *few, float *inject, const weights *w, uint32_t first, uint32_t rows) {
    __shared__ float parts[FEW_WARPS][FEW][STRIP];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3u, r0 = blockIdx.x * STRIP;
    float acc[4] = {};
    for (uint32_t k = warp; k < HC * SPANS; k += FEW_WARPS * AT_ONCE) {
        uint4 a[AT_ONCE][2], b[AT_ONCE];
        float ws[AT_ONCE][2], ts[AT_ONCE][2];
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) {
            const uint32_t s = k + i * FEW_WARPS;
            const down_span &from = w->down[s];
            #pragma unroll
            for (uint32_t e = 0; e < 2; e++) {
                a[i][e] = *(const uint4 *)(from.code[r0 + 8 * e + g] + c * 16);
                ws[i][e] = from.scale[r0 + 8 * e + g];
                ts[i][e] = few->scale[2 * c + e][s];
            }
            b[i] = *(const uint4 *)(few->code[g][s] + c * 16);
        }
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) {
            uint32_t sum[4] = {agn::ZERO, agn::ZERO, agn::ZERO, agn::ZERO};
            agn::mma(sum, a[i][0].x, a[i][1].x, a[i][0].y, a[i][1].y, b[i].x, b[i].y);
            agn::mma(sum, a[i][0].z, a[i][1].z, a[i][0].w, a[i][1].w, b[i].z, b[i].w);
            #pragma unroll
            for (uint32_t e = 0; e < 4; e++) { acc[e] = fmaf(agn::value(sum[e]), ws[i][e / 2] * ts[i][e % 2], acc[e]); }
        }
    }
    #pragma unroll
    for (uint32_t e = 0; e < 4; e++) { parts[warp][2 * c + e % 2][g + e / 2 * 8] = acc[e]; }
    __syncthreads();
    const uint32_t i = threadIdx.x / STRIP, r = r0 + threadIdx.x % STRIP;
    if (i >= rows || r >= GATES) { return; }
    float all = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < FEW_WARPS; k++) { all += parts[k][i][r - r0]; }
    const float open = 1.0f / (1.0f + expf(-all));
    if (r < LOW) { few->low[i][r] = all * open; }
    else { inject[(uint64_t)(first + i) * HC + r - LOW] = 2.0f * open; }
}

// A group of channels a block: up . low, then x of rows first .. in rows 0 on of `to`.
__global__ void __launch_bounds__(FEW_WARPS * 32) blend(input_of to, const few_rows *few, cell *state, const weights *w, uint32_t first, uint32_t rows) {
    __shared__ __align__(16) int8_t low[FEW][LOW];
    __shared__ float low_scale[FEW][LOW_SPANS];
    __shared__ __align__(16) float logit[HC][FEW][GROUP];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3u, d = blockIdx.x;
    const bool live = warp < rows;
    // A warp ends with a row; its streams are on their way from here.
    uint2 s[HC] = {}, gain[HC];
    float by[HC] = {};
    #pragma unroll
    for (uint32_t h = 0; h < HC; h++) {
        const uint32_t channel = d * GROUP + lane * 4;
        gain[h] = *(const uint2 *)(w->gain + h * DIM + channel);
        if (live) {
            s[h] = *(const uint2 *)cell_at(state, first + warp, h, channel);
            by[h] = few->by[warp][h];
        }
    }
    #pragma unroll
    for (uint32_t k = 0; k < LOW_SPANS; k++) {
        const float2 v = live ? *(const float2 *)(few->low[warp] + k * SPAN + 2 * lane) : make_float2(0.0f, 0.0f);
        float most = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), agn::TINY);
        #pragma unroll
        for (uint32_t i = 16; i; i >>= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, i)); }
        low[warp][k * SPAN + 2 * lane] = (int8_t)__float2int_rn(v.x * (127.0f / most));
        low[warp][k * SPAN + 2 * lane + 1] = (int8_t)__float2int_rn(v.y * (127.0f / most));
        if (!lane) { low_scale[warp][k] = most / 127.0f; }
    }
    __syncthreads();

    // Rows warp * 16 .. of each stream's 128, as the M of the products.
    #pragma unroll
    for (uint32_t h0 = 0; h0 < HC; h0 += 2) {
        uint4 a[2][LOW_SPANS][2];
        float ws[2][LOW_SPANS][2];
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            #pragma unroll
            for (uint32_t k = 0; k < LOW_SPANS; k++) {
                #pragma unroll
                for (uint32_t e = 0; e < 2; e++) {
                    const uint32_t r = (h0 + h) * GROUP + warp * 16 + 8 * e + g;
                    a[h][k][e] = *(const uint4 *)(w->up[d][k].code[r] + c * 16);
                    ws[h][k][e] = w->up[d][k].scale[r];
                }
            }
        }
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            float acc[4] = {};
            #pragma unroll
            for (uint32_t k = 0; k < LOW_SPANS; k++) {
                const uint4 b = *(const uint4 *)(low[g] + k * SPAN + c * 16);
                uint32_t sum[4] = {agn::ZERO, agn::ZERO, agn::ZERO, agn::ZERO};
                agn::mma(sum, a[h][k][0].x, a[h][k][1].x, a[h][k][0].y, a[h][k][1].y, b.x, b.y);
                agn::mma(sum, a[h][k][0].z, a[h][k][1].z, a[h][k][0].w, a[h][k][1].w, b.z, b.w);
                #pragma unroll
                for (uint32_t e = 0; e < 4; e++) { acc[e] = fmaf(agn::value(sum[e]), ws[h][k][e / 2] * low_scale[2 * c + e % 2][k], acc[e]); }
            }
            #pragma unroll
            for (uint32_t e = 0; e < 4; e++) { logit[h0 + h][2 * c + e % 2][up_channel(warp * 16 + e / 2 * 8 + g)] = acc[e]; }
        }
    }
    __syncthreads();
    if (!live) { return; }

    float x[4] = {}, most = agn::TINY;
    #pragma unroll
    for (uint32_t h = 0; h < HC; h++) {
        const float4 l = *(const float4 *)(logit[h][warp] + lane * 4);
        const float2 n[2] = {open2(s[h].x), open2(s[h].y)}, v[2] = {open2(gain[h].x), open2(gain[h].y)};
        x[0] += n[0].x * v[0].x * by[h] / (1.0f + expf(-l.x));
        x[1] += n[0].y * v[0].y * by[h] / (1.0f + expf(-l.y));
        x[2] += n[1].x * v[1].x * by[h] / (1.0f + expf(-l.z));
        x[3] += n[1].y * v[1].y * by[h] / (1.0f + expf(-l.w));
    }
    #pragma unroll
    for (uint32_t k = 0; k < 4; k++) { most = fmaxf(most, fabsf(x[k])); }
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, i)); }
    const agn::slot at(to.codes, DIM, warp, d);
    at.put(lane * 4, agn::four_codes(x, 127.0f / most));
    if (!lane) { at.scale(most / 127.0f); }
    agn::store(to.rows + (uint64_t)warp * DIM + d * GROUP + lane * 4, x);
}

/* F32 rows of four streams, `stream` values apart, into tokens `first` on and
 * S' of them out again, for a writer and a reader outside the visits. */
__global__ void stow(cell *state, const float *from, uint32_t row, uint32_t stream, uint32_t first) {
    const uint32_t t = blockIdx.y, d = (blockIdx.x * blockDim.x + threadIdx.x) * 4, h = d / DIM;
    const float4 v = *(const float4 *)(from + (uint64_t)t * row + h * stream + d % DIM);
    *(four *)cell_at(state, first + t, h, d % DIM) = make_uint2(close2(v.x, v.y), close2(v.z, v.w));
}
__global__ void unfold(float *to, cell *state, const bf16 *y, const float *inject, uint32_t first) {
    const uint32_t t = blockIdx.y, d = (blockIdx.x * blockDim.x + threadIdx.x) * 4, h = d / DIM;
    const float4 was = open4(*(const four *)cell_at(state, first + t, h, d % DIM)), out = agn::four(y + (uint64_t)(first + t) * DIM + d % DIM);
    const float by = inject[(uint64_t)(first + t) * HC + h];
    *(float4 *)(to + (uint64_t)t * WIDTH + d) = make_float4(fmaf(out.x, by, was.x), fmaf(out.y, by, was.y), fmaf(out.z, by, was.z), fmaf(out.w, by, was.w));
}

}  // namespace agh

#endif
