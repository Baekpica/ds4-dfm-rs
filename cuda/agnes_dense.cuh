#ifndef DS4_AGNES_DENSE_CUH
#define DS4_AGNES_DENSE_CUH

#include "beam_mma8w.cuh"

/* Agnes-3.1-Pro's dense matrices. Q8_0 keeps a scale for every 32 columns
 * between the codes. Loading repacks a matrix in place, 128 rows a tile, so
 * that a tile reads front to back and S8 products run 128 columns before a
 * scale applies:
 *
 *   tile: [stage of 64 columns][128 rows][64 codes] [group of 128 columns][128 rows, F32]
 *
 * One scale for four rounds a weight by another 0.7 %; Q8_0 itself rounded
 * by 0.6 %. Inputs are S8 with a scale per token and group, in tiles of 256
 * tokens that bulk copies read a stage at a time:
 *
 *   [stage]{ [256 tokens][64 codes] [128 scales: the group's first or last 128 tokens] } */
namespace agn {

enum : uint32_t {
    ROWS = 128, GROUP = 128, STAGE = 64, TOKENS = 256,
    WARPS = 8, THREADS = WARPS * 32, FRAGS = TOKENS / 8,
    STAGES = 5, TURN = 4,                         // stages in flight; fragments whose products interleave
    BLOCK = 32, BLOCK_BYTES = 34,                 // Q8_0
};
static constexpr float TINY = 1e-20f;             // a group of zeros keeps a scale

// Four neighbours of a row, either form.
__device__ __forceinline__ float4 four(const float *x) { return *(const float4 *)x; }
__device__ __forceinline__ float4 four(const __nv_bfloat16 *x) {
    const uint2 v = *(const uint2 *)x;
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}
__device__ __forceinline__ void store(float *to, const float (&v)[4]) { *(float4 *)to = make_float4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ void store(__nv_bfloat16 *to, const float (&v)[4]) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
    *(uint2 *)to = make_uint2(*(const uint32_t *)&a, *(const uint32_t *)&b);
}

struct stage { int8_t code[TOKENS][STAGE]; float scale[TOKENS / 2]; };

__host__ __device__ __forceinline__ uint64_t tile_bytes(uint32_t in) { return (uint64_t)ROWS * (in + in / GROUP * sizeof(float)); }
__host__ __device__ __forceinline__ uint64_t packed_bytes(uint32_t in, uint32_t out) { return out / ROWS * tile_bytes(in); }
__host__ __device__ __forceinline__ uint64_t input_stages(uint32_t in, uint32_t rows) { return (uint64_t)((rows + TOKENS - 1) / TOKENS) * (in / STAGE); }

// Where a token's codes and scale of a group go; `in` columns a token.
struct slot {
    stage *at;
    uint32_t t;
    __device__ __forceinline__ slot(stage *x, uint32_t in, uint32_t token, uint32_t group)
        : at(x + (uint64_t)(token / TOKENS) * (in / STAGE) + 2 * group), t(token % TOKENS) {}
    template <class T> __device__ __forceinline__ void put(uint32_t column, T codes) const { *(T *)(at[column / STAGE].code[t] + column % STAGE) = codes; }
    __device__ __forceinline__ void scale(float v) const { at[t / (TOKENS / 2)].scale[t % (TOKENS / 2)] = v; }
};

// A group of a tile a block, a row a thread.
__global__ void pack(uint8_t *to, const uint8_t *from, uint32_t in) {
    const uint32_t tile = blockIdx.x, group = blockIdx.y, r = threadIdx.x;
    const uint8_t *blocks = from + ((uint64_t)(tile * ROWS + r) * (in / BLOCK) + group * (GROUP / BLOCK)) * BLOCK_BYTES;
    float most = 0.0f, scale[GROUP / BLOCK];
    for (uint32_t b = 0; b < GROUP / BLOCK; b++) {
        scale[b] = __half2float(*(const __half *)(blocks + b * BLOCK_BYTES));
        for (uint32_t i = 0; i < BLOCK; i++) { most = fmaxf(most, fabsf((float)(int8_t)blocks[b * BLOCK_BYTES + 2 + i] * scale[b])); }
    }
    const float by = 127.0f / fmaxf(most, TINY);
    uint8_t *mine = to + tile * tile_bytes(in);
    for (uint32_t b = 0; b < GROUP / BLOCK; b++) {
        uint8_t *row = mine + ((2 * group + b / 2) * ROWS + r) * STAGE + b % 2 * BLOCK;
        for (uint32_t i = 0; i < BLOCK; i++) { row[i] = (uint8_t)__float2int_rn((float)(int8_t)blocks[b * BLOCK_BYTES + 2 + i] * scale[b] * by); }
    }
    ((float *)(mine + (uint64_t)ROWS * in))[group * ROWS + r] = fmaxf(most, TINY) / 127.0f;
}

__device__ __forceinline__ uint32_t four_codes(const float *v, float by) {
    uint32_t word = 0;
    #pragma unroll
    for (uint32_t i = 0; i < 4; i++) { word |= (uint32_t)(__float2int_rn(v[i] * by) & 255) << 8 * i; }
    return word;
}

/* A group's 128 values, N a lane over 128 / N neighbouring lanes, to codes:
 * 127 at the peak. */
template <uint32_t N> __device__ __forceinline__ void encode_group(const slot &to, const float (&v)[N], uint32_t lane) {
    constexpr uint32_t LANES = GROUP / N;
    const uint32_t i0 = lane % LANES, mates = (LANES == 32 ? ~0u : (1u << LANES % 32) - 1u) << lane / LANES * LANES;
    float most = TINY;
    #pragma unroll
    for (uint32_t i = 0; i < N; i++) { most = fmaxf(most, fabsf(v[i])); }
    #pragma unroll
    for (uint32_t i = LANES / 2; i; i >>= 1) { most = fmaxf(most, __shfl_xor_sync(mates, most, i)); }
    const float by = 127.0f / most;
    #pragma unroll
    for (uint32_t j = 0; j < N; j += 4) { to.put(i0 * N + j, four_codes(v + j, by)); }
    if (!i0) { to.scale(most / 127.0f); }
}

// Rows to encode: eight values from a flat index.
template <class T> __device__ __forceinline__ void read(const T *x, uint64_t at, float (&v)[8]) {
    const float4 w[2] = {four(x + at), four(x + at + 4)};
    #pragma unroll
    for (uint32_t j = 0; j < 2; j++) {
        v[4 * j] = w[j].x;
        v[4 * j + 1] = w[j].y;
        v[4 * j + 2] = w[j].z;
        v[4 * j + 3] = w[j].w;
    }
}
struct glu { const __nv_bfloat16 *gate, *up; };
__device__ __forceinline__ void read(const glu &x, uint64_t at, float (&v)[8]) {
    float gate[8];
    read(x.gate, at, gate);
    read(x.up, at, v);
    #pragma unroll
    for (uint32_t j = 0; j < 8; j++) { v[j] *= gate[j] / (1.0f + expf(-gate[j])); }
}

// Rows of `in` values to input tiles: a token and two groups a warp at a time.
template <class ROWS_OF> __global__ void encode(stage *to, ROWS_OF x, uint32_t in, uint32_t rows) {
    const uint32_t lane = threadIdx.x & 31u, warps = blockDim.x / 32, pairs = (in / GROUP + 1) / 2;
    for (uint32_t i = blockIdx.x * warps + threadIdx.x / 32; i < rows * pairs; i += gridDim.x * warps) {
        const uint32_t t = i / pairs, group = i % pairs * 2 + lane / 16;
        if (group >= in / GROUP) { continue; }
        float v[8];
        read(x, (uint64_t)t * in + group * GROUP + lane % 16 * 8, v);
        encode_group(slot(to, in, t, group), v, lane);
    }
}

struct room {
    stage x[STAGES];                              // then rows of y
    uint64_t full[STAGES], empty[STAGES];
};
static_assert(sizeof(room) <= 101376);

__device__ __forceinline__ void mma(uint32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Sums start at the bits of 1.5 * 2^23, where an integer step is a step of one: 128 products of codes stay within.
static constexpr uint32_t ZERO = 0x4B400000u;
__device__ __forceinline__ float value(uint32_t sum) { return __uint_as_float(sum) - 12582912.0f; }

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
enum nesting : uint32_t { TOKENS_INSIDE, ROWS_INSIDE };   // what neighbouring blocks differ in: the larger operand stays outside

/* y = W x: a tile of weights by a tile of tokens. A warp takes sixteen rows
 * for all tokens; lane (g, c) holds rows g and g + 8 at columns 16c .. 16c + 15
 * of a stage. */
template <class OUT>
__global__ void __launch_bounds__(THREADS, 1) project(OUT *y, const uint8_t *w, const stage *x,
                                                      uint32_t in, uint32_t out, uint32_t rows, nesting nest) {
#if __CUDA_ARCH__ >= 900
    extern __shared__ __align__(16) uint8_t memory[];
    room &m = *(room *)memory;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3u;
    const uint32_t tile = nest == TOKENS_INSIDE ? blockIdx.y : blockIdx.x, first = (nest == TOKENS_INSIDE ? blockIdx.x : blockIdx.y) * TOKENS;
    const uint32_t live = min((uint32_t)TOKENS, rows - first), frags = (live + 7) / 8, stages = in / STAGE;
    const uint8_t *mine = w + tile * tile_bytes(in);
    const float *scales = (const float *)(mine + (uint64_t)ROWS * in);
    if (!threadIdx.x) {
        for (uint32_t s = 0; s < STAGES; s++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(m.full + s)), "r"(1u) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(m.empty + s)), "r"((uint32_t)WARPS) : "memory");
        }
    }
    __syncthreads();

    const auto fetch = [&](uint32_t s) {          // inputs of stage s, by one lane
        if (threadIdx.x || s >= stages) { return; }
        const uint32_t at = s % STAGES;
        if (s >= STAGES) { beam_w_wait(m.empty + at, (s / STAGES - 1) & 1u); }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(beam_w_smem(m.full + at)), "r"((uint32_t)sizeof(stage)) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
            "r"(beam_w_smem(m.x + at)), "l"(x + (uint64_t)(first / TOKENS) * stages + s), "r"((uint32_t)sizeof(stage)), "r"(beam_w_smem(m.full + at)) : "memory");
    };
    uint4 a[2][2], next[2][2];                    // by stage of a group and by row
    float2 by, next_by;
    const auto load = [&](uint32_t s) {
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) { next[i][h] = *(const uint4 *)(mine + ((s + i) * ROWS + warp * 16 + 8 * h + g) * STAGE + c * 16); }
        }
        next_by = make_float2(scales[s / 2 * ROWS + warp * 16 + g], scales[s / 2 * ROWS + warp * 16 + g + 8]);
        // A warp's 1 KiB of both stages two groups on.
        if (!(lane & 1u) && s + 4 < stages) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(mine + ((s + 4 + lane / 16) * ROWS + warp * 16) * STAGE + lane % 16 / 2 * 128));
        }
    };

    float acc[FRAGS][4];
    #pragma unroll
    for (uint32_t f = 0; f < FRAGS; f++) { acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.0f; }
    for (uint32_t s = 0; s + 1 < STAGES; s++) { fetch(s); }
    load(0);
    for (uint32_t s = 0; s < stages; s += 2) {
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) { a[i][h] = next[i][h]; }
        }
        by = next_by;
        if (s + 2 < stages) { load(s + 2); }
        const uint32_t at[2] = {s % STAGES, (s + 1) % STAGES};
        beam_w_wait(m.full + at[0], s / STAGES & 1u);
        beam_w_wait(m.full + at[1], (s + 1) / STAGES & 1u);
        #pragma unroll
        for (uint32_t f = 0; f < FRAGS; f += TURN) {
            if (f >= frags) { break; }
            uint32_t sum[TURN][4];
            #pragma unroll
            for (uint32_t h = 0; h < TURN; h++) { sum[h][0] = sum[h][1] = sum[h][2] = sum[h][3] = ZERO; }
            #pragma unroll
            for (uint32_t i = 0; i < 2; i++) {
                uint4 b[TURN];
                #pragma unroll
                for (uint32_t h = 0; h < TURN; h++) { b[h] = *(const uint4 *)(m.x[at[i]].code[8 * (f + h) + g] + c * 16); }
                #pragma unroll
                for (uint32_t h = 0; h < TURN; h++) { mma(sum[h], a[i][0].x, a[i][1].x, a[i][0].y, a[i][1].y, b[h].x, b[h].y); }
                #pragma unroll
                for (uint32_t h = 0; h < TURN; h++) { mma(sum[h], a[i][0].z, a[i][1].z, a[i][0].w, a[i][1].w, b[h].z, b[h].w); }
            }
            #pragma unroll
            for (uint32_t h = 0; h < TURN; h++) {
                const float2 t = *(const float2 *)(m.x[at[(f + h) / (FRAGS / 2)]].scale + 8 * ((f + h) % (FRAGS / 2)) + 2 * c);
                acc[f + h][0] = fmaf(value(sum[h][0]), by.x * t.x, acc[f + h][0]);
                acc[f + h][1] = fmaf(value(sum[h][1]), by.x * t.y, acc[f + h][1]);
                acc[f + h][2] = fmaf(value(sum[h][2]), by.y * t.x, acc[f + h][2]);
                acc[f + h][3] = fmaf(value(sum[h][3]), by.y * t.y, acc[f + h][3]);
            }
        }
        __syncwarp();
        if (!lane) {
            beam_w_arrive(m.empty + at[0]);
            beam_w_arrive(m.empty + at[1]);
        }
        fetch(s + STAGES - 1);
        fetch(s + STAGES);
    }

    // Rows gather in shared memory for stores of sixteen bytes: as many tokens at once as it holds.
    constexpr uint32_t HELD = sizeof(OUT) == 2 ? TOKENS : TOKENS / 2, EACH = sizeof(uint4) / sizeof(OUT);
    static_assert(sizeof(OUT) * HELD * ROWS <= sizeof(m.x));
    OUT *held = (OUT *)memory;
    #pragma unroll
    for (uint32_t t0 = 0; t0 < TOKENS; t0 += HELD) {
        if (t0 >= live) { break; }
        __syncthreads();
        #pragma unroll
        for (uint32_t f = 0; f < HELD / 8; f++) {
            if (t0 / 8 + f >= frags) { break; }
            #pragma unroll
            for (uint32_t e = 0; e < 4; e++) { held[(8 * f + 2 * c + e % 2) * ROWS + warp * 16 + g + e / 2 * 8] = (OUT)acc[t0 / 8 + f][e]; }
        }
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < min(HELD, live - t0) * (ROWS / EACH); i += THREADS) {
            const uint32_t t = i / (ROWS / EACH), r = i % (ROWS / EACH) * EACH;
            *(uint4 *)(y + (uint64_t)(first + t0 + t) * out + tile * ROWS + r) = *(const uint4 *)(held + t * ROWS + r);
        }
    }
#else
    __trap();                                     // bulk copies need sm_90
#endif
}

/* y = W x of up to eight rows, for a few matrices at once. The weights' way
 * from DRAM is all there is to wait for: a block takes sixteen rows of a W,
 * its warps a share of their groups each, so that small matrices also reach
 * every SM. */
enum : uint32_t { STRIP = 16, FEW = 8, MATRICES = 4, NARROW_WARPS = 8, AT_ONCE = 2 };   // groups a warp has in flight
template <class OUT> struct product { OUT *y; const uint8_t *w; uint32_t out; };
template <class OUT> struct products {
    product<OUT> of[MATRICES];
    uint32_t strips() const { return (of[0].out + of[1].out + of[2].out + of[3].out) / STRIP; }
};
template <class OUT>
__global__ void __launch_bounds__(NARROW_WARPS * 32) narrow(products<OUT> list, const stage *x, uint32_t in, uint32_t rows) {
    __shared__ float part[NARROW_WARPS][FEW][STRIP];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3u;
    uint32_t strip = blockIdx.x;
    product<OUT> to = list.of[0];
    bool found = false;
    #pragma unroll
    for (uint32_t n = 0; n + 1 < MATRICES; n++) {
        const uint32_t past = list.of[n].out / STRIP;
        found = found || strip < past;
        if (found) { continue; }
        strip -= past;
        to = list.of[n + 1];
    }
    const uint32_t tile = strip / (ROWS / STRIP), row = strip % (ROWS / STRIP) * STRIP, groups = in / GROUP;
    const uint8_t *mine = to.w + tile * tile_bytes(in);
    const float *scales = (const float *)(mine + (uint64_t)ROWS * in);
    float acc[4] = {};
    for (uint32_t k = warp; k < groups; k += NARROW_WARPS * AT_ONCE) {
        uint4 a[AT_ONCE][2][2], b[AT_ONCE][2];    // by stage of a group and by row
        float2 by[AT_ONCE], t[AT_ONCE];
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) {
            const uint32_t group = min(k + i * NARROW_WARPS, groups - 1);
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                #pragma unroll
                for (uint32_t r = 0; r < 2; r++) { a[i][h][r] = *(const uint4 *)(mine + ((2 * group + h) * ROWS + row + 8 * r + g) * STAGE + c * 16); }
                b[i][h] = *(const uint4 *)(x[2 * group + h].code[g] + c * 16);
            }
            by[i] = k + i * NARROW_WARPS < groups ? make_float2(scales[group * ROWS + row + g], scales[group * ROWS + row + g + 8]) : make_float2(0.0f, 0.0f);
            t[i] = *(const float2 *)(x[2 * group].scale + 2 * c);
        }
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) {
            uint32_t sum[4] = {ZERO, ZERO, ZERO, ZERO};
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                mma(sum, a[i][h][0].x, a[i][h][1].x, a[i][h][0].y, a[i][h][1].y, b[i][h].x, b[i][h].y);
                mma(sum, a[i][h][0].z, a[i][h][1].z, a[i][h][0].w, a[i][h][1].w, b[i][h].z, b[i][h].w);
            }
            #pragma unroll
            for (uint32_t e = 0; e < 4; e++) { acc[e] = fmaf(value(sum[e]), (e < 2 ? by[i].x : by[i].y) * (e % 2 ? t[i].y : t[i].x), acc[e]); }
        }
    }
    #pragma unroll
    for (uint32_t e = 0; e < 4; e++) { part[warp][2 * c + e % 2][g + e / 2 * 8] = acc[e]; }
    __syncthreads();
    if (threadIdx.x < rows * STRIP) {
        const uint32_t i = threadIdx.x / STRIP, r = threadIdx.x % STRIP;
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < NARROW_WARPS; k++) { sum += part[k][i][r]; }
        to.y[(uint64_t)i * to.out + tile * ROWS + row + r] = (OUT)sum;
    }
}

/* The same for a small BF16 matrix and F32 products: four rows of W a block,
 * eight columns a thread. */
enum : uint32_t { LINES = 4, COLUMNS = 8 };
__global__ void narrow_bf16(float *y, const __nv_bfloat16 *w, const __nv_bfloat16 *x, uint32_t in, uint32_t out, uint32_t rows) {
    extern __shared__ float part[];               // [warp][row of x][row of W]
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, warps = blockDim.x / 32, at = threadIdx.x * COLUMNS, line = blockIdx.x * LINES;
    float a[LINES][COLUMNS], b[COLUMNS];
    #pragma unroll
    for (uint32_t r = 0; r < LINES; r++) { read(w, (uint64_t)(line + r) * in + at, a[r]); }
    for (uint32_t i = 0; i < rows; i++) {
        read(x, (uint64_t)i * in + at, b);
        #pragma unroll
        for (uint32_t r = 0; r < LINES; r++) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t k = 0; k < COLUMNS; k++) { sum = fmaf(a[r][k], b[k], sum); }
            #pragma unroll
            for (uint32_t k = 16; k; k >>= 1) { sum += __shfl_xor_sync(~0u, sum, k); }
            if (!lane) { part[(warp * rows + i) * LINES + r] = sum; }
        }
    }
    __syncthreads();
    if (threadIdx.x >= rows * LINES) { return; }
    float sum = 0.0f;
    for (uint32_t k = 0; k < warps; k++) { sum += part[k * rows * LINES + threadIdx.x]; }
    y[(uint64_t)(threadIdx.x / LINES) * out + line + threadIdx.x % LINES] = sum;
}

}  // namespace agn

#endif
