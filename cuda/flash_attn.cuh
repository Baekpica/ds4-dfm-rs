#ifndef DS4_FLASH_ATTN_CUH
#define DS4_FLASH_ATTN_CUH

#include "xing41_fa8.cuh"
#include "flash_dense.cuh"

/* DeepSeek V4 Flash attention over a long run of one sequence.
 *
 * 64 heads share one 512-wide row per position as key and value: 448 channels
 * the cache stores in E4M3 at a power-of-two scale per 64, then 64 rotary ones
 * it keeps wide. A token attends to the last 128 rows, itself included, to its
 * compressed rows (the indexer's 512 picks, or every one it may see) and to a
 * sink per head.
 *
 * `tile` runs one token's 64 heads per block over its own keys:
 *
 *        warp 0..3               warp 4..7          heads 16g..16g+15 in warps g, g+4
 *   [ 224 E4M3 | 32 F16 ]   [ 224 E4M3 | 32 F16 ]   the channels a warp owns
 *
 * A warp scores its channels, adds the other half's scores, and multiplies the
 * probabilities by its channels: nothing is read twice across tokens, whose
 * picks differ. Q is normalised and turned here, O is turned back, so neither
 * makes another round trip through memory.
 *
 * Q comes and O leaves in 8 bits: as F32 and F16 they were 805 MB for 4,096
 * tokens, 3.3 ms at DRAM's rate, more than the products take.
 *
 * Arithmetic: `pack_*` moves the cache's codes to one scale per layer, exact
 * for all but the smallest codes (scales are powers of two). Q's E4M3 codes
 * have one scale for the run, which its RMS norm cancels; its rotary channels
 * widen to turn. The softmax's P rounds at 1/256; the 448 channels divide by
 * the sum of the rounded P, the rotary ones, F16 throughout, by the exact sum.
 * Scores, softmax and O accumulate in F32. O rounds to S8, a scale per 128
 * channels, for flash_out::project. */
namespace flash_attn {

using xing_fa8::e4m3x4;
using xing_fa8::ldsm8t;
using xing_fa8::mma8;
using tail_elem = glmvq_fa_elem<__half>;

enum : uint32_t {
    HEADS = 64,
    DIM = 512,
    ROPE = 64,
    NOPE = DIM - ROPE,
    WINDOW = 128,
    TOP = 512,
    KEYS = 32,  // per tile
    BLOCK = 128,  // channels of O under one scale
    WARPS = 8,
    THREADS = WARPS * 32,
    STEPS = NOPE / 2 / 32,                  // k32 products over a warp's codes
    TAIL_ROW = ROPE * sizeof(__half),
    KV_ROW = NOPE + TAIL_ROW,               // working copy of a cached row
    CODE_ROW = DIM,                         // 28 chunks in 32: chunk ^ (key & 7) stays inside
    PACKED_ROW = NOPE + ROPE * sizeof(float),  // the cache's compressed row, scales apart
    PACKED_SCALES = NOPE / 64,
    NONE = GLMVQ_FA_NONE,
};
static_assert(TAIL_ROW == uint32_t(L31_FA_PE_ROW) && KEYS == uint32_t(GLMVQ_FA_KEYS) && WINDOW % KEYS == 0);

static constexpr float P_RANGE = 256.0f;
static constexpr float BIAS = 12582912.0f;  // 1.5 x 2^23: added to it, a float rounds to a whole number in the low bits
static constexpr uint32_t E4M3_ONES = 0x38383838u;

struct shared {
    uint8_t code[2][KEYS * CODE_ROW], tail[2][KEYS * TAIL_ROW];
    float part[WARPS][16 * KEYS];
    float square[WARPS][16], peak[WARPS][16][DIM / BLOCK];
    uint32_t top[TOP], key[2][KEYS];
};
static_assert(sizeof(shared) <= 101376, "one block per SM");

// Where a run's keys lie. raw[0] is WINDOW - 1 positions before its first token.
struct keys {
    const uint8_t *raw, *comp;  // KV_ROW bytes a row
    const int32_t *top;         // TOP picks per token, or null: every row it may see
    uint32_t first_raw;         // raw rows below hold nothing
    uint32_t n_comp, ratio;
    uint32_t seen;              // a token at p sees (p + seen) / ratio compressed rows
};

__device__ __forceinline__ uint32_t code_at(uint32_t key, uint32_t chunk) {
    return key * CODE_ROW + ((chunk ^ (key & 7u)) << 4);
}

__device__ __forceinline__ void quad_max(float &v) {
    v = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
    v = fmaxf(v, __shfl_xor_sync(~0u, v, 2));
}

__device__ __forceinline__ void quad_sum(float &v) {
    v += __shfl_xor_sync(~0u, v, 1);
    v += __shfl_xor_sync(~0u, v, 2);
}

__device__ __forceinline__ uint32_t half2_bits(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *(const uint32_t *)&v;
}

/* The value of a code of 1 for a block of channels with this peak, in a group
 * of heads with this sum of squares: a BF16 number, rounded up. */
__device__ __forceinline__ float s8_unit(float peak, float squares) {
    const float v = fmaxf(fmaxf(peak / flash_dense::S8_TOP, sqrtf(squares) / flash_dense::S8_NORM), 1e-20f);
    return __uint_as_float((__float_as_uint(v) + 0xffffu) & 0xffff0000u);
}

/* heads: S8 [token][head][channel]; scales: BF16 [token][head][block], the
 * value of a code of 1. q: E4M3 codes; eps in their units. */
__global__ void __launch_bounds__(THREADS, 1) tile(
        int8_t *heads, uint16_t *scales, const uint8_t *q, const float *sinks, const float2 *turn, keys kv,
        uint32_t pos0, float unit, float eps) {
    extern __shared__ __align__(16) uint8_t bytes[];
    shared &s = *reinterpret_cast<shared *>(bytes);

    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t r = lane >> 2, q4 = lane & 3u, group = warp & 3u, half = warp >> 2;
    const uint32_t row = blockIdx.x, head0 = group * 16, other = group + 4 * (half ^ 1u);
    const uint32_t visible = kv.ratio ? min((pos0 + row + kv.seen) / kv.ratio, kv.n_comp) : 0;
    const uint32_t slots = WINDOW + (kv.top ? (visible ? TOP : 0) : visible);
    const uint32_t tiles = (slots + KEYS - 1) / KEYS;
    const uint32_t first = kv.first_raw > row ? (kv.first_raw - row) / KEYS : 0;
    const float2 *cs = turn + (uint64_t)row * (ROPE / 2);  // (cos, -sin): turns back

    auto meet = [&] { asm volatile("bar.sync %0, %1;" :: "r"(1 + group), "r"(64) : "memory"); };

    /* Q: this warp's channels of heads r and r + 8. Its codes are A fragments
     * as they lie, and B ones of heads 8h..8h+7: the diagonal of that product
     * is the heads' squares. */
    const uint8_t *src = q + ((uint64_t)row * HEADS + head0 + r) * DIM;
    uint32_t qa[STEPS][4], qt[2][4];
    float gain[2];  // code products to scores, base 2
    {
        float square[2][4] = {};
        #pragma unroll
        for (uint32_t k = 0; k <= STEPS; k++) {
            const uint32_t from = k < STEPS ? (half * STEPS + k) * 32 : NOPE + half * 32;
            uint32_t a[4];
            #pragma unroll
            for (uint32_t f = 0; f < 4; f++) {
                a[f] = *(const uint32_t *)(src + (f & 1u) * 8 * DIM + from + 16 * (f >> 1) + 4 * q4);
                if (k < STEPS) { qa[k][f] = a[f]; }
            }
            mma8(square[0], a, a[0], a[2]);
            mma8(square[1], a, a[1], a[3]);
        }
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            const float v = __shfl_sync(~0u, square[h][2 * h + (r & 1u)], (lane & ~3u) | r >> 1);
            if (!q4) { s.square[warp][r + 8 * h] = v; }
        }
        meet();

        constexpr float log2e = 1.4426950408889634f;
        const float root = log2e / sqrtf((float)DIM);
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            const float norm = rsqrtf((s.square[warp][r + 8 * h] + s.square[other][r + 8 * h]) / DIM + eps) * root;
            gain[h] = norm * unit;
            #pragma unroll
            for (uint32_t k = 0; k < 2; k++) {
                #pragma unroll
                for (uint32_t f = h; f < 4; f += 2) {
                    const float2 v = flash_dense::wide2(*(const uint16_t *)(src + h * 8 * DIM + NOPE + (half * 2 + k) * 16 +
                        8 * (f >> 1) + 2 * q4));
                    const float2 c = cs[(half * 2 + k) * 8 + 4 * (f >> 1) + q4];
                    const float a = v.x * norm, b = v.y * norm;
                    qt[k][f] = half2_bits(a * c.x + b * c.y, b * c.x - a * c.y);
                }
            }
        }
    }

    // Warp w brings a tile's keys 4w..4w+3; lane i names the i-th, and all copy it.
    constexpr uint32_t mine = KEYS / WARPS;
    const auto name = [&](uint32_t t, uint32_t buf) {
        uint32_t id = NONE;
        if (lane < mine) {
            const uint32_t slot = t * KEYS + warp * mine + lane;
            if (t < WINDOW / KEYS) {
                id = row + slot >= kv.first_raw ? row + slot : NONE;
            } else {
                id = kv.top ? s.top[slot - WINDOW] : slot - WINDOW;
                if (id >= visible) { id = NONE; }  // an empty pick is -1
            }
            s.key[buf][warp * mine + lane] = id;
        }
        return id;
    };
    const auto copy = [&](uint32_t t, uint32_t buf, uint32_t id, uint32_t i) {
        const uint32_t slot = warp * mine + i, k = __shfl_sync(~0u, id, i);
        const uint32_t size = k == NONE ? 0 : 16;
        const uint8_t *from = (t < WINDOW / KEYS ? kv.raw : kv.comp) + (uint64_t)(k == NONE ? 0 : k) * KV_ROW;
        if (lane < NOPE / 16) { glmvq_fa_copy(s.code[buf] + code_at(slot, lane), from + lane * 16, size); }
        if (lane < TAIL_ROW / 16) { glmvq_fa_copy(s.tail[buf] + l31_fa_pe_swz(slot, lane), from + NOPE + lane * 16, size); }
    };

    // The sink is the first key: weight 1, no value.
    float o[4 * STEPS + 4][4] = {}, sum8[4] = {P_RANGE, P_RANGE, P_RANGE, P_RANGE};
    float (*ot)[4] = o + 4 * STEPS;                      // rotary channels
    float m[2], l[2];
    #pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
        m[h] = sinks[head0 + r + 8 * h] * 1.4426950408889634f;
        l[h] = q4 ? 0.0f : 1.0f;
    }

    // Picks land with the first tile; the first compressed tile is issued after it.
    if (kv.top && tid < TOP / 4) { glmvq_fa_copy(s.top + 4 * tid, kv.top + (uint64_t)row * TOP + 4 * tid, 16); }
    const uint32_t opening = name(first, 0);
    #pragma unroll
    for (uint32_t i = 0; i < mine; i++) { copy(first, 0, opening, i); }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (uint32_t t = first; t < tiles; t++) {
        const uint32_t buf = (t - first) & 1u, mat = lane >> 3;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const bool more = t + 1 < tiles;
        const uint32_t next = more ? name(t + 1, buf ^ 1u) : NONE;
        const uint8_t *code = s.code[buf], *tail = s.tail[buf];

        float x[4][4] = {};
        #pragma unroll
        for (uint32_t k = 0; k < STEPS; k++) {
            #pragma unroll
            for (uint32_t j = 0; j < 4; j += 2) {
                uint32_t b[4];
                glmvq_fa_ldsm4(b, code + code_at((j + (mat >> 1)) * 8 + (lane & 7u), (half * STEPS + k) * 2 + (mat & 1u)), false);
                mma8(x[j], qa[k], b[0], b[1]);
                mma8(x[j + 1], qa[k], b[2], b[3]);
            }
            // All at once, the copies would hold the warp until the memory pipe took them.
            if (more && k % 2) { copy(t + 1, buf ^ 1u, next, k / 2); }
        }
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            x[j][0] *= gain[0]; x[j][1] *= gain[0]; x[j][2] *= gain[1]; x[j][3] *= gain[1];
        }
        #pragma unroll
        for (uint32_t k = 0; k < 2; k++) {
            #pragma unroll
            for (uint32_t j = 0; j < 4; j += 2) {
                uint32_t b[4];
                glmvq_fa_ldsm4(b, tail + l31_fa_pe_swz((j + (mat >> 1)) * 8 + (lane & 7u), (half * 2 + k) * 2 + (mat & 1u)), false);
                tail_elem::mma(x[j], qt[k], b[0], b[1]);
                tail_elem::mma(x[j + 1], qt[k], b[2], b[3]);
            }
        }

        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            *(float2 *)(s.part[warp] + glmvq_fa_slot(r, 4 * j + q4)) = make_float2(x[j][0], x[j][1]);
            *(float2 *)(s.part[warp] + glmvq_fa_slot(r + 8, 4 * j + q4)) = make_float2(x[j][2], x[j][3]);
        }
        meet();
        float peak[2] = {m[0], m[1]};
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            const float2 a = *(const float2 *)(s.part[other] + glmvq_fa_slot(r, 4 * j + q4));
            const float2 c = *(const float2 *)(s.part[other] + glmvq_fa_slot(r + 8, 4 * j + q4));
            const uint2 id = *(const uint2 *)&s.key[buf][8 * j + 2 * q4];
            x[j][0] = id.x == NONE ? -INFINITY : x[j][0] + a.x;
            x[j][1] = id.y == NONE ? -INFINITY : x[j][1] + a.y;
            x[j][2] = id.x == NONE ? -INFINITY : x[j][2] + c.x;
            x[j][3] = id.y == NONE ? -INFINITY : x[j][3] + c.y;
            peak[0] = fmaxf(peak[0], fmaxf(x[j][0], x[j][1]));
            peak[1] = fmaxf(peak[1], fmaxf(x[j][2], x[j][3]));
        }

        // Running softmax: a higher peak shrinks what came before it.
        float shrink[2];
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            quad_max(peak[h]);
            shrink[h] = exp2f(m[h] - peak[h]);
            m[h] = peak[h];
            l[h] *= shrink[h];
            #pragma unroll
            for (uint32_t j = 0; j < 4; j++) {
                x[j][2 * h] = exp2f(x[j][2 * h] - peak[h]);
                x[j][2 * h + 1] = exp2f(x[j][2 * h + 1] - peak[h]);
                l[h] += x[j][2 * h] + x[j][2 * h + 1];
            }
        }
        if (__any_sync(~0u, shrink[0] != 1.0f || shrink[1] != 1.0f)) {
            auto scale = [&](float *acc) {
                acc[0] *= shrink[0]; acc[1] *= shrink[0]; acc[2] *= shrink[1]; acc[3] *= shrink[1];
            };
            #pragma unroll
            for (uint32_t u = 0; u < 4 * STEPS + 4; u++) { scale(o[u]); }
            scale(sum8);
        }

        /* The scores' fragment already is P's: keys 8j + 2q4 + e sit at
         * k = 4q4 + 2j + e of a k32 product (xing41_fa8.cuh), and in plain
         * order for the k16 ones. */
        const uint32_t p8[4] = {
            e4m3x4(x[0][0] * P_RANGE, x[0][1] * P_RANGE, x[1][0] * P_RANGE, x[1][1] * P_RANGE),
            e4m3x4(x[0][2] * P_RANGE, x[0][3] * P_RANGE, x[1][2] * P_RANGE, x[1][3] * P_RANGE),
            e4m3x4(x[2][0] * P_RANGE, x[2][1] * P_RANGE, x[3][0] * P_RANGE, x[3][1] * P_RANGE),
            e4m3x4(x[2][2] * P_RANGE, x[2][3] * P_RANGE, x[3][2] * P_RANGE, x[3][3] * P_RANGE)};
        const uint32_t at = lane & 15u;
        const uint32_t key = 16u * (lane >> 4) + 8u * ((at & 3u) >> 1) + 2u * (at >> 2) + (at & 1u);
        #pragma unroll
        for (uint32_t c = 0; c < 2 * STEPS; c++) {
            uint32_t v[4];
            ldsm8t(v, code + code_at(key, half * 2 * STEPS + c));
            mma8(o[2 * c], p8, v[0], v[2]);
            mma8(o[2 * c + 1], p8, v[1], v[3]);
            if (more && c == 1) { copy(t + 1, buf ^ 1u, next, mine - 1); }
        }
        mma8(sum8, p8, E4M3_ONES, E4M3_ONES);
        #pragma unroll
        for (uint32_t k = 0; k < 2; k++) {
            const uint32_t pt[4] = {half2_bits(x[2 * k][0], x[2 * k][1]), half2_bits(x[2 * k][2], x[2 * k][3]),
                half2_bits(x[2 * k + 1][0], x[2 * k + 1][1]), half2_bits(x[2 * k + 1][2], x[2 * k + 1][3])};
            #pragma unroll
            for (uint32_t u = 0; u < 4; u += 2) {
                uint32_t v[4];
                glmvq_fa_ldsm4(v, tail + l31_fa_pe_swz(k * 16 + (mat & 1u) * 8 + (lane & 7u), half * 4 + u + (mat >> 1)), true);
                tail_elem::mma(ot[u], pt, v[0], v[1]);
                tail_elem::mma(ot[u + 1], pt, v[2], v[3]);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    /* O: divided and turned back, then S8. A block of channels has parts in
     * both halves: the chunks of eight a half owns, by part, and each part's
     * block, a hex digit from the right. */
    const auto part_of = [](uint32_t u) { return u < 4 ? 0u : u < 16 ? 1u : u < 20 ? 2u : u < 28 ? 3u : 4u; };
    const uint32_t blocks = half ? 0x33221u : 0x31100u;
    float top[2][5] = {}, square[2] = {};
    #pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
        quad_sum(l[h]);
        const float inv8 = unit / sum8[2 * h], inv = 1.0f / l[h];
        #pragma unroll
        for (uint32_t u = 0; u < 4 * STEPS + 4; u++) {
            float &a = o[u][2 * h], &b = o[u][2 * h + 1], &most = top[h][part_of(u)];
            if (u < 4 * STEPS) {
                a *= inv8;
                b *= inv8;
            } else {
                const float2 c = cs[half * (ROPE / 4) + 4 * (u - 4 * STEPS) + q4];
                const float x = a * inv, y = b * inv;
                a = x * c.x - y * c.y;
                b = x * c.y + y * c.x;
            }
            most = fmaxf(most, fmaxf(fabsf(a), fabsf(b)));
            square[h] = fmaf(a, a, fmaf(b, b, square[h]));
        }
        #pragma unroll
        for (uint32_t i = 16; i; i >>= 1) { square[h] += __shfl_xor_sync(~0u, square[h], i); }
        if (!lane) { s.square[warp][h] = square[h]; }
        #pragma unroll
        for (uint32_t p = 0; p < 5; p++) { quad_max(top[h][p]); }
        #pragma unroll
        for (uint32_t b = 0; b < DIM / BLOCK; b++) {
            float most = 0.0f;
            #pragma unroll
            for (uint32_t p = 0; p < 5; p++) { most = fmaxf(most, (blocks >> 4 * p & 15u) == b ? top[h][p] : 0.0f); }
            if (!q4) { s.peak[warp][r + 8 * h][b] = most; }
        }
    }
    meet();
    #pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
        const uint32_t i = r + 8 * h;
        const float squares = s.square[warp][h] + s.square[other][h];
        const auto value = [&](uint32_t b) { return s8_unit(fmaxf(s.peak[warp][i][b], s.peak[other][i][b]), squares); };
        const uint64_t head = (uint64_t)row * HEADS + head0 + i;
        if (q4 < 2) { scales[head * (DIM / BLOCK) + 2 * half + q4] = (uint16_t)(__float_as_uint(value(2 * half + q4)) >> 16); }

        float inv[5];
        #pragma unroll
        for (uint32_t p = 0; p < 5; p++) { inv[p] = 1.0f / value(blocks >> 4 * p & 15u); }
        #pragma unroll
        for (uint32_t u = 0; u < 4 * STEPS + 4; u++) {
            const uint32_t channel = u < 4 * STEPS ? half * (NOPE / 2) + 8 * u : NOPE + half * (ROPE / 2) + 8 * (u - 4 * STEPS);
            const uint32_t x = __float_as_uint(fmaf(o[u][2 * h], inv[part_of(u)], BIAS));
            const uint32_t y = __float_as_uint(fmaf(o[u][2 * h + 1], inv[part_of(u)], BIAS));
            *(uint16_t *)(heads + head * DIM + channel + 2 * q4) = (uint16_t)((x & 255u) | y << 8);
        }
    }
}

// A warp writes one row's last eight chunks: its rotary channels in F16.
__device__ __forceinline__ void put_tail(uint8_t *out, const float *tail, uint32_t lane) {
    if (lane >= TAIL_ROW / 16) { return; }
    const float4 a = ((const float4 *)tail)[2 * lane], b = ((const float4 *)tail)[2 * lane + 1];
    ((uint4 *)(out + NOPE))[lane] = make_uint4(half2_bits(a.x, a.y), half2_bits(a.z, a.w),
        half2_bits(b.x, b.y), half2_bits(b.z, b.w));
}

// The run's own rows and the WINDOW - 1 before it, out of the F32 ring.
__global__ void pack_raw(uint8_t *out, const float *ring, uint32_t cap, uint32_t pos0, uint32_t rows,
        uint32_t first_raw, float unit) {
    const uint32_t row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31u;
    if (row >= rows || row < first_raw) { return; }
    const float *src = ring + (uint64_t)((pos0 + row - (WINDOW - 1)) % cap) * DIM;
    out += (uint64_t)row * KV_ROW;
    if (lane < NOPE / 16) {
        const float inv = 1.0f / unit;
        uint32_t w[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const float4 v = ((const float4 *)src)[4 * lane + i];
            w[i] = e4m3x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
        ((uint4 *)out)[lane] = make_uint4(w[0], w[1], w[2], w[3]);
    }
    put_tail(out, src + NOPE, lane);
}

// Compressed rows, out of the packed cache.
__global__ void pack_comp(uint8_t *out, const uint8_t *codes, const float *scales, uint32_t rows, float unit) {
    const uint32_t row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31u;
    if (row >= rows) { return; }
    codes += (uint64_t)row * PACKED_ROW;
    out += (uint64_t)row * KV_ROW;
    if (lane < NOPE / 16) {
        const float f = scales[(uint64_t)row * PACKED_SCALES + lane / 4] / unit;
        const uint4 v = ((const uint4 *)codes)[lane];
        const uint32_t from[4] = {v.x, v.y, v.z, v.w};
        uint32_t w[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t c = from[i];
            w[i] = e4m3x4(xing41::f8(c) * f, xing41::f8(c >> 8) * f, xing41::f8(c >> 16) * f, xing41::f8(c >> 24) * f);
        }
        ((uint4 *)out)[lane] = make_uint4(w[0], w[1], w[2], w[3]);
    }
    put_tail(out, (const float *)(codes + NOPE), lane);
}

/* A decoded token, or a few of several sequences, split over the GPU. A block
 * takes 16 heads and a span of the token's rows, a warp 64 of the channels:
 *
 *   rows -> F16, once for both products       a warp's 64 channels x 64 rows
 *   16 heads x 64 rows, scored by each warp    its share of the 512 channels
 *   two heads a warp: the shares added, softmax, P for all
 *   P x the warp's channels                    -> `merge`: spans and the sink
 *
 * F16 holds E4M3 codes at their powers of two exactly; scores, softmax and O
 * stay in F32. */
enum : uint32_t { FEW = 8, SPANS = 12, SPAN_ROWS = 64, SLICE = DIM / WARPS };
static_assert(SLICE * sizeof(__half) == uint32_t(L31_FA_PE_ROW) && SPAN_ROWS == SLICE);

struct few_shared {
    uint8_t rows[WARPS][SPAN_ROWS * TAIL_ROW], p[16 * TAIL_ROW];
    float part[WARPS][16 * SPAN_ROWS], shrink[16];
    uint8_t seen[SPAN_ROWS];
};
static_assert(sizeof(few_shared) <= 101376, "one block per SM");

// The rows of each token: up to WINDOW of the ring, then its picks or every compressed row it sees.
struct few_rows {
    const float *raw;                      // [sequence][raw_cap][DIM]
    const uint8_t *codes;                  // [sequence][comp_cap][PACKED_ROW]
    const float *scales;
    const int32_t *top;                    // TOP per token, or null: all
    const int32_t *position, *sequence;    // per token, or null: one token, its counts below
    const uint32_t *live_ring, *live_comp; // where set, {first, n_raw} and n_comp as the launch finds them
    uint32_t first, n_raw, n_comp, raw_cap, comp_cap, ratio;
};

// Slot of (head, row) in a warp's shares: a half-warp's eight-byte stores meet each bank twice.
__device__ __forceinline__ uint32_t share_at(uint32_t head, uint32_t row) { return head * SPAN_ROWS + (row ^ (head & 7u) << 3); }

__device__ __forceinline__ uint32_t codes_half2(uint32_t two, __half2 scale) {
    const __half2 v = __hmul2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)two, __NV_E4M3)), scale);
    return *(const uint32_t *)&v;
}

/* o: [token][head][span][DIM], not yet divided; stats: each one's peak and
 * its sum of exponentials below that peak. */
__global__ void __launch_bounds__(THREADS, 1) span(float *o_out, float2 *stats, const float *q, uint32_t heads, few_rows kv) {
    extern __shared__ __align__(16) uint8_t bytes[];
    few_shared &s = *reinterpret_cast<few_shared *>(bytes);
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, r = lane >> 2, q4 = lane & 3u, mat = lane >> 3;
    const uint32_t token = blockIdx.z, head0 = blockIdx.y * 16, spans = gridDim.x;

    uint32_t first = kv.live_ring ? kv.live_ring[0] : kv.first, n_raw = kv.live_ring ? kv.live_ring[1] : kv.n_raw;
    uint32_t visible = kv.live_comp ? *kv.live_comp : kv.n_comp;
    if (kv.position) {
        const uint32_t pos = kv.position[token];
        n_raw = min(pos + 1, (uint32_t)WINDOW);
        first = (pos + 1 - n_raw) % kv.raw_cap;
        visible = kv.ratio ? min(pos / kv.ratio, visible) : 0;
    }
    const uint64_t bank = kv.sequence ? kv.sequence[token] : 0, raw0 = bank * kv.raw_cap, comp0 = bank * kv.comp_cap;
    const uint32_t slots = n_raw + (kv.top ? (visible ? TOP : 0) : visible), each = ((slots + spans - 1) / spans + 7) & ~7u;
    const uint32_t end = min((blockIdx.x + 1) * each, slots);

    // Q: this warp's channels of heads r and r + 8, A fragments as they lie.
    const float *src = q + ((uint64_t)token * heads + head0 + r) * DIM + warp * SLICE + 2 * q4;
    uint32_t a[SLICE / 16][4];
    #pragma unroll
    for (uint32_t i = 0; i < SLICE / 4; i++) {
        const float2 v = *(const float2 *)(src + (i & 1u) * 8 * DIM + (i / 4) * 16 + (i >> 1 & 1u) * 8);
        a[i / 4][i & 3u] = half2_bits(v.x, v.y);
    }

    float o[SLICE / 8][4] = {};
    const uint32_t mine = warp * 2 + (lane >> 4), part4 = lane & 15u;   // the head and the four rows this lane adds up
    float peak = -1e30f, sum = 0.0f;
    for (uint32_t base = blockIdx.x * each; base < end; base += SPAN_ROWS) {
        uint8_t *tile = s.rows[warp];
        #pragma unroll
        for (uint32_t i = lane; i < SPAN_ROWS; i += 32) {
            const uint32_t slot = base + i;
            const float *wide = nullptr;
            const uint8_t *code = nullptr;
            const float *scale = nullptr;
            if (slot < min(end, n_raw)) {
                wide = kv.raw + (raw0 + (first + slot) % kv.raw_cap) * DIM + warp * SLICE;
            } else if (slot < end) {
                const uint32_t id = kv.top ? kv.top[(uint64_t)token * TOP + slot - n_raw] : slot - n_raw;
                if (id < visible) {
                    code = kv.codes + (comp0 + id) * PACKED_ROW + warp * SLICE;
                    scale = kv.scales + (comp0 + id) * PACKED_SCALES + warp;
                    if (warp == NOPE / SLICE) { wide = (const float *)code; }
                }
            }
            if (!warp) { s.seen[i] = wide || code; }
            uint4 v[SLICE / 8] = {};
            if (wide) {
                float4 x[SLICE / 4];
                #pragma unroll
                for (uint32_t c = 0; c < SLICE / 4; c++) { x[c] = ((const float4 *)wide)[c]; }
                #pragma unroll
                for (uint32_t c = 0; c < SLICE / 8; c++) {
                    const float4 lo = x[2 * c], hi = x[2 * c + 1];
                    v[c] = make_uint4(half2_bits(lo.x, lo.y), half2_bits(lo.z, lo.w), half2_bits(hi.x, hi.y), half2_bits(hi.z, hi.w));
                }
            } else if (code) {
                const __half2 unit = __floats2half2_rn(*scale, *scale);
                uint2 x[SLICE / 8];
                #pragma unroll
                for (uint32_t c = 0; c < SLICE / 8; c++) { x[c] = ((const uint2 *)code)[c]; }
                #pragma unroll
                for (uint32_t c = 0; c < SLICE / 8; c++) {
                    v[c] = make_uint4(codes_half2(x[c].x & 0xffffu, unit), codes_half2(x[c].x >> 16, unit),
                        codes_half2(x[c].y & 0xffffu, unit), codes_half2(x[c].y >> 16, unit));
                }
            }
            #pragma unroll
            for (uint32_t c = 0; c < SLICE / 8; c++) { *(uint4 *)(tile + l31_fa_pe_swz(i, c)) = v[c]; }
        }
        __syncwarp();

        const uint32_t rows = min(end - base, (uint32_t)SPAN_ROWS);
        for (uint32_t j = 0; j * 8 < rows; j += 2) {
            float x[2][4] = {};
            #pragma unroll
            for (uint32_t k = 0; k < SLICE / 16; k++) {
                uint32_t b[4];
                glmvq_fa_ldsm4(b, tile + l31_fa_pe_swz((j + (mat >> 1)) * 8 + (lane & 7u), k * 2 + (mat & 1u)), false);
                tail_elem::mma(x[0], a[k], b[0], b[1]);
                tail_elem::mma(x[1], a[k], b[2], b[3]);
            }
            #pragma unroll
            for (uint32_t g = 0; g < 2; g++) {
                const uint32_t row = (j + g) * 8 + 2 * q4;
                *(float2 *)(s.part[warp] + share_at(r, row)) = make_float2(x[g][0], x[g][1]);
                *(float2 *)(s.part[warp] + share_at(r + 8, row)) = make_float2(x[g][2], x[g][3]);
            }
        }
        __syncthreads();

        // Running softmax: a higher peak shrinks what came before it.
        float v[4] = {};
        #pragma unroll
        for (uint32_t w = 0; w < WARPS; w++) {
            const float4 x = *(const float4 *)(s.part[w] + share_at(mine, part4 * 4));
            v[0] += x.x; v[1] += x.y; v[2] += x.z; v[3] += x.w;
        }
        const uint32_t seen = part4 * 4 < rows ? *(const uint32_t *)(s.seen + part4 * 4) : 0;
        float top = peak;
        #pragma unroll
        for (uint32_t e = 0; e < 4; e++) {
            v[e] = seen >> 8 * e & 1u ? v[e] * (1.0f / 22.627416998f) : -INFINITY;  // 1 / sqrt(DIM)
            top = fmaxf(top, v[e]);
        }
        #pragma unroll
        for (uint32_t d = 8; d; d >>= 1) { top = fmaxf(top, __shfl_xor_sync(~0u, top, d)); }
        const float shrink = expf(peak - top);
        peak = top;
        sum *= shrink;
        #pragma unroll
        for (uint32_t e = 0; e < 4; e++) {
            v[e] = expf(v[e] - top);
            sum += v[e];
        }
        *(uint2 *)(s.p + l31_fa_pe_swz(mine, part4 / 2) + part4 % 2 * 8) = make_uint2(half2_bits(v[0], v[1]), half2_bits(v[2], v[3]));
        if (!part4) { s.shrink[mine] = shrink; }
        __syncthreads();

        const float f0 = s.shrink[r], f1 = s.shrink[r + 8];
        #pragma unroll
        for (uint32_t u = 0; u < SLICE / 8; u++) { o[u][0] *= f0; o[u][1] *= f0; o[u][2] *= f1; o[u][3] *= f1; }
        for (uint32_t k = 0; k * 16 < rows; k++) {
            uint32_t p[4], b[4];
            glmvq_fa_ldsm4(p, s.p + l31_fa_pe_swz((mat & 1u) * 8 + (lane & 7u), k * 2 + (mat >> 1)), false);
            #pragma unroll
            for (uint32_t u = 0; u < SLICE / 8; u += 2) {
                glmvq_fa_ldsm4(b, tile + l31_fa_pe_swz(k * 16 + (mat & 1u) * 8 + (lane & 7u), u + (mat >> 1)), true);
                tail_elem::mma(o[u], p, b[0], b[1]);
                tail_elem::mma(o[u + 1], p, b[2], b[3]);
            }
        }
    }

    #pragma unroll
    for (uint32_t d = 8; d; d >>= 1) { sum += __shfl_xor_sync(~0u, sum, d); }
    const uint64_t out = ((uint64_t)token * heads + head0) * spans + blockIdx.x;
    if (!part4) { stats[out + mine * spans] = make_float2(peak, sum); }
    #pragma unroll
    for (uint32_t u = 0; u < SLICE / 8; u++) {
        float *to = o_out + (out + r * spans) * DIM + warp * SLICE + u * 8 + 2 * q4;
        *(float2 *)to = make_float2(o[u][0], o[u][1]);
        *(float2 *)(to + 8 * spans * DIM) = make_float2(o[u][2], o[u][3]);
    }
}

// One head of a token per block: its spans under one softmax, the sink with them.
__global__ void merge(float *heads, const float *o, const float2 *stats, const float *sinks, uint32_t spans) {
    const uint32_t head = blockIdx.x, d = threadIdx.x * 4;
    const uint64_t at = (uint64_t)blockIdx.y * gridDim.x + head;
    float4 v[SPANS];
    float2 part[SPANS];
    float peak = sinks[head];
    #pragma unroll
    for (uint32_t i = 0; i < SPANS; i++) {
        if (i >= spans) { break; }
        part[i] = stats[at * spans + i];
        v[i] = *(const float4 *)(o + (at * spans + i) * DIM + d);
    }
    #pragma unroll
    for (uint32_t i = 0; i < SPANS; i++) { if (i < spans) { peak = fmaxf(peak, part[i].x); } }
    float sum = expf(sinks[head] - peak);
    float4 all = {};
    #pragma unroll
    for (uint32_t i = 0; i < SPANS; i++) {
        if (i >= spans) { break; }
        const float f = expf(part[i].x - peak);
        sum += f * part[i].y;
        all.x += f * v[i].x; all.y += f * v[i].y; all.z += f * v[i].z; all.w += f * v[i].w;
    }
    const float inv = 1.0f / sum;
    *(float4 *)(heads + at * DIM + d) = make_float4(all.x * inv, all.y * inv, all.z * inv, all.w * inv);
}

// heads[token][head][DIM] of up to FEW tokens, or false where `bytes` of scratch or the shape do not suit.
static bool decode(float *out, const float *q, const float *sinks, uint32_t heads, uint32_t tokens, const few_rows &kv,
        float *work, uint64_t bytes, uint32_t sms, cudaStream_t st) {
    static const bool sized = cudaFuncSetAttribute(span, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(few_shared)) == cudaSuccess;
    const uint32_t groups = heads / 16, spans = groups ? min(max(sms / groups, 4u), (uint32_t)SPANS) : 0;
    const uint64_t parts = (uint64_t)tokens * heads * spans;
    if (!sized || !groups || heads % 16 || !tokens || tokens > FEW || (tokens > 1 && !kv.position) ||
        bytes < parts * (DIM * sizeof(float) + sizeof(float2))) {
        return false;
    }
    auto *stats = (float2 *)(work + parts * DIM);
    span<<<dim3(spans, groups, tokens), THREADS, sizeof(few_shared), st>>>(work, stats, q, heads, kv);
    merge<<<dim3(heads, tokens), DIM / 4, 0, st>>>(out, work, stats, sinks, spans);
    return true;
}

}  // namespace flash_attn

#endif
