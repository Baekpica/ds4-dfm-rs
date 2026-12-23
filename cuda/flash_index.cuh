#ifndef DS4_FLASH_INDEX_CUH
#define DS4_FLASH_INDEX_CUH

#include "axk2_topk.cuh"
#include <algorithm>

/* DeepSeek V4 Flash's key index over a long run of one sequence: each token
 * keeps the 512 compressed rows of the highest
 *
 *   score(key) = sum over 64 heads of weight[head] * relu(query[head] . key)
 *
 * Queries and keys lie on one grid, E2M1 codes at a power of two per 32 of
 * their 128 channels, so MXF4 products are exact.
 *
 * The scores of 4,096 tokens at 64K keys are 1 GB. They stay in registers:
 *
 *   score<SAMPLE>  one key in 32, jittered   -> the 56th best is the floor
 *   score<PICK>    every key                 -> about 1,800 pairs at or above it
 *   select         the best 512 of those pairs, in key order
 *
 * A total order (score, then the lower key) makes the floor hold for a text of
 * one repeated token, whose keys all score the same. While the keys number no
 * more than a token's pairs, score<ROWS> writes them all. */
#ifdef DS4_CUDA_HAVE_MXF4
namespace flash_index {

enum : uint32_t {
    HEADS = 64, DIM = 128, TOP = 512,
    CODES = DIM / 2, SCALES = 4,                   // bytes and F32 powers of two of a row
    WARPS = 12, THREADS = WARPS * 32,              // of score: 168 registers a thread
    TOKENS = 16, GROUPS = 6, KEYS = GROUPS * 8,    // of a warp's tile
    STEP = 32, RANK = 56,                          // of the sample
    KEY_BITS = 18,
    RANKERS = 8, BINS = 256,                       // of select: a warp per token
};

struct shared {
    uint32_t code[HEADS][2][32][4];                // half the channels, lane: the words an MMA takes as they lie
    uint32_t scale[HEADS][TOKENS / 2][2];          // the four exponents of tokens t and t + 8
    float weight[HEADS][TOKENS / 2][2];
};
static_assert(sizeof(shared) <= 101376, "one block per SM");

struct queries {
    const uint8_t *codes;    // [token][head][CODES]
    const float *scales;     // [token][head][SCALES]
    const float *weights;    // [token][head]
    uint32_t tokens;
};

struct keys {
    const uint8_t *codes;
    const float *scales;
    uint32_t n, ratio, seen;  // token t sees (seen + t) / ratio keys
    __device__ uint32_t visible(uint32_t token) const { return min((seen + token) / ratio, n); }
};

struct floor_at { float score; uint32_t key; };

struct pairs {
    uint64_t *word;          // [token][cap]: ordered score, then the complement of the key
    uint32_t *count;         // may pass cap
    uint32_t cap;
};

enum mode { ROWS, SAMPLE, PICK };

__device__ __forceinline__ uint64_t rank_word(float score, uint32_t key) {
    return (uint64_t)axk2_topk_key(score) << 32 | (uint32_t)~key;
}

// A sampled column's key: one per STEP keys, offset by a hash so that periodic text does not alias.
template <mode M>
__device__ __forceinline__ uint32_t key_of(uint32_t column) {
    return M == SAMPLE ? column * STEP + (column * 0x9E3779B1u >> 27) : column;
}
static_assert(STEP == 32);

// A tile's products of 16 tokens and 8 keys over 64 channels, HALF of the row.
template <uint32_t HALF>
__device__ __forceinline__ void mma(float *d, const uint4 &a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%12, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(HALF * 2));
}

__device__ __forceinline__ uint32_t exponents(const float *scale) {
    const uint4 s = *(const uint4 *)scale;
    return s.x >> 23 | s.y >> 23 << 8 | s.z >> 23 << 16 | s.w >> 23 << 24;
}

/* A block takes TOKENS queries over a stripe of the columns and holds the
 * queries in shared memory, a warp KEYS keys in registers.
 * rows: [token][column], minus infinity where the token does not see the key. */
template <mode M>
__global__ void __launch_bounds__(THREADS, 1) score(float *rows, const floor_at *floors, pairs out, queries q, keys k,
        uint32_t columns) {
    extern __shared__ __align__(16) uint8_t bytes[];
    shared &s = *reinterpret_cast<shared *>(bytes);
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, r = lane >> 2, quad = lane & 3u;
    const uint32_t token0 = blockIdx.y * TOKENS;

    #pragma unroll 8
    for (uint32_t i = tid; i < HEADS * TOKENS * SCALES; i += THREADS) {
        const uint32_t block = i & 3u, t = i >> 2 & (TOKENS - 1), head = i / (TOKENS * SCALES);
        const uint64_t row = (uint64_t)min(token0 + t, q.tokens - 1) * HEADS + head;
        const uint4 v = *(const uint4 *)(q.codes + row * CODES + block * 16);
        uint32_t *to = &s.code[head][block / 2][(t & 7u) * 4][block % 2 * 2 + t / 8];
        to[0] = v.x;
        to[4] = v.y;
        to[8] = v.z;
        to[12] = v.w;
        if (!block) {
            s.scale[head][t & 7u][t >> 3] = exponents(q.scales + row * SCALES);
            s.weight[head][t & 7u][t >> 3] = q.weights[row];
        }
    }
    __syncthreads();

    // An MMA's rows r and r + 8: two tokens a lane.
    uint32_t visible[2];
    floor_at floor[2];
    #pragma unroll
    for (uint32_t m = 0; m < 2; m++) {
        const uint32_t token = token0 + r + 8 * m;
        visible[m] = token < q.tokens ? k.visible(token) : 0;
        if (M == PICK) { floor[m] = floors[min(token, q.tokens - 1)]; }
    }

    struct operand { uint4 lo, hi; float2 weight; uint32_t scale; };
    const auto load = [&](uint32_t head) -> operand {
        return {*(const uint4 *)s.code[head][0][lane], *(const uint4 *)s.code[head][1][lane],
                *(const float2 *)s.weight[head][r], s.scale[head][r][lane & 1u]};
    };
    operand a = load(0);
    const uint32_t tiles = (columns + KEYS - 1) / KEYS, stripe = (tiles + gridDim.x - 1) / gridDim.x;
    const uint32_t end = min(tiles, (blockIdx.x + 1) * stripe);
    for (uint32_t tile = blockIdx.x * stripe + warp; tile < end; tile += WARPS) {
        uint32_t b[GROUPS][4], sb[GROUPS];
        #pragma unroll
        for (uint32_t g = 0; g < GROUPS; g++) {
            const uint32_t key = min(key_of<M>(tile * KEYS + g * 8 + r), k.n - 1);
            const auto *code = (const uint32_t *)(k.codes + (uint64_t)key * CODES) + quad;
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) { b[g][i] = code[i * 4]; }
            sb[g] = exponents(k.scales + (uint64_t)key * SCALES);
        }

        // One head's sums are taken in between the products of the next.
        float sum[GROUPS][4] = {}, d[2][GROUPS][4] = {};
        float2 w = {};
        const auto add = [&](uint32_t g, const float (&dot)[4]) {
            sum[g][0] += fmaxf(dot[0], 0.f) * w.x;
            sum[g][1] += fmaxf(dot[1], 0.f) * w.x;
            sum[g][2] += fmaxf(dot[2], 0.f) * w.y;
            sum[g][3] += fmaxf(dot[3], 0.f) * w.y;
        };
        const auto turn = [&](uint32_t head, float (&now)[GROUPS][4], const float (&before)[GROUPS][4]) {
            const uint4 a0 = a.lo, a1 = a.hi;
            const uint32_t sa = a.scale;
            #pragma unroll
            for (uint32_t g = 0; g < GROUPS; g++) {
                now[g][0] = now[g][1] = now[g][2] = now[g][3] = 0;
                mma<0>(now[g], a0, b[g][0], b[g][1], sa, sb[g]);
                add(g, before[g]);
            }
            w = a.weight;
            a = load(head + 1 & (HEADS - 1));
            #pragma unroll
            for (uint32_t g = 0; g < GROUPS; g++) { mma<1>(now[g], a1, b[g][2], b[g][3], sa, sb[g]); }
        };
        for (uint32_t head = 0; head < HEADS; head += 2) {
            turn(head, d[0], d[1]);
            turn(head + 1, d[1], d[0]);
        }
        #pragma unroll
        for (uint32_t g = 0; g < GROUPS; g++) { add(g, d[1][g]); }

        #pragma unroll
        for (uint32_t m = 0; m < 2; m++) {
            const uint32_t token = token0 + r + 8 * m;
            uint32_t kept = 0;
            #pragma unroll
            for (uint32_t i = 0; i < GROUPS * 2; i++) {
                const uint32_t column = tile * KEYS + i / 2 * 8 + quad * 2 + i % 2, key = key_of<M>(column);
                const float v = sum[i / 2][m * 2 + i % 2];
                if (M == PICK) {
                    const bool in = v > floor[m].score || (v == floor[m].score && key <= floor[m].key);
                    kept |= (uint32_t)(in && key < visible[m]) << i;
                } else if (token < q.tokens && column < columns) {
                    rows[(uint64_t)token * columns + column] = key < visible[m] ? v : -INFINITY;
                }
            }
            if (M != PICK || !kept) { continue; }
            uint32_t slot = atomicAdd(out.count + token, __popc(kept));
            #pragma unroll
            for (uint32_t i = 0; i < GROUPS * 2; i++) {
                if (!(kept >> i & 1u)) { continue; }
                if (slot < out.cap) {
                    out.word[(uint64_t)token * out.cap + slot] =
                        rank_word(sum[i / 2][m * 2 + i % 2], tile * KEYS + i / 2 * 8 + quad * 2 + i % 2);
                }
                slot++;
            }
        }
    }
}

// A token's candidates as words of the order: its row, its pairs, or
struct row_words {
    const float *row;
    __device__ __forceinline__ uint64_t operator[](uint32_t key) const { return rank_word(row[key], key); }
};
struct pair_words {
    const uint64_t *word;
    __device__ __forceinline__ uint64_t operator[](uint32_t i) const { return word[i]; }
};
/* every key, scored on the spot: for a floor that kept too few pairs, or more
 * than there was room for. Seconds a token; one in 1e11 needs it. */
struct direct_words {
    queries q;
    keys k;
    uint32_t token;

    // Nibble i of a row: 0, 0.5, 1, 1.5, 2, 3, 4 or 6, and the sign above.
    __device__ static float level(const uint8_t *row, uint32_t i) {
        const uint32_t code = row[i / 2] >> i % 2 * 4 & 15u;
        const float v = (0xC8643210u >> (code & 7u) * 4 & 15u) * 0.5f;
        return code & 8u ? -v : v;
    }
    __device__ __noinline__ uint64_t operator[](uint32_t key) const {
        if (key >= k.visible(token)) { return rank_word(-INFINITY, key); }
        float sum = 0;
        for (uint32_t head = 0; head < HEADS; head++) {
            const uint64_t row = (uint64_t)token * HEADS + head;
            float dot = 0;
            for (uint32_t i = 0; i < DIM; i++) {
                const float unit = q.scales[row * SCALES + i / 32] * k.scales[(uint64_t)key * SCALES + i / 32];
                dot += level(q.codes + row * CODES, i) * level(k.codes + (uint64_t)key * CODES, i) * unit;
            }
            sum += fmaxf(dot, 0.f) * q.weights[row];
        }
        return rank_word(sum, key);
    }
};

/* The word that exactly `need` of a warp's n >= need words reach. Each pass
 * counts the words between lo and hi in 256 bins and narrows to the bin that
 * holds the need-th; words differ, so a bin comes to be taken whole. */
template <typename WORDS>
__device__ __forceinline__ uint64_t least_of(const WORDS &at, uint32_t n, uint32_t need, uint32_t *bins, uint32_t lane) {
    uint64_t lo = ~0ull, hi = 0;
    #pragma unroll 4
    for (uint32_t i = lane; i < n; i += 32) {
        const uint64_t v = at[i];
        lo = min(lo, v);
        hi = max(hi, v);
    }
    for (uint32_t s = 16; s; s >>= 1) {
        lo = min(lo, __shfl_xor_sync(~0u, lo, s));
        hi = max(hi, __shfl_xor_sync(~0u, hi, s));
    }

    while (true) {
        const uint32_t width = 64 - __clzll(hi - lo), shift = width > 8 ? width - 8 : 0;
        for (uint32_t i = lane; i < BINS; i += 32) { bins[i] = 0; }
        __syncwarp();
        #pragma unroll 4
        for (uint32_t i = lane; i < n; i += 32) {
            const uint64_t v = at[i];
            if (v >= lo && v <= hi) { atomicAdd(&bins[(v - lo) >> shift], 1u); }
        }
        __syncwarp();

        // From the top bin down, eight a lane.
        uint32_t local = 0;
        #pragma unroll
        for (uint32_t i = 0; i < 8; i++) { local += bins[BINS - 1 - lane * 8 - i]; }
        uint32_t above = axk2_warp_scan(local, lane) - local, bin = 0, in = 0;
        const bool mine = above < need && above + local >= need;
        if (mine) {
            for (uint32_t i = 0; ; i++) {
                bin = BINS - 1 - lane * 8 - i;
                in = bins[bin];
                if (above + in >= need) { break; }
                above += in;
            }
        }
        const uint32_t owner = __ffs(__ballot_sync(~0u, mine)) - 1;
        need -= __shfl_sync(~0u, above, owner);
        in = __shfl_sync(~0u, in, owner);
        lo += (uint64_t)__shfl_sync(~0u, bin, owner) << shift;
        hi = min(hi, lo + ((uint64_t)1 << shift) - 1);
        if (in == need) { return lo; }
    }
}

// floors[token]: the RANK-th best of its sampled scores.
__global__ void __launch_bounds__(RANKERS * 32) sample_floor(floor_at *floors, const float *rows, uint32_t columns, uint32_t tokens) {
    __shared__ uint32_t bins[RANKERS][BINS];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, token = blockIdx.x * RANKERS + warp;
    if (token >= tokens) { return; }
    const uint64_t w = least_of(row_words{rows + (uint64_t)token * columns}, columns, RANK, bins[warp], lane);
    const uint32_t score = w >> 32;
    if (!lane) { floors[token] = {__uint_as_float(score & 0x80000000u ? score ^ 0x80000000u : ~score), key_of<SAMPLE>(~(uint32_t)w)}; }
}

// picks[TOP]: the keys of the best of n >= TOP words, ascending.
template <typename WORDS>
__device__ __forceinline__ void best_of(int32_t *picks, const WORDS &at, uint32_t n, uint32_t *bins, uint32_t (*work)[TOP],
        uint32_t lane) {
    enum : uint32_t { DIGIT = 6, DIGITS = 1 << DIGIT };
    const uint32_t below = (1u << lane) - 1;
    const uint64_t least = least_of(at, n, TOP, bins, lane);

    uint32_t *from = work[0], *to = work[1], filled = 0;
    #pragma unroll 4
    for (uint32_t i = 0; i < n; i += 32) {
        const uint64_t v = i + lane < n ? at[i + lane] : 0;
        const uint32_t in = __ballot_sync(~0u, v >= least);
        if (in >> lane & 1u) { from[filled + __popc(in & below)] = ~(uint32_t)v; }
        filled += __popc(in);
    }

    // Pairs came in any order: sort the keys, six bits a pass.
    for (uint32_t shift = 0; shift < KEY_BITS; shift += DIGIT) {
        for (uint32_t i = lane; i < DIGITS; i += 32) { bins[i] = 0; }
        __syncwarp();
        for (uint32_t i = lane; i < TOP; i += 32) { atomicAdd(&bins[from[i] >> shift & (DIGITS - 1)], 1u); }
        __syncwarp();
        const uint32_t a = bins[lane * 2], b = bins[lane * 2 + 1], first = axk2_warp_scan(a + b, lane) - a - b;
        bins[lane * 2] = first;
        bins[lane * 2 + 1] = first + a;
        __syncwarp();
        for (uint32_t i = lane; i < TOP; i += 32) {
            const uint32_t key = from[i], digit = key >> shift & (DIGITS - 1);
            const uint32_t peers = __match_any_sync(~0u, digit), start = bins[digit];
            __syncwarp();
            to[start + __popc(peers & below)] = key;
            if (!(peers & below)) { bins[digit] = start + __popc(peers); }
            __syncwarp();
        }
        uint32_t *const swap = from;
        from = to;
        to = swap;
    }
    for (uint32_t i = lane; i < TOP; i += 32) { picks[i] = from[i]; }
}

/* picks[token][TOP], from rows[token][key] or, where null, from its pairs. A
 * token may be told to pick keys it does not see: readers skip those. */
__global__ void __launch_bounds__(RANKERS * 32) select(int32_t *picks, const float *rows, pairs in, queries q, keys k) {
    __shared__ uint32_t bins[RANKERS][BINS], work[RANKERS][2][TOP];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, token = blockIdx.x * RANKERS + warp;
    if (token >= q.tokens) { return; }
    int32_t *out = picks + (uint64_t)token * TOP;
    if (rows) {
        best_of(out, row_words{rows + (uint64_t)token * k.n}, k.n, bins[warp], work[warp], lane);
        return;
    }
    const uint32_t n = in.count[token];
    if (n >= TOP && n <= in.cap) {
        best_of(out, pair_words{in.word + (uint64_t)token * in.cap}, n, bins[warp], work[warp], lane);
        return;
    }
    best_of(out, direct_words{q, k, token}, k.n, bins[warp], work[warp], lane);
}

/* Scratch of a run: rows, or pairs with the sample's rows behind them. */
struct layout {
    enum : uint32_t { CAP = 4096, CAP_MIN = 3072 };   // of 1,800 pairs expected; a floor outside is not to be met
    uint32_t cap, columns;                            // cap 0: rows
    bool fits;

    layout(uint64_t bytes, uint32_t tokens, uint32_t n) : cap(0), columns((n + STEP - 1) / STEP), fits(true) {
        const uint64_t each = bytes / tokens;
        if (n <= CAP) {
            fits = each >= n * sizeof(float);
            return;
        }
        const uint64_t rest = columns * sizeof(float) + sizeof(floor_at) + sizeof(uint32_t);
        cap = each > rest ? std::min<uint64_t>((each - rest) / sizeof(uint64_t), CAP) : 0;
        fits = cap >= CAP_MIN;
    }
};

/* Stripes of the keys for each TOKENS tokens: blocks run in rounds of one per
 * SM, and a block takes as long to load its queries as to score START keys. */
static inline uint32_t stripes_for(uint32_t tokens, uint32_t columns, uint32_t sms) {
    enum : uint32_t { START = 384, MOST = 48 };
    const uint32_t groups = (tokens + TOKENS - 1) / TOKENS;
    uint32_t best = 1;
    uint64_t least = ~0ull;
    for (uint32_t s = 1; s <= MOST; s++) {
        const uint64_t cost = (uint64_t)((groups * s + sms - 1) / sms) * (columns / s + START);
        if (cost < least) {
            least = cost;
            best = s;
        }
    }
    return best;
}

// The picks of a run, or false where `bytes` of scratch or the keys do not suit.
static bool run(int32_t *picks, void *work, uint64_t bytes, queries q, keys k, uint32_t sms, cudaStream_t st) {
    static const bool sized = [] {
        for (auto f : {score<ROWS>, score<SAMPLE>, score<PICK>}) {
            if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared)) != cudaSuccess) { return false; }
        }
        return true;
    }();
    const layout at(bytes, q.tokens, k.n);
    if (!sized || !at.fits || k.n <= TOP || k.n > 1u << KEY_BITS) { return false; }

    const uint32_t groups = (q.tokens + TOKENS - 1) / TOKENS, rankers = (q.tokens + RANKERS - 1) / RANKERS;
    const dim3 grid(stripes_for(q.tokens, k.n, sms), groups);
    if (!at.cap) {
        score<ROWS><<<grid, THREADS, sizeof(shared), st>>>((float *)work, nullptr, pairs{}, q, k, k.n);
        select<<<rankers, RANKERS * 32, 0, st>>>(picks, (const float *)work, pairs{}, q, k);
        return true;
    }
    auto *word = (uint64_t *)work;
    auto *sample = (float *)(word + (uint64_t)q.tokens * at.cap);
    auto *floors = (floor_at *)(sample + (uint64_t)q.tokens * at.columns);
    const pairs found{word, (uint32_t *)(floors + q.tokens), at.cap};
    score<SAMPLE><<<dim3(stripes_for(q.tokens, at.columns, sms), groups), THREADS, sizeof(shared), st>>>(sample, nullptr, pairs{},
        q, k, at.columns);
    sample_floor<<<rankers, RANKERS * 32, 0, st>>>(floors, sample, at.columns, q.tokens);
    (void)cudaMemsetAsync(found.count, 0, q.tokens * sizeof(uint32_t), st);
    score<PICK><<<grid, THREADS, sizeof(shared), st>>>(nullptr, floors, found, q, k, k.n);
    select<<<rankers, RANKERS * 32, 0, st>>>(picks, nullptr, found, q, k);
    return true;
}

}  // namespace flash_index
#endif

#endif
