#ifndef DS4_FLASH_INDEX_CUH
#define DS4_FLASH_INDEX_CUH

#include "axk2_topk.cuh"
#include <algorithm>

/* DeepSeek V4 Flash's key index over a long run of one sequence, or for one
 * decoded token: each keeps the 512 compressed rows of the highest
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
    CAP = 4096, CAP_MIN = 3072,                    // pairs a token, of 1,800 expected: a floor outside is not to be met
    RANKERS = 8, BINS = 256,                       // of select: a warp per token
    FEW = 8,                                       // decoded tokens, one by one:
    ONE_WARPS = 8, ONE_KEYS = 8,                   // of a lone token's score,
    PICKERS = 16, READ = 16,                       // and of its picks: warps, scores a thread loads at once
    ONE_MOST = (1u << KEY_BITS) + 32,              // keys it may have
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

__device__ __forceinline__ float score_of(uint64_t word) {
    const uint32_t v = word >> 32;
    return __uint_as_float(v & 0x80000000u ? v ^ 0x80000000u : ~v);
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

// Threads that rank one token's words: a warp in a run, a block for a lone token.
template <uint32_t SIZE>
__device__ __forceinline__ void meet() {
    if (SIZE == 32) {
        __syncwarp();
    } else {
        __syncthreads();
    }
}

/* The word that exactly `need` of n >= need words reach. Each pass counts the
 * words between lo and hi in 256 bins and narrows to the bin that holds the
 * need-th; words differ, so a bin comes to be taken whole. */
template <uint32_t SIZE, typename WORDS>
__device__ __forceinline__ uint64_t least_of(const WORDS &at, uint32_t n, uint32_t need, uint32_t *bins, uint32_t id) {
    const uint32_t lane = id & 31u;
    uint64_t lo = ~0ull, hi = 0;
    const auto widest = [&] {
        for (uint32_t s = 16; s; s >>= 1) {
            lo = min(lo, __shfl_xor_sync(~0u, lo, s));
            hi = max(hi, __shfl_xor_sync(~0u, hi, s));
        }
    };
    #pragma unroll 4
    for (uint32_t i = id; i < n; i += SIZE) {
        const uint64_t v = at[i];
        lo = min(lo, v);
        hi = max(hi, v);
    }
    widest();
    if (SIZE > 32) {
        auto *edge = (uint64_t (*)[2])bins;
        if (!lane) {
            edge[id / 32][0] = lo;
            edge[id / 32][1] = hi;
        }
        meet<SIZE>();
        lo = edge[lane % (SIZE / 32)][0];
        hi = edge[lane % (SIZE / 32)][1];
        meet<SIZE>();
        widest();
    }

    while (true) {
        const uint32_t width = 64 - __clzll(hi - lo), shift = width > 8 ? width - 8 : 0;
        for (uint32_t i = id; i < BINS; i += SIZE) { bins[i] = 0; }
        meet<SIZE>();
        #pragma unroll 4
        for (uint32_t i = id; i < n; i += SIZE) {
            const uint64_t v = at[i];
            if (v >= lo && v <= hi) { atomicAdd(&bins[(v - lo) >> shift], 1u); }
        }
        meet<SIZE>();

        // From the top bin down, eight a lane.
        uint32_t count[8], local = 0;
        #pragma unroll
        for (uint32_t i = 0; i < 8; i++) { local += count[i] = bins[BINS - 1 - lane * 8 - i]; }
        uint32_t above = axk2_warp_scan(local, lane) - local, bin = BINS - 1 - lane * 8, in = count[0];
        const bool mine = above < need && above + local >= need;
        #pragma unroll
        for (uint32_t i = 1; i < 8; i++) {
            if (above + in < need) {
                above += in;
                in = count[i];
                bin--;
            }
        }
        const uint32_t owner = __ffs(__ballot_sync(~0u, mine)) - 1;
        need -= __shfl_sync(~0u, above, owner);
        in = __shfl_sync(~0u, in, owner);
        lo += (uint64_t)__shfl_sync(~0u, bin, owner) << shift;
        hi = min(hi, lo + ((uint64_t)1 << shift) - 1);
        meet<SIZE>();
        if (in == need) { return lo; }
    }
}

// floors[token]: the RANK-th best of its sampled scores.
__global__ void __launch_bounds__(RANKERS * 32) sample_floor(floor_at *floors, const float *rows, uint32_t columns, uint32_t tokens) {
    __shared__ uint32_t bins[RANKERS][BINS];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, token = blockIdx.x * RANKERS + warp;
    if (token >= tokens) { return; }
    const uint64_t w = least_of<32>(row_words{rows + (uint64_t)token * columns}, columns, RANK, bins[warp], lane);
    if (!lane) { floors[token] = {score_of(w), key_of<SAMPLE>(~(uint32_t)w)}; }
}

// picks[K]: the keys of the best of n >= K words, ascending; keys have BITS bits.
template <uint32_t BITS = KEY_BITS, uint32_t K, typename WORDS>
__device__ __forceinline__ void best_of(int32_t *picks, const WORDS &at, uint32_t n, uint32_t *bins, uint32_t (*work)[K],
        uint32_t lane) {
    enum : uint32_t { DIGIT = 6, DIGITS = 1 << DIGIT };
    const uint32_t below = (1u << lane) - 1;
    const uint64_t least = least_of<32>(at, n, K, bins, lane);

    uint32_t *from = work[0], *to = work[1], filled = 0;
    #pragma unroll 4
    for (uint32_t i = 0; i < n; i += 32) {
        const uint64_t v = i + lane < n ? at[i + lane] : 0;
        const uint32_t in = __ballot_sync(~0u, v >= least);
        if (in >> lane & 1u) { from[filled + __popc(in & below)] = ~(uint32_t)v; }
        filled += __popc(in);
    }

    // Pairs came in any order: sort the keys, six bits a pass.
    for (uint32_t shift = 0; shift < BITS; shift += DIGIT) {
        for (uint32_t i = lane; i < DIGITS; i += 32) { bins[i] = 0; }
        __syncwarp();
        for (uint32_t i = lane; i < K; i += 32) { atomicAdd(&bins[from[i] >> shift & (DIGITS - 1)], 1u); }
        __syncwarp();
        const uint32_t a = bins[lane * 2], b = bins[lane * 2 + 1], first = axk2_warp_scan(a + b, lane) - a - b;
        bins[lane * 2] = first;
        bins[lane * 2 + 1] = first + a;
        __syncwarp();
        for (uint32_t i = lane; i < K; i += 32) {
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
    for (uint32_t i = lane; i < K; i += 32) { picks[i] = from[i]; }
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

/* What a lone token sees, as the launch finds it: a captured one outlasts k.n. */
struct lone {
    const uint32_t *live;                  // the layer's count, or null: k.n
    const int32_t *position, *sequence;    // of a bank's token, or null
    uint32_t cap;                          // keys a bank
    __device__ uint32_t count(keys k) const {
        const uint32_t n = live ? *live : k.n;
        return position ? min(*position / k.ratio, n) : n;
    }
};

/* A lone token over every key, unscaled: its 64 heads are the rows of four
 * MMAs and stay in registers while the keys stream past. */
__global__ void __launch_bounds__(ONE_WARPS * 32) score_one(float *scores, queries q, keys k, lone at) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, r = lane >> 2, quad = lane & 3u;
    const uint32_t n = at.count(k);
    const uint64_t bank = at.sequence ? (uint64_t)*at.sequence * at.cap : 0;
    uint4 a[HEADS / 16][2];
    uint32_t sa[HEADS / 16];
    float w[HEADS / 16][2];
    #pragma unroll
    for (uint32_t h = 0; h < HEADS / 16; h++) {
        const uint32_t head = h * 16 + r;
        #pragma unroll
        for (uint32_t half = 0; half < 2; half++) {
            const auto *lo = (const uint32_t *)(q.codes + head * CODES + half * CODES / 2) + quad, *hi = lo + 8 * CODES / 4;
            a[h][half] = make_uint4(lo[0], hi[0], lo[4], hi[4]);
        }
        sa[h] = exponents(q.scales + (head + 8 * (lane & 1u)) * SCALES);
        w[h][0] = q.weights[head];
        w[h][1] = q.weights[head + 8];
    }

    for (uint32_t base = (blockIdx.x * ONE_WARPS + warp) * ONE_KEYS; base < n; base += gridDim.x * ONE_WARPS * ONE_KEYS) {
        const uint64_t row = bank + min(base + r, n - 1);
        const auto *code = (const uint32_t *)(k.codes + row * CODES) + quad;
        uint32_t b[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) { b[i] = code[i * 4]; }
        const uint32_t sb = exponents(k.scales + row * SCALES);
        float sum[2] = {};
        #pragma unroll
        for (uint32_t h = 0; h < HEADS / 16; h++) {
            float d[4] = {};
            mma<0>(d, a[h][0], b[0], b[1], sa[h], sb);
            mma<1>(d, a[h][1], b[2], b[3], sa[h], sb);
            sum[0] += fmaxf(d[0], 0.f) * w[h][0] + fmaxf(d[2], 0.f) * w[h][1];
            sum[1] += fmaxf(d[1], 0.f) * w[h][0] + fmaxf(d[3], 0.f) * w[h][1];
        }
        #pragma unroll
        for (uint32_t i = 16; i > 2; i >>= 1) {
            sum[0] += __shfl_xor_sync(~0u, sum[0], i);
            sum[1] += __shfl_xor_sync(~0u, sum[1], i);
        }
        const uint32_t key = base + quad * 2;
        if (!r && key < n) { scores[key] = sum[0]; }
        if (!r && key + 1 < n) { scores[key + 1] = sum[1]; }
    }
}

/* picks[TOP] of a lone token's scores, ascending, by one block. Past
 * CAP keys it ranks those that reach a sampled score, or all where equal
 * scores make them too many. Marks in a bitmap put the picks in order. It
 * reads whole groups of READ: up to READ - 1 scores past the last. */
struct pick_room {
    uint64_t word[CAP];
    uint32_t bins[BINS], mark[ONE_MOST / 32], first[PICKERS], filled;   // least_of also writes words to its bins
};
static_assert(sizeof(pick_room) <= 101376);

__global__ void __launch_bounds__(PICKERS * 32, 1) pick_one(int32_t *picks, const float *scores, keys k, lone at) {
    enum : uint32_t { SIZE = PICKERS * 32 };
    extern __shared__ __align__(16) uint8_t bytes[];
    pick_room &s = *reinterpret_cast<pick_room *>(bytes);
    const uint32_t id = threadIdx.x, lane = id & 31u, n = at.count(k), marks = (n + 31) / 32;
    static_assert(SIZE == TOP);
    if (n <= TOP) { picks[id] = id; return; }   // all of them, and rows the token does not see
    const auto mark = [&](uint64_t w) {
        const uint32_t key = ~(uint32_t)w;
        atomicOr(&s.mark[key / 32], 1u << key % 32);
    };

    for (uint32_t i = id; i < marks; i += SIZE) { s.mark[i] = 0; }
    uint32_t found = n;
    if (n <= CAP) {
        #pragma unroll 4
        for (uint32_t i = id; i < n; i += SIZE) { s.word[i] = rank_word(scores[i], i); }
        __syncthreads();
    } else {
        // Every STEP-th key fills `word` up to 128K keys; beyond, every second of those.
        const uint32_t thin = n > CAP * STEP, step = STEP << thin, columns = n / step;
        #pragma unroll 4
        for (uint32_t i = id; i < columns; i += SIZE) {
            const uint32_t key = i * step + (i * 0x9E3779B1u >> 27 - thin);
            s.word[i] = rank_word(scores[key], key);
        }
        __syncthreads();
        const float least = score_of(least_of<SIZE>(pair_words{s.word}, columns, RANK >> thin, s.bins, id));
        if (!id) { s.filled = 0; }
        __syncthreads();
        for (uint32_t base = (id - lane) * READ; base < n; base += SIZE * READ) {
            const uint32_t i = base + lane * READ;
            float4 v[READ / 4] = {};
            uint32_t hits = 0;
            if (i < n) {
                #pragma unroll
                for (uint32_t j = 0; j < READ / 4; j++) { v[j] = ((const float4 *)(scores + i))[j]; }
                #pragma unroll
                for (uint32_t j = 0; j < READ / 4; j++) {
                    hits |= ((uint32_t)(v[j].x >= least) | (uint32_t)(v[j].y >= least) << 1 |
                        (uint32_t)(v[j].z >= least) << 2 | (uint32_t)(v[j].w >= least) << 3) << 4 * j;
                }
                if (n - i < READ) { hits &= (1u << n - i) - 1; }
            }
            const uint32_t upto = axk2_warp_scan(__popc(hits), lane);
            uint32_t slot = lane == 31 ? atomicAdd(&s.filled, upto) : 0;
            slot = __shfl_sync(~0u, slot, 31) + upto - __popc(hits);
            if (!hits) { continue; }
            #pragma unroll
            for (uint32_t j = 0; j < READ; j++) {
                if (!(hits >> j & 1u)) { continue; }
                const float4 x = v[j / 4];
                if (slot < CAP) { s.word[slot] = rank_word(j % 4 < 2 ? (j % 2 ? x.y : x.x) : (j % 2 ? x.w : x.z), i + j); }
                slot++;
            }
        }
        __syncthreads();
        found = s.filled;
        __syncthreads();
    }

    if (found >= TOP && found <= CAP) {
        const uint64_t least = least_of<SIZE>(pair_words{s.word}, found, TOP, s.bins, id);
        for (uint32_t i = id; i < found; i += SIZE) {
            if (s.word[i] >= least) { mark(s.word[i]); }
        }
    } else {
        const row_words all{scores};
        const uint64_t least = least_of<SIZE>(all, n, TOP, s.bins, id);
        for (uint32_t i = id; i < n; i += SIZE) {
            if (all[i] >= least) { mark(all[i]); }
        }
    }
    __syncthreads();

    const uint32_t each = (marks + SIZE - 1) / SIZE, from = min(id * each, marks), end = min(from + each, marks);
    uint32_t count = 0;
    for (uint32_t i = from; i < end; i++) { count += __popc(s.mark[i]); }
    const uint32_t upto = axk2_warp_scan(count, lane);
    if (lane == 31) { s.first[id / 32] = upto; }
    __syncthreads();
    uint32_t next = upto - count;
    for (uint32_t w = 0; w < id / 32; w++) { next += s.first[w]; }
    for (uint32_t i = from; i < end; i++) {
        for (uint32_t m = s.mark[i]; m; m &= m - 1) { picks[next++] = i * 32 + __ffs(m) - 1; }
    }
}

/* Scratch of a run: rows, or pairs with the sample's rows behind them. */
struct layout {
    uint32_t cap, columns;   // cap 0: rows
    bool fits;

    layout(uint64_t bytes, uint32_t tokens, uint32_t n) : cap(0), columns((n + STEP - 1) / STEP), fits(true) {
        const uint64_t each = bytes / tokens;
        if (n <= CAP) {
            fits = each >= n * sizeof(float);
            return;
        }
        const uint64_t rest = columns * sizeof(float) + sizeof(floor_at) + sizeof(uint32_t);
        cap = each > rest ? std::min<uint64_t>((each - rest) / sizeof(uint64_t), (uint32_t)CAP) : 0;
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

/* picks[token][TOP] of a few tokens, each on its own. `most` bounds their keys
 * for as long as a captured launch lives; false where they or the `bytes` for
 * one token's scores do not suit. */
static bool few(int32_t *picks, float *scores, uint64_t bytes, queries q, keys k, lone at, uint32_t most, uint32_t sms, cudaStream_t st) {
    static const bool sized = cudaFuncSetAttribute(pick_one, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(pick_room)) == cudaSuccess;
    if (!sized || most > ONE_MOST || bytes < (most + READ) * sizeof(float) || q.tokens > FEW || (q.tokens > 1 && !at.position)) {
        return false;
    }
    for (uint32_t t = 0; t < q.tokens; t++) {
        const queries one{q.codes + t * HEADS * CODES, q.scales + t * HEADS * SCALES, q.weights + t * HEADS, 1};
        const lone its{at.live, at.position ? at.position + t : nullptr, at.sequence ? at.sequence + t : nullptr, at.cap};
        score_one<<<sms, ONE_WARPS * 32, 0, st>>>(scores, one, k, its);
        pick_one<<<1, PICKERS * 32, sizeof(pick_room), st>>>(picks + t * TOP, scores, k, its);
    }
    return true;
}

}  // namespace flash_index
#endif

#endif
