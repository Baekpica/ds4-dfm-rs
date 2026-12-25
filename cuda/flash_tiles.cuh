#ifndef DS4_FLASH_TILES_CUH
#define DS4_FLASH_TILES_CUH

#include "minimax_mma8w.cuh"

/* VQ experts for a long run, input channels outermost: V4 Flash's R13+8, or
 * 12 and 13 bits without a residual (GLM-5.4).
 *
 * mw_kernel finishes a stage (128 channels) pair tile by pair tile, so the
 * stage's codewords stay in registers through all of them and an item ends at
 * 64 pairs. Here a step is 32 channels of every pair:
 *
 *   for each step k                      one codeword per (weight row, 8 channels)
 *     for each tile m of 16 pairs        sum[m] += x[m][k] . (C1 + C2)[k]
 *     look step k + 1's codewords up meanwhile
 *
 * A step's codewords die with it. That leaves registers for 128 pairs an item
 * (a crowded expert's weights stream half as often) and for eight warps of
 * products.
 *
 * Everything is S8. Codewords of the two books add up in registers, so a tile
 * takes one product where E4M3 takes two; a row has one scale, so products add
 * straight into S32 sums. KL to unrounded inputs is 0.0087, E4M3's 0.0094.
 *
 * Gate and up share books and input: a unit takes 64 rows of each and leaves
 * their SwiGLU, down's input. Input rows are asked for in L2 two stages ahead
 * of their copies; without that a copy waits for DRAM and the products for
 * the copy. */
namespace flash_tiles {

enum : uint32_t {
    ROWS = 128,                         // weight rows of a unit
    PAIRS = 128,                        // (token, expert) pairs of an item, at most
    TILE = 16,                          // pairs of an m16n8k32 product
    TILES = PAIRS / TILE,
    STEP = 32,                          // input channels
    STAGE = 128,                        // four steps: a line of an input row
    SUMS = 8, INDEX = 2, INPUT = 2,     // warps: products, index copies, input copies
    THREADS = (SUMS + INDEX + INPUT) * 32,
    COLUMNS = ROWS / (8 * SUMS),        // n8 tiles of a warp
    AHEAD = 2,                          // stages from an input line's prefetch to its copy
    LAG = 2,                            // items from a hidden row's last unit to its common scale
};

// A family's experts.
struct v4_flash {
    enum : uint32_t { FFN = 2048, DIM = 4096 };
    static constexpr bool RESIDUAL = true;
    static constexpr glmvq_clamp CLAMP = GLMVQ_CLAMP_BOTH;
};

enum role { HIDDEN, DOWN };             // gate and up together; down

template <role R, class F> struct shape {
    static constexpr uint32_t WIDTH = R == DOWN ? F::FFN : F::DIM, HEIGHT = R == DOWN ? F::DIM : F::FFN;
    static constexpr uint32_t PARTS = R == DOWN ? 1 : 2, OWN = ROWS / PARTS;       // matrices of a unit, its rows of each
    static constexpr uint32_t UNITS = HEIGHT / OWN;                                // of an item
    static constexpr uint32_t LOW = WIDTH * 3 / 16, HIGH = WIDTH / 64, RES = WIDTH / 8;     // bytes of a weight row
};

// Shared memory: both books, then two rings that producers fill with cp.async.
struct ring {
    enum : uint32_t {
        INDEX_SLOTS = 2, INPUT_SLOTS = 5,
        // Index slot: two stages of 128 rows (48 bytes of low bits, 32 of residuals, a word of 13th bits), then its matrices' items.
        LOW = 48, RES = ROWS * LOW, HIGH = RES + ROWS * 32, ITEM = HIGH + ROWS * 4, INDEX_BYTES = ITEM + 32,
        // Input slot: four tiles of a step, two tiles of two or one of four.
        INPUT_BYTES = 4 * TILE * STEP,
        AT_INDEX = MW_BOOK + MW_RBOOK,
        AT_SCALE = AT_INDEX + INDEX_SLOTS * INDEX_BYTES,          // of this unit's rows and the next's
        AT_INPUT = AT_SCALE + 2 * PAIRS * sizeof(float),
        AT_BARRIERS = AT_INPUT + INPUT_SLOTS * INPUT_BYTES,
        AT_PEAKS = AT_BARRIERS + 2 * (INDEX_SLOTS + INPUT_SLOTS) * sizeof(uint64_t),
        BYTES = AT_PEAKS + PAIRS * sizeof(uint32_t),
    };
    uint8_t *memory;

    __device__ float *scales(uint32_t count) const { return (float *)(memory + AT_SCALE) + count % 2 * PAIRS; }
    __device__ uint32_t *peaks() const { return (uint32_t *)(memory + AT_PEAKS); }      // of this unit's hidden values
    __device__ uint64_t *index_full() const { return (uint64_t *)(memory + AT_BARRIERS); }
    __device__ uint64_t *index_empty() const { return index_full() + INDEX_SLOTS; }
    __device__ uint64_t *input_full() const { return index_empty() + INDEX_SLOTS; }
    __device__ uint64_t *input_empty() const { return input_full() + INPUT_SLOTS; }
};
static_assert(ring::BYTES <= 101376, "GB10 gives a block 99 KiB of shared memory");

struct job {
    mw_item *items;                     // gate's or down's; HIDDEN counts an item's finished units in `pad`
    const mw_item *with;                // up's
    const uint32_t *count;
    const uint32_t *books;              // E4M3: 8,192 codewords, then 256 residual ones
    const uint8_t *x;                   // S8 rows in beam_w's channel order, by token or (down) by pair
    const float *x_scale;               // value of a code of 1, by token or by pair
    const uint32_t *token;              // of a pair
    uint8_t *hidden;                    // down's x, by pair
    float *hidden_scale, *part_scale;   // by pair; by pair and unit until the item is whole
    float clamp;
    __nv_bfloat16 *y;                   // down's output, by pair
};

static constexpr uint32_t SIGNS = 0x80808080u;
static constexpr float ROUND = 12582912.0f;     // 1.5 x 2^23: added to it, a float rounds to a whole number in the low bits
static constexpr float S8_MAX = 127.0f, TINY = 1e-20f;

// Four values as S8 codes, plus a bias; `inverse`: code of a value of 1.
__device__ __forceinline__ uint32_t code4(const float (&v)[4], float inverse, float bias = 0.0f) {
    uint32_t w = 0;
    #pragma unroll
    for (uint32_t k = 0; k < 4; k++) { w |= (__float_as_uint(fmaf(v[k], inverse, ROUND + bias)) & 255u) << 8 * k; }
    return w;
}

__device__ __forceinline__ void mma(uint32_t (&d)[4], const uint32_t (&a)[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

/* Both books into shared memory as codes of one unit, wide enough that no two
 * codewords add up past 127. Each byte carries a bias, 128 for the two
 * together, so codewords add as 32-bit words without a carry between bytes.
 * Returns the unit; the peaks have to be zeros and are again. One book needs
 * no bias. */
template <class F> __device__ __forceinline__ float load_books(const job &j, const ring &r, uint32_t tid) {
    constexpr uint32_t FIRST = MW_BOOK / 4, WORDS = FIRST + MW_RBOOK / 4;
    uint32_t *words = (uint32_t *)r.memory, *peaks = r.peaks();
    const auto load = [&](uint32_t from, uint32_t to) {
        uint32_t top = 0;
        for (uint32_t i = from + tid; i < to; i += THREADS) {
            const uint32_t w = words[i] = j.books[i];
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) { top = max(top, w >> 8 * k & 127u); }
        }
        return top;
    };
    const auto value = [](uint32_t e4m3) { return __half2float(__nv_cvt_fp8_to_halfraw((uint8_t)e4m3, __NV_E4M3)); };
    atomicMax(peaks, load(0, FIRST));
    if constexpr (F::RESIDUAL) { atomicMax(peaks + 1, load(FIRST, WORDS)); }
    __syncthreads();
    const float residual = value(peaks[1]), unit = fmaxf((value(peaks[0]) + residual) / (S8_MAX - 1.0f), TINY);
    __syncthreads();

    const auto recode = [&](uint32_t from, uint32_t to, float bias) {
        for (uint32_t i = from + tid; i < to; i += THREADS) {
            const uint32_t w = words[i];
            float v[4];
            #pragma unroll
            for (uint32_t k = 0; k < 4; k++) { v[k] = value(w >> 8 * k); }
            words[i] = code4(v, 1.0f / unit, bias);
        }
    };
    if constexpr (F::RESIDUAL) {
        const float bias = ceilf(residual / unit) + 1.0f;
        recode(0, FIRST, 128.0f - bias);
        recode(FIRST, WORDS, bias);
    } else {
        recode(0, FIRST, 0.0f);
    }
    if (tid < 2) { peaks[tid] = 0; }
    __syncthreads();
    return unit;
}

template <uint32_t N, typename F> __device__ __forceinline__ void each(F &&f) {
    if constexpr (N > 0) {
        each<N - 1>(f);
        f(std::integral_constant<uint32_t, N - 1>{});
    }
}

// 16 bytes to `to` + J * TO from `from` + J * FROM.
template <uint32_t TO, uint32_t FROM, uint32_t N> __device__ __forceinline__ void copy16(uint32_t to, const uint8_t *from) {
    each<N>([&](auto j) {
        constexpr uint32_t J = decltype(j)::value;
        asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16;" :: "r"(to), "l"(from), "n"(J * TO), "n"(J * FROM) : "memory");
    });
}

__device__ __forceinline__ void filled(uint64_t *bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(beam_w_smem(bar)) : "memory");
}

/* Half h of row r in a tile of sixteen 32-byte rows. ldmatrix takes the same half of eight rows at
 * once: with every other four rows' halves swapped they fill the 32 banks, and a copied sector stays whole. */
__device__ __forceinline__ uint32_t place(uint32_t r, uint32_t h) { return r * STEP + (h ^ (r >> 2 & 1u)) * 16; }

// Units go round the blocks: the next one of this block is gridDim.x on.
template <role R, class F> struct unit {
    uint32_t item, part;
    __device__ unit(uint32_t work, uint32_t units) {
        const uint32_t at = min(work, units - 1);
        item = at / shape<R, F>::UNITS;
        part = at % shape<R, F>::UNITS;
    }
    __device__ uint32_t row() const { return part * shape<R, F>::OWN; }
};

/* Two warps take the index slots in turn. L1 fills by 32-byte sectors, and a
 * row's 48 bytes are one and a half: lanes 2i and 2i + 1 copy the whole one of
 * row i, a lane alone the half. The next unit's weights stream into L2 behind. */
template <role R, class F>
__device__ __forceinline__ void index_warp(const job &j, ring r, uint32_t mine, uint32_t lane, uint32_t units) {
    using S = shape<R, F>;
    constexpr uint32_t SLOTS = S::WIDTH / STAGE / 2, P = S::PARTS;
    const auto matrix = [&](uint32_t part, uint32_t item) -> const mw_item & { return part ? j.with[item] : j.items[item]; };
    const auto prefetch = [&](const unit<R, F> &u, uint32_t piece, uint32_t pieces) {
        if (lane) { return; }
        const mw_item &it = matrix(piece % P, u.item);
        const uint32_t at = piece / P;
        glmvq_mma_prefetch(it.main + (uint64_t)u.row() * S::LOW + at * (ROWS * S::LOW / pieces), ROWS * S::LOW / pieces);
        if constexpr (F::RESIDUAL) {
            glmvq_mma_prefetch(it.res + (uint64_t)u.row() * S::RES + at * (ROWS * S::RES / pieces), ROWS * S::RES / pieces);
        }
    };
    const uint32_t base = beam_w_smem(r.memory), half = lane % 2;
    // A warp of products has eight rows of each matrix or sixteen of the one: slot rows 16w + i and 32w + i.
    const uint32_t part16 = P == 2 ? lane >> 4 : 0, row16 = P == 2 ? lane >> 1 & 7u : lane >> 1;
    const uint32_t part32 = P == 2 ? lane >> 3 & 1u : 0, row32 = P == 2 ? (lane >> 4) * 8 + (lane & 7u) : lane;
    unit<R, F> now(blockIdx.x, units);
    if (blockIdx.x < units) {
        for (uint32_t piece = mine; piece < MW_PF_FIRST; piece += INDEX) { prefetch(now, piece, MW_PF_FIRST); }
    }

    uint32_t seen = mine;
    for (uint32_t work = blockIdx.x; work < units; work += gridDim.x) {
        const unit<R, F> next(work + gridDim.x, units);
        const mw_item &a = matrix(part16, now.item), &b = matrix(part32, now.item);
        const uint8_t *whole = a.main + (uint64_t)(now.row() + row16) * S::LOW + mine * (ring::LOW + 16) + half * 16;
        const uint8_t *rest = b.main + (uint64_t)(now.row() + row32) * S::LOW + mine * ring::LOW + (mine ? 0 : 32);
        const uint8_t *res = a.res + (uint64_t)(now.row() + row16) * S::RES + mine * 32 + half * 16;
        const uint8_t *high = b.plane + (uint64_t)(now.row() + row32) * S::HIGH + mine * 4;
        for (uint32_t i = mine; i < SLOTS; i += INDEX, seen += INDEX) {
            const uint32_t s = seen % ring::INDEX_SLOTS, use = seen / ring::INDEX_SLOTS;
            if (use) { beam_w_wait(r.index_empty() + s, (use - 1) & 1u); }
            const uint32_t slot = base + ring::AT_INDEX + s * ring::INDEX_BYTES;
            copy16<16 * ring::LOW, 16 / P * S::LOW, 8>(slot + lane / 2 * ring::LOW + mine * 16 + half * 16, whole);
            copy16<32 * ring::LOW, 32 / P * S::LOW, 4>(slot + lane * ring::LOW + (mine ? 0 : 32), rest);
            if constexpr (F::RESIDUAL) { copy16<16 * 32, 16 / P * S::RES, 8>(slot + ring::RES + lane * 16, res); }
            each<ROWS / 32>([&](auto k) {
                constexpr uint32_t K = decltype(k)::value;
                asm volatile("cp.async.ca.shared.global [%0+%2], [%1+%3], 4;" :: "r"(slot + ring::HIGH + lane * 4), "l"(high),
                    "n"(K * 32 * 4), "n"(K * 32 / P * S::HIGH) : "memory");
            });
            if (i == 0 && lane < P) { glmvq_mma_copy<16>(r.memory + ring::AT_INDEX + s * ring::INDEX_BYTES + ring::ITEM + lane * 16, &matrix(lane, now.item)); }
            filled(r.index_full() + s);
            whole += INDEX * ring::LOW;
            rest += INDEX * ring::LOW;
            res += INDEX * 32;
            high += INDEX * 4;
            if (work + gridDim.x < units) { prefetch(next, i, SLOTS); }
        }
        now = next;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

/* Two warps take the input slots in turn, lanes 2i and 2i + 1 row i of a tile.
 * An item of more than four tiles has two slots a step, one per warp; smaller
 * ones share a slot between steps. */
template <role R, class F>
__device__ __forceinline__ void input_warp(const job &j, ring r, uint32_t mine, uint32_t lane, uint32_t units) {
    constexpr uint32_t WIDTH = shape<R, F>::WIDTH, STAGES = WIDTH / STAGE;
    struct plan {
        const uint8_t *row[4];
        uint32_t source[4], bytes, live, tiles, slots;
    };
    const uint32_t base = beam_w_smem(r.memory), half = lane % 2;
    const auto tile_at = [&](uint32_t tiles, uint32_t k) { return tiles == 1 ? 0 : tiles == 2 ? k % 2 : tiles <= 4 ? k : mine * 4 + k; };
    const auto resolve = [&](const mw_item &it) {
        plan p;
        p.tiles = (it.tokens + TILE - 1) / TILE;
        p.slots = STAGES * (p.tiles <= 2 ? p.tiles : p.tiles <= 4 ? 4 : 8);
        p.bytes = p.live = 0;
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t m = tile_at(p.tiles, k), t = m * TILE + lane / 2, pair = it.offset + (t < it.tokens ? t : 0);
            p.source[k] = R == DOWN ? pair : j.token[pair];
            p.row[k] = j.x + (uint64_t)p.source[k] * WIDTH;
            p.bytes |= (t < it.tokens) << k;      // rows past the last pair are zeros
            p.live |= (m < p.tiles) << k;
        }
        return p;
    };

    uint32_t seen = mine, count = 0;
    plan now = resolve(j.items[unit<R, F>(blockIdx.x, units).item]), then;
    for (uint32_t work = blockIdx.x; work < units; work += gridDim.x, count++) {
        const bool more = work + gridDim.x < units;
        const mw_item &next = j.items[unit<R, F>(work + gridDim.x, units).item];
        const bool two = now.tiles > 4;
        const uint32_t steps = now.tiles == 1 ? 4 : now.tiles == 2 ? 2 : 1;       // of a slot
        const uint32_t apart = two ? STEP : 2 * steps * STEP;                     // this warp's slots in a row
        const uint32_t lines = two ? 4 : now.tiles > 2 ? 2 : 1;                   // its slots per line
        const uint8_t *from[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t step = (now.tiles == 1 ? k : now.tiles == 2 ? k / 2 : 0) + (two ? 0 : mine * steps);
            from[k] = now.row[k] + step * STEP + half * 16;
        }
        for (uint32_t i = mine; i < now.slots; i += INPUT, seen += INPUT) {
            const uint32_t s = seen % ring::INPUT_SLOTS, use = seen / ring::INPUT_SLOTS, turn = i / INPUT;
            if (use) { beam_w_wait(r.input_empty() + s, (use - 1) & 1u); }
            if (half == 0 && turn % lines == 0 && (two || now.tiles == 1 || mine == 0)) {
                const uint32_t stage = now.tiles == 1 ? i : turn / lines, line = stage + AHEAD;
                if (stage == 0) {
                    #pragma unroll
                    for (uint32_t k = 0; k < 4; k++) {
                        if (k >= now.tiles) { break; }
                        const uint32_t to = beam_w_smem(r.scales(count) + tile_at(now.tiles, k) * TILE + lane / 2);
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(to), "l"(j.x_scale + now.source[k]) : "memory");
                    }
                }
                #pragma unroll
                for (uint32_t k = 0; k < 4; k++) {
                    if (k >= now.tiles) { break; }
                    if (line < STAGES) {
                        if (now.live >> k & 1u) { asm volatile("prefetch.global.L2 [%0];" :: "l"(now.row[k] + line * STAGE)); }
                    } else if (more && turn > 1 && (then.live >> k & 1u)) {
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(then.row[k] + (line - STAGES) * STAGE));
                    }
                }
            }
            const uint32_t slot = base + ring::AT_INPUT + s * ring::INPUT_BYTES + place(lane / 2, half);
            each<4>([&](auto k) {
                constexpr uint32_t K = decltype(k)::value;
                asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n @p cp.async.cg.shared.global [%0+%3], [%1], 16, %2;\n}"
                    :: "r"(slot), "l"(from[K]), "r"((now.bytes >> K & 1u) * 16), "n"(K * TILE * STEP), "r"(now.live >> K & 1u) : "memory");
                from[K] += apart;
            });
            filled(r.input_full() + s);
            if (turn == 1) { then = resolve(next); }
        }
        now = then;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

/* F32 rows as gate and up read them, a block per row. */
enum : uint32_t { ENCODERS = 256 };
template <class F> __global__ void __launch_bounds__(ENCODERS) encode(uint8_t *codes, float *scales, const float *x) {
    constexpr uint32_t DIM = F::DIM;
    __shared__ float peaks[ENCODERS / 32];
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const float *row = x + (uint64_t)blockIdx.x * DIM;
    float v[DIM / ENCODERS / 4][4], peak = TINY;
    #pragma unroll
    for (uint32_t i = 0; i < DIM / ENCODERS / 4; i++) {
        *(float4 *)v[i] = *(const float4 *)(row + (i * ENCODERS + tid) * 4);
        #pragma unroll
        for (uint32_t k = 0; k < 4; k++) { peak = fmaxf(peak, fabsf(v[i][k])); }
    }
    for (uint32_t s = 16; s; s >>= 1) { peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, s)); }
    if (lane == 0) { peaks[tid / 32] = peak; }
    __syncthreads();
    for (uint32_t w = 0; w < ENCODERS / 32; w++) { peak = fmaxf(peak, peaks[w]); }
    #pragma unroll
    for (uint32_t i = 0; i < DIM / ENCODERS / 4; i++) {
        *(uint32_t *)(codes + (uint64_t)blockIdx.x * DIM + beam_w_perm((i * ENCODERS + tid) * 4)) = code4(v[i], S8_MAX / peak);
    }
    if (tid == 0) { scales[blockIdx.x] = peak / S8_MAX; }
}

/* Hidden rows leave their units with a scale per unit. Each unit puts four
 * pairs of an item LAG items back on one scale a pair: the work is spread
 * evenly, where an item's last unit would be the slowest block's every time. */
template <class F> __device__ __forceinline__ void rescale(const job &j, uint32_t work, uint32_t tid) {
    constexpr uint32_t PARTS = shape<HIDDEN, F>::UNITS, FFN = F::FFN;
    static_assert(FFN == 2048 && PAIRS % PARTS == 0, "a warp pair takes a row");
    if (work < LAG * PARTS) { return; }
    const uint32_t back = work - LAG * PARTS;
    const mw_item &it = j.items[back / PARTS];
    if (tid == 0) { while (*(volatile uint32_t *)&it.pad < PARTS) {} }
    beam_w_consumers_sync();
    __threadfence();
    const uint32_t t = back % PARTS * (PAIRS / PARTS) + (tid >> 6), k = tid & 63u;
    if (t >= it.tokens) { return; }
    const uint64_t pair = it.offset + t;
    const float *parts = j.part_scale + pair * PARTS;
    uint4 *codes = (uint4 *)(j.hidden + pair * FFN + k * 32);
    uint4 v[2] = {codes[0], codes[1]};
    float top = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < PARTS; i += 4) {
        const float4 p = *(const float4 *)(parts + i);
        top = fmaxf(top, fmaxf(fmaxf(p.x, p.y), fmaxf(p.z, p.w)));
    }
    uint32_t *w = (uint32_t *)v;
    #pragma unroll
    for (uint32_t i = 0; i < 8; i++) {
        float was[4];
        #pragma unroll
        for (uint32_t b = 0; b < 4; b++) { was[b] = (float)(int8_t)(w[i] >> 8 * b); }
        w[i] = code4(was, parts[k / 2] / top);
    }
    codes[0] = v[0];
    codes[1] = v[1];
    if (k == 0) { j.hidden_scale[pair] = top; }
}

/* Eight warps of products, sixteen weight rows each. */
template <role R, class F>
__device__ __forceinline__ void sum_warp(const job &j, ring r, float book_unit, uint32_t warp, uint32_t lane, uint32_t units) {
    using std::integral_constant;
    using S = shape<R, F>;
    constexpr uint32_t STAGES = S::WIDTH / STAGE;
    // Pairs g and g + 8 of a tile, weight rows 2q and 2q + 1 of an n8 tile; row g's codeword is the B fragment.
    const uint32_t g = lane >> 2, q = lane & 3u, tid = warp * 32 + lane;
    const uint32_t mine = place((lane & 7u) + (lane >> 3 & 1u) * 8, lane >> 4);               // of a tile, by ldmatrix

    uint32_t low[COLUMNS][6], res[COLUMNS][F::RESIDUAL ? 4 : 1], high[COLUMNS] = {};
    uint2 code[2][COLUMNS];                               // of this step and the next
    uint4 head[2];
    uint32_t stage = 0, slot = 0, count = 0;               // so far

    // The next stage's index words move to registers; its slot is free after two.
    const auto words = [&](bool first) {
        const uint32_t s = stage / 2 % ring::INDEX_SLOTS, odd = stage & 1u;
        const uint8_t *from = r.memory + ring::AT_INDEX + s * ring::INDEX_BYTES;
        if (!odd) { beam_w_wait(r.index_full() + s, stage / 2 / ring::INDEX_SLOTS & 1u); }
        #pragma unroll
        for (uint32_t p = 0; p < S::PARTS && first; p++) { head[p] = *(const uint4 *)(from + ring::ITEM + p * 16); }
        #pragma unroll
        for (uint32_t n = 0; n < COLUMNS; n++) {
            const uint32_t row = warp * 8 * COLUMNS + 8 * n + g;
            #pragma unroll
            for (uint32_t i = 0; i < 3; i++) {
                const uint2 v = *(const uint2 *)(from + row * ring::LOW + odd * 24 + i * 8);
                low[n][2 * i] = v.x;
                low[n][2 * i + 1] = v.y;
            }
            if constexpr (F::RESIDUAL) {
                const uint4 v = *(const uint4 *)(from + ring::RES + row * 32 + odd * 16);
                res[n][0] = v.x; res[n][1] = v.y; res[n][2] = v.z; res[n][3] = v.w;
            }
            high[n] = odd ? high[n] >> 16 : *(const uint32_t *)(from + ring::HIGH + row * 4);
        }
        if (odd) {
            __syncwarp();
            if (lane == 0) { beam_w_arrive(r.index_empty() + s); }
        }
        stage++;
    };
    const auto look = [&](auto k) {
        constexpr uint32_t K = decltype(k)::value;
        #pragma unroll
        for (uint32_t n = 0; n < COLUMNS; n++) {
            const uint32_t i = glmvq_mma8_code<K>(low[n], q) | (high[n] >> (4 * K + q) & 1u) << 12;
            const uint2 c1 = *(const uint2 *)(r.memory + i * GLMVQ_VECTOR);
            if constexpr (F::RESIDUAL) {
                const uint2 c2 = *(const uint2 *)(r.memory + MW_BOOK + (res[n][K] >> (8 * q) & 255u) * GLMVQ_VECTOR);
                code[K & 1][n] = make_uint2((c1.x + c2.x) ^ SIGNS, (c1.y + c2.y) ^ SIGNS);
            } else {
                code[K & 1][n] = c1;
            }
        }
    };

    uint32_t work = blockIdx.x;
    for (; work < units; work += gridDim.x, count++) {
        words(true);
        const uint32_t first = head[0].x, pairs = head[0].y, tiles = (pairs + TILE - 1) / TILE;
        const uint32_t part = work % S::UNITS, column = part * S::OWN + warp * (S::OWN / SUMS) + 2 * q;
        __half2 gain[COLUMNS];
        #pragma unroll
        for (uint32_t n = 0; n < COLUMNS; n++) {
            const uint4 h = head[R == DOWN ? 0 : n];
            const __half *gains = (const __half *)((uint64_t)h.z | (uint64_t)h.w << 32);
            gain[n] = *(const __half2 *)(gains + column + (R == DOWN ? 8 * n : 0));
        }

        uint32_t sum[TILES][COLUMNS][4] = {};
        const auto run = [&](auto of) {
            constexpr uint32_t N = decltype(of)::value, HELD = N == 1 ? 4 : N == 2 ? 2 : 1;   // steps of a slot
            uint32_t x[2][4];
            const uint8_t *from = nullptr;
            // Tile P % N of step P / N, one product ahead.
            const auto fetch = [&](auto p, uint32_t (&to)[4]) {
                constexpr uint32_t P = decltype(p)::value % (4 * N), M = P % N, K = P / N % HELD;
                const uint32_t s = slot % ring::INPUT_SLOTS;
                if constexpr (M % 4 == 0 && K == 0) {
                    beam_w_wait(r.input_full() + s, slot / ring::INPUT_SLOTS & 1u);
                    from = r.memory + ring::AT_INPUT + s * ring::INPUT_BYTES + mine;
                }
                beam_w_ldsm4(to, from + (K * N + M % 4) * TILE * STEP);
                if constexpr ((M % 4 == 3 || M == N - 1) && K == HELD - 1) {
                    __syncwarp();
                    if (lane == 0) { beam_w_arrive(r.input_empty() + s); }
                    slot++;
                }
            };
            look(integral_constant<uint32_t, 0>{});
            fetch(integral_constant<uint32_t, 0>{}, x[0]);
            for (uint32_t at = 0; at < STAGES; at++) {
                const bool more = at + 1 < STAGES;
                each<4 * N>([&](auto p) {
                    constexpr uint32_t P = decltype(p)::value, M = P % N, K = P / N;
                    if (P + 1 < 4 * N || more) { fetch(integral_constant<uint32_t, P + 1>{}, x[(P + 1) & 1]); }
                    if constexpr (M == 0 && K == 3) { if (more) { words(false); } }
                    #pragma unroll
                    for (uint32_t n = 0; n < COLUMNS; n++) { mma(sum[M][n], x[P & 1], code[K & 1][n]); }
                    if constexpr (M == 0) { if (K < 3 || more) { look(integral_constant<uint32_t, (K + 1) % 4>{}); } }
                });
            }
        };
        const auto pick = [&](auto self, auto of) {
            constexpr uint32_t N = decltype(of)::value;
            if constexpr (N < TILES) { if (tiles > N) { self(self, integral_constant<uint32_t, N + 1>{}); return; } }
            run(of);
        };
        pick(pick, integral_constant<uint32_t, 1>{});

        const float *scales = r.scales(count);
        if constexpr (R == DOWN) {
            #pragma unroll
            for (uint32_t m = 0; m < TILES; m++) {
                if (m >= tiles) { break; }
                #pragma unroll
                for (uint32_t h = 0; h < 2; h++) {
                    const uint32_t t = m * TILE + h * 8 + g;
                    if (t >= pairs) { continue; }
                    const float scale = scales[t] * book_unit;
                    __nv_bfloat16 *to = j.y + (uint64_t)(first + t) * F::DIM + column;
                    #pragma unroll
                    for (uint32_t n = 0; n < COLUMNS; n++) {
                        const float2 f = __half22float2(gain[n]);
                        *(__nv_bfloat162 *)(to + 8 * n) = __floats2bfloat162_rn((float)(int)sum[m][n][2 * h] * scale * f.x, (float)(int)sum[m][n][2 * h + 1] * scale * f.y);
                    }
                }
            }
        } else {
            // sum[m][0] is gate's and sum[m][1] up's, of the same pairs and channels.
            uint32_t *peaks = r.peaks();
            const float2 a = __half22float2(gain[0]), b = __half22float2(gain[1]);
            #pragma unroll
            for (uint32_t m = 0; m < TILES; m++) {
                if (m >= tiles) { break; }
                #pragma unroll
                for (uint32_t h = 0; h < 2; h++) {
                    const uint32_t t = m * TILE + h * 8 + g;
                    const float scale = scales[t] * book_unit;
                    const float v = glmvq_swiglu_value<F::CLAMP>((float)(int)sum[m][0][2 * h] * (scale * a.x), (float)(int)sum[m][1][2 * h] * (scale * b.x), j.clamp);
                    const float w = glmvq_swiglu_value<F::CLAMP>((float)(int)sum[m][0][2 * h + 1] * (scale * a.y), (float)(int)sum[m][1][2 * h + 1] * (scale * b.y), j.clamp);
                    sum[m][0][2 * h] = __float_as_uint(v);
                    sum[m][0][2 * h + 1] = __float_as_uint(w);
                    float peak = fmaxf(fmaxf(fabsf(v), fabsf(w)), TINY);
                    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 1));
                    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, 2));
                    if (!q) { atomicMax(peaks + t, __float_as_uint(peak)); }
                }
            }
            beam_w_consumers_sync();
            const uint32_t at4 = beam_w_perm(part * S::OWN + warp * 8 + (q & 2u) * 2);
            #pragma unroll
            for (uint32_t m = 0; m < TILES; m++) {
                if (m >= tiles) { break; }
                uint32_t half[2];
                #pragma unroll
                for (uint32_t h = 0; h < 2; h++) {
                    const float inverse = S8_MAX / __uint_as_float(peaks[m * TILE + h * 8 + g]);
                    const uint32_t v = __float_as_uint(fmaf(__uint_as_float(sum[m][0][2 * h]), inverse, ROUND));
                    const uint32_t w = __float_as_uint(fmaf(__uint_as_float(sum[m][0][2 * h + 1]), inverse, ROUND));
                    half[h] = (v & 255u) | (w & 255u) << 8;
                }
                // Four channels a store: an even lane has pair g's, an odd one pair g + 8's.
                const uint32_t odd = q & 1u, other = __shfl_xor_sync(~0u, half[odd ^ 1u], 1);
                const uint32_t t = m * TILE + odd * 8 + g;
                if (t < pairs) { *(uint32_t *)(j.hidden + (uint64_t)(first + t) * F::FFN + at4) = odd ? other | half[1] << 16 : half[0] | other << 16; }
            }
            if (tid < pairs) { j.part_scale[(uint64_t)(first + tid) * S::UNITS + part] = __uint_as_float(peaks[tid]) / S8_MAX; }
            __threadfence();
            beam_w_consumers_sync();
            if (tid < PAIRS) { peaks[tid] = 0; }
            if (tid == 0) { atomicAdd((uint32_t *)&j.items[work / S::UNITS].pad, 1u); }
            rescale<F>(j, work, tid);
        }
    }
    for (; R == HIDDEN && work < units + LAG * S::UNITS; work += gridDim.x) { rescale<F>(j, work, tid); }
}

template <role R, class F>
__global__ void __launch_bounds__(THREADS, 1) project(job j) {
    extern __shared__ __align__(16) uint8_t memory[];
    const ring r{memory};
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (tid == 0) {
        const auto init = [](uint64_t *bar, uint32_t slots, uint32_t arrivals) {
            for (uint32_t s = 0; s < slots; s++) {
                asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(bar + s)), "r"(arrivals) : "memory");
            }
        };
        init(r.index_full(), ring::INDEX_SLOTS, 32);
        init(r.index_empty(), ring::INDEX_SLOTS, SUMS);
        init(r.input_full(), ring::INPUT_SLOTS, 32);
        init(r.input_empty(), ring::INPUT_SLOTS, SUMS);
    }
    if (tid < PAIRS) { r.peaks()[tid] = 0; }
    __syncthreads();
    const float unit = load_books<F>(j, r, tid);

    const uint32_t units = *j.count * shape<R, F>::UNITS;
    if (warp < SUMS) { sum_warp<R, F>(j, r, unit, warp, lane, units); }
    else if (warp < SUMS + INDEX) { index_warp<R, F>(j, r, warp - SUMS, lane, units); }
    else { input_warp<R, F>(j, r, warp - SUMS - INDEX, lane, units); }
}

}  // namespace flash_tiles

#endif
