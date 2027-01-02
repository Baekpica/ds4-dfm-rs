#ifndef DS4_AGNES_EXPERTS_CUH
#define DS4_AGNES_EXPERTS_CUH

#include "agnes_dense.cuh"

/* Agnes-3.1-Pro's routed experts (HSS4 version 3):
 *
 *   W[r][4b + d] = gain[r][b / 32] * ((s_d ? -C[i][d] : C[i][d]) + R[k][d])
 *
 * The release stores a matrix plane by plane (gains, words, residual indices),
 * so a tile's next columns lie in 256 places. Loading repacks each matrix, in
 * place and bit for bit, into records a tile reads front to back:
 *
 *   expert: [gate and up: 10 tiles x 20 records][down: 20 tiles x 5 records]
 *   record: 128 weight rows x 128 columns in the lanes' order
 *
 * A gate/up tile is 64 features, rows f of both matrices. */
namespace agx {

enum : uint32_t {
    HIDDEN = 2560, FF = 640, EXPERTS = 512, USED = 10,
    WORDS = 4096, RESIDUALS = 64, BOOK = WORDS + RESIDUALS,
    HEADER = 128, ALIGN = 4096,                   // of the release's matrices
    ROWS = 128, GROUP = 128, STAGE = 64,          // weight rows a tile, columns a gain, columns a stage
    SUMS = 8,                                     // blocks of sixteen weight rows
};

enum part { GLU, DOWN };

// Rows 8w + g (GLU: of gate and of up) or 16w + g and 16w + g + 8 of a tile belong to warp w, lanes 4g .. 4g + 3.
struct record {
    uint4 word[2][SUMS][32];                      // by stage: lane c's four code words of both rows
    uint32_t low[2][SUMS][32];                    // their residual indices, 24 bits a row
    uint16_t high[2][SUMS][32];
    uint32_t gain[SUMS][8];                       // F16 of both rows
};
static_assert(sizeof(record) == 11520, "5.625 bits a weight");

template <part P> struct shape {
    static constexpr uint32_t COLS = P == GLU ? HIDDEN : FF, OUTS = P == GLU ? FF : HIDDEN;
    static constexpr uint32_t TILES = P == GLU ? FF / 64 : HIDDEN / ROWS, RECORDS = COLS / GROUP, STAGES = 2 * RECORDS;
    static constexpr uint32_t GAINS = COLS / GROUP * 2, WORD_ROW = COLS / 2, RES_ROW = COLS / 16 * 3;     // bytes a row
    static constexpr uint32_t AT_WORDS = HEADER + OUTS * GAINS, AT_RES = AT_WORDS + OUTS * WORD_ROW;
};
static constexpr uint32_t MATRIX = (shape<GLU>::AT_RES + FF * shape<GLU>::RES_ROW + ALIGN - 1) / ALIGN * ALIGN;
static constexpr uint32_t EXPERT = 3 * MATRIX;
static_assert(shape<DOWN>::AT_RES + HIDDEN * shape<DOWN>::RES_ROW <= MATRIX, "three equal matrices an expert");
static_assert(shape<GLU>::TILES * shape<GLU>::RECORDS * sizeof(record) <= 2 * MATRIX, "records fit the planes' place");

template <part P> __host__ __device__ __forceinline__ const record *records(const uint8_t *experts, uint32_t expert, uint32_t tile) {
    return (const record *)(experts + (uint64_t)expert * EXPERT + (P == GLU ? 0 : 2 * MATRIX)) + tile * shape<P>::RECORDS;
}

// A record a block, from one expert's planes.
template <part P> __global__ void pack(uint8_t *to, const uint8_t *from) {
    using S = shape<P>;
    const uint32_t at = blockIdx.x % (S::TILES * S::RECORDS), e = blockIdx.x / (S::TILES * S::RECORDS);
    const uint32_t tile = at / S::RECORDS, group = at % S::RECORDS, w = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, c = lane & 3u;
    record &out = const_cast<record *>(records<P>(to, e, tile))[group];
    uint2 word[2][2];
    uint32_t res[2][2], gain[2];
    for (uint32_t r = 0; r < 2; r++) {
        const uint8_t *m = from + (uint64_t)e * EXPERT + (P == GLU ? r : 2) * MATRIX;
        const uint32_t row = P == GLU ? tile * 64 + 8 * w + g : tile * ROWS + 16 * w + 8 * r + g;
        gain[r] = ((const uint16_t *)(m + HEADER + row * S::GAINS))[group];
        for (uint32_t s = 0; s < 2; s++) {
            word[s][r] = ((const uint2 *)(m + S::AT_WORDS + row * S::WORD_ROW))[(2 * group + s) * 4 + c];
            const uint8_t *b = m + S::AT_RES + row * S::RES_ROW + (2 * group + s) * 12 + 3 * c;
            res[s][r] = b[0] | b[1] << 8 | b[2] << 16;
        }
    }
    for (uint32_t s = 0; s < 2; s++) {
        out.word[s][w][lane] = make_uint4(word[s][0].x, word[s][0].y, word[s][1].x, word[s][1].y);
        out.low[s][w][lane] = res[s][0] | res[s][1] << 24;
        out.high[s][w][lane] = res[s][1] >> 8;
    }
    if (!c) { out.gain[w][g] = gain[0] | gain[1] << 16; }
}

/* 8,192 rows reach nearly all of 512 experts: half of them get under fifty
 * routed rows, the hottest 6,000. An item is a tile of weights by up to 128
 * routed rows of one expert and multiplies only the columns it has. A block
 * walks its items record by record:
 *
 *   warps 0-7    products: a quarter of the weight rows by half of the columns
 *                each, as square as it gets, to load the fewest codes
 *   warps 8-11   records to codes, and the columns of input rows that come after
 *
 * Lookups take as long as the products of 64 rows, so they overlap them: a
 * record waits in the decoders' registers, in shared memory and in the
 * products' registers.
 *
 * Products are S8 by S8, added as floats wherever a gain or an input scale
 * changes. Gate and up read the block's input tiles (agnes_dense.cuh) and
 * leave features, tile by tile the stages that down reads. Down's rows stay
 * S8 and apart, a quarter of their F32 size, with a scale for sixteen
 * values, so that no warp waits for another's: adding them into the block
 * output from here took as long as the products. */
enum : uint32_t {
    COLS = 128,                                   // routed rows of an item
    MULTIPLIERS = 8, SIDE = 4,                    // warps of products: SIDE by weight rows, the others by columns
    MINE = COLS * SIDE / MULTIPLIERS, FRAGS = MINE / 8,
    BLOCKS = SUMS / SIDE, TURN = 2,               // blocks of sixteen weight rows a warp; fragments in turns
    DECODERS = 4, MATES = SUMS / DECODERS,        // blocks a decoder works for
    THREADS = (MULTIPLIERS + DECODERS) * 32,
    RECORDS_AHEAD = 3, INPUT_AHEAD = 2,           // records on their way to L2: with ten, they push each other out
    OWN = 16, SCALES = HIDDEN / OWN,              // down's outputs of a warp, and of a row by scale
};

static constexpr float TINY = agn::TINY;

// A tile of gate and up's products by routed row.
struct feature { int8_t code[COLS][STAGE]; float scale[COLS]; };

// Up to COLS routed rows of one expert, from sorted row `first`; `id` finds their features.
struct batch { uint32_t expert, first, rows, id; };

/* The batches of `bounds` (first sorted row by expert): an expert's follow
 * each other, which then find their weights in L2, and the experts of a
 * single batch, which wait for DRAM, lie evenly among the others, which wait
 * for products. */
__global__ void split(batch *to, uint32_t *count, const uint32_t *bounds) {
    __shared__ uint32_t parts[EXPERTS];
    const uint32_t e = threadIdx.x, rows = bounds[e + 1] - bounds[e];
    parts[e] = (rows + COLS - 1) / COLS;
    __syncthreads();
    uint32_t all = 0, before = 0, singles = 0, singles_before = 0;
    for (uint32_t i = 0; i < EXPERTS; i++) {
        all += parts[i];
        singles += parts[i] == 1;
        before += i < e ? parts[i] : 0;
        singles_before += i < e && parts[i] == 1;
    }
    if (!e) { *count = all; }
    const uint32_t many = all - singles;
    for (uint32_t k = 0; k < parts[e]; k++) {
        // floor(i n / a) and ceil((j + 1) n / (n - a)) - 1 share out n places.
        const uint32_t j = before - singles_before + k;
        to[parts[e] == 1 ? singles_before * all / singles : ((j + 1) * all + many - 1) / many - 1] =
            {e, bounds[e] + k * COLS, min((uint32_t)COLS, rows - k * COLS), before + k};
    }
}

// Scales are the value of a code of 1.
struct job {
    const uint8_t *experts;
    const uint32_t *books;                        // BOOK words a projection
    const float *units;                           // scales of the books
    const agn::stage *tiles;                      // of the block's input
    const uint32_t *pair;                         // token * USED + k of a sorted row; a pair's expert for a few rows
    const batch *batches;
    const uint32_t *count;
    feature *features;                            // [batch or pair][tile of gate and up]
    uint8_t *out, *out_scale;                     // pairs x 2560 codes, x SCALES
};

// Scales of down's rows: floats of three fraction bits from 2^-24 on.
static constexpr uint32_t STEP_BIT = 20, STEP_ZERO = (127 - 24) << 3;
__device__ __forceinline__ float from_step(uint32_t e) { return __uint_as_float((e + STEP_ZERO) << STEP_BIT); }
__device__ __forceinline__ uint32_t to_step(float least) {
    const int up = (int)((__float_as_uint(least) + (1u << STEP_BIT) - 1) >> STEP_BIT) - (int)STEP_ZERO;
    return (uint32_t)min(max(up, 0), 255);
}

// Nearest code of v / step, in the low byte.
__device__ __forceinline__ uint32_t code_of(float v, float by) { return __float_as_uint(fmaf(v, by, 12582912.0f)); }

/* A codebook in shared memory. A random word in each lane takes the banks
 * three turns or more: residuals, few enough, lie there once for every four
 * lanes. */
struct book {
    enum : uint32_t { COPIES = 8 };
    uint32_t word[WORDS], rest[RESIDUALS][COPIES];
    __device__ __forceinline__ void load(const uint32_t *from) {
        for (uint32_t i = threadIdx.x; i < WORDS; i += blockDim.x) { word[i] = from[i]; }
        for (uint32_t i = threadIdx.x; i < RESIDUALS * COPIES; i += blockDim.x) { rest[i / COPIES][i % COPIES] = from[WORDS + i / COPIES]; }
    }
};

// A record as codes: lanes' fragments of both rows, and the rows' gains.
struct weights { uint4 code[2][2][SUMS][32]; float2 gain[SUMS][8]; };    // [stage][half]

// As many columns of an item's input rows. Gate and up's scales, one for both stages, lie beside the second.
struct columns { feature stage[2]; };

template <part P> struct room {
    static constexpr uint32_t SLOTS = P == GLU ? 2 : 3, HALF = MINE / 2;
    book books[P == GLU ? 2 : 1];
    agn::ring<weights, 1, MULTIPLIERS> w;
    agn::ring<columns, SLOTS, MULTIPLIERS> x;
    union {
        feature glu;
        float part[SIDE][COLS];                   // what each warp finds to be its columns' peaks
        struct { uint8_t code[HALF][BLOCKS][OWN], step[HALF][BLOCKS]; } down[MULTIPLIERS];
    } out;
};
static_assert(sizeof(room<GLU>) <= 101376 && sizeof(room<DOWN>) <= 101376, "GB10 gives a block 99 KiB of shared memory");

// An expert's tiles go together: they read the same input rows.
template <part P> struct work {
    batch b;
    uint32_t tile;
    __device__ __forceinline__ work(const job &j, uint32_t i) {
        b = j.batches[i / shape<P>::TILES];
        tile = i % shape<P>::TILES;
    }
    __device__ __forceinline__ const record *at(const job &j) const { return records<P>(j.experts, b.expert, tile); }
};

// A lane's part of a record, and its eight blocks of both rows looked up.
struct raw {
    uint4 word[2];
    uint32_t low[2], high[2], gain;
    __device__ __forceinline__ void load(const record &rec, uint32_t warp, uint32_t lane) {
        #pragma unroll
        for (uint32_t s = 0; s < 2; s++) {
            word[s] = rec.word[s][warp][lane];
            low[s] = rec.low[s][warp][lane];
            high[s] = rec.high[s][warp][lane];
        }
        gain = rec.gain[warp][lane >> 2];
    }
};
struct looked {
    uint4 word[2];
    uint32_t c[2][8], r[2][8], gain;
};

__device__ __forceinline__ uint32_t code_word(const uint4 (&q)[2], uint32_t row, uint32_t b) {
    const uint4 w = q[b / 4];
    return row ? (b & 2 ? w.w : w.z) : (b & 2 ? w.y : w.x);
}

template <part P> __device__ __forceinline__ void look(looked &v, const book *books, const raw &from) {
    v.word[0] = from.word[0];
    v.word[1] = from.word[1];
    v.gain = from.gain;
    #pragma unroll
    for (uint32_t s = 0; s < 2; s++) {
        #pragma unroll
        for (uint32_t row = 0; row < 2; row++) {
            const uint32_t res = row ? __funnelshift_r(from.low[s], from.high[s], 24) : from.low[s];
            const book &in = books[P == GLU ? row : 0];
            #pragma unroll
            for (uint32_t b = 0; b < 4; b++) {
                const uint32_t w = code_word(v.word, row, 4 * s + b);
                v.c[row][4 * s + b] = in.word[(b & 1 ? w >> 16 : w) & (WORDS - 1)];
                v.r[row][4 * s + b] = in.rest[res >> 6 * b & (RESIDUALS - 1)][threadIdx.x % book::COPIES];
            }
        }
    }
}

// Sign bit d of a code word onto bit 7 of byte d; the product leaves other bits set.
__device__ __forceinline__ uint32_t signs(uint32_t w, uint32_t b) { return (b & 1 ? w >> 28 : w >> 12 & 15u) * 0x10204080u; }

// Weight codes of both rows' blocks. Magnitude bytes are n + 128 for (n + 1/2) units: NOT negates. Residual bytes add without a carry.
__device__ __forceinline__ void weigh(uint32_t (&a)[2][8], const looked &v) {
    #pragma unroll
    for (uint32_t row = 0; row < 2; row++) {
        #pragma unroll
        for (uint32_t b = 0; b < 8; b++) {
            uint32_t mask;
            asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(mask) : "r"(signs(code_word(v.word, row, b), b)));
            a[row][b] = ((v.c[row][b] ^ mask) + v.r[row][b]) ^ 0x80808080u;
        }
    }
}

/* What a decoder copies, records counted from the block's first item on. `now`
 * and `next` are the item that input copies have reached and the one behind it. */
template <part P> struct feeder {
    using S = shape<P>;
    static constexpr uint32_t ROWS_EACH = P == GLU ? COLS * 4 / (DECODERS * 32) : 0;     // sixteen bytes of four input rows a lane
    const job &j;
    room<P> &m;
    uint32_t items, reached, mine, c;
    work<P> now, next;
    uint32_t token[2][ROWS_EACH + 1];             // the lane's rows of both items
    __device__ __forceinline__ feeder(const job &job, room<P> &room, uint32_t total)
        : j(job), m(room), items((total - 1 - blockIdx.x) / gridDim.x + 1), reached(0), mine((threadIdx.x - MULTIPLIERS * 32) / 4),
          c(threadIdx.x & 3u), now(j, item(0)), next(j, item(1)) {
        name(token[0], now.b);
        name(token[1], next.b);
    }
    __device__ __forceinline__ uint32_t item(uint32_t k) const { return blockIdx.x + min(k, items - 1) * gridDim.x; }
    __device__ __forceinline__ uint32_t all() const { return items * S::RECORDS; }
    __device__ __forceinline__ uint32_t own(uint32_t k) const { return mine + k * (DECODERS * 32 / 4); }
    __device__ __forceinline__ void name(uint32_t (&t)[ROWS_EACH + 1], const batch &b) const {
        #pragma unroll
        for (uint32_t k = 0; k < ROWS_EACH; k++) { t[k] = __ldg(j.pair + b.first + min(own(k), b.rows - 1)) / USED; }
    }

    // Record r of the item at hand or of the next one.
    __device__ __forceinline__ const record *at(uint32_t r) const { return (r / S::RECORDS == reached ? now : next).at(j) + r % S::RECORDS; }

    // Gate and up's records make room in L2 for input rows, which ten experts read.
    __device__ __forceinline__ void record_ahead(uint32_t r) const {
        if (threadIdx.x != MULTIPLIERS * 32 || r >= all() || r / S::RECORDS > reached + 1) { return; }
        uint64_t once = 0;
        if (P == GLU) { asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(once)); }
        asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(at(r)), "r"((uint32_t)sizeof(record)), "l"(once));
    }

    __device__ __forceinline__ void columns_in(uint32_t r) {
        if (r >= all()) { return; }
        if (r / S::RECORDS != reached) {
            reached++;
            now = next;
            next = work<P>(j, item(reached + 1));
            #pragma unroll
            for (uint32_t k = 0; k < ROWS_EACH; k++) { token[0][k] = token[1][k]; }
            name(token[1], next.b);
        }
        if constexpr (P == GLU) { gather(r, r % S::RECORDS); }
        else if (threadIdx.x == MULTIPLIERS * 32) {
            constexpr uint32_t SCALE_BYTES = sizeof(feature::scale);
            const feature *from = j.features + (uint64_t)now.b.id * shape<GLU>::TILES + r % S::RECORDS * 2;
            columns &to = m.x.vacant(r);
            uint64_t *full = m.x.full + r % room<P>::SLOTS;
            const uint32_t bytes = (now.b.rows + 7) / 8 * 8 * STAGE;
            agn::expect(full, 2 * (bytes + SCALE_BYTES));
            #pragma unroll
            for (uint32_t st = 0; st < 2; st++) {
                agn::bulk(to.stage[st].code, from[st].code, bytes, full);
                agn::bulk(to.stage[st].scale, from[st].scale, SCALE_BYTES, full);
            }
        }
    }

    __device__ __forceinline__ void gather(uint32_t r, uint32_t group) {
        constexpr uint32_t HALF = agn::TOKENS / 2;
        const auto tile = [&](uint32_t token, uint32_t group) { return j.tiles + token / agn::TOKENS * S::STAGES + 2 * group; };
        columns &to = m.x.vacant(r);
        #pragma unroll
        for (uint32_t k = 0; k < ROWS_EACH; k++) {
            if (own(k) >= now.b.rows) { break; }
            const uint32_t t = token[0][k] % agn::TOKENS;
            const agn::stage *from = tile(token[0][k], group);
            #pragma unroll
            for (uint32_t st = 0; st < 2; st++) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(beam_w_smem(to.stage[st].code[own(k)] + 16 * c)), "l"(from[st].code[t] + 16 * c) : "memory");
            }
            if (!c) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(beam_w_smem(to.stage[1].scale + own(k))), "l"(from[t / HALF].scale + t % HALF) : "memory"); }
        }
        #pragma unroll
        for (uint32_t k = 0; k < ROWS_EACH; k++) {
            const bool same = group + INPUT_AHEAD < S::RECORDS;
            if (c > 1 || own(k) >= (same ? now : next).b.rows) { break; }
            const uint32_t t = token[same ? 0 : 1][k];
            asm volatile("prefetch.global.L2 [%0];" :: "l"(tile(t, same ? group + INPUT_AHEAD : group + INPUT_AHEAD - S::RECORDS)[c].code[t % agn::TOKENS]));
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(beam_w_smem(m.x.full + r % room<P>::SLOTS)) : "memory");
    }
};

template <part P> __device__ __forceinline__ void decode(const job &j, room<P> &m, uint32_t total) {
    constexpr uint32_t AHEAD = room<P>::SLOTS - 1;
    const uint32_t lane = threadIdx.x & 31u, first = (threadIdx.x / 32 - MULTIPLIERS) * MATES;
    feeder<P> feed(j, m, total);
    const uint32_t all = feed.all();
    raw ahead[MATES];
    const auto load = [&](uint32_t r) {
        const record *from = feed.at(r);
        #pragma unroll
        for (uint32_t i = 0; i < MATES; i++) { ahead[i].load(*from, first + i, lane); }
    };
    for (uint32_t r = 0; r < RECORDS_AHEAD; r++) { feed.record_ahead(r); }
    load(0);
    for (uint32_t r = 0; r < AHEAD; r++) { feed.columns_in(r); }
    for (uint32_t r = 0; r < all; r++) {
        uint32_t a[MATES][2][8];
        float2 gain[MATES];
        {
            looked v[MATES];
            #pragma unroll
            for (uint32_t i = 0; i < MATES; i++) { look<P>(v[i], m.books, ahead[i]); }
            if (r + 1 < all) { load(r + 1); }
            feed.record_ahead(r + RECORDS_AHEAD);
            #pragma unroll
            for (uint32_t i = 0; i < MATES; i++) {
                weigh(a[i], v[i]);
                gain[i] = __half22float2(*(const __half2 *)&v[i].gain);
            }
        }
        weights &to = m.w.vacant(r);
        #pragma unroll
        for (uint32_t i = 0; i < MATES; i++) {
            #pragma unroll
            for (uint32_t h = 0; h < 4; h++) { to.code[h / 2][h % 2][first + i][lane] = make_uint4(a[i][0][2 * h], a[i][1][2 * h], a[i][0][2 * h + 1], a[i][1][2 * h + 1]); }
            if (!(lane & 3u)) { to.gain[first + i][lane / 4] = gain[i]; }
        }
        m.w.post(r, lane);
        feed.columns_in(r + AHEAD);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

/* A warp of products: its blocks of weight rows and its columns. Lane (g, c)
 * ends with rows g and g + 8 of a block for columns 2c and 2c + 1 of a
 * fragment. */
struct place {
    uint32_t warp, lane, g, c, block, col;
    __device__ __forceinline__ place() : warp(threadIdx.x / 32), lane(threadIdx.x & 31u), g(lane >> 2), c(lane & 3u),
                                         block(warp % SIDE * BLOCKS), col(warp / SIDE * MINE) {}
    __device__ __forceinline__ uint32_t frags(const batch &b) const { return b.rows > col ? (min(b.rows - col, (uint32_t)MINE) + 7) / 8 : 0; }
};
typedef float sums[BLOCKS][FRAGS][4];

// The largest value of the lanes that share c.
__device__ __forceinline__ float peak_of(float v) {
    #pragma unroll
    for (uint32_t i = 4; i < 32; i *= 2) { v = fmaxf(v, __shfl_xor_sync(~0u, v, i)); }
    return v;
}

// Gate and up's item: silu(gate) * up in S8, 127 at the peak of a routed row's 64.
__device__ __forceinline__ void leave(const job &j, room<GLU> &m, const work<GLU> &w, sums &acc, const place &at) {
    const uint32_t frags = at.frags(w.b), tid = threadIdx.x;
    #pragma unroll
    for (uint32_t f = 0; f < FRAGS; f++) {
        if (f >= frags) { break; }
        float most[2] = {};
        #pragma unroll
        for (uint32_t i = 0; i < 2 * BLOCKS; i++) {
            float (&v)[4] = acc[i / 2][f];
            const float gate = v[i % 2] * j.units[0];
            v[i % 2] = gate / (1.0f + expf(-gate)) * (v[2 + i % 2] * j.units[1]);
            most[i % 2] = fmaxf(most[i % 2], fabsf(v[i % 2]));
        }
        const float2 peak = make_float2(peak_of(most[0]), peak_of(most[1]));
        if (!at.g) { *(float2 *)(m.out.part[at.warp % SIDE] + at.col + 8 * f + 2 * at.c) = peak; }
    }
    beam_w_consumers_sync();
    float peak = TINY;
    if (tid < w.b.rows) {
        #pragma unroll
        for (uint32_t k = 0; k < SIDE; k++) { peak = fmaxf(peak, m.out.part[k][tid]); }
    }
    beam_w_consumers_sync();
    if (tid < COLS) { m.out.glu.scale[tid] = peak / 127.0f; }
    beam_w_consumers_sync();
    #pragma unroll
    for (uint32_t f = 0; f < FRAGS; f++) {
        if (f >= frags) { break; }
        const uint32_t t = at.col + 8 * f + 2 * at.c;
        const float2 scale = *(const float2 *)(m.out.glu.scale + t);
        const float by[2] = {1.0f / scale.x, 1.0f / scale.y};
        #pragma unroll
        for (uint32_t i = 0; i < 2 * BLOCKS; i++) { m.out.glu.code[t + i % 2][(at.block + i / 2) * 8 + at.g] = (int8_t)code_of(acc[i / 2][f][i % 2], by[i % 2]); }
    }
    beam_w_consumers_sync();
    feature &to = j.features[(uint64_t)w.b.id * shape<GLU>::TILES + w.tile];
    #pragma unroll
    for (uint32_t i = tid; i < COLS * STAGE / 16; i += MULTIPLIERS * 32) {
        if (i / 4 < w.b.rows) { ((uint4 *)to.code)[i] = ((const uint4 *)m.out.glu.code)[i]; }
    }
    if (tid < COLS / 4) { ((float4 *)to.scale)[tid] = ((const float4 *)m.out.glu.scale)[tid]; }
}

// Down's item: a warp codes and stores its outputs of its columns' rows.
__device__ __forceinline__ void leave(const job &j, room<DOWN> &m, const work<DOWN> &w, sums &acc, const place &at) {
    constexpr uint32_t HALF = room<DOWN>::HALF;
    const uint32_t first = w.b.first + at.col, end = w.b.first + w.b.rows, group = w.tile * SUMS + at.block;
    auto &mine = m.out.down[at.warp];
    #pragma unroll
    for (uint32_t t0 = 0; t0 < MINE; t0 += HALF) {
        if (first + t0 >= end) { break; }
        __syncwarp();
        #pragma unroll
        for (uint32_t i = 0; i < HALF / 8 * 2 * BLOCKS; i++) {
            const uint32_t h = i % 2, b = i / 2 % BLOCKS, f = i / 2 / BLOCKS, t = 8 * f + 2 * at.c + h;
            const float (&v)[4] = acc[b][t0 / 8 + f];
            const uint32_t step = to_step(peak_of(fmaxf(fabsf(v[h]), fabsf(v[2 + h]))) * j.units[0] / 127.0f);
            const float by = j.units[0] / from_step(step);
            mine.code[t][b][at.g] = (uint8_t)code_of(v[h], by);
            mine.code[t][b][at.g + 8] = (uint8_t)code_of(v[2 + h], by);
            if (!at.g) { mine.step[t][b] = (uint8_t)step; }
        }
        __syncwarp();
        #pragma unroll
        for (uint32_t i = at.lane; i < HALF * BLOCKS; i += 32) {
            const uint32_t t = i / BLOCKS, b = i % BLOCKS;
            if (first + t0 + t >= end) { break; }
            const uint64_t pair = __ldg(j.pair + first + t0 + t);
            *(uint4 *)(j.out + pair * HIDDEN + (group + b) * OWN) = *(const uint4 *)mine.code[t][b];
            j.out_scale[pair * SCALES + group + b] = mine.step[t][b];
        }
    }
}

template <part P> __device__ __forceinline__ void multiply(const job &j, room<P> &m, uint32_t total) {
    const place at;
    for (uint32_t i = blockIdx.x, r = 0; i < total; i += gridDim.x) {
        const work<P> w(j, i);
        const uint32_t frags = at.frags(w.b);
        sums acc;
        #pragma unroll
        for (uint32_t e = 0; e < BLOCKS * FRAGS * 4; e++) { acc[e / 4 / FRAGS][e / 4 % FRAGS][e % 4] = 0.0f; }
        for (const uint32_t end = r + shape<P>::RECORDS; r < end; r++) {
            const weights &from = m.w.await(r);
            uint4 a[BLOCKS][2][2];
            float2 gain[BLOCKS];
            #pragma unroll
            for (uint32_t b = 0; b < BLOCKS; b++) {
                gain[b] = from.gain[at.block + b][at.g];
                #pragma unroll
                for (uint32_t h = 0; h < 4; h++) { a[b][h / 2][h % 2] = from.code[h / 2][h % 2][at.block + b][at.lane]; }
            }
            m.w.release(r, at.lane);

            const columns &x = m.x.await(r);
            #pragma unroll
            for (uint32_t f = 0; f < FRAGS; f += TURN) {
                if (f >= frags) { break; }
                const uint32_t t = at.col + 8 * f;
                uint32_t sum[BLOCKS * TURN][4];
                float part[BLOCKS * TURN][4];
                #pragma unroll
                for (uint32_t st = 0; st < 2; st++) {
                    uint4 codes[TURN];
                    #pragma unroll
                    for (uint32_t h = 0; h < TURN; h++) { codes[h] = *(const uint4 *)(x.stage[st].code[t + 8 * h + at.g] + 16 * at.c); }
                    #pragma unroll
                    for (uint32_t k = 0; k < BLOCKS * TURN; k++) {
                        if (P == DOWN || !st) { sum[k][0] = sum[k][1] = sum[k][2] = sum[k][3] = agn::ZERO; }
                    }
                    #pragma unroll
                    for (uint32_t h = 0; h < 2; h++) {
                        #pragma unroll
                        for (uint32_t k = 0; k < BLOCKS * TURN; k++) {
                            const uint4 &w = a[k / TURN][st][h], &c = codes[k % TURN];
                            agn::mma(sum[k], w.x, w.y, w.z, w.w, h ? c.z : c.x, h ? c.w : c.y);
                        }
                    }
                    if (P == GLU && !st) { continue; }
                    #pragma unroll
                    for (uint32_t k = 0; k < BLOCKS * TURN; k++) {
                        const float2 by = *(const float2 *)(x.stage[st].scale + t + 8 * (k % TURN) + 2 * at.c);
                        #pragma unroll
                        for (uint32_t e = 0; e < 4; e++) {
                            const float v = agn::value(sum[k][e]), scale = e & 1 ? by.y : by.x;
                            part[k][e] = P == DOWN && st ? fmaf(v, scale, part[k][e]) : v * scale;
                        }
                    }
                }
                #pragma unroll
                for (uint32_t k = 0; k < BLOCKS * TURN; k++) {
                    float (&to)[4] = acc[k / TURN][f + k % TURN];
                    #pragma unroll
                    for (uint32_t e = 0; e < 4; e++) { to[e] = fmaf(part[k][e], e < 2 ? gain[k / TURN].x : gain[k / TURN].y, to[e]); }
                }
            }
            m.x.release(r, at.lane);
        }
        leave(j, m, w, acc, at);
    }
}

template <part P> __global__ void __launch_bounds__(THREADS, 1) project(job j) {
#if __CUDA_ARCH__ >= 900
    extern __shared__ __align__(16) uint8_t memory[];
    room<P> &m = *(room<P> *)memory;
    const uint32_t tid = threadIdx.x, total = *j.count * shape<P>::TILES;
    for (uint32_t i = 0; i < (P == GLU ? 2 : 1); i++) { m.books[i].load(j.books + i * BOOK); }
    if (!tid) {
        m.w.open(DECODERS);
        m.x.open(P == GLU ? DECODERS * 32 : 1);
    }
    __syncthreads();
    if (blockIdx.x >= total) { return; }
    if (tid < MULTIPLIERS * 32) { multiply<P>(j, m, total); }
    else { decode<P>(j, m, total); }
#else
    __trap();                                     // bulk copies need sm_90
#endif
}

/* Up to agn::FEW tokens, where the weights' way from DRAM is all there is to
 * wait for: a tile of one routed row a block, all of them at once so that
 * they share that way evenly, over products of a single column. A pair's
 * features take the first row of a batch's. */
template <part P> __global__ void __launch_bounds__(SUMS * 32) few(job j) {
    using S = shape<P>;
    enum : uint32_t { WIDTH = S::OUTS / S::TILES, AT_ONCE = P == GLU ? 4 : 5 };
    __shared__ book books[P == GLU ? 2 : 1];
    __shared__ float held[WIDTH];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, c = lane & 3u;
    const uint32_t p = blockIdx.x / S::TILES, tile = blockIdx.x % S::TILES, token = p / USED;
    const record *at = records<P>(j.experts, j.pair[p], tile);
    const agn::stage *x = j.tiles + token / agn::TOKENS * shape<GLU>::STAGES;
    feature *mine = j.features + (uint64_t)p * shape<GLU>::TILES;
    raw words[AT_ONCE];
    const auto load = [&](uint32_t k) {
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) { words[i].load(at[k + i], warp, lane); }
    };
    load(0);
    for (uint32_t i = 0; i < (P == GLU ? 2 : 1); i++) { books[i].load(j.books + i * BOOK); }
    __syncthreads();

    float acc[2] = {};                                    // of rows g and g + 8, by lanes with c = 0
    for (uint32_t k = 0; k < S::RECORDS; k += AT_ONCE) {
        raw now[AT_ONCE];
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) { now[i] = words[i]; }
        if (k + AT_ONCE < S::RECORDS) { load(k + AT_ONCE); }
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) {
            looked v;
            uint32_t a[2][8], sum[4] = {agn::ZERO, agn::ZERO, agn::ZERO, agn::ZERO};
            look<P>(v, books, now[i]);
            weigh(a, v);
            const float2 gain = __half22float2(*(const __half2 *)&v.gain);
            #pragma unroll
            for (uint32_t st = 0; st < 2; st++) {
                const uint32_t stage = 2 * (k + i) + st;
                const int8_t *codes = P == GLU ? x[stage].code[token % agn::TOKENS] : mine[stage].code[0];
                const uint4 b = g ? make_uint4(0, 0, 0, 0) : *(const uint4 *)(codes + 16 * c);
                agn::mma(sum, a[0][4 * st], a[1][4 * st], a[0][4 * st + 1], a[1][4 * st + 1], b.x, b.y);
                agn::mma(sum, a[0][4 * st + 2], a[1][4 * st + 2], a[0][4 * st + 3], a[1][4 * st + 3], b.z, b.w);
                if (P == GLU && !st) { continue; }
                const float by = P == GLU ? x[stage - 1 + token % agn::TOKENS / (agn::TOKENS / 2)].scale[token % (agn::TOKENS / 2)] : mine[stage].scale[0];
                acc[0] = fmaf(agn::value(sum[0]) * by, gain.x, acc[0]);
                acc[1] = fmaf(agn::value(sum[2]) * by, gain.y, acc[1]);
                sum[0] = sum[1] = sum[2] = sum[3] = agn::ZERO;
            }
        }
    }
    if (!c) {
        if constexpr (P == GLU) {
            const float gate = acc[0] * j.units[0];
            held[warp * 8 + g] = gate / (1.0f + expf(-gate)) * (acc[1] * j.units[1]);
        } else {
            held[warp * 16 + g] = acc[0] * j.units[0];
            held[warp * 16 + g + 8] = acc[1] * j.units[0];
        }
    }
    __syncthreads();
    if (warp) { return; }
    constexpr uint32_t EACH = WIDTH / 32, MATES = P == GLU ? 32 : OWN / EACH;      // lanes that share a scale
    float v[4] = {}, most = TINY;
    #pragma unroll
    for (uint32_t i = 0; i < EACH; i++) {
        v[i] = held[lane * EACH + i];
        most = fmaxf(most, fabsf(v[i]));
    }
    #pragma unroll
    for (uint32_t i = MATES / 2; i; i >>= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, i)); }
    if constexpr (P == GLU) {
        *(uint16_t *)(mine[tile].code[0] + lane * EACH) = (uint16_t)agn::four_codes(v, 127.0f / most);
        if (!lane) { mine[tile].scale[0] = most / 127.0f; }
    } else {
        const uint32_t step = to_step(most / 127.0f);
        *(uint32_t *)(j.out + (uint64_t)p * HIDDEN + tile * WIDTH + lane * EACH) = agn::four_codes(v, 1.0f / from_step(step));
        if (lane % MATES == 0) { j.out_scale[(uint64_t)p * SCALES + tile * SUMS + lane / MATES] = (uint8_t)step; }
    }
}

/* y[t] = its USED weighted rows of down + sigmoid(w . x[t]) * shared[t], a
 * token a block. `logit` stands in for w . x where a caller has it. */
enum : uint32_t { SUM_WARPS = 20, EACH = HIDDEN / (SUM_WARPS * 32) };
struct gate { const __nv_bfloat16 *x, *w; const float *logit; };
template <class T> __global__ void __launch_bounds__(SUM_WARPS * 32) sum(T *y, const uint8_t *rows, const uint8_t *scale, const float *weight,
                                                                        const T *shared, gate open_by) {
    __shared__ float parts[SUM_WARPS];
    const uint32_t t = blockIdx.x, d = threadIdx.x * EACH, lane = threadIdx.x & 31u;
    const float4 always = agn::four(shared + (uint64_t)t * HIDDEN + d);
    float v[EACH] = {}, logit = 0.0f;
    if (open_by.logit) { logit = open_by.logit[t]; }
    else {
        const float4 a = agn::four(open_by.x + (uint64_t)t * HIDDEN + d), b = agn::four(open_by.w + d);
        float part = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        #pragma unroll
        for (uint32_t i = 16; i; i >>= 1) { part += __shfl_xor_sync(~0u, part, i); }
        if (!lane) { parts[threadIdx.x / 32] = part; }
    }
    #pragma unroll
    for (uint32_t k = 0; k < USED; k++) {
        const uint64_t p = (uint64_t)t * USED + k;
        const uint32_t codes = *(const uint32_t *)(rows + p * HIDDEN + d);
        const float by = from_step(scale[p * SCALES + d / OWN]) * weight[p];
        #pragma unroll
        for (uint32_t i = 0; i < EACH; i++) { v[i] = fmaf((float)(int8_t)(codes >> 8 * i), by, v[i]); }
    }
    if (!open_by.logit) {
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0; i < SUM_WARPS; i++) { logit += parts[i]; }
    }
    const float open = 1.0f / (1.0f + expf(-logit));
    v[0] += always.x * open;
    v[1] += always.y * open;
    v[2] += always.z * open;
    v[3] += always.w * open;
    agn::store(y + (uint64_t)t * HIDDEN + d, v);
}

}  // namespace agx

#endif
