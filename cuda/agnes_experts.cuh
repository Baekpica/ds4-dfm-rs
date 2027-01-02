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
    SUMS = 8,                                     // warps of products, sixteen weight rows each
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

/* 4,096 rows reach about 400 of 512 experts: half of those get under 27
 * routed rows, the hottest 3,000. An item is a tile of weights by up to 128
 * routed rows of one expert and multiplies only the columns it has.
 *
 *   warps 0-7   products: sixteen weight rows each, all of the item's columns
 *   warp 8      records into a ring of two, the ones behind them into L2
 *   warps 9-10  input rows into a ring of 64-column stages
 *
 * Products are S8 by S8, added as floats wherever a gain or an input scale
 * changes. Gate and up read the block's input tiles (agnes_dense.cuh). Rows
 * leave as S8 too, with a scale per tile of weights. Down's rows stay apart,
 * a quarter of their F32 size: adding them into the block output from here
 * took as long as the products. */
enum : uint32_t {
    COLS = 128, FRAGS = COLS / 8,                 // routed rows of an item
    FEEDERS = 2, THREADS = (SUMS + 1 + FEEDERS) * 32,
    RECORD_SLOTS = 2, RECORDS_AHEAD = 6, INPUT_AHEAD = 4,
};

static constexpr float TINY = 1e-20f;             // a row of zeros keeps a scale

// Up to COLS routed rows of one expert, from sorted row `first`.
struct batch { uint32_t expert, first, rows, pad; };

/* The batches of `bounds` (first sorted row by expert) in two orders. `near`
 * keeps an expert's batches together, so gate and up find their weights in
 * L2. Down's weights are half as large: `spread` puts the experts of a single
 * batch, which wait for DRAM, evenly among the others, which wait for
 * products. */
__global__ void split(batch *near, batch *spread, uint32_t *count, const uint32_t *bounds) {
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
        const batch b = {e, bounds[e] + k * COLS, min((uint32_t)COLS, rows - k * COLS), 0};
        near[before + k] = b;
        // floor(i n / a) and ceil((j + 1) n / (n - a)) - 1 share out n places.
        const uint32_t j = before - singles_before + k;
        spread[parts[e] == 1 ? singles_before * all / singles : ((j + 1) * all + many - 1) / many - 1] = b;
    }
}

// Scales are the value of a code of 1.
struct job {
    const uint8_t *experts;
    const uint32_t *books;                        // BOOK words a projection
    const float *units;                           // scales of the books
    const agn::stage *tiles;                      // GLU: of the block's input
    const uint8_t *x;                             // DOWN: GLU's out
    const float *scale;                           // DOWN: GLU's out_scale
    const uint32_t *pair;                         // token * USED + k of a sorted row
    const batch *batches;
    const uint32_t *count;
    const float *weight;                          // DOWN: of a pair, folded into out_scale
    uint8_t *out;                                 // GLU: sorted rows x 640; DOWN: pairs x 2560
    float *out_scale;                             // of out's rows by tile
    // Columns 64 st .. of input row r, and the scale of a group's last stage.
    template <part P> __device__ __forceinline__ const uint8_t *codes(uint32_t r, uint32_t st) const {
        return P == GLU ? (const uint8_t *)tiles[r / agn::TOKENS * shape<GLU>::STAGES + st].code[r % agn::TOKENS] : x + ((uint64_t)r * shape<DOWN>::STAGES + st) * STAGE;
    }
    template <part P> __device__ __forceinline__ const float *by(uint32_t r, uint32_t st) const {
        constexpr uint32_t HALF = agn::TOKENS / 2;
        return P == GLU ? tiles[r / agn::TOKENS * shape<GLU>::STAGES + st / 2 * 2 + r % agn::TOKENS / HALF].scale + r % HALF : scale + (uint64_t)r * shape<DOWN>::STAGES + st;
    }
};

template <part P> struct room {
    static constexpr uint32_t SLOTS = P == GLU ? 4 : 5, WIDTH = shape<P>::OUTS / shape<P>::TILES;
    uint32_t book[P == GLU ? 2 : 1][BOOK];
    record ring[RECORD_SLOTS];
    uint8_t input[SLOTS][COLS][STAGE];
    float scale[SLOTS][COLS];                     // GLU: of a group, beside its last stage; DOWN: of a stage
    uint8_t out[COLS][WIDTH];                     // an item on its way out
    uint32_t peak[COLS];
    uint64_t record_full[RECORD_SLOTS], record_empty[RECORD_SLOTS], input_full[SLOTS], input_empty[SLOTS];
};
static_assert(sizeof(room<GLU>) <= 101376 && sizeof(room<DOWN>) <= 101376, "GB10 gives a block 99 KiB of shared memory");

// An expert's tiles go together: they read the same input rows.
template <part P> struct work {
    batch b;
    uint32_t tile;
    __device__ __forceinline__ work(const job &j, uint32_t at, uint32_t n) {
        const uint32_t i = min(at, n * shape<P>::TILES - 1);
        b = j.batches[i / shape<P>::TILES];
        tile = i % shape<P>::TILES;
    }
};

template <part P> __device__ __forceinline__ void record_warp(const job &j, room<P> &m, uint32_t n, uint32_t lane) {
    using S = shape<P>;
    const uint32_t total = n * S::TILES;
    if (lane || blockIdx.x >= total) { return; }
    const auto at = [&](uint32_t i) { const work<P> w(j, i, n); return records<P>(j.experts, w.b.expert, w.tile); };
    // Gate and up's records make room for input rows, which ten experts read.
    uint64_t once = 0;
    if (P == GLU) { asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(once)); }
    const auto ahead = [&](const record *r) {
        asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(r), "r"((uint32_t)sizeof(record)), "l"(once));
    };
    const record *now = at(blockIdx.x), *next = nullptr;
    for (uint32_t r = 0; r < RECORDS_AHEAD && r < S::RECORDS; r++) { ahead(now + r); }
    uint32_t seen = 0;
    for (uint32_t i = blockIdx.x; i < total; i += gridDim.x, now = next) {
        const bool more = i + gridDim.x < total;
        if (more) { next = at(i + gridDim.x); }
        for (uint32_t r = 0; r < S::RECORDS; r++, seen++) {
            const uint32_t s = seen % RECORD_SLOTS, later = r + RECORDS_AHEAD;
            if (later < S::RECORDS) { ahead(now + later); }
            else if (more && later - S::RECORDS < S::RECORDS) { ahead(next + (later - S::RECORDS)); }
            if (seen >= RECORD_SLOTS) { beam_w_wait(m.record_empty + s, (seen / RECORD_SLOTS - 1) & 1u); }
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(beam_w_smem(m.record_full + s)), "r"((uint32_t)sizeof(record)) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
                "r"(beam_w_smem(m.ring + s)), "l"(now + r), "r"((uint32_t)sizeof(record)), "r"(beam_w_smem(m.record_full + s)), "l"(once) : "memory");
        }
    }
}

// Feeder `mine` copies every other stage, lanes 4i .. 4i + 3 rows i + 8k.
template <part P> __device__ __forceinline__ void input_warp(const job &j, room<P> &m, uint32_t n, uint32_t mine, uint32_t lane) {
    using S = shape<P>;
    using R = room<P>;
    constexpr uint32_t COPIES = COLS / 8, LINE = P == GLU ? 1 : 128 / STAGE;    // stages in 128 bytes of an input row
    const uint32_t total = n * S::TILES, chunk = lane & 3u;
    struct plan { uint32_t row[COPIES]; batch b; };
    const auto resolve = [&](plan &p, uint32_t i) {
        p.b = work<P>(j, i, n).b;
        #pragma unroll
        for (uint32_t k = 0; k < COPIES; k++) {
            const uint32_t s = p.b.first + min(8 * k + (lane >> 2), p.b.rows - 1);
            p.row[k] = P == GLU ? __ldg(j.pair + s) / USED : s;
        }
    };
    const auto copy4 = [](void *to, const void *from) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(beam_w_smem(to)), "l"(from) : "memory");
    };
    if (blockIdx.x >= total) { return; }
    plan now, next;
    resolve(now, blockIdx.x);
    uint32_t seen = mine;
    for (uint32_t i = blockIdx.x; i < total; i += gridDim.x) {
        const bool more = i + gridDim.x < total;
        if (more) { resolve(next, i + gridDim.x); }
        for (uint32_t st = mine; st < S::STAGES; st += FEEDERS, seen += FEEDERS) {
            const uint32_t s = seen % R::SLOTS;
            // A line of an input row goes to L2 ahead of its copies.
            if (!chunk && st % LINE == 0) {
                const uint32_t later = st + INPUT_AHEAD;
                const bool same = later < S::STAGES;
                #pragma unroll
                for (uint32_t k = 0; k < COPIES; k++) {
                    if (8 * k >= (same ? now : next).b.rows) { break; }
                    const uint8_t *from = j.codes<P>((same ? now : next).row[k], same ? later : later - S::STAGES);
                    if (same || more) { asm volatile("prefetch.global.L2 [%0];" :: "l"(from)); }
                }
            }
            if (seen >= R::SLOTS) { beam_w_wait(m.input_empty + s, (seen / R::SLOTS - 1) & 1u); }
            #pragma unroll
            for (uint32_t k = 0; k < COPIES; k++) {
                if (8 * k >= now.b.rows) { break; }
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(beam_w_smem(m.input[s][8 * k + (lane >> 2)] + chunk * 16)),
                    "l"(j.codes<P>(now.row[k], st) + chunk * 16) : "memory");
            }
            #pragma unroll
            for (uint32_t k = 0; k < COLS / 32; k++) {
                const uint32_t t = k * 32 + lane, r = now.b.first + t;
                if (t >= now.b.rows) { break; }
                if (P == DOWN || st % 2) { copy4(&m.scale[s][t], j.by<P>(P == GLU ? __ldg(j.pair + r) / USED : r, st)); }
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(beam_w_smem(m.input_full + s)) : "memory");
        }
        now = next;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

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

template <part P> __device__ __forceinline__ void look(looked &v, const uint32_t (*books)[BOOK], const raw &from) {
    v.word[0] = from.word[0];
    v.word[1] = from.word[1];
    v.gain = from.gain;
    #pragma unroll
    for (uint32_t s = 0; s < 2; s++) {
        #pragma unroll
        for (uint32_t row = 0; row < 2; row++) {
            const uint32_t res = row ? __funnelshift_r(from.low[s], from.high[s], 24) : from.low[s], *book = books[P == GLU ? row : 0];
            #pragma unroll
            for (uint32_t b = 0; b < 4; b++) {
                const uint32_t w = code_word(v.word, row, 4 * s + b);
                v.c[row][4 * s + b] = book[(b & 1 ? w >> 16 : w) & (WORDS - 1)];
                v.r[row][4 * s + b] = book[WORDS + (res >> 6 * b & (RESIDUALS - 1))];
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

__device__ __forceinline__ void mma8(uint32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <part P> __device__ __forceinline__ void sum_warp(const job &j, room<P> &m, uint32_t n, uint32_t warp, uint32_t lane) {
    using S = shape<P>;
    using R = room<P>;
    const uint32_t total = n * S::TILES, g = lane >> 2, c = lane & 3u;
    if (blockIdx.x >= total) { return; }
    uint32_t seen = 0, stage = 0;                         // records and stages so far
    const float unit[2] = {j.units[0], j.units[P == GLU ? 1 : 0]};
    looked ahead;
    const auto take = [&] {                               // the next record: its slot is free once its words are in registers
        const uint32_t s = seen % RECORD_SLOTS;
        beam_w_wait(m.record_full + s, seen / RECORD_SLOTS & 1u);
        raw words;
        words.load(m.ring[s], warp, lane);
        look<P>(ahead, m.book, words);
        __syncwarp();
        if (!lane) { beam_w_arrive(m.record_empty + s); }
        seen++;
    };
    take();
    for (uint32_t i = blockIdx.x; i < total; i += gridDim.x) {
        const work<P> w(j, i, n);
        const uint32_t frags = (w.b.rows + 7) / 8;
        const bool more = i + gridDim.x < total;
        float acc[FRAGS][4];
        #pragma unroll
        for (uint32_t f = 0; f < FRAGS; f++) { acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.0f; }

        for (uint32_t k = 0; k < S::RECORDS; k++, stage += 2) {
            uint32_t a[2][8];
            const float2 gain = __half22float2(*(const __half2 *)&ahead.gain);
            weigh(a, ahead);
            if (k + 1 < S::RECORDS || more) { take(); }

            uint32_t sum[2][4];
            #pragma unroll
            for (uint32_t st = 0; st < 2; st++) { beam_w_wait(m.input_full + (stage + st) % R::SLOTS, (stage + st) / R::SLOTS & 1u); }
            #pragma unroll
            for (uint32_t f = 0; f < FRAGS; f += 2) {
                if (f >= frags) { break; }
                #pragma unroll
                for (uint32_t st = 0; st < 2; st++) {
                    const uint32_t slot = (stage + st) % R::SLOTS;
                    uint4 x[2];
                    #pragma unroll
                    for (uint32_t h = 0; h < 2; h++) {
                        x[h] = *(const uint4 *)(m.input[slot][8 * (f + h) + g] + 16 * c);
                        if (P == DOWN || !st) { sum[h][0] = sum[h][1] = sum[h][2] = sum[h][3] = 0; }
                    }
                    #pragma unroll
                    for (uint32_t h = 0; h < 2; h++) { mma8(sum[h], a[0][4 * st], a[1][4 * st], a[0][4 * st + 1], a[1][4 * st + 1], x[h].x, x[h].y); }
                    #pragma unroll
                    for (uint32_t h = 0; h < 2; h++) { mma8(sum[h], a[0][4 * st + 2], a[1][4 * st + 2], a[0][4 * st + 3], a[1][4 * st + 3], x[h].z, x[h].w); }
                    if (P == GLU && !st) { continue; }
                    #pragma unroll
                    for (uint32_t h = 0; h < 2; h++) {
                        const float2 by = *(const float2 *)&m.scale[slot][8 * (f + h) + 2 * c];
                        #pragma unroll
                        for (uint32_t e = 0; e < 4; e++) { acc[f + h][e] = fmaf((float)(int)sum[h][e] * (e & 1 ? by.y : by.x), e < 2 ? gain.x : gain.y, acc[f + h][e]); }
                    }
                }
            }
            __syncwarp();
            if (!lane) {
                #pragma unroll
                for (uint32_t st = 0; st < 2; st++) { beam_w_arrive(m.input_empty + (stage + st) % R::SLOTS); }
            }
        }

        // Lane (g, c) ends with output rows g and g + 8 for routed rows 2c, 2c + 1 of each fragment.
        constexpr uint32_t OWN = P == GLU ? 1 : 2;       // outputs of a lane and routed row
        #pragma unroll
        for (uint32_t f = 0; f < FRAGS; f++) {
            if (f >= frags) { break; }
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t t = 8 * f + 2 * c + h;
                float peak;
                if constexpr (P == GLU) {
                    const float gate = t < w.b.rows ? acc[f][h] * unit[0] : 0.0f;
                    acc[f][h] = gate / (1.0f + expf(-gate)) * (acc[f][2 + h] * unit[1]);
                    peak = fabsf(acc[f][h]);
                } else {
                    peak = fmaxf(fabsf(acc[f][h]), fabsf(acc[f][2 + h]));
                }
                atomicMax(m.peak + t, __float_as_uint(peak));
            }
        }
        beam_w_consumers_sync();

        #pragma unroll
        for (uint32_t f = 0; f < FRAGS; f++) {
            if (f >= frags) { break; }
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t t = 8 * f + 2 * c + h;
                const float inverse = 127.0f / fmaxf(__uint_as_float(m.peak[t]), TINY);
                #pragma unroll
                for (uint32_t r = 0; r < OWN; r++) {
                    m.out[t][warp * 8 * OWN + 8 * r + g] = (uint8_t)__float2int_rn(acc[f][2 * r + h] * inverse);
                }
            }
        }
        beam_w_consumers_sync();

        // Sixteen outputs a store.
        constexpr uint32_t CHUNKS = R::WIDTH / 16, APART = SUMS * 32 / CHUNKS;
        const uint32_t tid = warp * 32 + lane;
        const auto row = [&](uint32_t t) { return P == GLU ? w.b.first + t : __ldg(j.pair + w.b.first + t); };
        #pragma unroll
        for (uint32_t k = 0; k < COLS / APART; k++) {
            const uint32_t t = k * APART + tid / CHUNKS, at = tid % CHUNKS * 16;
            if (t < w.b.rows) { *(uint4 *)(j.out + (uint64_t)row(t) * S::OUTS + w.tile * R::WIDTH + at) = *(const uint4 *)(m.out[t] + at); }
        }
        if (tid < w.b.rows) {
            const uint32_t to = row(tid);
            const float by = P == GLU ? 1.0f : unit[0] * j.weight[to];
            j.out_scale[(uint64_t)to * S::TILES + w.tile] = fmaxf(__uint_as_float(m.peak[tid]), TINY) * by / 127.0f;
        }
        beam_w_consumers_sync();
        if (tid < COLS) { m.peak[tid] = 0; }             // the ring of two records holds other warps off the next peaks
    }
}

template <part P> __global__ void __launch_bounds__(THREADS, 1) project(job j) {
#if __CUDA_ARCH__ >= 900
    extern __shared__ __align__(16) uint8_t memory[];
    room<P> &m = *(room<P> *)memory;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (uint32_t i = tid; i < sizeof(m.book) / 4; i += THREADS) { ((uint32_t *)m.book)[i] = j.books[i]; }
    if (tid < COLS) { m.peak[tid] = 0; }
    if (!tid) {
        const auto init = [](uint64_t *bar, uint32_t slots, uint32_t arrivals) {
            for (uint32_t s = 0; s < slots; s++) {
                asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(bar + s)), "r"(arrivals) : "memory");
            }
        };
        init(m.record_full, RECORD_SLOTS, 1);
        init(m.record_empty, RECORD_SLOTS, SUMS);
        init(m.input_full, room<P>::SLOTS, 32);
        init(m.input_empty, room<P>::SLOTS, SUMS);
    }
    __syncthreads();
    const uint32_t n = *j.count;
    if (warp < SUMS) { sum_warp<P>(j, m, n, warp, lane); }
    else if (warp == SUMS) { record_warp<P>(j, m, n, lane); }
    else { input_warp<P>(j, m, n, warp - SUMS - 1, lane); }
#else
    __trap();                                     // bulk copies need sm_90
#endif
}

/* Up to agn::FEW tokens, where the weights' way from DRAM is all there is to
 * wait for: a tile of one routed row a block, all of them at once so that
 * they share that way evenly, over products of a single column. */
template <part P> __global__ void __launch_bounds__(SUMS * 32) few(job j) {
    using S = shape<P>;
    enum : uint32_t { WIDTH = S::OUTS / S::TILES, AT_ONCE = P == GLU ? 4 : 5, OWN = P == GLU ? 1 : 2 };
    __shared__ uint32_t book[P == GLU ? 2 : 1][BOOK];
    __shared__ float held[WIDTH];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, c = lane & 3u;
    const uint32_t p = blockIdx.x / S::TILES, tile = blockIdx.x % S::TILES, in = P == GLU ? p / USED : p;
    const record *at = records<P>(j.experts, j.pair[p], tile);
    raw words[AT_ONCE];
    const auto load = [&](uint32_t k) {
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) { words[i].load(at[k + i], warp, lane); }
    };
    load(0);
    for (uint32_t i = tid; i < sizeof(book) / 4; i += SUMS * 32) { ((uint32_t *)book)[i] = j.books[i]; }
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
            uint32_t a[2][8], sum[4] = {};
            look<P>(v, book, now[i]);
            weigh(a, v);
            const float2 gain = __half22float2(*(const __half2 *)&v.gain);
            #pragma unroll
            for (uint32_t st = 0; st < 2; st++) {
                const uint32_t stage = 2 * (k + i) + st;
                const uint4 x = g ? make_uint4(0, 0, 0, 0) : *(const uint4 *)(j.codes<P>(in, stage) + 16 * c);
                mma8(sum, a[0][4 * st], a[1][4 * st], a[0][4 * st + 1], a[1][4 * st + 1], x.x, x.y);
                mma8(sum, a[0][4 * st + 2], a[1][4 * st + 2], a[0][4 * st + 3], a[1][4 * st + 3], x.z, x.w);
                if (P == GLU && !st) { continue; }
                const float by = *j.by<P>(in, stage);
                acc[0] += (float)(int)sum[0] * by * gain.x;
                acc[1] += (float)(int)sum[2] * by * gain.y;
                sum[0] = sum[1] = sum[2] = sum[3] = 0;
            }
        }
    }
    if (!c) {
        if constexpr (P == GLU) {
            const float gate = acc[0] * j.units[0];
            held[warp * 8 + g] = gate / (1.0f + expf(-gate)) * (acc[1] * j.units[1]);
        } else {
            held[warp * 16 + g] = acc[0];
            held[warp * 16 + g + 8] = acc[1];
        }
    }
    __syncthreads();
    if (warp) { return; }
    constexpr uint32_t EACH = WIDTH / 32;
    float v[4] = {}, most = TINY;
    #pragma unroll
    for (uint32_t i = 0; i < EACH; i++) {
        v[i] = held[lane * EACH + i];
        most = fmaxf(most, fabsf(v[i]));
    }
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, i)); }
    uint8_t *out = j.out + (uint64_t)p * S::OUTS + tile * WIDTH + lane * EACH;
    const uint32_t codes = agn::four_codes(v, 127.0f / most);
    if constexpr (EACH == 4) { *(uint32_t *)out = codes; }
    else { *(uint16_t *)out = (uint16_t)codes; }
    if (!lane) { j.out_scale[(uint64_t)p * S::TILES + tile] = most * (P == GLU ? 1.0f : j.units[0] * j.weight[p]) / 127.0f; }
}

/* y[t] = its USED rows of down + sigmoid(w . x[t]) * shared[t], a token a
 * block. `logit` stands in for w . x where a caller has it. */
enum : uint32_t { SUM_WARPS = 20, EACH = HIDDEN / (SUM_WARPS * 32) };
template <class T> __global__ void __launch_bounds__(SUM_WARPS * 32) sum(T *y, const uint8_t *rows, const float *scale, const T *shared,
                                                                        const __nv_bfloat16 *x, const __nv_bfloat16 *w, const float *logit) {
    using S = shape<DOWN>;
    __shared__ float parts[SUM_WARPS];
    const uint32_t t = blockIdx.x, d = threadIdx.x * EACH, lane = threadIdx.x & 31u;
    const float4 always = agn::four(shared + (uint64_t)t * HIDDEN + d);
    float v[EACH] = {}, gate = 0.0f;
    if (logit) { gate = logit[t]; }
    else {
        const float4 a = agn::four(x + (uint64_t)t * HIDDEN + d), b = agn::four(w + d);
        float part = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        #pragma unroll
        for (uint32_t i = 16; i; i >>= 1) { part += __shfl_xor_sync(~0u, part, i); }
        if (!lane) { parts[threadIdx.x / 32] = part; }
    }
    #pragma unroll
    for (uint32_t k = 0; k < USED; k++) {
        const uint64_t p = (uint64_t)t * USED + k;
        const uint32_t codes = *(const uint32_t *)(rows + p * HIDDEN + d);
        const float by = scale[p * S::TILES + d / (S::OUTS / S::TILES)];
        #pragma unroll
        for (uint32_t i = 0; i < EACH; i++) { v[i] = fmaf((float)(int8_t)(codes >> 8 * i), by, v[i]); }
    }
    if (!logit) {
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0; i < SUM_WARPS; i++) { gate += parts[i]; }
    }
    const float open = 1.0f / (1.0f + expf(-gate));
    v[0] += always.x * open;
    v[1] += always.y * open;
    v[2] += always.z * open;
    v[3] += always.w * open;
    agn::store(y + (uint64_t)t * HIDDEN + d, v);
}

}  // namespace agx

#endif
