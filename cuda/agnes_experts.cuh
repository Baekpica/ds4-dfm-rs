#ifndef DS4_AGNES_EXPERTS_CUH
#define DS4_AGNES_EXPERTS_CUH

#include "beam_mma8w.cuh"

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
 * changes. Input rows have one scale; rows leave as S8 too, with a scale per
 * tile. Down's rows stay apart, a quarter of their F32 size: adding them into
 * the block output from here took as long as the products. */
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

// A token's x as S8 codes, 127 at its peak.
__global__ void encode(uint8_t *codes, float *scale, const float *x) {
    __shared__ uint32_t peak;
    const uint32_t t = blockIdx.x, at = threadIdx.x * 4;
    const float4 v = *(const float4 *)(x + (uint64_t)t * HIDDEN + at);
    if (!threadIdx.x) { peak = 0; }
    __syncthreads();
    atomicMax(&peak, __float_as_uint(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)))));
    __syncthreads();
    const float top = fmaxf(__uint_as_float(peak), TINY), by = 127.0f / top;
    *(uint32_t *)(codes + (uint64_t)t * HIDDEN + at) = (__float2int_rn(v.x * by) & 255) | (__float2int_rn(v.y * by) & 255) << 8 |
        (__float2int_rn(v.z * by) & 255) << 16 | (uint32_t)__float2int_rn(v.w * by) << 24;
    if (!threadIdx.x) { scale[t] = top / 127.0f; }
}

// Scales are the value of a code of 1.
struct job {
    const uint8_t *experts;
    const uint32_t *books;                        // BOOK words a projection
    const float *units;                           // scales of the books
    const uint8_t *x;                             // GLU: tokens x 2560; DOWN: GLU's out
    const float *scale;                           // GLU: by token; DOWN: GLU's out_scale
    const uint32_t *pair;                         // token * USED + k of a sorted row
    const batch *batches;
    const uint32_t *count;
    const float *weight;                          // DOWN: of a pair, folded into out_scale
    uint8_t *out;                                 // GLU: sorted rows x 640; DOWN: pairs x 2560
    float *out_scale;                             // of out's rows by tile
};

template <part P> struct room {
    static constexpr uint32_t SLOTS = P == GLU ? 4 : 5, WIDTH = shape<P>::OUTS / shape<P>::TILES;
    uint32_t book[P == GLU ? 2 : 1][BOOK];
    record ring[RECORD_SLOTS];
    uint8_t input[SLOTS][COLS][STAGE];
    float scale[P == GLU ? 2 : SLOTS][COLS];      // GLU: of this item and the next; DOWN: of a stage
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
    constexpr uint32_t COPIES = COLS / 8, LINE = 128 / STAGE;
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
    uint32_t seen = mine, items = 0;
    for (uint32_t i = blockIdx.x; i < total; i += gridDim.x, items++) {
        const bool more = i + gridDim.x < total;
        if (more) { resolve(next, i + gridDim.x); }
        for (uint32_t st = mine; st < S::STAGES; st += FEEDERS, seen += FEEDERS) {
            const uint32_t s = seen % R::SLOTS;
            // A 128-byte line of an input row goes to L2 ahead of its copies.
            if (!chunk && st % LINE == 0) {
                const uint32_t later = st + INPUT_AHEAD;
                const bool same = later < S::STAGES;
                #pragma unroll
                for (uint32_t k = 0; k < COPIES; k++) {
                    if (8 * k >= (same ? now : next).b.rows) { break; }
                    const uint64_t to = (uint64_t)(same ? now : next).row[k] * S::STAGES + (same ? later : later - S::STAGES);
                    if (same || more) { asm volatile("prefetch.global.L2 [%0];" :: "l"(j.x + to * STAGE)); }
                }
            }
            if (seen >= R::SLOTS) { beam_w_wait(m.input_empty + s, (seen / R::SLOTS - 1) & 1u); }
            #pragma unroll
            for (uint32_t k = 0; k < COPIES; k++) {
                if (8 * k >= now.b.rows) { break; }
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(beam_w_smem(m.input[s][8 * k + (lane >> 2)] + chunk * 16)),
                    "l"(j.x + ((uint64_t)now.row[k] * S::STAGES + st) * STAGE + chunk * 16) : "memory");
            }
            #pragma unroll
            for (uint32_t k = 0; k < COLS / 32; k++) {
                const uint32_t t = k * 32 + lane, r = now.b.first + t;
                if (t >= now.b.rows) { break; }
                if constexpr (P == DOWN) { copy4(&m.scale[s][t], j.scale + (uint64_t)r * S::STAGES + st); }
                else if (!st) { copy4(&m.scale[items & 1][t], j.scale + __ldg(j.pair + r) / USED); }
            }
            asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(beam_w_smem(m.input_full + s)) : "memory");
        }
        now = next;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

// A lane's eight blocks of both rows of a record, looked up.
struct looked {
    uint4 word[2];
    uint32_t c[2][8], r[2][8], gain;
};

__device__ __forceinline__ uint32_t code_word(const uint4 (&q)[2], uint32_t row, uint32_t b) {
    const uint4 w = q[b / 4];
    return row ? (b & 2 ? w.w : w.z) : (b & 2 ? w.y : w.x);
}

template <part P> __device__ __forceinline__ void look(looked &v, const room<P> &m, const record &rec, uint32_t warp, uint32_t lane) {
    #pragma unroll
    for (uint32_t s = 0; s < 2; s++) { v.word[s] = rec.word[s][warp][lane]; }
    v.gain = rec.gain[warp][lane >> 2];
    #pragma unroll
    for (uint32_t s = 0; s < 2; s++) {
        const uint32_t low = rec.low[s][warp][lane], high = rec.high[s][warp][lane];
        #pragma unroll
        for (uint32_t row = 0; row < 2; row++) {
            const uint32_t res = row ? __funnelshift_r(low, high, 24) : low, *book = m.book[P == GLU ? row : 0];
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

__device__ __forceinline__ void mma8(uint32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <part P> __device__ __forceinline__ void sum_warp(const job &j, room<P> &m, uint32_t n, uint32_t warp, uint32_t lane) {
    using S = shape<P>;
    using R = room<P>;
    const uint32_t total = n * S::TILES, g = lane >> 2, c = lane & 3u;
    if (blockIdx.x >= total) { return; }
    uint32_t seen = 0, stage = 0, items = 0;              // records, stages and items so far
    const float unit[2] = {j.units[0], j.units[P == GLU ? 1 : 0]};
    looked ahead;
    const auto take = [&] {                               // the next record: its slot is free once its words are in registers
        const uint32_t s = seen % RECORD_SLOTS;
        beam_w_wait(m.record_full + s, seen / RECORD_SLOTS & 1u);
        look<P>(ahead, m, m.ring[s], warp, lane);
        __syncwarp();
        if (!lane) { beam_w_arrive(m.record_empty + s); }
        seen++;
    };
    take();
    for (uint32_t i = blockIdx.x; i < total; i += gridDim.x, items++) {
        const work<P> w(j, i, n);
        const uint32_t frags = (w.b.rows + 7) / 8;
        const bool more = i + gridDim.x < total;
        float acc[FRAGS][4];
        #pragma unroll
        for (uint32_t f = 0; f < FRAGS; f++) { acc[f][0] = acc[f][1] = acc[f][2] = acc[f][3] = 0.0f; }

        for (uint32_t k = 0; k < S::RECORDS; k++, stage += 2) {
            uint32_t a[2][8];
            const float2 gain = __half22float2(*(const __half2 *)&ahead.gain);
            #pragma unroll
            for (uint32_t row = 0; row < 2; row++) {
                #pragma unroll
                for (uint32_t b = 0; b < 8; b++) {
                    // Magnitude bytes are n + 128 for (n + 1/2) units: NOT negates. Residual bytes add without a carry.
                    uint32_t mask;
                    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(mask) : "r"(signs(code_word(ahead.word, row, b), b)));
                    a[row][b] = ((ahead.c[row][b] ^ mask) + ahead.r[row][b]) ^ 0x80808080u;
                }
            }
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
                        float2 by = make_float2(1.0f, 1.0f);
                        if constexpr (P == DOWN) { by = *(const float2 *)&m.scale[slot][8 * (f + h) + 2 * c]; }
                        #pragma unroll
                        for (uint32_t e = 0; e < 4; e++) {
                            float v = (float)(int)sum[h][e];
                            if constexpr (P == DOWN) { v *= e & 1 ? by.y : by.x; }
                            acc[f + h][e] = fmaf(v, e < 2 ? gain.x : gain.y, acc[f + h][e]);
                        }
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
                    const float by = t < w.b.rows ? m.scale[items & 1][t] : 0.0f, gate = acc[f][h] * (by * unit[0]);
                    acc[f][h] = gate / (1.0f + expf(-gate)) * (acc[f][2 + h] * (by * unit[1]));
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

// y[t] = its USED rows of down + sigmoid(gate[t]) * shared[t].
__global__ void sum(float *y, const uint8_t *rows, const float *scale, const float *shared, const float *gate) {
    using S = shape<DOWN>;
    const uint32_t t = blockIdx.y, d = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const float4 always = *(const float4 *)(shared + (uint64_t)t * HIDDEN + d);
    const float open = 1.0f / (1.0f + expf(-gate[t]));
    float v[4] = {always.x * open, always.y * open, always.z * open, always.w * open};
    #pragma unroll
    for (uint32_t k = 0; k < USED; k++) {
        const uint64_t p = (uint64_t)t * USED + k;
        const uint32_t codes = *(const uint32_t *)(rows + p * HIDDEN + d);
        const float by = scale[p * S::TILES + d / (S::OUTS / S::TILES)];
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) { v[i] = fmaf((float)(int8_t)(codes >> 8 * i), by, v[i]); }
    }
    *(float4 *)(y + (uint64_t)t * HIDDEN + d) = make_float4(v[0], v[1], v[2], v[3]);
}

}  // namespace agx

#endif
