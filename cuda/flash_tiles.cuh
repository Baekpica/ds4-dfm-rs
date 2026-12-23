#ifndef DS4_FLASH_TILES_CUH
#define DS4_FLASH_TILES_CUH

#include "minimax_mma8w.cuh"

/* R13+8 experts for a long run of V4 Flash, input channels outermost.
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
 * products. Products add straight into the sums, so a row has one E4M3 scale:
 * gate and up's x its own, down's input one for all (KL to exact inputs 0.0089
 * either way, as with a scale per 128 channels).
 *
 * Input rows are asked for in L2 two stages ahead of their copies. Without
 * that a copy waits for DRAM and the products for the copy: 22.2 ms against
 * 18.8 for the three projections of 4,096 tokens (mw_kernel: 22.9). */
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
};

// Shared memory: both books, then two rings that producers fill with cp.async.
struct ring {
    enum : uint32_t {
        INDEX_SLOTS = 2, INPUT_SLOTS = 5,
        // Index slot: two stages of 128 rows (48 bytes of low bits, 32 of residuals, a word of 13th bits), then the item.
        LOW = 48, RES = ROWS * LOW, HIGH = RES + ROWS * 32, ITEM = HIGH + ROWS * 4, INDEX_BYTES = ITEM + 16,
        // Input slot: four tiles of a step, two tiles of two or one of four.
        INPUT_BYTES = 4 * TILE * STEP,
        AT_INDEX = MW_BOOK + MW_RBOOK,
        AT_SCALE = AT_INDEX + INDEX_SLOTS * INDEX_BYTES,          // of this unit's rows and the next's
        AT_INPUT = AT_SCALE + 2 * PAIRS * sizeof(float),
        AT_BARRIERS = AT_INPUT + INPUT_SLOTS * INPUT_BYTES,
        BYTES = AT_BARRIERS + 2 * (INDEX_SLOTS + INPUT_SLOTS) * sizeof(uint64_t),
    };
    uint8_t *memory;

    __device__ float *scales(uint32_t count) const { return (float *)(memory + AT_SCALE) + count % 2 * PAIRS; }
    __device__ uint64_t *index_full() const { return (uint64_t *)(memory + AT_BARRIERS); }
    __device__ uint64_t *index_empty() const { return index_full() + INDEX_SLOTS; }
    __device__ uint64_t *input_full() const { return index_empty() + INDEX_SLOTS; }
    __device__ uint64_t *input_empty() const { return input_full() + INPUT_SLOTS; }
};
static_assert(ring::BYTES <= 101376, "GB10 gives a block 99 KiB of shared memory");

/* One projection of every expert the run selected. Up ends in SwiGLU: it
 * reads gate's rows and leaves down's input. */
enum role { GATE, UP, DOWN };

struct job {
    const mw_item *items;
    const uint32_t *count;
    const uint8_t *book, *book2;
    const uint8_t *x;                   // E4M3 rows in beam_w's channel order, by token or (down) by pair
    const float *x_scale;               // gate, up: value of a code of 1, by token
    const uint32_t *token;              // of a pair
    __nv_bfloat16 *y;                   // gate: written, up: read, down: written; a row per pair
    uint8_t *mid;                       // up: down's x
    float mid_scale;                    // code of a mid value of 1
    float clamp;
};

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

// Units go round the blocks: the next one of this block is gridDim.x on.
struct unit {
    uint32_t item, row;
    __device__ unit(uint32_t work, uint32_t units, uint32_t per_item) {
        const uint32_t at = min(work, units - 1);
        item = at / per_item;
        row = at % per_item * ROWS;
    }
};

/* Two warps take the index slots in turn. L1 fills by 32-byte sectors, and a
 * row's 48 bytes are one and a half: lanes 2i and 2i + 1 copy the whole one of
 * row i, a lane alone the half. The next unit's weights stream into L2 behind. */
template <uint32_t WIDTH>
__device__ __forceinline__ void index_warp(const job &j, ring r, uint32_t mine, uint32_t lane, uint32_t units, uint32_t per_item) {
    constexpr uint32_t LOW = WIDTH * 3 / 16, HIGH = WIDTH / 64, RES = WIDTH / 8, SLOTS = WIDTH / STAGE / 2;
    const auto prefetch = [&](const mw_item &it, uint32_t row, uint32_t piece, uint32_t pieces) {
        if (lane) { return; }
        glmvq_mma_prefetch(it.main + (uint64_t)row * LOW + piece * (ROWS * LOW / pieces), ROWS * LOW / pieces);
        glmvq_mma_prefetch(it.res + (uint64_t)row * RES + piece * (ROWS * RES / pieces), ROWS * RES / pieces);
    };
    const uint32_t base = beam_w_smem(r.memory), half = lane % 2;
    unit now(blockIdx.x, units, per_item);
    mw_item it = j.items[now.item];
    if (blockIdx.x < units) {
        for (uint32_t piece = mine; piece < MW_PF_FIRST; piece += INDEX) { prefetch(it, now.row, piece, MW_PF_FIRST); }
    }

    uint32_t seen = mine;
    for (uint32_t work = blockIdx.x; work < units; work += gridDim.x) {
        const unit next(work + gridDim.x, units, per_item);
        const mw_item then = j.items[next.item];
        const uint8_t *low = it.main + (uint64_t)now.row * LOW + mine * ring::LOW;
        const uint8_t *whole = low + lane / 2 * LOW + mine * 16 + half * 16, *rest = low + lane * LOW + (mine ? 0 : 32);
        const uint8_t *res = it.res + (uint64_t)(now.row + lane / 2) * RES + mine * 32 + half * 16;
        const uint8_t *high = it.plane + (uint64_t)(now.row + lane) * HIGH + mine * 4;
        for (uint32_t i = mine; i < SLOTS; i += INDEX, seen += INDEX) {
            const uint32_t s = seen % ring::INDEX_SLOTS, use = seen / ring::INDEX_SLOTS;
            if (use) { beam_w_wait(r.index_empty() + s, (use - 1) & 1u); }
            const uint32_t slot = base + ring::AT_INDEX + s * ring::INDEX_BYTES;
            copy16<16 * ring::LOW, 16 * LOW, 8>(slot + lane / 2 * ring::LOW + mine * 16 + half * 16, whole);
            copy16<32 * ring::LOW, 32 * LOW, 4>(slot + lane * ring::LOW + (mine ? 0 : 32), rest);
            copy16<16 * 32, 16 * RES, 8>(slot + ring::RES + lane * 16, res);
            each<ROWS / 32>([&](auto k) {
                constexpr uint32_t K = decltype(k)::value;
                asm volatile("cp.async.ca.shared.global [%0+%2], [%1+%3], 4;" :: "r"(slot + ring::HIGH + lane * 4), "l"(high),
                    "n"(K * 32 * 4), "n"(K * 32 * HIGH) : "memory");
            });
            if (i == 0 && lane == 0) { glmvq_mma_copy<16>(r.memory + ring::AT_INDEX + s * ring::INDEX_BYTES + ring::ITEM, j.items + now.item); }
            filled(r.index_full() + s);
            whole += INDEX * ring::LOW;
            rest += INDEX * ring::LOW;
            res += INDEX * 32;
            high += INDEX * 4;
            if (work + gridDim.x < units) { prefetch(then, next.row, i, SLOTS); }
        }
        now = next;
        it = then;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

/* Two warps take the input slots in turn, lanes 2i and 2i + 1 row i of a tile.
 * An item of more than four tiles has two slots a step, one per warp; smaller
 * ones share a slot between steps. */
template <role R, uint32_t WIDTH>
__device__ __forceinline__ void input_warp(const job &j, ring r, uint32_t mine, uint32_t lane, uint32_t units, uint32_t per_item) {
    constexpr uint32_t STAGES = WIDTH / STAGE;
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
    plan now = resolve(j.items[unit(blockIdx.x, units, per_item).item]), then;
    for (uint32_t work = blockIdx.x; work < units; work += gridDim.x, count++) {
        const bool more = work + gridDim.x < units;
        const mw_item next = j.items[unit(work + gridDim.x, units, per_item).item];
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
                if (R != DOWN && stage == 0) {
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
            const uint32_t slot = base + ring::AT_INPUT + s * ring::INPUT_BYTES + lane * 16;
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
static __global__ void __launch_bounds__(ENCODERS) encode(uint8_t *codes, float *scales, const float *x, uint32_t width) {
    __shared__ float peaks[ENCODERS / 32];
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const float *row = x + (uint64_t)blockIdx.x * width;
    float peak = 0.0f;
    for (uint32_t c = tid * 4; c < width; c += ENCODERS * 4) {
        const float4 v = *(const float4 *)(row + c);
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (uint32_t s = 16; s; s >>= 1) { peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, s)); }
    if (lane == 0) { peaks[tid / 32] = peak; }
    __syncthreads();
    for (uint32_t w = 0; w < ENCODERS / 32; w++) { peak = fmaxf(peak, peaks[w]); }

    const float scale = peak > 0.0f ? peak / GLMVQ_E4M3_MAX : 1.0f, inverse = 1.0f / scale;
    for (uint32_t c = tid * 4; c < width; c += ENCODERS * 4) {
        const float4 v = *(const float4 *)(row + c);
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inverse, v.w * inverse), __NV_SATFINITE, __NV_E4M3);
        *(uint32_t *)(codes + (uint64_t)blockIdx.x * width + beam_w_perm(c)) = lo | hi << 16;
    }
    if (tid == 0) { scales[blockIdx.x] = scale; }
}

/* Eight warps of products, sixteen weight rows each. */
template <role R, uint32_t HEIGHT, uint32_t WIDTH>
__device__ __forceinline__ void sum_warp(const job &j, ring r, uint32_t warp, uint32_t lane, uint32_t units, uint32_t per_item) {
    using std::integral_constant;
    constexpr uint32_t STAGES = WIDTH / STAGE;
    // Pairs g and g + 8 of a tile, weight rows 2q and 2q + 1 of an n8 tile; row g's codeword is the B fragment.
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t mine = ((lane & 7u) + (lane >> 3 & 1u) * 8) * STEP + (lane >> 4) * 16;    // of a tile, by ldmatrix

    uint32_t low[COLUMNS][6], res[COLUMNS][4], high[COLUMNS] = {};
    uint2 c1[2][COLUMNS], c2[2][COLUMNS];                  // of this step and the next
    uint4 head;
    uint32_t stage = 0, slot = 0, count = 0;               // so far

    // The next stage's index words move to registers; its slot is free after two.
    const auto words = [&](bool first) {
        const uint32_t s = stage / 2 % ring::INDEX_SLOTS, odd = stage & 1u;
        const uint8_t *from = r.memory + ring::AT_INDEX + s * ring::INDEX_BYTES;
        if (!odd) { beam_w_wait(r.index_full() + s, stage / 2 / ring::INDEX_SLOTS & 1u); }
        if (first) { head = *(const uint4 *)(from + ring::ITEM); }
        #pragma unroll
        for (uint32_t n = 0; n < COLUMNS; n++) {
            const uint32_t row = warp * 8 * COLUMNS + 8 * n + g;
            #pragma unroll
            for (uint32_t i = 0; i < 3; i++) {
                const uint2 v = *(const uint2 *)(from + row * ring::LOW + odd * 24 + i * 8);
                low[n][2 * i] = v.x;
                low[n][2 * i + 1] = v.y;
            }
            const uint4 v = *(const uint4 *)(from + ring::RES + row * 32 + odd * 16);
            res[n][0] = v.x; res[n][1] = v.y; res[n][2] = v.z; res[n][3] = v.w;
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
            c1[K & 1][n] = *(const uint2 *)(r.memory + i * GLMVQ_VECTOR);
            c2[K & 1][n] = *(const uint2 *)(r.memory + MW_BOOK + (res[n][K] >> (8 * q) & 255u) * GLMVQ_VECTOR);
        }
    };

    for (uint32_t work = blockIdx.x; work < units; work += gridDim.x, count++) {
        words(true);
        const uint32_t first = head.x, pairs = head.y, tiles = (pairs + TILE - 1) / TILE;
        const uint32_t column = work % per_item * ROWS + warp * 8 * COLUMNS + 2 * q;
        const __half *gains = (const __half *)((uint64_t)head.z | (uint64_t)head.w << 32);
        __half2 gain[COLUMNS];
        #pragma unroll
        for (uint32_t n = 0; n < COLUMNS; n++) { gain[n] = *(const __half2 *)(gains + column + 8 * n); }

        float sum[TILES][COLUMNS][4] = {};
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
                    for (uint32_t n = 0; n < COLUMNS; n++) { beam_w_mma(sum[M][n], x[P & 1], c1[K & 1][n]); }
                    #pragma unroll
                    for (uint32_t n = 0; n < COLUMNS; n++) { beam_w_mma(sum[M][n], x[P & 1], c2[K & 1][n]); }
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

        // Gate's half of every value is on its way before the first is due.
        uint32_t gate[TILES][2][COLUMNS];
        #pragma unroll
        for (uint32_t m = 0; m < TILES && R == UP; m++) {
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t t = min(m * TILE + h * 8 + g, pairs - 1);
                #pragma unroll
                for (uint32_t n = 0; n < COLUMNS; n++) { gate[m][h][n] = *(const uint32_t *)(j.y + (uint64_t)(first + t) * HEIGHT + column + 8 * n); }
            }
        }
        const float *scales = r.scales(count);
        #pragma unroll
        for (uint32_t m = 0; m < TILES; m++) {
            if (m >= tiles) { break; }
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t t = m * TILE + h * 8 + g;
                if (t >= pairs) { continue; }
                const uint64_t row = (uint64_t)(first + t) * HEIGHT;
                const float scale = R == DOWN ? 1.0f / j.mid_scale : scales[t];
                #pragma unroll
                for (uint32_t n = 0; n < COLUMNS; n++) {
                    const float2 f = __half22float2(gain[n]);
                    const float2 y = make_float2(sum[m][n][2 * h] * scale * f.x, sum[m][n][2 * h + 1] * scale * f.y);
                    if constexpr (R != UP) {
                        *(__nv_bfloat162 *)(j.y + row + column + 8 * n) = __floats2bfloat162_rn(y.x, y.y);
                    } else {
                        const float2 by = __bfloat1622float2(*(const __nv_bfloat162 *)&gate[m][h][n]);
                        const float2 mid = make_float2(glmvq_swiglu_value<GLMVQ_CLAMP_BOTH>(by.x, y.x, j.clamp) * j.mid_scale,
                            glmvq_swiglu_value<GLMVQ_CLAMP_BOTH>(by.y, y.y, j.clamp) * j.mid_scale);
                        *(uint16_t *)(j.mid + row + beam_w_perm(column + 8 * n)) = __nv_cvt_float2_to_fp8x2(mid, __NV_SATFINITE, __NV_E4M3);
                    }
                }
            }
        }
    }
}

template <role R>
__global__ void __launch_bounds__(THREADS, 1) project(job j) {
    constexpr uint32_t HIDDEN = 4096, FFN = 2048, HEIGHT = R == DOWN ? HIDDEN : FFN, WIDTH = R == DOWN ? FFN : HIDDEN;
    extern __shared__ __align__(16) uint8_t memory[];
    const ring r{memory};
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (uint32_t i = tid * 16; i < MW_BOOK; i += THREADS * 16) { glmvq_mma_copy<16>(memory + i, j.book + i); }
    for (uint32_t i = tid * 16; i < MW_RBOOK; i += THREADS * 16) { glmvq_mma_copy<16>(memory + MW_BOOK + i, j.book2 + i); }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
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
    __syncthreads();

    constexpr uint32_t PER_ITEM = HEIGHT / ROWS;
    const uint32_t units = *j.count * PER_ITEM;
    if (warp < SUMS) { sum_warp<R, HEIGHT, WIDTH>(j, r, warp, lane, units, PER_ITEM); }
    else if (warp < SUMS + INDEX) { index_warp<WIDTH>(j, r, warp - SUMS, lane, units, PER_ITEM); }
    else { input_warp<R, WIDTH>(j, r, warp - SUMS - INDEX, lane, units, PER_ITEM); }
}

}  // namespace flash_tiles

#endif
