#ifndef DS4_AGNES_INDEX_CUH
#define DS4_AGNES_INDEX_CUH

#include "agnes_dense.cuh"
#include "flash_index.cuh"

/* Agnes-3.1-Pro's sparse attention picks 512 blocks of four tokens a row:
 *
 *   key(b)      = rope(norm(mean of the block's four raw keys))
 *   score(t, b) = sum over 4 heads of relu(query[t][head] . key(b))
 *
 * Keys and queries are S8 at a scale a key and a row, 132 bytes a block in
 * place of 512. Scores stay in registers once there are more than a few
 * thousand blocks (flash_index.cuh): one key in 32 gives a floor, every key
 * the pairs at or above it, and those the best 512. */
namespace agi {

typedef __nv_bfloat16 bf16;

enum : uint32_t {
    TOP = 512, HEADS = 4, DIM = 128, POOL = 4, COLUMNS = (HEADS + 1) * DIM,   // of a projected row: queries, then the raw key
    WARPS = 12, THREADS = WARPS * 32, OWN = 8,                        // tokens a warp scores
    KEYS = 96, STAGES = 4, FRAGS = 6,                                 // keys a stage; fragments whose products interleave
};

// Rotation angles: a row's position, or an image token's on three axes in turn.
struct places {
    const int32_t *at;       // [token][3], or null
    float inv_freq[32], factor;
    __device__ float angle(uint32_t token, uint32_t pair) const {
        return (at ? (float)at[(uint64_t)token * 3 + pair % 3] : (float)token) * inv_freq[pair];
    }
};

/* A vector over a warp, DIM / 32 neighbours a lane: RMS norm, its weight, and
 * the rotation of channels 0 .. 63, whose pairs lie 32 apart. */
template <uint32_t N> __device__ __forceinline__ void settle(float (&v)[N], const float *weight, const places &turn, uint32_t token, float eps, uint32_t lane) {
    constexpr uint32_t PAIRS = 32, APART = PAIRS / N;
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < N; i++) { sum += v[i] * v[i]; }
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { sum += __shfl_xor_sync(~0u, sum, i); }
    const float by = rsqrtf(sum / (32 * N) + eps);
    #pragma unroll
    for (uint32_t i = 0; i < N; i++) { v[i] *= by * (1.0f + weight[lane * N + i]); }
    #pragma unroll
    for (uint32_t i = 0; i < N; i++) {
        const float other = __shfl_xor_sync(~0u, v[i], APART);
        if (lane >= 2 * APART) { continue; }
        float s, c;
        qwen4exp_reduced_sincos(turn.angle(token, lane % APART * N + i), &s, &c);
        v[i] = turn.factor * (lane < APART ? v[i] * c - other * s : v[i] * c + other * s);
    }
}

__device__ __forceinline__ void quad(const bf16 *x, float (&v)[4]) {
    const float4 w = agn::four(x);
    v[0] = w.x;
    v[1] = w.y;
    v[2] = w.z;
    v[3] = w.w;
}
__device__ __forceinline__ float peak_of(const float (&v)[4]) {
    float most = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, i)); }
    return most;
}

// A row's queries, one scale for the four: it does not change their ranking.
__global__ void queries(int8_t *codes, const bf16 *rows, const float *weight, places turn, uint32_t pos0, float eps) {
    __shared__ float peak[HEADS];
    const uint32_t lane = threadIdx.x & 31u, head = threadIdx.x >> 5, t = blockIdx.x;
    float v[4];
    quad(rows + (uint64_t)t * COLUMNS + head * DIM + lane * 4, v);
    settle(v, weight, turn, pos0 + t, eps, lane);
    const float mine = peak_of(v);
    if (!lane) { peak[head] = mine; }
    __syncthreads();
    const float most = fmaxf(fmaxf(fmaxf(peak[0], peak[1]), fmaxf(peak[2], peak[3])), agn::TINY);
    *(uint32_t *)(codes + ((uint64_t)t * HEADS + head) * DIM + lane * 4) = agn::four_codes(v, 127.0f / most);
}

// Keys of the blocks that tokens pos0 .. complete; `open` holds the earlier rows of the first, by token % POOL.
__global__ void pool(int8_t *codes, float *scale, const float *open, const bf16 *rows, const float *weight, places turn,
                     uint32_t pos0, uint32_t blocks, float eps) {
    const uint32_t lane = threadIdx.x & 31u, i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= blocks) { return; }
    const uint32_t block = pos0 / POOL + i;
    float v[4] = {};
    #pragma unroll
    for (uint32_t r = 0; r < POOL; r++) {
        const uint32_t token = block * POOL + r;
        float u[4];
        if (token < pos0) {
            #pragma unroll
            for (uint32_t j = 0; j < 4; j++) { u[j] = open[r * DIM + lane * 4 + j]; }
        } else { quad(rows + (uint64_t)(token - pos0) * COLUMNS + HEADS * DIM + lane * 4, u); }
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) { v[j] += u[j] / POOL; }
    }
    settle(v, weight, turn, block * POOL, eps, lane);
    const float most = fmaxf(peak_of(v), agn::TINY);
    *(uint32_t *)(codes + (uint64_t)block * DIM + lane * 4) = agn::four_codes(v, 127.0f / most);
    if (!lane) { scale[block] = most / 127.0f; }
}

// Raw keys of the block left open stay for the next call.
__global__ void keep(float *open, const bf16 *rows, uint32_t pos0, uint32_t first, uint32_t end) {
    const uint32_t token = first + blockIdx.x, d = threadIdx.x;
    if (token < end) { open[token % POOL * DIM + d] = __bfloat162float(rows[(uint64_t)(token - pos0) * COLUMNS + HEADS * DIM + d]); }
}

struct table {
    const int8_t *codes;     // [block][DIM]
    const float *scale;
    uint32_t n;
};
struct asked {
    const int8_t *codes;     // [row][HEADS][DIM]
    uint32_t rows, pos0;
    __host__ __device__ uint32_t visible(uint32_t row) const { return (pos0 + row + 1) / POOL; }
};

#ifdef DS4_CUDA_HAVE_MXF4
using flash_index::CAP;
using flash_index::CAP_MIN;
using flash_index::floor_at;
using flash_index::key_of;
using flash_index::pairs;
using flash_index::PICK;
using flash_index::rank_word;
using flash_index::RANKERS;
using flash_index::ROWS;
using flash_index::SAMPLE;
using flash_index::STEP;
static_assert((uint32_t)flash_index::TOP == TOP);

// The sampled keys side by side.
__global__ void gather(int8_t *codes, float *scale, table k, uint32_t columns) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x, column = i / (DIM / 16), at = i % (DIM / 16);
    if (column >= columns) { return; }
    const uint32_t key = min(key_of<SAMPLE>(column), k.n - 1);
    *(uint4 *)(codes + (uint64_t)column * DIM + at * 16) = *(const uint4 *)(k.codes + (uint64_t)key * DIM + at * 16);
    if (!at) { scale[column] = k.scale[key]; }
}

struct room {
    int8_t key[STAGES][KEYS][DIM];
    float scale[STAGES][KEYS];
    uint64_t full[STAGES], empty[STAGES];
};

/* Every warp scores eight tokens, whose 32 queries stay in its registers,
 * against the keys that stream through shared memory. Lane (g, c) ends with
 * token g's scores of keys 2c and 2c + 1 of each fragment.
 *
 * out: ROWS and SAMPLE write [token][column]; PICK the pairs at or above the floor. */
template <flash_index::mode M>
__global__ void __launch_bounds__(THREADS, 1) score(float *out, const floor_at *floors, pairs kept, asked q, table k, uint32_t columns) {
    extern __shared__ __align__(16) uint8_t memory[];
    room &m = *(room *)memory;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, c = lane & 3u;
    const uint32_t token = (blockIdx.x * WARPS + warp) * OWN + g;
    const bool live = token < q.rows;
    const uint32_t visible = live ? q.visible(token) : 0;
    const floor_at floor = M == PICK && live ? floors[token] : floor_at{INFINITY, 0};
    if (!threadIdx.x) {
        for (uint32_t s = 0; s < STAGES; s++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(m.full + s)), "r"(1u) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(m.empty + s)), "r"((uint32_t)WARPS) : "memory");
        }
    }
    uint4 a[2][2][2];                             // by half of the channels, pair of heads and head
    #pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            a[h][i / 2][i % 2] = live ? *(const uint4 *)(q.codes + ((uint64_t)token * HEADS + i) * DIM + h * 64 + c * 16) : make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    const uint32_t tiles = (columns + KEYS - 1) / KEYS, stripe = (tiles + gridDim.y - 1) / gridDim.y;
    const uint32_t first = blockIdx.y * stripe, end = min(tiles, first + stripe), steps = end > first ? end - first : 0;
    const auto fetch = [&](uint32_t s) {          // by one lane
        if (threadIdx.x || s >= steps) { return; }
        const uint32_t at = s % STAGES, key = (first + s) * KEYS, n = min((uint32_t)KEYS, columns - key);
        if (s >= STAGES) { beam_w_wait(m.empty + at, (s / STAGES - 1) & 1u); }
        const auto copy = [&](void *to, const void *from, uint32_t bytes) {
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
                "r"(beam_w_smem(to)), "l"(from), "r"(bytes), "r"(beam_w_smem(m.full + at)) : "memory");
        };
        // Bulk copies come in sixteens of bytes: the scales of a short last stage round up.
        const uint32_t scales = (n + 3) / 4 * 16;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(beam_w_smem(m.full + at)), "r"(n * DIM + scales) : "memory");
        copy(m.key[at], k.codes + (uint64_t)key * DIM, n * DIM);
        copy(m.scale[at], k.scale + key, scales);
    };
    for (uint32_t s = 0; s + 1 < STAGES; s++) { fetch(s); }

    for (uint32_t s = 0; s < steps; s++) {
        const uint32_t at = s % STAGES, column0 = (first + s) * KEYS;
        beam_w_wait(m.full + at, s / STAGES & 1u);
        #pragma unroll
        for (uint32_t f0 = 0; f0 < KEYS / 8; f0 += FRAGS) {
            uint32_t dot[FRAGS][2][4] = {};
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                uint4 b[FRAGS];
                #pragma unroll
                for (uint32_t f = 0; f < FRAGS; f++) { b[f] = *(const uint4 *)(m.key[at][8 * (f0 + f) + g] + h * 64 + c * 16); }
                #pragma unroll
                for (uint32_t p = 0; p < 2; p++) {
                    const uint4 lo = a[h][p][0], hi = a[h][p][1];
                    #pragma unroll
                    for (uint32_t f = 0; f < FRAGS; f++) { agn::mma(dot[f][p], lo.x, hi.x, lo.y, hi.y, b[f].x, b[f].y); }
                    #pragma unroll
                    for (uint32_t f = 0; f < FRAGS; f++) { agn::mma(dot[f][p], lo.z, hi.z, lo.w, hi.w, b[f].z, b[f].w); }
                }
            }
            float v[FRAGS][2];
            uint32_t hits = 0;
            #pragma unroll
            for (uint32_t f = 0; f < FRAGS; f++) {
                const float2 by = *(const float2 *)(m.scale[at] + 8 * (f0 + f) + 2 * c);
                #pragma unroll
                for (uint32_t e = 0; e < 2; e++) {
                    const int sum = max((int)dot[f][0][e], 0) + max((int)dot[f][0][2 + e], 0) + max((int)dot[f][1][e], 0) + max((int)dot[f][1][2 + e], 0);
                    v[f][e] = (float)sum * (e ? by.y : by.x);
                    const uint32_t column = column0 + 8 * (f0 + f) + 2 * c + e, key = key_of<M>(column);
                    if (M == PICK) {
                        const bool in = v[f][e] > floor.score || (v[f][e] == floor.score && key <= floor.key);
                        hits |= (uint32_t)(in && key < visible && column < columns) << (2 * f + e);
                    } else if (live && column < columns) { out[(uint64_t)token * columns + column] = key < visible ? v[f][e] : -INFINITY; }
                }
            }
            if (M != PICK || !hits) { continue; }
            uint32_t slot = atomicAdd(kept.count + token, (uint32_t)__popc(hits));
            #pragma unroll
            for (uint32_t i = 0; i < 2 * FRAGS; i++) {
                if (!(hits >> i & 1u)) { continue; }
                if (slot < kept.cap) { kept.word[(uint64_t)token * kept.cap + slot] = rank_word(v[i / 2][i % 2], column0 + 8 * (f0 + i / 2) + 2 * c + i % 2); }
                slot++;
            }
        }
        __syncwarp();
        if (!lane) { beam_w_arrive(m.empty + at); }
        fetch(s + STAGES - 1);
    }
}

// A row whose floor kept too few pairs, or more than there is room for, ranks every key on its own.
struct every {
    asked q;
    table k;
    uint32_t row;
    __device__ __noinline__ uint64_t operator[](uint32_t key) const {
        if (key >= q.visible(row)) { return rank_word(-INFINITY, key); }
        int sum = 0;
        for (uint32_t h = 0; h < HEADS; h++) {
            int dot = 0;
            for (uint32_t d = 0; d < DIM; d++) { dot += q.codes[((uint64_t)row * HEADS + h) * DIM + d] * k.codes[(uint64_t)key * DIM + d]; }
            sum += max(dot, 0);
        }
        return rank_word((float)sum * k.scale[key], key);
    }
};

// picks[row][TOP], ascending, from rows[row][key] or, where null, from its pairs. Blocks a row does not see may follow those it does.
__global__ void __launch_bounds__(RANKERS * 32) select(int32_t *picks, const float *rows, pairs in, asked q, table k) {
    using namespace flash_index;
    __shared__ uint32_t bins[RANKERS][BINS], work[RANKERS][2][agi::TOP];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, row = blockIdx.x * RANKERS + warp;
    if (row >= q.rows) { return; }
    int32_t *out = picks + (uint64_t)row * agi::TOP;
    const uint32_t n = rows ? k.n : in.count[row];
    if (rows) { best_of(out, row_words{rows + (uint64_t)row * k.n}, n, bins[warp], work[warp], lane); }
    else if (n >= agi::TOP && n <= in.cap) { best_of(out, pair_words{in.word + (uint64_t)row * in.cap}, n, bins[warp], work[warp], lane); }
    else { best_of(out, every{q, k, row}, k.n, bins[warp], work[warp], lane); }
}

// Scratch of a call: score rows, or pairs, floors, counts and the sample.
struct layout {
    uint32_t cap, columns;   // cap 0: rows
    uint64_t row, fixed;     // bytes a row, and once
    explicit layout(uint32_t n) : cap(n <= CAP ? 0 : CAP_MIN), columns((n + STEP - 1) / STEP) {
        row = cap ? cap * sizeof(uint64_t) + columns * sizeof(float) + sizeof(floor_at) + sizeof(uint32_t) : n * sizeof(float);
        fixed = cap ? (uint64_t)columns * (DIM + sizeof(float)) + 2 * sizeof(uint4) : 0;
    }
};

// Blocks of a launch run one a SM: as many stripes of the keys as even out the last round.
static uint32_t stripes_for(uint32_t rows, uint32_t columns, uint32_t sms) {
    enum : uint32_t { START = 384, MOST = 48 };   // keys a block could score while it starts
    const uint32_t groups = (rows + WARPS * OWN - 1) / (WARPS * OWN), tiles = (columns + KEYS - 1) / KEYS;
    uint32_t best = 1;
    uint64_t least = ~0ull;
    for (uint32_t s = 1; s <= std::min<uint32_t>(MOST, tiles); s++) {
        const uint64_t cost = (uint64_t)((groups * s + sms - 1) / sms) * ((tiles + s - 1) / s * KEYS + START);
        if (cost < least) {
            least = cost;
            best = s;
        }
    }
    return best;
}

/* picks[row][TOP] of the rows of q over k.n > TOP keys; false where `bytes` of
 * scratch do not hold a row or a launch fails. */
static bool run(int32_t *picks, void *work, uint64_t bytes, asked q, table k, uint32_t sms, cudaStream_t st) {
    static const bool sized = [] {
        for (auto f : {score<ROWS>, score<SAMPLE>, score<PICK>}) {
            if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(room)) != cudaSuccess) { return false; }
        }
        return cudaFuncSetAttribute(flash_index::pick_one, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(flash_index::pick_room)) == cudaSuccess;
    }();
    if (!sized || k.n <= TOP || k.n > 1u << flash_index::KEY_BITS) { return false; }
    const auto grid = [&](uint32_t rows, uint32_t columns) { return dim3((rows + WARPS * OWN - 1) / (WARPS * OWN), stripes_for(rows, columns, sms)); };

    // A few rows one by one: every SM takes a stripe, and one block picks.
    if (q.rows <= flash_index::FEW && q.visible(0) >= TOP && bytes >= (k.n + flash_index::READ) * sizeof(float)) {
        for (uint32_t r = 0; r < q.rows; r++) {
            const asked one{q.codes + (uint64_t)r * HEADS * DIM, 1, q.pos0 + r};
            const uint32_t seen = std::min((one.pos0 + 1) / POOL, k.n);
            score<ROWS><<<grid(1, seen), THREADS, sizeof(room), st>>>((float *)work, nullptr, pairs{}, one, k, seen);
            flash_index::pick_one<<<1, flash_index::PICKERS * 32, sizeof(flash_index::pick_room), st>>>(
                picks + (uint64_t)r * TOP, (const float *)work, flash_index::keys{nullptr, nullptr, seen, POOL, 0}, flash_index::lone{});
        }
        return cudaGetLastError() == cudaSuccess;
    }

    const layout at(k.n);
    const uint64_t room_rows = bytes > at.fixed ? (bytes - at.fixed) / at.row : 0;
    if (!room_rows) { return false; }
    const uint32_t parts = (uint32_t)((q.rows + room_rows - 1) / room_rows), each = (q.rows + parts - 1) / parts;
    auto *codes = (int8_t *)work;
    auto *scale = (float *)(codes + (uint64_t)at.columns * DIM);
    void *rows_at = (uint8_t *)work + (at.fixed + 15) / 16 * 16;
    if (at.cap) { gather<<<(at.columns * (DIM / 16) + 255) / 256, 256, 0, st>>>(codes, scale, k, at.columns); }
    for (uint32_t done = 0; done < q.rows; done += each) {
        const asked part{q.codes + (uint64_t)done * HEADS * DIM, std::min(each, q.rows - done), q.pos0 + done};
        int32_t *out = picks + (uint64_t)done * TOP;
        const uint32_t rankers = (part.rows + RANKERS - 1) / RANKERS;
        if (!at.cap) {
            score<ROWS><<<grid(part.rows, k.n), THREADS, sizeof(room), st>>>((float *)rows_at, nullptr, pairs{}, part, k, k.n);
            select<<<rankers, RANKERS * 32, 0, st>>>(out, (const float *)rows_at, pairs{}, part, k);
            continue;
        }
        auto *word = (uint64_t *)rows_at;
        auto *floors = (floor_at *)(word + (uint64_t)part.rows * at.cap);
        auto *count = (uint32_t *)(floors + part.rows);
        auto *sample = (float *)(count + part.rows);
        const pairs kept{word, count, at.cap};
        score<SAMPLE><<<grid(part.rows, at.columns), THREADS, sizeof(room), st>>>(sample, nullptr, pairs{}, part, table{codes, scale, k.n}, at.columns);
        flash_index::sample_floor<<<rankers, RANKERS * 32, 0, st>>>(floors, sample, at.columns, part.rows);
        if (cudaMemsetAsync(count, 0, part.rows * sizeof(uint32_t), st) != cudaSuccess) { return false; }
        score<PICK><<<grid(part.rows, k.n), THREADS, sizeof(room), st>>>(nullptr, floors, kept, part, k, k.n);
        select<<<rankers, RANKERS * 32, 0, st>>>(out, nullptr, kept, part, k);
    }
    return cudaGetLastError() == cudaSuccess;
}
#endif

}  // namespace agi

#endif
