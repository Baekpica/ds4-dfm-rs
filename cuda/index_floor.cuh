#ifndef DS4_INDEX_FLOOR_CUH
#define DS4_INDEX_FLOOR_CUH

#include "flash_index.cuh"

/* The K best of a long run of E4M3 index keys for many rows, without score rows.
 *
 * axk2_topk_kernel reads a score five times after the scorer wrote it: 24 bytes
 * a key and row, all from DRAM once the keys pass 64K. As in flash_index, the
 * scores stay in registers:
 *
 *   score<SAMPLE>  one key in 32, jittered  -> the RANK-th best is the floor
 *   score<PICK>    every key                -> about 3,800 pairs at or above it
 *   select         the best K of them, in key order
 *
 * A row whose floor kept fewer than K pairs, or more than CAP, raises `missed`
 * and the caller ranks its score rows. */
#ifdef DS4_CUDA_HAVE_MXF4
namespace index_floor {

using flash_index::floor_at;
using flash_index::key_of;
using flash_index::pairs;
using flash_index::PICK;
using flash_index::rank_word;
using flash_index::SAMPLE;

enum : uint32_t {
    K = 2048, RANK = 120, CAP = 8192,   // 3,840 +- 350 pairs expected
    KEY_BITS = 20, KEY_BYTES = 132,
    ROWS = 4, RANKERS = 4,              // of a block of score, of select
    KEYS_MIN = 32768,
};

struct call {
    const uint8_t *codes;               // [row][head][128]
    const float *weights;               // [row][head]
    const uint8_t *keys;
    uint32_t rows, pos, n;              // row t sees keys 0 .. pos + t of n
};

/* ernie_score_fp8's tiles: a warp holds 16 keys and takes the heads of ROWS
 * queries from shared memory. */
template <flash_index::mode M, uint32_t HEADS>
__global__ void __launch_bounds__(ERNIE_SC_WARPS * 32) score(float *samples, const floor_at *floors, pairs out, call q,
        uint32_t columns) {
    extern __shared__ __align__(16) uint8_t bytes[];
    auto *weights = (float *)(bytes + ROWS * HEADS * 128);
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, quad = lane & 3u;
    const uint32_t r0 = blockIdx.x * ROWS, rows = min((uint32_t)ROWS, q.rows - r0);

    // Chunk c (8 bytes) of head h lands at c ^ 4(h & 3): a load touches every bank once.
    for (uint32_t i = tid; i < ROWS * HEADS * 16; i += ERNIE_SC_WARPS * 32) {
        const uint32_t r = i / (HEADS * 16), h = i / 16 % HEADS, c = i % 16;
        const uint2 v = r < rows ? *(const uint2 *)(q.codes + ((uint64_t)(r0 + r) * HEADS + h) * 128 + c * 8)
                                 : make_uint2(0, 0);
        *(uint2 *)(bytes + (r * HEADS + h) * 128 + (c ^ 4 * (h & 3)) * 8) = v;
    }
    for (uint32_t i = tid; i < ROWS * HEADS; i += ERNIE_SC_WARPS * 32) {
        weights[i] = i / HEADS < rows ? q.weights[(uint64_t)r0 * HEADS + i] : 0.f;
    }
    __syncthreads();

    const uint32_t tiles = (columns + ERNIE_SC_KEYS - 1) / ERNIE_SC_KEYS;
    for (uint32_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
        const uint32_t column0 = tile * ERNIE_SC_KEYS + warp * 16;
        if (column0 >= columns) { continue; }

        const uint32_t lo_key = min(key_of<M>(column0 + g), q.n - 1), hi_key = min(key_of<M>(column0 + g + 8), q.n - 1);
        const uint8_t *lo_row = q.keys + (uint64_t)lo_key * KEY_BYTES, *hi_row = q.keys + (uint64_t)hi_key * KEY_BYTES;
        uint32_t a[4][4];
        #pragma unroll
        for (uint32_t kb = 0; kb < 4; kb++) {
            const auto *lo = (const uint32_t *)(lo_row + kb * 32 + quad * 8);
            const auto *hi = (const uint32_t *)(hi_row + kb * 32 + quad * 8);
            a[kb][0] = lo[0];
            a[kb][1] = hi[0];
            a[kb][2] = lo[1];
            a[kb][3] = hi[1];
        }
        const float s_lo = *(const float *)(lo_row + 128), s_hi = *(const float *)(hi_row + 128);

        for (uint32_t r = 0; r < rows; r++) {
            float c[HEADS / 8][4] = {};
            const uint8_t *query = bytes + (r * HEADS + g) * 128;
            #pragma unroll
            for (uint32_t kb = 0; kb < 4; kb++) {
                #pragma unroll
                for (uint32_t nt = 0; nt < HEADS / 8; nt++) {
                    const uint2 b = *(const uint2 *)(query + nt * 1024 + ((4 * kb + quad) ^ 4 * (g & 3)) * 8);
                    ernie_mma_e4m3(c[nt], a[kb], b.x, b.y);
                }
            }
            const float *w = weights + r * HEADS + 2 * quad;
            float lo = 0.f, hi = 0.f;
            #pragma unroll
            for (uint32_t nt = 0; nt < HEADS / 8; nt++) {
                lo = fmaf(w[nt * 8], fmaxf(c[nt][0], 0.f), lo);
                lo = fmaf(w[nt * 8 + 1], fmaxf(c[nt][1], 0.f), lo);
                hi = fmaf(w[nt * 8], fmaxf(c[nt][2], 0.f), hi);
                hi = fmaf(w[nt * 8 + 1], fmaxf(c[nt][3], 0.f), hi);
            }
            for (uint32_t s = 1; s < 4; s <<= 1) {
                lo += __shfl_xor_sync(~0u, lo, s);
                hi += __shfl_xor_sync(~0u, hi, s);
            }

            // Lane 0 of a quad answers for its low key, lane 1 for the high one.
            const uint32_t row = r0 + r, column = column0 + g + 8 * quad, key = quad ? hi_key : lo_key;
            const float v = quad ? hi * s_hi : lo * s_lo;
            const bool mine = quad < 2 && column < columns, seen = key <= q.pos + row;
            if (M == SAMPLE) {
                if (mine) { samples[(uint64_t)row * columns + column] = seen ? v : -INFINITY; }
                continue;
            }
            const floor_at floor = floors[row];
            const bool in = mine && seen && (v > floor.score || (v == floor.score && key <= floor.key));
            const uint32_t kept = __ballot_sync(~0u, in);
            if (!kept) { continue; }
            uint32_t slot = 0;
            if (!lane) { slot = atomicAdd(out.count + row, __popc(kept)); }
            slot = __shfl_sync(~0u, slot, 0) + __popc(kept & ((1u << lane) - 1u));
            if (in && slot < out.cap) { out.word[(uint64_t)row * out.cap + slot] = rank_word(v, key); }
        }
    }
}

// floors[row]: the RANK-th best of its samples.
__global__ void __launch_bounds__(RANKERS * 32) lower(floor_at *floors, const float *samples, uint32_t columns, uint32_t rows) {
    __shared__ uint32_t bins[RANKERS][flash_index::BINS];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, row = blockIdx.x * RANKERS + warp;
    if (row >= rows) { return; }
    const uint64_t w = flash_index::least_of<32>(flash_index::row_words{samples + (uint64_t)row * columns}, columns, RANK,
                                                 bins[warp], lane);
    if (!lane) { floors[row] = {flash_index::score_of(w), key_of<SAMPLE>(~(uint32_t)w)}; }
}

__global__ void __launch_bounds__(RANKERS * 32) select(uint32_t *picks, pairs in, uint32_t rows, uint32_t *missed) {
    __shared__ uint32_t bins[RANKERS][flash_index::BINS], work[RANKERS][2][K];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, row = blockIdx.x * RANKERS + warp;
    if (row >= rows) { return; }
    const uint32_t n = in.count[row];
    if (n < K || n > in.cap) {
        *missed = 1;
        return;
    }
    flash_index::best_of<KEY_BITS>((int32_t *)picks + (uint64_t)row * K, flash_index::pair_words{in.word + (uint64_t)row * in.cap},
                                   n, bins[warp], work[warp], lane);
}

// Bytes a row of a call over n keys takes: pairs, samples, floor and count.
static uint64_t row_bytes(uint32_t n) { return CAP * 8ull + n / flash_index::STEP * 4ull + sizeof(floor_at) + 4; }

enum class result { PICKED, MISSED, FAILED };

// picks[row][K] for q.rows rows; waits for the stream. Room holds rows * row_bytes(n) + 256 bytes.
template <uint32_t HEADS>
static result run(uint32_t *picks, void *room, const call &q, uint32_t sms, cudaStream_t st) {
    const uint32_t columns = q.n / flash_index::STEP, groups = (q.rows + ROWS - 1) / ROWS;
    auto *missed = (uint32_t *)room;
    const pairs out{(uint64_t *)((uint8_t *)room + 256), nullptr, CAP};
    auto *floors = (floor_at *)(out.word + (uint64_t)q.rows * CAP);
    auto *count = (uint32_t *)(floors + q.rows);
    auto *samples = (float *)(count + q.rows);
    const pairs kept{out.word, count, CAP};
    const auto across = [&](uint32_t n) {
        return std::max(1u, std::min((n + ERNIE_SC_KEYS - 1) / ERNIE_SC_KEYS, (4 * sms + groups - 1) / groups));
    };
    constexpr uint32_t shared = ernie_score_smem<ROWS, HEADS>();
    const uint32_t rankers = (q.rows + RANKERS - 1) / RANKERS;
    if (cudaMemsetAsync(missed, 0, 4, st) != cudaSuccess || cudaMemsetAsync(count, 0, q.rows * 4ull, st) != cudaSuccess) {
        return result::FAILED;
    }
    score<SAMPLE, HEADS><<<dim3(groups, across(columns)), ERNIE_SC_WARPS * 32, shared, st>>>(samples, nullptr, kept, q, columns);
    lower<<<rankers, RANKERS * 32, 0, st>>>(floors, samples, columns, q.rows);
    score<PICK, HEADS><<<dim3(groups, across(q.n)), ERNIE_SC_WARPS * 32, shared, st>>>(nullptr, floors, kept, q, q.n);
    select<<<rankers, RANKERS * 32, 0, st>>>(picks, kept, q.rows, missed);
    uint32_t any = 0;
    if (cudaGetLastError() != cudaSuccess || cudaMemcpyAsync(&any, missed, 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return result::FAILED;
    }
    return any ? result::MISSED : result::PICKED;
}

} // namespace index_floor
#endif
#endif
