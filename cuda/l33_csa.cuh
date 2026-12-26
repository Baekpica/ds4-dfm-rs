#ifndef DS4_L33_CSA_CUH
#define DS4_L33_CSA_CUH

#include "../ds4_ling33.h"
#include "flash_index.cuh"
#include "glm_vq_index.cuh"
#include "l31_flash.cuh"

/* Ling-3.3 CSA kernels (ds4_ling33.h). The scores of wide rows are GLM VQ's
 * (cuda/glm_vq_index.cuh): the same 32 heads of 128 over keys of four rows,
 * up to a constant factor that no ranking sees. */

/* Index key of block pos / 4 + blockIdx.x: per channel, the four rows
 * weighted by softmax(gate + ape); BF16; LayerNorm; BF16; then the rotation
 * of the block's first row over the leading 64 channels. */
__global__ void l33_pool(__nv_bfloat16 *keys, const float *recent, const float *raw, const float *gate,
        const __nv_bfloat16 *ape, const __nv_bfloat16 *norm, const __nv_bfloat16 *bias, const float *inv_freq,
        const int32_t *positions, int3 carried, uint32_t pos) {
    constexpr uint32_t D = DS4_L33_KEY, HW_PAIRS = 24, LEAD = DS4_L31_ROPE;
    __shared__ float key[D], part[D / 32];
    glmvq_pdl_open();
    glmvq_pdl_wait();
    const uint32_t d = threadIdx.x, warp = d / 32, block = pos / DS4_L33_POOL + blockIdx.x;
    const uint32_t first = block * DS4_L33_POOL;

    float value[DS4_L33_POOL], weight[DS4_L33_POOL], peak = -INFINITY;
    #pragma unroll
    for (uint32_t r = 0; r < DS4_L33_POOL; r++) {
        const uint32_t row = first + r;
        const float *old = recent + (row % DS4_L33_RECENT) * DS4_L33_OPERANDS;
        value[r] = row < pos ? old[d] : raw[(uint64_t)(row - pos) * D + d];
        weight[r] = (row < pos ? old[D + d] : gate[(uint64_t)(row - pos) * D + d]) + __bfloat162float(ape[r * D + d]);
        peak = fmaxf(peak, weight[r]);
    }
    float total = 0.0f, pooled = 0.0f;
    #pragma unroll
    for (uint32_t r = 0; r < DS4_L33_POOL; r++) { total += weight[r] = expf(weight[r] - peak); }
    #pragma unroll
    for (uint32_t r = 0; r < DS4_L33_POOL; r++) { pooled += value[r] * (weight[r] / total); }
    const float x = glmvq_round(pooled);

    const auto mean = [&](float v) {
        #pragma unroll
        for (uint32_t s = 16; s; s >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, s); }
        if (!(d & 31u)) { part[warp] = v; }
        __syncthreads();
        v = (part[0] + part[1] + part[2] + part[3]) / D;
        __syncthreads();
        return v;
    };
    const float center = mean(x), delta = x - center;
    const float scale = rsqrtf(mean(delta * delta) + GLMVQ_INDEX_EPS);
    key[d] = glmvq_round(delta * scale * __bfloat162float(norm[d]) + __bfloat162float(bias[d]));
    __syncthreads();

    __nv_bfloat16 *out = keys + (uint64_t)block * D;
    if (d >= LEAD) {
        out[d] = __float2bfloat16_rn(key[d]);
        return;
    }
    // Pairs 0-23 alternate height and width, 24-31 carry time.
    const uint32_t pair = d / 2, axis = pair < HW_PAIRS ? 1u + (pair & 1u) : 0u;
    const int32_t at = first >= pos ? positions[(uint64_t)(first - pos) * 3 + axis]
        : axis == 0 ? carried.x : axis == 1 ? carried.y : carried.z;
    double sine, cosine;
    sincos((double)at * (double)inv_freq[pair], &sine, &cosine);
    const float a = key[2 * pair], b = key[2 * pair + 1], c = (float)cosine, s = (float)sine;
    out[d] = __float2bfloat16_rn(d & 1u ? a * s + b * c : a * c - b * s);
}

// The newest rows' operands, kept for the block that a later chunk completes.
__global__ void l33_keep(float *recent, const float *raw, const float *gate, uint32_t pos, uint32_t rows) {
    glmvq_pdl_open();
    glmvq_pdl_wait();
    const uint32_t r = rows - gridDim.x + blockIdx.x, d = threadIdx.x;
    float *to = recent + ((pos + r) % DS4_L33_RECENT) * DS4_L33_OPERANDS;
    to[d] = raw[(uint64_t)r * DS4_L33_KEY + d];
    to[DS4_L33_KEY + d] = gate[(uint64_t)r * DS4_L33_KEY + d];
}

// w_kc [head][nope][latent] to k_b [head][latent][nope]; w_vc [head][latent][value] to v_b [head][value][latent].
__global__ void l33_kv_b(__nv_bfloat16 *k_b, __nv_bfloat16 *v_b, const __nv_bfloat16 *w_kc, const __nv_bfloat16 *w_vc) {
    constexpr uint64_t R = DS4_L31_LATENT, D = DS4_L31_NOPE;
    static_assert(D == DS4_L31_VALUE, "both maps hold the same count");
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, h = i / (R * D), r = i / D % R, d = i % D;
    if (h >= DS4_L31_HEADS) { return; }
    k_b[(h * R + r) * D + d] = w_kc[(h * D + d) * R + r];
    v_b[(h * D + d) * R + r] = w_vc[(h * R + r) * D + d];
}

// BF16 heads [row][64][128] times their head's sigmoid gate, in place.
__global__ void l33_gate(__nv_bfloat16 *heads, const float *gate, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const float g = glmvq_sigmoid(gate[i / (DS4_L31_VALUE / 8)]);
    uint4 *at = (uint4 *)heads + i, v = *at;
    uint32_t *words = &v.x;
    #pragma unroll
    for (uint32_t w = 0; w < 4; w++) {
        const float2 x = __bfloat1622float2(*(const __nv_bfloat162 *)&words[w]);
        *(__nv_bfloat162 *)&words[w] = __floats2bfloat162_rn(x.x * g, x.y * g);
    }
    *at = v;
}

/* The rows a query attends: its 512 blocks, then its unfinished block. */
struct l33_keys {
    static constexpr uint32_t heads = GLMVQ_FA_HEADS, query_dim = L31_FA_KEY;
    static constexpr bool contiguous = false, has_sinks = false;
    uint32_t pos0;
    const uint32_t *blocks;
    uint32_t mask = ~0u, cold = 0, stage = 0;   // ds4_l33_cache
    const int32_t *slots = nullptr;
    __device__ uint32_t count(uint32_t position) const {
        return DS4_L33_TOP * DS4_L33_POOL + (position + 1) % DS4_L33_POOL;
    }
    __device__ uint32_t at(uint32_t row, uint32_t position, uint32_t slot) const {
        const uint32_t i = slot / DS4_L33_POOL;
        const uint32_t block = i < DS4_L33_TOP ? blocks[(uint64_t)row * DS4_L33_TOP + i] : (position + 1) / DS4_L33_POOL;
        const uint32_t at = block * DS4_L33_POOL + slot % DS4_L33_POOL;
        if (at >= cold) { return at & mask; }
        return stage + (slots ? (uint32_t)slots[block] * DS4_L33_POOL + slot % DS4_L33_POOL : at);
    }
};

template <bool FP8, typename T>
__global__ void __launch_bounds__(GLMVQ_FA_THREADS, 1) l33_fa_kernel(T *out, float *partial, float *stats,
        const float *q, const T *q_abs, const void *latent, const int8_t *exps, const __nv_bfloat16 *k_pe,
        l33_keys keys, uint32_t tiles_per_split, float scale) {
    l31_fa_tile<FP8>(out, partial, stats, q, q_abs, latent, exps, k_pe, keys, tiles_per_split, scale);
}

/* One block per row. A few rows (F32 in and out) split their keys over
 * L31_FA_SPLITS blocks with the partials in `scratch`, as l31_fa_launch does.
 * `exps` (the FP8 rows' exponents) selects the FP8 kernel. */
template <typename T>
static cudaError_t l33_fa_launch(T *out, void *scratch, const float *q, const T *q_abs, const void *latent,
        const int8_t *exps, const __nv_bfloat16 *k_pe, l33_keys keys, uint32_t rows, float scale,
        glmvq_launch mode, cudaStream_t stream) {
    constexpr uint32_t tiles = (DS4_L33_SLOTS + GLMVQ_FA_KEYS - 1) / GLMVQ_FA_KEYS;
    const uint32_t want = scratch ? max(1u, min(tiles, (uint32_t)L31_FA_SPLITS / rows)) : 1u;
    const uint32_t per = (tiles + want - 1) / want, splits = (tiles + per - 1) / per;
    float *partial = splits > 1 ? (float *)scratch : nullptr;
    float *stats = splits > 1 ? partial + (uint64_t)rows * splits * GLMVQ_FA_HEADS * GLMVQ_FA_LATENT : nullptr;
    cudaError_t err = glmvq_launch_kernel(mode, exps ? l33_fa_kernel<true, T> : l33_fa_kernel<false, T>,
        dim3(rows, splits), GLMVQ_FA_THREADS, exps ? L31_FA8_SMEM : L31_FA_SMEM, stream, out, partial, stats, q, q_abs,
        latent, exps, k_pe, keys, splits > 1 ? per : UINT32_MAX, scale);
    if constexpr (std::is_same_v<T, float>) {
        if (err == cudaSuccess && splits > 1) {
            err = glmvq_launch_kernel(mode, l31_fa_combine, dim3(rows, GLMVQ_FA_HEADS), GLMVQ_FA_LATENT / 2, 0,
                stream, out, (const float *)partial, (const float *)stats, splits);
        }
    }
    return err;
}

/* Block scores of one row: its 32 heads stay in registers as MMA rows while
 * every key streams past once (GLM VQ's grid would restage the query for
 * each 128 keys). */
enum { L33_ONE_WARPS = 8, L33_ONE_KEYS = 8 };
__global__ void __launch_bounds__(L33_ONE_WARPS * 32) l33_score_one(float *scores, const float *query,
        const float *weights, const __nv_bfloat16 *keys, uint32_t n) {
    constexpr uint32_t D = DS4_L33_KEY, STEPS = D / 16, TILES = DS4_L33_HEADS / 16;
    glmvq_pdl_open();
    glmvq_pdl_wait();
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3u;
    uint32_t a[TILES][STEPS][4];
    float w[TILES][2];
    #pragma unroll
    for (uint32_t h = 0; h < TILES; h++) {
        #pragma unroll
        for (uint32_t s = 0; s < STEPS; s++) {
            const float *lo = query + (h * 16 + g) * D + s * 16 + 2 * t, *hi = lo + 8 * D;
            a[h][s][0] = glmvq_idx_pack(lo[0], lo[1]);
            a[h][s][1] = glmvq_idx_pack(hi[0], hi[1]);
            a[h][s][2] = glmvq_idx_pack(lo[8], lo[9]);
            a[h][s][3] = glmvq_idx_pack(hi[8], hi[9]);
        }
        w[h][0] = weights[h * 16 + g];
        w[h][1] = weights[h * 16 + 8 + g];
    }

    for (uint32_t base = (blockIdx.x * L33_ONE_WARPS + warp) * L33_ONE_KEYS; base < n;
            base += gridDim.x * L33_ONE_WARPS * L33_ONE_KEYS) {
        const auto *key = (const uint32_t *)(keys + (uint64_t)min(base + g, n - 1) * D) + t;
        float c[TILES][4] = {}, sum[2] = {};
        #pragma unroll
        for (uint32_t s = 0; s < STEPS; s++) {
            const uint32_t b0 = key[s * 8], b1 = key[s * 8 + 4];
            #pragma unroll
            for (uint32_t h = 0; h < TILES; h++) { glmvq_idx_mma(c[h], a[h][s], b0, b1); }
        }
        #pragma unroll
        for (uint32_t e = 0; e < 2; e++) {
            #pragma unroll
            for (uint32_t h = 0; h < TILES; h++) {
                sum[e] += fmaxf(c[h][e], 0.0f) * w[h][0] + fmaxf(c[h][2 + e], 0.0f) * w[h][1];
            }
            #pragma unroll
            for (uint32_t s = 4; s < 32; s <<= 1) { sum[e] += __shfl_xor_sync(0xffffffffu, sum[e], s); }
        }
        const uint32_t at = base + 2 * t;
        if (!g && at < n) { scores[at] = sum[0]; }
        if (!g && at + 1 < n) { scores[at + 1] = sum[1]; }
    }
}

#ifdef DS4_CUDA_HAVE_MXF4
/* The 512 best blocks of many rows past flash_index::CAP blocks, without score
 * rows, by V4 Flash's floor (cuda/flash_index.cuh):
 *
 *   walk<SAMPLE>  one block in 32          -> the 56th best is a row's floor
 *   walk<PICK>    every block, in registers -> about 1,800 pairs at or above it
 *   l33_pick      the best 512 of those, in block order
 *
 * The walk is glmvq_index_walk's: two rows a warp as B fragments, keys staged
 * 128 at a time and shared by the block's sixteen rows. A pair's score does
 * not depend on its place in a tile, so PICK finds the floor's score again. */
template <flash_index::mode M>
__global__ void __launch_bounds__(GLMVQ_IDW_THREADS, 1) l33_walk(float *samples, const flash_index::floor_at *floors,
        flash_index::pairs out, const float *query, const float *weights, const __nv_bfloat16 *keys, uint32_t rows,
        uint32_t pos, uint32_t blocks, uint32_t columns, uint32_t span) {
    extern __shared__ __align__(16) uint8_t walk_shared[];
    constexpr uint32_t D = DS4_L33_KEY, H = DS4_L33_HEADS, TILES = H / 8, STEPS = D / 16, SUB = GLMVQ_IDW_SUB;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, g = lane >> 2, t = lane & 3u;
    uint32_t qb[SUB][TILES][STEPS][2], row[SUB], seen[SUB];
    float w[SUB][TILES][2];
    flash_index::floor_at floor[SUB];
    #pragma unroll
    for (uint32_t r = 0; r < SUB; r++) {
        row[r] = (blockIdx.x * GLMVQ_IDW_WARPS + warp) * SUB + r;
        const bool live = row[r] < rows;
        seen[r] = live ? (pos + row[r] + 1) / DS4_L33_POOL : 0;
        const uint32_t from = live ? row[r] : 0;
        if (M == flash_index::PICK) { floor[r] = floors[from]; }
        #pragma unroll
        for (uint32_t j = 0; j < TILES; j++) {
            const float *q = query + ((uint64_t)from * H + 8 * j + g) * D + 2 * t;
            #pragma unroll
            for (uint32_t s = 0; s < STEPS; s++) {
                qb[r][j][s][0] = glmvq_idx_pack(q[16 * s], q[16 * s + 1]);
                qb[r][j][s][1] = glmvq_idx_pack(q[16 * s + 8], q[16 * s + 9]);
            }
            w[r][j][0] = weights[(uint64_t)from * H + 8 * j + 2 * t];
            w[r][j][1] = weights[(uint64_t)from * H + 8 * j + 2 * t + 1];
        }
    }

    // A warp copies two key rows, 512 bytes, per instruction.
    const auto stage = [&](uint32_t tile) {
        auto *dst = (__nv_bfloat16 *)walk_shared + (tile & 1u) * GLMVQ_IDW_POOLS * GLMVQ_IDX_PITCH;
        #pragma unroll
        for (uint32_t i = 0; i < GLMVQ_IDW_POOLS / 2 / GLMVQ_IDW_WARPS; i++) {
            const uint32_t n = (i * GLMVQ_IDW_WARPS + warp) * 2 + (lane >> 4);
            const uint32_t key = min(flash_index::key_of<M>(tile * GLMVQ_IDW_POOLS + n), blocks - 1);
            const uint32_t to = (uint32_t)__cvta_generic_to_shared(dst + n * GLMVQ_IDX_PITCH + (lane & 15u) * 8);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                "r"(to), "l"(keys + (uint64_t)key * D + (lane & 15u) * 8) : "memory");
        }
    };
    const uint32_t first = blockIdx.y * span, tiles = min((columns + GLMVQ_IDW_POOLS - 1) / GLMVQ_IDW_POOLS, first + span);
    const uint32_t a_at = (lane & 15u) * GLMVQ_IDX_PITCH + (lane >> 4) * 8;
    if (first < tiles) { stage(first); }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (uint32_t tile = first; tile < tiles; tile++) {
        if (tile + 1 < tiles) { stage(tile + 1); }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        const auto *ks = (const __nv_bfloat16 *)walk_shared + (tile & 1u) * GLMVQ_IDW_POOLS * GLMVQ_IDX_PITCH;
        #pragma unroll 1
        for (uint32_t m = 0; m < GLMVQ_IDW_POOLS / 16; m++) {
            const uint32_t from = (uint32_t)__cvta_generic_to_shared(ks + m * 16 * GLMVQ_IDX_PITCH + a_at);
            float c[SUB][TILES][4] = {};
            #pragma unroll
            for (uint32_t s = 0; s < STEPS; s++) {
                uint32_t a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(from + 32 * s));
                #pragma unroll
                for (uint32_t r = 0; r < SUB; r++) {
                    #pragma unroll
                    for (uint32_t j = 0; j < TILES; j++) { glmvq_idx_mma(c[r][j], a, qb[r][j][s][0], qb[r][j][s][1]); }
                }
            }
            // c[r][j][2e + h]: key 16m + g + 8e, head 8j + 2t + h.
            #pragma unroll
            for (uint32_t r = 0; r < SUB; r++) {
                float sum[2];
                #pragma unroll
                for (uint32_t e = 0; e < 2; e++) {
                    float part[2] = {};
                    #pragma unroll
                    for (uint32_t j = 0; j < TILES; j++) {
                        part[0] += fmaxf(c[r][j][2 * e], 0.0f) * w[r][j][0];
                        part[1] += fmaxf(c[r][j][2 * e + 1], 0.0f) * w[r][j][1];
                    }
                    sum[e] = part[0] + part[1];
                    sum[e] += __shfl_xor_sync(0xffffffffu, sum[e], 1);
                    sum[e] += __shfl_xor_sync(0xffffffffu, sum[e], 2);
                }
                // Lanes 4g and 4g + 1 answer for keys g and g + 8.
                const uint32_t column = tile * GLMVQ_IDW_POOLS + m * 16 + g + 8 * t, key = flash_index::key_of<M>(column);
                const float v = t ? sum[1] : sum[0];
                const bool mine = t < 2 && column < columns;
                if (M == flash_index::SAMPLE) {
                    if (mine && row[r] < rows) { samples[(uint64_t)row[r] * columns + column] = key < seen[r] ? v : -INFINITY; }
                    continue;
                }
                const bool in = mine && key < seen[r] && (v > floor[r].score || (v == floor[r].score && key <= floor[r].key));
                const uint32_t kept = __ballot_sync(0xffffffffu, in);
                if (!kept) { continue; }
                uint32_t slot = lane ? 0 : atomicAdd(out.count + row[r], __popc(kept));
                slot = __shfl_sync(0xffffffffu, slot, 0) + __popc(kept & ((1u << lane) - 1u));
                if (in && slot < out.cap) { out.word[(uint64_t)row[r] * out.cap + slot] = flash_index::rank_word(v, key); }
            }
        }
        __syncthreads();
    }
}

// A row whose floor kept too few pairs, or more than there is room for, is
// ranked over every key's score: one row in 1e11, seconds of one block.
struct l33_direct {
    const float *query, *weights;
    const __nv_bfloat16 *keys;
    uint32_t seen;
    __device__ __noinline__ uint64_t operator[](uint32_t key) const {
        if (key >= seen) { return flash_index::rank_word(-INFINITY, key); }
        float sum = 0;
        for (uint32_t h = 0; h < DS4_L33_HEADS; h++) {
            float dot = 0;
            for (uint32_t d = 0; d < DS4_L33_KEY; d++) {
                dot += glmvq_round(query[h * DS4_L33_KEY + d]) * __bfloat162float(keys[(uint64_t)key * DS4_L33_KEY + d]);
            }
            sum += fmaxf(dot, 0.0f) * weights[h];
        }
        return flash_index::rank_word(sum, key);
    }
};

__global__ void __launch_bounds__(flash_index::RANKERS * 32) l33_pick(int32_t *picks, flash_index::pairs in,
        const float *query, const float *weights, const __nv_bfloat16 *keys, uint32_t rows, uint32_t pos, uint32_t blocks) {
    using namespace flash_index;
    __shared__ uint32_t bins[RANKERS][BINS], work[RANKERS][2][TOP];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, row = blockIdx.x * RANKERS + warp;
    if (row >= rows) { return; }
    int32_t *out = picks + (uint64_t)row * TOP;
    const uint32_t n = in.count[row];
    if (n >= TOP && n <= in.cap) {
        best_of(out, pair_words{in.word + (uint64_t)row * in.cap}, n, bins[warp], work[warp], lane);
        return;
    }
    const l33_direct every{query + (uint64_t)row * DS4_L33_HEADS * DS4_L33_KEY, weights + (uint64_t)row * DS4_L33_HEADS, keys,
        (pos + row + 1) / DS4_L33_POOL};
    best_of(out, every, blocks, bins[warp], work[warp], lane);
}

// Scratch a row takes over `blocks` keys: pairs, samples, floor and count.
static uint64_t l33_floor_bytes(uint32_t blocks) {
    using namespace flash_index;
    return CAP * sizeof(uint64_t) + (uint64_t)(blocks / STEP) * sizeof(float) + sizeof(floor_at) + sizeof(uint32_t);
}

static cudaError_t l33_floor_picks(int32_t *picks, void *room, const float *query, const float *weights,
        const __nv_bfloat16 *keys, uint32_t rows, uint32_t pos, uint32_t blocks, uint32_t sms, cudaStream_t stream) {
    using namespace flash_index;
    const uint32_t columns = blocks / STEP, groups = (rows + GLMVQ_IDW_ROWS - 1) / GLMVQ_IDW_ROWS;
    auto *word = (uint64_t *)room;
    auto *floors = (floor_at *)(word + (uint64_t)rows * CAP);
    auto *count = (uint32_t *)(floors + rows);
    auto *samples = (float *)(count + rows);
    const pairs kept{word, count, CAP};
    // Rows fewer than sixteen a SM split the keys between blocks.
    const auto walk = [&](auto kernel, uint32_t n) {
        const uint32_t tiles = (n + GLMVQ_IDW_POOLS - 1) / GLMVQ_IDW_POOLS;
        const uint32_t split = groups >= sms ? 1u : min(tiles, (sms + groups - 1) / groups), span = (tiles + split - 1) / split;
        kernel<<<dim3(groups, (tiles + span - 1) / span), GLMVQ_IDW_THREADS, GLMVQ_IDW_SMEM, stream>>>(samples, floors, kept,
            query, weights, keys, rows, pos, blocks, n, span);
    };
    walk(l33_walk<SAMPLE>, columns);
    sample_floor<<<(rows + RANKERS - 1) / RANKERS, RANKERS * 32, 0, stream>>>(floors, samples, columns, rows);
    const cudaError_t err = cudaMemsetAsync(count, 0, rows * sizeof(uint32_t), stream);
    if (err != cudaSuccess) { return err; }
    walk(l33_walk<PICK>, blocks);
    l33_pick<<<(rows + RANKERS - 1) / RANKERS, RANKERS * 32, 0, stream>>>(picks, kept, query, weights, keys, rows, pos, blocks);
    return cudaGetLastError();
}
#endif

#endif
