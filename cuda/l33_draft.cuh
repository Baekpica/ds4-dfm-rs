#ifndef DS4_L33_DRAFT_CUH
#define DS4_L33_DRAFT_CUH

#include "../ds4_ling33.h"
#include "glm_vq_decode.cuh"
#include "glm_vq_kda.cuh"
#include "glm_vq_linear.cuh"
#include "l31_flash.cuh"

/* Ling-3.3 DSpark: the drafter's own kernels and those of a verify pass wider
 * than MTP's four rows. */

/* ------------------------------------------------------------ experts
 * GLM VQ's union pass (glm_vq_decode.cuh) streams an expert once for every
 * row that routes to it, up to four rows an item. A wider call gives such an
 * expert one item per four rows:
 *
 *   rows 0-5 on expert 9   ->  item {9, rows 0-3}, item {9, rows 4-5}
 *
 * A pair is row * 8 + route slot, as the shared kernels read it. */
enum { L33_PAIR = GLMVQ_DEC_USED, L33_UNION_ROWS = DS4_L33_VERIFY, L33_UNION_PAIRS = L33_UNION_ROWS * L33_PAIR };

template <uint32_t USED, uint32_t EXPERTS>
__global__ void l33_union_route(glmvq_verify_item *items, glmvq_verify_plan *plan, uint32_t *order,
        const int32_t *selected, uint32_t rows, const uint32_t *table, const glmvq_source *sources) {
    __shared__ uint32_t expert[L33_UNION_ROWS * USED], turn[L33_UNION_ROWS * USED], width[L33_UNION_ROWS * USED];
    glmvq_pdl_open();
    glmvq_pdl_wait();
    const uint32_t t = threadIdx.x, pairs = rows * USED, row = t / USED, slot = t % USED;
    const bool live = t < pairs;
    if (live) { expert[t] = min((uint32_t)selected[t], EXPERTS - 1u); }
    __syncthreads();
    uint32_t e = 0, before = 0, same = 0;
    if (live) {
        e = expert[t];
        for (uint32_t j = 0; j < pairs; j++) {
            same += expert[j] == e;
            before += j < t && expert[j] == e;
        }
        turn[t] = before;
    }
    __syncthreads();
    if (live) {
        // Items ascend by expert; `before` counts this expert's earlier rows.
        uint32_t at = before / GLMVQ_VER_ROWS, below = 0;
        for (uint32_t j = 0; j < pairs; j++) { at += turn[j] % GLMVQ_VER_ROWS == 0 && expert[j] < e; }
        const uint32_t place = before % GLMVQ_VER_ROWS;
        if (!place) {
            items[at].gate = sources[table[e]].vq;
            items[at].up = sources[table[EXPERTS + e]].vq;
            items[at].down = sources[table[2 * EXPERTS + e]].vq;
            items[at].count = width[at] = min(same - before, (uint32_t)GLMVQ_VER_ROWS);
        }
        items[at].pair[place] = row * L33_PAIR + slot;
        for (uint32_t k = 0; k < USED; k++) { below += expert[row * USED + k] < e; }
        order[row * USED + below] = slot;
    }
    __syncthreads();
    if (t) { return; }
    uint32_t n = 0, groups = 0, used = GLMVQ_VER_GROUP;
    for (uint32_t j = 0; j < pairs; j++) { n += turn[j] % GLMVQ_VER_ROWS == 0; }
    for (uint32_t i = 0; i < n; i++) {
        if (used + width[i] > GLMVQ_VER_GROUP) { plan->group[groups++] = i; used = 0; }
        items[i].slot = used;
        used += width[i];
    }
    plan->group[groups] = n;
    plan->items = n;
    plan->groups = groups;
}
// Two items of five or more pairs never share a group, so groups stay few.
static_assert(L33_UNION_PAIRS / (GLMVQ_VER_GROUP - GLMVQ_VER_ROWS + 1) < GLMVQ_VER_PAIRS, "groups fit the plan");

template <uint32_t USED>
__global__ void l33_union_reduce(float *out, const float *partial, const float *weights, const uint32_t *order,
        uint32_t rows, const float *shared) {
    glmvq_pdl_open();
    glmvq_pdl_wait();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * DS4_L31_HIDDEN) { return; }
    const uint32_t r = i / DS4_L31_HIDDEN, h = i % DS4_L31_HIDDEN;
    float sum = 0;
    #pragma unroll
    for (uint32_t e = 0; e < USED; e++) {
        const uint32_t slot = order[r * USED + e];
        sum = glmvq_reduce_add<GLMVQ_REDUCE_F32>(sum, partial[(uint64_t)(r * L33_PAIR + slot) * DS4_L31_HIDDEN + h],
            weights[r * USED + slot]);
    }
    out[i] = glmvq_reduce_end<GLMVQ_REDUCE_F32>(sum, shared, i);
}

struct l33_union_layout { uint64_t items, plan, order, mid, partial, bytes; };

static l33_union_layout l33_union_plan() {
    enum : uint64_t { ALIGN = 256 };
    l33_union_layout l = {};
    uint64_t at = 0;
    const auto take = [&](uint64_t bytes) { const uint64_t here = at; at += (bytes + ALIGN - 1) / ALIGN * ALIGN; return here; };
    l.items = take(sizeof(glmvq_verify_item) * L33_UNION_PAIRS);
    l.plan = take(sizeof(glmvq_verify_plan));
    l.order = take(sizeof(uint32_t) * L33_UNION_PAIRS);
    l.mid = take((uint64_t)L33_UNION_PAIRS * DS4_L31_FFN * sizeof(__nv_bfloat16));
    l.partial = take((uint64_t)L33_UNION_PAIRS * DS4_L31_HIDDEN * sizeof(float));
    l.bytes = at;
    return l;
}

/* Verify gate/up stages every row beside the book: six rows for a 12-bit
 * book, four beside a 13-bit one. */
template <uint32_t BITS> static constexpr uint32_t l33_union_rows() { return BITS == 13 ? 4u : (uint32_t)L33_UNION_ROWS; }
template <uint32_t BITS> static constexpr auto l33_union_gu =
    glmvq_verify_gu<BITS, 32, GLMVQ_GAIN_DOT, DS4_L31_FFN, GLMVQ_CLAMP_SILU, false, DS4_L31_HIDDEN, GLMVQ_VERIFY_STATIC>;
template <uint32_t BITS> static constexpr auto l33_union_down =
    glmvq_verify_down<BITS, 32, GLMVQ_GAIN_DOT, DS4_L31_FFN, false, DS4_L31_HIDDEN, GLMVQ_VERIFY_STATIC>;

template <uint32_t BITS>
static cudaError_t l33_union_prepare() {
    constexpr uint32_t book = glmvq_decode_books<BITS, false>();
    const cudaError_t err = cudaFuncSetAttribute(l33_union_gu<BITS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        book + l33_union_rows<BITS>() * DS4_L31_HIDDEN * sizeof(__nv_bfloat16));
    return err != cudaSuccess ? err : cudaFuncSetAttribute(l33_union_down<BITS>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, book + GLMVQ_VER_GROUP * DS4_L31_FFN * sizeof(__nv_bfloat16));
}

// `base` holds l33_union_plan().bytes; `blocks` covers the SMs.
template <uint32_t BITS, uint32_t USED, uint32_t EXPERTS>
static cudaError_t l33_union_launch(uint8_t *base, const glmvq_source *sources, uint32_t blocks, float *out,
        const float *input, const int32_t *selected, const float *weights, const uint32_t *table, const void *book,
        uint32_t rows, float clamp, const float *shared, glmvq_launch launch, cudaStream_t stream) {
    constexpr uint32_t books = glmvq_decode_books<BITS, false>(), limit = l33_union_rows<BITS>(), THREADS = 32 * 32;
    const l33_union_layout l = l33_union_plan();
    auto *items = (glmvq_verify_item *)(base + l.items);
    auto *plan = (glmvq_verify_plan *)(base + l.plan);
    auto *order = (uint32_t *)(base + l.order);
    auto *mid = (__nv_bfloat16 *)(base + l.mid);
    auto *partial = (float *)(base + l.partial);
    cudaError_t err = cudaSuccess;
    for (uint32_t done = 0; done < rows && err == cudaSuccess; done += limit) {
        const uint32_t n = min(limit, rows - done);
        const uint64_t skip = (uint64_t)done * DS4_L31_HIDDEN;
        glmvq_launch_kernel(launch, l33_union_route<USED, EXPERTS>, 1, L33_UNION_ROWS * USED, 0, stream, items, plan,
            order, selected + done * USED, n, table, sources);
        glmvq_launch_kernel(launch, l33_union_gu<BITS>, blocks, THREADS, books + n * DS4_L31_HIDDEN * sizeof(__nv_bfloat16),
            stream, items, plan, (const uint4 *)book, input + skip, n, mid, clamp, (const uint4 *)nullptr);
        glmvq_launch_kernel(launch, l33_union_down<BITS>, blocks, THREADS,
            books + GLMVQ_VER_GROUP * DS4_L31_FFN * sizeof(__nv_bfloat16), stream, items, plan, (const uint4 *)book,
            (const __nv_bfloat16 *)mid, partial, (const uint4 *)nullptr);
        err = glmvq_launch_kernel(launch, l33_union_reduce<USED>, n * DS4_L31_HIDDEN / GLMVQ_THREADS, GLMVQ_THREADS, 0,
            stream, out + skip, (const float *)partial, weights + done * USED, (const uint32_t *)order, n,
            shared ? shared + skip : nullptr);
    }
    return err == cudaSuccess ? cudaGetLastError() : err;
}

/* The drafter routes among 128 experts in eight groups of 16: the four groups
 * whose two best biased scores sum highest, their four best experts, and the
 * unbiased probabilities normalized over those. Ties go to the lower id. */
__global__ void l33_draft_router(int32_t *ids, float *weights, const float *logits, const float *bias, float scale) {
    glmvq_pdl_open();
    glmvq_pdl_wait();
    constexpr uint32_t E = DS4_L33_DRAFT_EXPERTS, G = 8, PER = E / G, KEEP = 4, USED = DS4_L33_DRAFT_USED;
    __shared__ float prob[E], score[E], group[G];
    const uint32_t e = threadIdx.x;
    const uint64_t row = blockIdx.x;
    prob[e] = 1.0f / (1.0f + expf(-logits[row * E + e]));
    score[e] = prob[e] + bias[e];
    if (__syncthreads_or(!isfinite(score[e]))) {
        if (e < USED) {
            ids[row * USED + e] = e;
            weights[row * USED + e] = NAN;
        }
        return;
    }
    if (e < G) {
        float best = -INFINITY, second = -INFINITY;
        for (uint32_t i = 0; i < PER; i++) {
            const float v = score[e * PER + i];
            second = fmaxf(second, fminf(best, v));
            best = fmaxf(best, v);
        }
        group[e] = best + second;
    }
    __syncthreads();
    uint32_t rank = 0;
    for (uint32_t g = 0; g < G; g++) { rank += group[g] > group[e / PER] || (group[g] == group[e / PER] && g < e / PER); }
    const float v = rank < KEEP ? score[e] : -INFINITY;
    __syncthreads();
    score[e] = v;
    __syncthreads();
    uint32_t place = 0;
    for (uint32_t i = 0; i < E; i++) { place += score[i] > v || (score[i] == v && i < e); }
    __shared__ uint32_t chosen[USED];
    if (place < USED) { chosen[place] = e; }
    __syncthreads();
    if (e >= USED) { return; }
    float sum = 0.0f;
    for (uint32_t i = 0; i < USED; i++) { sum += prob[chosen[i]]; }
    ids[row * USED + e] = chosen[e];
    weights[row * USED + e] = prob[chosen[e]] / sum * scale;
}

/* ------------------------------------------------------------ context
 * Every block row attends the context rows before the anchor and the whole
 * block, in slots of one ring. */
struct l33_window {
    static constexpr uint32_t heads = GLMVQ_FA_HEADS, query_dim = L31_FA_KEY;
    static constexpr bool contiguous = false, has_sinks = false;
    uint32_t pos0, first, rows, ring;
    __device__ uint32_t count(uint32_t) const { return rows; }
    __device__ uint32_t at(uint32_t, uint32_t, uint32_t slot) const { return (first + slot) % ring; }
};

__global__ void __launch_bounds__(GLMVQ_FA_THREADS, 1) l33_window_attn(float *out, float *partial, float *stats,
        const float *q, const float *q_abs, const __nv_bfloat16 *latent, const __nv_bfloat16 *k_pe, l33_window keys,
        uint32_t tiles_per_split, float scale) {
    l31_fa_tile<false>(out, partial, stats, q, q_abs, latent, nullptr, k_pe, keys, tiles_per_split, scale);
}

// The residual after one tapped layer: `rows` rows of cur (its compact BF16
// rows sit in the first half of each F32 row) into [row][tap][4096].
template <typename T>
__global__ void l33_tap(__nv_bfloat16 *taps, const float *cur, uint32_t tap) {
    glmvq_pdl_open();
    glmvq_pdl_wait();
    constexpr uint64_t H = DS4_L31_HIDDEN;
    const uint64_t row = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    const T v = ((const T *)(cur + row * H))[d];
    taps[(row * DS4_L33_TAPS + tap) * H + d] = __float2bfloat16_rn((float)v);
}

/* ------------------------------------------------------------ recurrence
 * glmvq_kda over a verify pass's rows, from one state into another. A pass
 * that keeps every row swaps the two; a shorter one runs this again over the
 * kept rows, whose raw projections it still holds. A state is a layer's span
 * of the pool: [head][key][dim], then the q, k and v convolution tails.
 *
 *   A --[rows 0..5]--> B     keep 6: B
 *   A --[rows 0..k]--> B     keep k + 1 */
__global__ void l33_kda(float *output, const float *from, float *to, const float *q_raw, const float *k_raw,
        const float *v_raw, const float *forget, const float *beta_logits, const float *q_weight, const float *k_weight,
        const float *v_weight, const float *a_log, const float *dt_bias, uint32_t rows, uint32_t heads, float lower_bound) {
    glmvq_pdl_open();
    glmvq_pdl_wait();
    constexpr uint32_t D = GLMVQ_KDA_DIM;
    const uint32_t head = blockIdx.x, d = threadIdx.x;
    const uint64_t channel = (uint64_t)head * D + d, width = (uint64_t)heads * D, matrix = (uint64_t)head * D * D + d;
    const uint64_t tails = width * D, tail = channel * GLMVQ_CONV, step = width * GLMVQ_CONV;
    __shared__ float q[D], k[D], decay[D], part[2][D / 32];
    const float scale = __fdiv_rn(1.0f, __fsqrt_rn((float)D)), a = expf(a_log[head]);
    const float4 qw = *(const float4 *)(q_weight + tail), kw = *(const float4 *)(k_weight + tail),
        vw = *(const float4 *)(v_weight + tail);
    float4 qt = *(const float4 *)(from + tails + tail), kt = *(const float4 *)(from + tails + step + tail),
        vt = *(const float4 *)(from + tails + 2 * step + tail);
    float st[D];
    #pragma unroll
    for (uint32_t key = 0; key < D; key++) { st[key] = from[matrix + key * D]; }

    const auto conv = [](float4 &window, float raw, const float4 &w) {
        window = make_float4(window.y, window.z, window.w, raw);
        float v = glmvq_mul(window.x, w.x);
        v = glmvq_add(v, glmvq_mul(window.y, w.y));
        v = glmvq_add(v, glmvq_mul(window.z, w.z));
        v = glmvq_round(glmvq_add(v, glmvq_mul(window.w, w.w)));
        return glmvq_round(__fdiv_rn(v, glmvq_add(1.0f, expf(-v))));
    };
    for (uint32_t t = 0; t < rows; t++) {
        const uint64_t input = t * width + channel;
        const float qs = conv(qt, q_raw[input], qw), ks = conv(kt, k_raw[input], kw), vs = conv(vt, v_raw[input], vw);
        decay[d] = expf(glmvq_mul(lower_bound, glmvq_sigmoid(glmvq_mul(a, glmvq_add(forget[input], dt_bias[channel])))));
        float square[2] = {glmvq_mul(qs, qs), glmvq_mul(ks, ks)};
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            #pragma unroll
            for (uint32_t s = 16; s; s >>= 1) { square[i] += __shfl_xor_sync(0xffffffffu, square[i], s); }
            if (!(d & 31u)) { part[i][d / 32] = square[i]; }
        }
        __syncthreads();
        const float qnorm = __fsqrt_rn(part[0][0] + part[0][1] + part[0][2] + part[0][3] + 1.0e-6f);
        const float knorm = __fsqrt_rn(part[1][0] + part[1][1] + part[1][2] + part[1][3] + 1.0e-6f);
        q[d] = glmvq_mul(__fdiv_rn(qs, qnorm), scale);
        k[d] = __fdiv_rn(ks, knorm);
        __syncthreads();

        float memory = 0.0f;
        #pragma unroll
        for (uint32_t key = 0; key < D; key++) {
            st[key] = glmvq_mul(st[key], glmvq_kda_read<GLMVQ_KDA_RELOAD>(decay + key));
            memory = glmvq_add(memory, glmvq_mul(st[key], glmvq_kda_read<GLMVQ_KDA_RELOAD>(k + key)));
        }
        const float beta = glmvq_round(glmvq_sigmoid(beta_logits[(uint64_t)t * heads + head]));
        const float delta = glmvq_mul(glmvq_add(vs, -memory), beta);
        float result = 0.0f;
        #pragma unroll
        for (uint32_t key = 0; key < D; key++) {
            st[key] = glmvq_add(st[key], glmvq_mul(glmvq_kda_read<GLMVQ_KDA_RELOAD>(k + key), delta));
            result = glmvq_add(result, glmvq_mul(st[key], glmvq_kda_read<GLMVQ_KDA_RELOAD>(q + key)));
        }
        output[input] = glmvq_round(result);
        __syncthreads();
    }

    *(float4 *)(to + tails + tail) = qt;
    *(float4 *)(to + tails + step + tail) = kt;
    *(float4 *)(to + tails + 2 * step + tail) = vt;
    #pragma unroll
    for (uint32_t key = 0; key < D; key++) { to[matrix + key * D] = st[key]; }
}

// markov_w1 [vocab][256] row of the token before a draft row.
__global__ void l33_markov_row(float *row, const __nv_bfloat16 *w1, const int32_t *previous) {
    glmvq_pdl_open();
    glmvq_pdl_wait();
    row[threadIdx.x] = __bfloat162float(w1[(uint64_t)*previous * DS4_L33_MARKOV + threadIdx.x]);
}

/* sigmoid(W [h ; w1[previous]] + b) of one block row, h before the final norm:
 * the chance that the row's proposal is the target's token. */
__global__ void l33_confidence(float *out, const float *hidden, const __nv_bfloat16 *w1, const int32_t *previous,
        const __nv_bfloat16 *weight, const __nv_bfloat16 *bias) {
    constexpr uint32_t H = DS4_L31_HIDDEN, T = DS4_L33_MARKOV;
    __shared__ float part[T / 32];
    const uint32_t row = blockIdx.x, t = threadIdx.x;
    float sum = __bfloat162float(w1[(uint64_t)previous[row] * T + t]) * __bfloat162float(weight[H + t]);
    for (uint32_t i = t; i < H; i += T) { sum = fmaf(hidden[(uint64_t)row * H + i], __bfloat162float(weight[i]), sum); }
    for (uint32_t s = 16; s; s >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, s); }
    if (!(t & 31u)) { part[t / 32] = sum; }
    __syncthreads();
    if (t) { return; }
    for (uint32_t i = 1; i < T / 32; i++) { sum += part[i]; }
    out[row] = 1.0f / (1.0f + expf(-sum - __bfloat162float(*bias)));
}

#endif
