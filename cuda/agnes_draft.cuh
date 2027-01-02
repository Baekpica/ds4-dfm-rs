#ifndef DS4_AGNES_DRAFT_CUH
#define DS4_AGNES_DRAFT_CUH

#include "agnes_hc.cuh"

/* Agnes-3.1-Pro's DFlash 2 drafter: five layers over one block of rows,
 * [anchor, mask x 7], that see each other and what the target made of the
 * last 2,047 tokens, the mean of its four streams behind five blocks.
 *
 *   target    tap x 5 -> fc -> norm -> K and V of every layer -> ring
 *   proposal  embed -> 5 x [ norm -> conv -> q, k, v -> attend -> o -> conv -> + ;
 *                            norm -> conv -> gate * up -> down -> conv -> + ] -> norm -> head
 *
 * The products are `narrow` and `project` of agnes_dense.cuh; these kernels
 * lie between them. */
namespace agf {

using agh::bf16;
using agh::cell;
using agh::HC;

enum : uint32_t {
    DIM = agh::DIM, TAPS = 5, LAYERS = 5, BLOCK = 8, FF = 7680,
    HEADS = 32, KEY_HEADS = 8, HEAD = 128, OUT = HEADS * HEAD, KEYS = KEY_HEADS * HEAD,
    WINDOW = 2048, CAP = 4096,                    // tokens a row sees with itself, and that the ring holds
    GROUPS = DIM / 16, MIX = 4 * GROUPS,          // channels that share a coefficient; coefficients of a row
    ROW_WARPS = DIM / 128,                        // four channels of a row a lane
};
static constexpr float EPS = 1e-6f;

/* The mean of the streams behind a target block whose output y is still to be
 * added: columns k * DIM on of the context projection's input. */
__global__ void tap(agn::stage *to, cell *state, const bf16 *y, const float *inject, uint32_t k, uint32_t first) {
    const uint32_t t = blockIdx.y, channel = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const float4 out = agn::four(y + (uint64_t)(first + t) * DIM + channel);
    float v[4] = {}, by = 0.0f;
    #pragma unroll
    for (uint32_t h = 0; h < HC; h++) {
        const float4 was = agh::open4(*(const agh::four *)agh::cell_at(state, first + t, h, channel));
        v[0] += was.x / HC, v[1] += was.y / HC, v[2] += was.z / HC, v[3] += was.w / HC;
        by += inject[(uint64_t)(first + t) * HC + h] / HC;
    }
    v[0] += out.x * by, v[1] += out.y * by, v[2] += out.z * by, v[3] += out.w * by;
    agn::encode_group(agn::slot(to, TAPS * DIM, t, (k * DIM + channel) / agn::GROUP), v, threadIdx.x % 32);
}

// RMS norm with its weight of DIM values over a block, four a thread, and their codes.
__device__ __forceinline__ void settle_row(float (&v)[4], const float *weight, agn::stage *codes, uint32_t row, float (&squares)[ROW_WARPS]) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    float sum = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { sum += __shfl_xor_sync(~0u, sum, i); }
    if (!lane) { squares[warp] = sum; }
    __syncthreads();
    sum = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < ROW_WARPS; k++) { sum += squares[k]; }
    const float4 w = agn::four(weight + threadIdx.x * 4);
    const float by = rsqrtf(sum / DIM + EPS);
    v[0] *= by * w.x, v[1] *= by * w.y, v[2] *= by * w.z, v[3] *= by * w.w;
    agn::encode_group(agn::slot(codes, DIM, row, warp), v, lane);
}

// What the tapped rows give every layer's keys and values, as their projection's input.
__global__ void context(agn::stage *codes, const float *rows, const float *weight) {
    __shared__ float squares[ROW_WARPS];
    const float4 x = agn::four(rows + (uint64_t)blockIdx.x * DIM + threadIdx.x * 4);
    float v[4] = {x.x, x.y, x.z, x.w};
    settle_row(v, weight, codes, blockIdx.x, squares);
}

// A head's vector over a warp: RMS norm, its weight, rotation by its token (pairs lie 64 apart).
__device__ __forceinline__ void turn_head(float (&v)[4], const float *weight, uint32_t token, uint32_t lane) {
    constexpr float STEP = -0.20762050593046014f;  // log2(10000) / 64
    float sum = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { sum += __shfl_xor_sync(~0u, sum, i); }
    const float by = rsqrtf(sum / HEAD + EPS);
    #pragma unroll
    for (uint32_t i = 0; i < 4; i++) { v[i] *= by * weight[lane * 4 + i]; }
    #pragma unroll
    for (uint32_t i = 0; i < 4; i++) {
        float s, c;
        qwen4exp_reduced_sincos((float)token * exp2f(STEP * (lane % 16 * 4 + i)), &s, &c);
        const float other = __shfl_xor_sync(~0u, v[i], 16);
        v[i] = lane < 16 ? v[i] * c - other * s : v[i] * c + other * s;
    }
}

// K (0) or V (1) of a token's head: HEAD halves.
__device__ __forceinline__ __half *ring_at(__half *ring, uint32_t layer, uint32_t kind, uint32_t head, uint32_t token) {
    return ring + ((uint64_t)((layer * 2 + kind) * KEY_HEADS + head) * CAP + token % CAP) * HEAD;
}

// Keys and values of tokens pos .., projected for layers l0 .. side by side.
struct key_norms { const float *of[LAYERS]; };
__global__ void remember(__half *ring, const bf16 *rows, key_norms norms, uint32_t l0, uint32_t layers, uint32_t pos) {
    const uint32_t l = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31u, head = (threadIdx.x >> 5) % KEY_HEADS, kind = (threadIdx.x >> 5) / KEY_HEADS;
    const float4 x = agn::four(rows + (((uint64_t)t * layers + l) * 2 + kind) * KEYS + head * HEAD + lane * 4);
    float v[4] = {x.x, x.y, x.z, x.w};
    if (!kind) { turn_head(v, norms.of[l0 + l], pos + t, lane); }
    *(uint2 *)(ring_at(ring, l0 + l, kind, head, pos + t) + lane * 4) = make_uint2(agh::close2(v[0], v[1]), agh::close2(v[2], v[3]));
}

/* A causal two-tap convolution ahead of a sublayer (side 0) and behind it
 * (side 1): each channel's own taps plus what the sublayer's input adds to
 * its group's. */
struct mixing {
    const float *dyn;                             // [row][side][tap][GROUPS]
    const float *base;                            // [side][tap][DIM]
    __device__ __forceinline__ void of(float (&y)[4], const float *x, uint32_t side, uint32_t row, uint32_t channel) const {
        y[0] = y[1] = y[2] = y[3] = 0.0f;
        #pragma unroll
        for (uint32_t tap = 0; tap < 2; tap++) {
            if (tap > row) { break; }
            const float4 v = agn::four(x + (row - tap) * DIM + channel), b = agn::four(base + (side * 2 + tap) * DIM + channel);
            const float d = dyn[row * MIX + (side * 2 + tap) * GROUPS + channel / 16];
            y[0] += (b.x + d) * v.x, y[1] += (b.y + d) * v.y, y[2] += (b.z + d) * v.z, y[3] += (b.w + d) * v.w;
        }
    }
};

/* Between two sublayers, a row of the block each: h += conv(o), or the
 * embeddings of anchor and mask at the start; x = norm(h), also in codes. */
__global__ void __launch_bounds__(ROW_WARPS * 32) between(agn::stage *codes, float *x, float *h, const bf16 *embedding, const float *o,
                                                         mixing m, const float *weight) {
    __shared__ float squares[ROW_WARPS];
    const uint32_t row = blockIdx.x, channel = threadIdx.x * 4;
    float v[4];
    if (embedding) {
        const float4 e = agn::four(embedding + (row ? DIM : 0) + channel);
        v[0] = e.x, v[1] = e.y, v[2] = e.z, v[3] = e.w;
    } else {
        const float4 was = agn::four(h + row * DIM + channel);
        m.of(v, o, 1, row, channel);
        v[0] += was.x, v[1] += was.y, v[2] += was.z, v[3] += was.w;
    }
    agn::store(h + row * DIM + channel, v);
    settle_row(v, weight, codes, row, squares);
    agn::store(x + row * DIM + channel, v);
}

// The convolution ahead of a sublayer, in codes.
__global__ void __launch_bounds__(ROW_WARPS * 32) convolve(agn::stage *codes, const float *x, mixing m) {
    const uint32_t row = blockIdx.x, channel = threadIdx.x * 4;
    float v[4];
    m.of(v, x, 0, row, channel);
    agn::encode_group(agn::slot(codes, DIM, row, channel / agn::GROUP), v, threadIdx.x % 32);
}

// Lane i gets the sum of part[i] over the warp.
__device__ __forceinline__ float share_sums(float (&part)[32], uint32_t lane) {
    #pragma unroll
    for (uint32_t half = 16; half; half >>= 1) {
        const bool upper = lane & half;
        #pragma unroll
        for (uint32_t i = 0; i < half; i++) {
            const float mine = upper ? part[i + half] : part[i], theirs = upper ? part[i] : part[i + half];
            part[i] = mine + __shfl_xor_sync(~0u, theirs, half);
        }
    }
    return part[0];
}

/* The four queries of a row to one key head a block: its warps take every
 * ATTEND_WARPS-th eight keys each, a softmax per warp whose peak moves, and
 * merge a query each. */
enum : uint32_t { ATTEND_WARPS = 8, QUERIES = HEADS / KEY_HEADS, AT_ONCE = 8 };
__global__ void __launch_bounds__(ATTEND_WARPS * 32) attend(agn::stage *codes, const bf16 *q, __half *ring, const float *q_norm, uint32_t layer,
                                                           uint32_t from, uint32_t pos) {
    __shared__ float turned[QUERIES][HEAD], most[ATTEND_WARPS][QUERIES], mass[ATTEND_WARPS][QUERIES], sum[ATTEND_WARPS][QUERIES][HEAD];
    __shared__ float weight[ATTEND_WARPS][32], fade[ATTEND_WARPS][QUERIES];
    const uint32_t head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    if (warp < QUERIES) {
        const float4 x = agn::four(q + (row * HEADS + head * QUERIES + warp) * HEAD + lane * 4);
        float v[4] = {x.x, x.y, x.z, x.w};
        turn_head(v, q_norm, pos + row, lane);
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) { turned[warp][lane * 4 + i] = v[i] * 0.08838834764831845f; }   // 128^-1/2
    }
    __syncthreads();

    float mine[QUERIES][4], acc[QUERIES][4] = {}, top = -INFINITY, total = 0.0f;
    #pragma unroll
    for (uint32_t g = 0; g < QUERIES; g++) {
        const float4 v = *(const float4 *)(turned[g] + lane * 4);
        mine[g][0] = v.x, mine[g][1] = v.y, mine[g][2] = v.z, mine[g][3] = v.w;
    }
    const uint32_t seen = pos + row >= WINDOW - 1 ? pos + row - (WINDOW - 1) : 0, lo = max(from, seen), end = pos + BLOCK, j = lane / QUERIES, g0 = lane % QUERIES;
    uint2 key[AT_ONCE], value[AT_ONCE];
    const auto load = [&](uint32_t p) {
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) {
            key[i] = *(const uint2 *)(ring_at(ring, layer, 0, head, p + i) + lane * 4);
            value[i] = *(const uint2 *)(ring_at(ring, layer, 1, head, p + i) + lane * 4);
        }
    };
    load(lo + warp * AT_ONCE);
    for (uint32_t p = lo + warp * AT_ONCE; p < end; p += ATTEND_WARPS * AT_ONCE) {
        float4 k[AT_ONCE], v[AT_ONCE];
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) { k[i] = agh::open4(key[i]), v[i] = agh::open4(value[i]); }
        if (p + ATTEND_WARPS * AT_ONCE < end) { load(p + ATTEND_WARPS * AT_ONCE); }
        float part[32];
        #pragma unroll
        for (uint32_t i = 0; i < AT_ONCE; i++) {
            #pragma unroll
            for (uint32_t g = 0; g < QUERIES; g++) { part[i * QUERIES + g] = mine[g][0] * k[i].x + mine[g][1] * k[i].y + mine[g][2] * k[i].z + mine[g][3] * k[i].w; }
        }
        float logit = share_sums(part, lane);
        if (p + j >= end) { logit = -INFINITY; }
        float peak = logit;
        #pragma unroll
        for (uint32_t i = 16; i >= QUERIES; i >>= 1) { peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, i)); }
        peak = fmaxf(peak, top);
        const float by = expf(top - peak);
        float e = expf(logit - peak);
        weight[warp][lane] = e;
        if (!j) { fade[warp][g0] = by; }
        #pragma unroll
        for (uint32_t i = 16; i >= QUERIES; i >>= 1) { e += __shfl_xor_sync(~0u, e, i); }
        total = total * by + e;
        top = peak;
        __syncwarp();
        #pragma unroll
        for (uint32_t g = 0; g < QUERIES; g++) {
            const float was = fade[warp][g];
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) { acc[g][i] *= was; }
            #pragma unroll
            for (uint32_t i = 0; i < AT_ONCE; i++) {
                const float w = weight[warp][i * QUERIES + g];
                acc[g][0] = fmaf(w, v[i].x, acc[g][0]), acc[g][1] = fmaf(w, v[i].y, acc[g][1]);
                acc[g][2] = fmaf(w, v[i].z, acc[g][2]), acc[g][3] = fmaf(w, v[i].w, acc[g][3]);
            }
        }
        __syncwarp();
    }
    if (!j) { most[warp][g0] = top, mass[warp][g0] = total; }
    #pragma unroll
    for (uint32_t g = 0; g < QUERIES; g++) { *(float4 *)(sum[warp][g] + lane * 4) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]); }
    __syncthreads();
    if (warp >= QUERIES) { return; }

    float peak = -INFINITY, all = 0.0f, out[4] = {};
    #pragma unroll
    for (uint32_t w = 0; w < ATTEND_WARPS; w++) { peak = fmaxf(peak, most[w][warp]); }
    #pragma unroll
    for (uint32_t w = 0; w < ATTEND_WARPS; w++) {
        const float by = expf(most[w][warp] - peak);
        const float4 v = *(const float4 *)(sum[w][warp] + lane * 4);
        all += mass[w][warp] * by;
        out[0] += v.x * by, out[1] += v.y * by, out[2] += v.z * by, out[3] += v.w * by;
    }
    #pragma unroll
    for (uint32_t i = 0; i < 4; i++) { out[i] /= all; }
    agn::encode_group(agn::slot(codes, OUT, row, head * QUERIES + warp), out, lane);
}

/* A row's TOP largest logits in order, a row a block. The TOP-th of its
 * threads' peaks is a floor that few values reach. */
enum : uint32_t { TOP = 16, SCANNERS = 1024, LISTED = 1024 };
__global__ void __launch_bounds__(SCANNERS) candidates(int32_t *ids, float *values, const float *logits, uint32_t vocab) {
    __shared__ float peaks[SCANNERS], floor_of, at[LISTED];
    __shared__ uint32_t id[LISTED], found;
    const float *row = logits + (uint64_t)blockIdx.x * vocab;
    const uint32_t me = threadIdx.x;
    float mine = -INFINITY;
    for (uint32_t i = me * 4; i < vocab; i += SCANNERS * 4) {
        const float4 v = *(const float4 *)(row + i);
        mine = fmaxf(mine, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    peaks[me] = mine;
    if (!me) { found = 0, floor_of = -INFINITY; }
    __syncthreads();
    uint32_t above = 0;
    for (uint32_t i = 0; i < SCANNERS; i++) { above += peaks[i] > mine || (peaks[i] == mine && i < me); }
    if (above == TOP - 1) { floor_of = mine; }
    __syncthreads();
    const float least = floor_of;
    for (uint32_t i = me * 4; mine >= least && i < vocab; i += SCANNERS * 4) {
        for (uint32_t k = 0; k < 4; k++) {
            if (!(row[i + k] >= least)) { continue; }
            const uint32_t to = atomicAdd(&found, 1u);
            if (to < LISTED) { at[to] = row[i + k], id[to] = i + k; }
        }
    }
    __syncthreads();
    const uint32_t n = min(found, (uint32_t)LISTED);
    if (me >= n) { return; }
    uint32_t rank = 0;
    for (uint32_t i = 0; i < n; i++) { rank += at[i] > at[me] || (at[i] == at[me] && id[i] < id[me]); }
    if (rank < TOP) { ids[blockIdx.x * TOP + rank] = (int32_t)id[me], values[blockIdx.x * TOP + rank] = at[me]; }
}

}  // namespace agf

#endif
