/* Block mixing and routers accumulate in FP32. RMS, the projections and SiTU return BF16. */
#include "../ds4_ernie55.h"
using ernie_bf = __nv_bfloat16;
__device__ __forceinline__ float ernie_wsum(float v) {
    for (int d = 16; d; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    return v;
}
__device__ __forceinline__ float ernie_sum(float v) {
    __shared__ float partial[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = ernie_wsum(v);
    if (!lane) {
        partial[warp] = v;
    }
    __syncthreads();
    v = ernie_wsum(lane < (int)blockDim.x / 32 ? partial[lane] : 0.f);
    __syncthreads();
    return v;
}
// The four mHC streams stay BF16-valued (the embedding, then ernie_hc_post's
// rounding): H = ernie_bf holds them exactly in half the bytes of float.
template <typename H> __global__ void ernie_broadcast(H *hidden, const ernie_bf *embedding) {
    const int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float x = float(embedding[t * 4096 + d]);
    for (int h = 0; h < 4; h++) {
        hidden[(t * 4 + h) * 4096 + d] = glmvq_cast<H>(x);
    }
}
__global__ void ernie_pack(ernie_bf *out, const float *in, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2bfloat16_rn(in[i]);
    }
}
__global__ void ernie_norm(float *x, const ernie_bf *weight, int width, int stride) {
    x += (size_t)blockIdx.x * stride;
    float ss = 0.f;
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        ss = fmaf(x[d], x[d], ss);
    }
    const float gain = rsqrtf(ernie_sum(ss) / width + 1e-6f);
    for (int d = threadIdx.x; d < width; d += blockDim.x) {
        x[d] = glmvq_round(x[d] * gain * (weight ? float(weight[d]) : 1.f));
    }
}
__global__ void ernie_hc_mix(float *mix, const float *h, const float *base, const float *pre, const float *post,
                             const float *res, bool head) {
    const int row = blockIdx.x, cols = head ? 4 : 24;
    __shared__ float scaled[24], scale[3];
    float ss = 0.f;
    for (int d = threadIdx.x; d < 16384; d += blockDim.x) {
        float v = h[row * 16384 + d];
        ss = fmaf(v, v, ss);
    }
    ss = ernie_sum(ss) / 16384.f;
    const float inv = head ? rsqrtf(ss + 1e-6f) : 1.f / (sqrtf(ss) + 1e-6f);
    mix += row * cols;
    if (threadIdx.x < cols) {
        scaled[threadIdx.x] = mix[threadIdx.x] * inv;
    }
    if (threadIdx.x == 0) {
        scale[0] = *pre;
        scale[1] = post ? *post : 0.f;
        scale[2] = res ? *res : 0.f;
    }
    __syncthreads();
    if (head) {
        if (threadIdx.x < 4) {
            mix[threadIdx.x] = glmvq_sigmoid(scaled[threadIdx.x] * scale[0] + base[threadIdx.x]) + 1e-6f;
        }
    } else if (threadIdx.x < 32) {
        glmvq_hc_weights_warp(mix, scaled, scale, base, 20, 1e-6f);
    }
}
__global__ void ernie_hc_pre(float *out, const float *h, const float *mix, int mix_cols) {
    const int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float v = 0.f;
    for (int i = 0; i < 4; i++) {
        v = fmaf(mix[t * mix_cols + i], h[(t * 4 + i) * 4096 + d], v);
    }
    out[t * 4096 + d] = glmvq_round(v);
}
/* The mHC mix in two launches instead of an F32 BLAS projection (TF32 in
 * prefill), ernie_hc_mix, ernie_hc_pre and ernie_norm. ernie_hc_dots: a block
 * stages one 512-column slice of the [16384][COLS] F32 mapping, transposed
 * for conflict-free reads, and each warp writes one row's slice dots and
 * square sum. ernie_hc_split adds the slices in order, takes ernie_hc_mix's
 * weights and applies ernie_hc_pre and ernie_norm with their operation
 * order, a thread's 16 dims held in registers. */
enum { ERNIE_HC_SPLITS = 32, ERNIE_HC_SLICE = 16384 / ERNIE_HC_SPLITS, ERNIE_HC_WARPS = 8 };
template <int COLS, typename H = float>
__global__ void __launch_bounds__(ERNIE_HC_WARPS * 32)
    ernie_hc_dots(float *part, const H *h, const float *matrix, int rows, int per = 1) {
    __shared__ float w[COLS * ERNIE_HC_SLICE];
    const int s = blockIdx.x, lane = threadIdx.x & 31;
    const auto *src = (const float4 *)(matrix + (size_t)s * ERNIE_HC_SLICE * COLS);
    for (int i = threadIdx.x; i < ERNIE_HC_SLICE * COLS / 4; i += blockDim.x) {
        const float4 v = src[i];
        const int k = i * 4 / COLS, c = i * 4 % COLS;
        w[c * ERNIE_HC_SLICE + k] = v.x;
        w[(c + 1) * ERNIE_HC_SLICE + k] = v.y;
        w[(c + 2) * ERNIE_HC_SLICE + k] = v.z;
        w[(c + 3) * ERNIE_HC_SLICE + k] = v.w;
    }
    __syncthreads();
    // Each warp takes `per` rows ERNIE_HC_WARPS apart, so one staged slice
    // serves per * ERNIE_HC_WARPS rows; every row's arithmetic is unchanged.
    for (int j = 0; j < per; j++) {
        const int t = (blockIdx.y * per + j) * ERNIE_HC_WARPS + threadIdx.x / 32;
        if (t >= rows) {
            return;
        }
        const H *x = h + (size_t)t * 16384 + s * ERNIE_HC_SLICE;
        float acc[COLS + 1] = {};
#pragma unroll 4
        for (int k = lane; k < ERNIE_HC_SLICE; k += 32) {
            const float v = float(x[k]);
            acc[COLS] = fmaf(v, v, acc[COLS]);
#pragma unroll
            for (int c = 0; c < COLS; c++) {
                acc[c] = fmaf(w[c * ERNIE_HC_SLICE + k], v, acc[c]);
            }
        }
        float *out = part + ((size_t)s * rows + t) * (COLS + 1);
#pragma unroll
        for (int c = 0; c <= COLS; c++) {
            const float v = ernie_wsum(acc[c]);
            if (!lane) {
                out[c] = v;
            }
        }
    }
}
// `packed` also receives the input's BF16 copy, the operand of its cuBLAS consumers.
template <int COLS, bool PREFETCH = false, typename H = float>
__global__ void __launch_bounds__(256)
    ernie_hc_split(float *mixes, float *input, const float *part, const H *h, const float *base,
                   const float *pre, const float *post, const float *res, const ernie_bf *norm, int rows,
                   ernie_bf *packed = nullptr) {
    constexpr bool head = COLS == 4;
    const int t = blockIdx.x;
    __shared__ float sums[COLS + 1], scaled[COLS], scale[3];
    __shared__ float local[PREFETCH ? COLS : 1];
    float *mix = mixes + t * COLS;
    float *coeff = PREFETCH ? local : mix;
    const H *row = h + (size_t)t * 16384;
    float hidden[16][4], weight[16];
    // Narrow rows leave the SM free to hold the inputs while the mix weights are computed.
    if constexpr (PREFETCH) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const int d = j * 256 + threadIdx.x;
#pragma unroll
            for (int i = 0; i < 4; i++) { hidden[j][i] = float(row[i * 4096 + d]); }
            weight[j] = float(norm[d]);
        }
    }
    if (threadIdx.x <= COLS) {
        float v = 0.f;
        for (int s = 0; s < ERNIE_HC_SPLITS; s++) {
            v += part[((size_t)s * rows + t) * (COLS + 1) + threadIdx.x];
        }
        sums[threadIdx.x] = v;
    }
    if (threadIdx.x == 0) {
        scale[0] = *pre;
        scale[1] = post ? *post : 0.f;
        scale[2] = res ? *res : 0.f;
    }
    __syncthreads();
    const float ss = sums[COLS] / 16384.f;
    const float inv = head ? rsqrtf(ss + 1e-6f) : 1.f / (sqrtf(ss) + 1e-6f);
    if (threadIdx.x < COLS) {
        scaled[threadIdx.x] = sums[threadIdx.x] * inv;
    }
    __syncthreads();
    if (head) {
        if (threadIdx.x < 4) {
            coeff[threadIdx.x] = glmvq_sigmoid(scaled[threadIdx.x] * scale[0] + base[threadIdx.x]) + 1e-6f;
        }
    } else if (threadIdx.x < 32) {
        glmvq_hc_weights_warp(coeff, scaled, scale, base, 20, 1e-6f);
    }
    __syncthreads();
    if constexpr (PREFETCH) {
        if (threadIdx.x < COLS) { mix[threadIdx.x] = coeff[threadIdx.x]; }
    }
    float x[16], squares = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const int d = j * 256 + threadIdx.x;
        float v = 0.f;
        for (int i = 0; i < 4; i++) {
            v = fmaf(coeff[i], PREFETCH ? hidden[j][i] : float(row[i * 4096 + d]), v);
        }
        x[j] = glmvq_round(v);
        squares = fmaf(x[j], x[j], squares);
    }
    const float gain = rsqrtf(ernie_sum(squares) / 4096 + 1e-6f);
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const int d = j * 256 + threadIdx.x;
        const float value = glmvq_round(x[j] * gain * (PREFETCH ? weight[j] : float(norm[d])));
        input[(size_t)t * 4096 + d] = value;
        if (packed) {
            packed[(size_t)t * 4096 + d] = __float2bfloat16_rn(value);
        }
    }
}
// `shared`: the MoE branch still owes the shared expert's output, added and
// rounded here as ernie_add did in its own pass.
template <typename H>
__global__ void ernie_hc_post(H *h, const float *f, const float *mix, const float *shared = nullptr) {
    const int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float old[4];
    h += t * 16384 + d;
    mix += t * 24;
    for (int i = 0; i < 4; i++) {
        old[i] = float(h[i * 4096]);
    }
    float branch = f[t * 4096 + d];
    if (shared) {
        branch = glmvq_round(branch + shared[t * 4096 + d]);
    }
    for (int j = 0; j < 4; j++) {
        float v = mix[4 + j] * branch;
        for (int i = 0; i < 4; i++) {
            v = fmaf(old[i], mix[8 + i * 4 + j], v);
        }
        h[j * 4096] = glmvq_cast<H>(glmvq_round(v));
    }
}
// ROUND: the gated value is a projection still to be rounded to BF16.
template <bool ROUND> __global__ void ernie_apply_gate(float *x, const float *gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = glmvq_round((ROUND ? glmvq_round(x[i]) : x[i]) * glmvq_sigmoid(gate[i]));
    }
}
// Emit MMQ's D4 operand directly. Each warp packs 128 consecutive values
// in four groups of 32, with the same two BF16 boundaries as ernie_apply_gate.
struct alignas(16) ernie_d4 {
    float scales[4];
    char4 codes[32];
};
static_assert(sizeof(ernie_d4) == 144, "MMQ Q8_1 D4 layout");

template <bool ROUND>
__global__ void ernie_gate_q8(ernie_d4 *out, const float *x, const float *gate) {
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    const int i = blockIdx.x * (gridDim.y * blockDim.x) + col;
    const float4 a = ((const float4 *)x)[i], b = ((const float4 *)gate)[i];
    auto gated = [](float v, float g) {
        return glmvq_round((ROUND ? glmvq_round(v) : v) * glmvq_sigmoid(g));
    };
    const float4 v = make_float4(gated(a.x, b.x), gated(a.y, b.y), gated(a.z, b.z), gated(a.w, b.w));
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int offset = 4; offset; offset >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
    }
    const float inverse = 127.f / peak;
    ernie_d4 &block = out[(col / 32) * gridDim.x + blockIdx.x];
    block.codes[col % 32] = make_char4(roundf(v.x * inverse), roundf(v.y * inverse),
                                      roundf(v.z * inverse), roundf(v.w * inverse));
    if (!(col % 8)) {
        block.scales[col % 32 / 8] = 1.f / inverse;
    }
}

__global__ void ernie_vha_matrix(float *m, const ernie_bf *u, const ernie_bf *v) {
    int i = blockIdx.x, j = threadIdx.x;
    float x = i == j ? 1.f : 0.f;
    for (int d = 0; d < 16; d++) {
        x = fmaf(float(v[i * 16 + d]), float(u[j * 16 + d]), x);
    }
    m[i * 64 + j] = x;
}
// One lane per expert. Preserve the original comparison path on older
// devices and for rows without a finite ordering.
__device__ __forceinline__ void ernie_pick(int *selected, float *scores, float score, float rank) {
    const int e = threadIdx.x;
    __shared__ float peak[16];
    __shared__ int winner[16];
    for (int k = 0; k < 10; k++) {
        float v = rank;
        int id = e;
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            int oid = __shfl_xor_sync(0xffffffffu, id, d);
            if (other > v || (other == v && oid < id)) {
                v = other;
                id = oid;
            }
        }
        if (!(e % 32)) {
            peak[e / 32] = v;
            winner[e / 32] = id;
        }
        __syncthreads();
        if (!e) {
            int w = 0;
            for (int i = 1; i < 16; i++) {
                if (peak[i] > peak[w]) {
                    w = i;
                }
            }
            selected[k] = winner[w];
        }
        __syncthreads();
        if (selected[k] == e) {
            scores[k] = score;
            rank = -INFINITY;
        }
        __syncthreads();
    }
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ernie_pick_warp(int *selected, float *scores, float score, float rank) {
    constexpr unsigned warps = ERNIE_EXPERTS / 32;
    __shared__ unsigned peak[warps];
    const unsigned e = threadIdx.x, lane = e % 32, warp = e / 32;

    // Map finite floats to unsigned order, merging signed zeros. Zero
    // itself sorts below every live key and retires the winning expert.
    const unsigned u = __float_as_uint(rank);
    unsigned key = u & 0x80000000u ? ~u : u ^ 0x80000000u;
    if (!(u << 1)) { key = 0x80000000u; }
    #pragma unroll
    for (int k = 0; k < ERNIE_USED; k++) {
        const unsigned local = __reduce_max_sync(0xffffffffu, key);
        const unsigned low = __ffs(__ballot_sync(0xffffffffu, key == local)) - 1;
        if (!lane) { peak[warp] = local; }
        __syncthreads();

        // Every warp chooses the same first warp, then its lowest
        // winning lane writes the unbiased score for normalization.
        const unsigned candidate = lane < warps ? peak[lane] : 0;
        const unsigned top = __reduce_max_sync(0xffffffffu, candidate);
        const unsigned first = __ffs(__ballot_sync(0xffffffffu, candidate == top)) - 1;
        if (warp == first && lane == low) {
            selected[k] = e;
            scores[k] = score;
            key = 0;
        }
        __syncthreads();
    }
}
#endif

template <bool REDUX = false>
__global__ void ernie_router(int *ids, float *probs, const float *a, const float *b, const float *bias,
                             const float *scale) {
    int e = threadIdx.x, t = blockIdx.x;
    __shared__ float sum, scores[ERNIE_USED];
    __shared__ int selected[ERNIE_USED];
    float score = glmvq_sigmoid(a[t * 512 + e]) + glmvq_sigmoid(b[t * 512 + e]);
    float rank = score + bias[e];
#if __CUDA_ARCH__ >= 800
    if (REDUX && !__syncthreads_or(!isfinite(rank))) {
        ernie_pick_warp(selected, scores, score, rank);
    } else
#endif
    {
        ernie_pick(selected, scores, score, rank);
    }
    if (!e) {
        sum = 0.f;
        for (int k = 0; k < 10; k++) {
            sum += scores[k];
        }
    }
    __syncthreads();
    if (e < 10) {
        ids[t * 10 + e] = selected[e];
        probs[t * 10 + e] = scores[e] / fmaxf(sum, 1e-20f) * scale[selected[e]];
    }
}

struct ernie_expert {
    const uint8_t *slot[6];
};
static inline unsigned ernie_expert_tiles(int rows, bool gb10) {
    // At ten pairs per row, short verifies leave partial 48-SM waves.
    constexpr unsigned tiles[] = {16, 16, 8, 2, 8, 4, 2, 8};
    return gb10 && rows >= 1 && rows <= 8 ? tiles[rows - 1] : (rows == 1 ? 16 : 2);
}
__device__ __forceinline__ float ernie_expert_dot(const ernie_expert &e, int proj, int row, const ernie_bf *x,
                                                  const uint2 *book, const uint2 *res_book) {
    const uint8_t *src = e.slot[proj];
    glmvq_matrix m = {};
    m.gain = (const __half *)(src + 128);
    m.main = src + 4224;
    m.plane = src + 790656;
    m.res = e.slot[proj + 3] + 128;
    const uint32_t *low = (const uint32_t *)m.main + row * 96;
    const uint32_t *hi = (const uint32_t *)m.plane + row * 8;
    const uint32_t *res = (const uint32_t *)m.res + row * 64;
    auto block = glmvq_decode_load<13, 8, true>(low, hi, res);
    return glmvq_decode_dot<2048, 13, GLMVQ_GAIN_WEIGHT, true>(m, row, x, book, &block, nullptr, nullptr,
                                                               res_book);
}
// One routed pair per CTA group; the existing GVQ decoder consumes both packed
// stages without expanding a weight matrix. The shared stage is 70 KiB.
template <bool DOWN>
__global__ void ernie_experts(const ernie_expert *experts, const int *ids, const float *in, float *out,
                              const uint4 *book, const uint4 *res_book) {
    extern __shared__ __align__(16) uint8_t buf[];
    const int pair = blockIdx.y;
    auto *x = (ernie_bf *)(buf + 67584);
    glmvq_decode_book<13, true>((uint4 *)buf, book, res_book);
    for (int d = threadIdx.x; d < 2048; d += blockDim.x) {
        x[d] = __float2bfloat16_rn(in[(DOWN ? pair : pair / 10) * 2048 + d]);
    }
    __syncthreads();
    const ernie_expert &e = experts[ids[pair]];
    for (int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; row < 2048;
         row += gridDim.x * (blockDim.x / 32)) {
        float v = ernie_expert_dot(e, DOWN ? 2 : 0, row, x, (const uint2 *)buf, (const uint2 *)(buf + 65536));
        if (!DOWN) {
            const float u = ernie_expert_dot(e, 1, row, x, (const uint2 *)buf, (const uint2 *)(buf + 65536));
            v = glmvq_swiglu_value<GLMVQ_CLAMP_SOFTCAP>(v, u, 0.f);
        }
        if (!(threadIdx.x % 32)) {
            out[pair * 2048 + row] = v;
        }
    }
}
/* Decode and verify rows (1-8) on persistent CTAs, one per SM beside the
 * 66 KiB books, instead of a CTA per (tile, pair) that stages them again:
 * 1-row gate/up 0.196 -> 0.133 ms and down 0.108 -> 0.074 ms on layer 1's
 * real routes (184-207 GB/s), three verify rows 0.739 -> 0.49 ms. CTA group
 * r = blockIdx.x / (gridDim.x / rows) serves row r and every group walks
 * (expert slot, weight row) in one order, so an expert two verify rows share
 * meets in L2. Each (pair, row) dot is ernie_expert_dot's: bit-identical. */
enum { ERNIE_DEC_BOOKS = 67584, ERNIE_DEC_WARPS = 16, ERNIE_DEC_GROUP = 5, ERNIE_DEC_ROWS = 8 };
static constexpr uint32_t ERNIE_DEC_GU_SMEM = ERNIE_DEC_BOOKS + 2048 * sizeof(ernie_bf);
static constexpr uint32_t ERNIE_DEC_DOWN_SMEM = ERNIE_DEC_BOOKS + ERNIE_DEC_GROUP * 2048 * sizeof(ernie_bf);

__device__ __forceinline__ glmvq_matrix ernie_expert_matrix(const ernie_expert &e, int proj) {
    const uint8_t *src = e.slot[proj];
    glmvq_matrix m = {};
    m.gain = (const __half *)(src + 128);
    m.main = src + 4224;
    m.plane = src + 790656;
    m.res = e.slot[proj + 3] + 128;
    return m;
}

// A matrix row streams six 128-byte lines: three of codes, one of the
// thirteenth plane and two of residual codes. Lanes 0-5 ask L2 for them
// without holding registers (the warps wait on DRAM: long scoreboard).
__device__ __forceinline__ void ernie_prefetch_row(const glmvq_matrix &m, uint32_t row, uint32_t lane) {
    const uint8_t *line = lane < 3    ? (const uint8_t *)m.main + row * 384 + lane * 128
                          : lane == 3 ? (const uint8_t *)m.plane + row * 32
                                      : (const uint8_t *)m.res + row * 256 + (lane - 4) * 128;
    if (lane < 6) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(line));
    }
}

// Gate and up of row r's ten pairs. Up's first block loads under the gate
// dot and the next task's gate block under the up dot (one row: -11%).
// `ahead` > 0 also asks L2 for the gate and up rows that many tasks ahead.
__global__ void __launch_bounds__(ERNIE_DEC_WARPS * 32, 1)
    ernie_decode_gu(const ernie_expert *experts, const int *ids, const float *latent, float *mid, const uint4 *book,
                    const uint4 *res_book, uint32_t rows, uint32_t ahead = 0) {
    extern __shared__ __align__(16) uint8_t buf[];
    auto *x = (ernie_bf *)(buf + ERNIE_DEC_BOOKS);
    const uint32_t ctas = gridDim.x / rows, r = blockIdx.x / ctas;
    glmvq_decode_book<13, true>((uint4 *)buf, book, res_book);
    for (uint32_t d = threadIdx.x; d < 2048; d += blockDim.x) {
        x[d] = __float2bfloat16_rn(latent[r * 2048 + d]);
    }
    __syncthreads();
    const auto *words = (const uint2 *)buf, *res_words = (const uint2 *)(buf + 65536);
    const uint32_t lane = threadIdx.x & 31, warp = (blockIdx.x % ctas) * ERNIE_DEC_WARPS + threadIdx.x / 32;
    const uint32_t tasks = ERNIE_USED * 2048, stride = ctas * ERNIE_DEC_WARPS;
    // One row keeps expert-major order; verify rows interleave the experts.
    auto locate = [&](uint32_t task, uint32_t &pair, uint32_t &row) {
        pair = r * ERNIE_USED + (rows == 1 ? task / 2048 : task % ERNIE_USED);
        row = rows == 1 ? task % 2048 : task / ERNIE_USED;
    };
    uint32_t pair, row;
    locate(warp, pair, row);
    glmvq_matrix gm = ernie_expert_matrix(experts[ids[pair]], 0);
    glmvq_decode_block carry = {};
    if (warp < tasks) {
        carry = glmvq_decode_load<13, 8, true>((const uint32_t *)gm.main + row * 96,
                                               (const uint32_t *)gm.plane + row * 8,
                                               (const uint32_t *)gm.res + row * 64);
    }
    for (uint32_t task = warp; task < tasks; task += stride) {
        if (ahead && task + ahead * stride < tasks) {
            uint32_t far_pair, far_row;
            locate(task + ahead * stride, far_pair, far_row);
            const ernie_expert &far = experts[ids[far_pair]];
            ernie_prefetch_row(ernie_expert_matrix(far, 0), far_row, lane);
            ernie_prefetch_row(ernie_expert_matrix(far, 1), far_row, lane ^ 8);
        }
        const glmvq_matrix um = ernie_expert_matrix(experts[ids[pair]], 1);
        const float g = glmvq_decode_dot<2048, 13, GLMVQ_GAIN_WEIGHT, true>(
            gm, row, x, words, &carry, (const uint32_t *)um.main + row * 96, (const uint32_t *)um.plane + row * 8,
            res_words, (const uint32_t *)um.res + row * 64);
        uint32_t next_pair = pair, next_row = row;
        const bool more = task + stride < tasks;
        if (more) {
            locate(task + stride, next_pair, next_row);
        }
        const glmvq_matrix nm = ernie_expert_matrix(experts[ids[next_pair]], 0);
        const float u = glmvq_decode_dot<2048, 13, GLMVQ_GAIN_WEIGHT, true>(
            um, row, x, words, &carry, more ? (const uint32_t *)nm.main + next_row * 96 : nullptr,
            (const uint32_t *)nm.plane + next_row * 8, res_words, (const uint32_t *)nm.res + next_row * 64);
        if (!lane) {
            mid[pair * 2048 + row] = glmvq_swiglu_value<GLMVQ_CLAMP_SOFTCAP>(g, u, 0.f);
        }
        gm = nm;
        pair = next_pair;
        row = next_row;
    }
}

// Down of row r's ten pairs, five staged mid rows at a time beside the books.
// `ahead` > 0 asks L2 for the row that many tasks ahead within the group.
__global__ void __launch_bounds__(ERNIE_DEC_WARPS * 32, 1)
    ernie_decode_down(const ernie_expert *experts, const int *ids, const float *mid, float *down, const uint4 *book,
                      const uint4 *res_book, uint32_t rows, uint32_t ahead = 0) {
    extern __shared__ __align__(16) uint8_t buf[];
    auto *x = (ernie_bf *)(buf + ERNIE_DEC_BOOKS);
    const uint32_t ctas = gridDim.x / rows, r = blockIdx.x / ctas;
    glmvq_decode_book<13, true>((uint4 *)buf, book, res_book);
    const auto *words = (const uint2 *)buf, *res_words = (const uint2 *)(buf + 65536);
    const uint32_t lane = threadIdx.x & 31, warp = (blockIdx.x % ctas) * ERNIE_DEC_WARPS + threadIdx.x / 32;
    for (uint32_t first = 0; first < ERNIE_USED; first += ERNIE_DEC_GROUP) {
        if (first) {
            __syncthreads();
        }
        for (uint32_t i = threadIdx.x; i < ERNIE_DEC_GROUP * 2048; i += blockDim.x) {
            x[i] = __float2bfloat16_rn(mid[(r * ERNIE_USED + first) * 2048 + i]);
        }
        __syncthreads();
        for (uint32_t task = warp; task < ERNIE_DEC_GROUP * 2048; task += ctas * ERNIE_DEC_WARPS) {
            const uint32_t far = task + ahead * ctas * ERNIE_DEC_WARPS;
            if (ahead && far < ERNIE_DEC_GROUP * 2048) {
                const uint32_t far_e = first + (rows == 1 ? far / 2048 : far % ERNIE_DEC_GROUP);
                const uint32_t far_row = rows == 1 ? far % 2048 : far / ERNIE_DEC_GROUP;
                ernie_prefetch_row(ernie_expert_matrix(experts[ids[r * ERNIE_USED + far_e]], 2), far_row, lane);
            }
            const uint32_t e = first + (rows == 1 ? task / 2048 : task % ERNIE_DEC_GROUP);
            const uint32_t row = rows == 1 ? task % 2048 : task / ERNIE_DEC_GROUP;
            const uint32_t pair = r * ERNIE_USED + e;
            const glmvq_matrix m = ernie_expert_matrix(experts[ids[pair]], 2);
            auto carry = glmvq_decode_load<13, 8, true>((const uint32_t *)m.main + row * 96,
                                                        (const uint32_t *)m.plane + row * 8,
                                                        (const uint32_t *)m.res + row * 64);
            const float v = glmvq_decode_dot<2048, 13, GLMVQ_GAIN_WEIGHT, true>(
                m, row, x + (e - first) * 2048, words, &carry, nullptr, nullptr, res_words, nullptr);
            if (!lane) {
                down[pair * 2048 + row] = v;
            }
        }
    }
}
// CTA groups of equal size, one per row.
static inline unsigned ernie_decode_grid(int rows, int sms) { return rows * (sms >= rows ? sms / rows : 1); }

__global__ void ernie_reduce(float *out, const float *down, const float *weight) {
    int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float sum = 0.f;
    for (int i = 0; i < 10; i++) {
        sum = fmaf(weight[t * 10 + i], down[(t * 10 + i) * 2048 + d], sum);
    }
    out[t * 2048 + d] = glmvq_round(sum);
}
// Keep eight channels per lane across the latent RMS. Round the expert
// sum before squaring and preserve the two-pass kernel's reduction order.
static constexpr unsigned ERNIE_LAT_THREADS = 256;
__global__ void ernie_latent_norm(float *out, const ernie_bf *weight, const float *down, const float *probs) {
    constexpr unsigned width = 2048, items = width / ERNIE_LAT_THREADS;
    const unsigned row = blockIdx.x;
    float v[items], w[items], ss = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < items; j++) {
        const unsigned d = j * ERNIE_LAT_THREADS + threadIdx.x;
        w[j] = float(weight[d]);
        float sum = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < ERNIE_USED; i++) {
            const unsigned pair = row * ERNIE_USED + i;
            sum = fmaf(probs[pair], down[pair * width + d], sum);
        }
        v[j] = glmvq_round(sum);
        ss = fmaf(v[j], v[j], ss);
    }

    const float gain = rsqrtf(ernie_sum(ss) / width + 1e-6f);
    #pragma unroll
    for (unsigned j = 0; j < items; j++) {
        out[row * width + j * ERNIE_LAT_THREADS + threadIdx.x] = glmvq_round(v[j] * gain * w[j]);
    }
}

__global__ void ernie_add(float *out, const float *shared, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = glmvq_round(out[i] + shared[i]);
    }
}
__global__ void ernie_multimax(float *logit, const ernie_bf *ranges, const ernie_bf *ts, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float x = logit[i], lo = fmaxf(float(ranges[2]) - x, 0.f), hi = fmaxf(x - float(ranges[3]), 0.f);
    logit[i] = x + float(ts[0]) * fmaxf(float(ranges[0]) - x, 0.f) +
               float(ts[1]) * fmaxf(x - float(ranges[1]), 0.f) + float(ts[2]) * lo * lo +
               float(ts[3]) * hi * hi;
}
template <typename H> __global__ void ernie_aux(float *aux, const H *h, int slot) {
    int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float v = 0.f;
    for (int i = 0; i < 4; i++) {
        v += float(h[(t * 4 + i) * 4096 + d]);
    }
    aux[(t * 3 + slot) * 4096 + d] = glmvq_round(v * .25f);
}
