#ifndef DS4_GLM54_KERNELS_CUH
#define DS4_GLM54_KERNELS_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "../ds4_glm54.h"
#include "xing41_fa8.cuh"
#include "flash_hvq.cuh"
#include <cublas_v2.h>

namespace glm54 {
using byte = uint8_t;
using bf = __nv_bfloat16;

constexpr double ROPE_THETA = 8e6;
constexpr float MLA_SCALE = 1.f / 16.f;   // 256^-0.5

// Multimodal rope: the 32 frequencies go to time, height and width in turn
// until each has its 8, 12 or 12; a spent axis passes its turn on.
__device__ constexpr unsigned mrope_axis(unsigned pair) {
    unsigned left[3] = {8, 12, 12}, axis = 0;
    for (unsigned j = 0; j <= pair; j++) {
        axis = j % 3;
        while (!left[axis]) { axis = (axis + 1) % 3; }
        left[axis]--;
    }
    return axis;
}

// cos and sin of each row's 32 rotary pairs. Without `media`, row r sits at pos + r on all three axes.
__global__ void phases(float2 *out, unsigned pos, const int *media) {
    const unsigned j = threadIdx.x, r = blockIdx.x;
    const double p = media ? double(media[r * 3 + mrope_axis(j)]) : double(pos + r);
    double sine, cosine;
    sincos(p * pow(ROPE_THETA, -double(j) / 32.), &sine, &cosine);
    out[r * 32 + j] = make_float2(float(cosine), float(sine));
}

__global__ void widen(float *out, const bf *in, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        out[i] = float(in[i]);
    }
}
__global__ void narrow(bf *out, const float *in, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        out[i] = __float2bfloat16_rn(in[i]);
    }
}
__global__ void add(float *x, const float *y, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        x[i] += y[i];
    }
}

// Pinned records to device memory; the copy engine moves 51 GB/s, this 120.
__global__ void copy_record(uint4 *out, const uint4 *in, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) { out[i] = in[i]; }
}

/* End of a loop cycle, one block per row:
 *   h = in + sigmoid(gate . rms(in) + bias) (h - in)
 * The weightless norm widens its BF16 input first: its epsilon is F32's. */
__global__ void damp(float *h, const bf *in, const bf *gate, const bf *bias) {
    __shared__ float2 part[256];
    const unsigned t = threadIdx.x;
    h += (size_t)blockIdx.x * GLM54_H;
    in += (size_t)blockIdx.x * GLM54_H;
    float sq = 0.f, dot = 0.f;
    for (unsigned i = t; i < GLM54_H; i += 256) {
        const float x = float(in[i]);
        sq = fmaf(x, x, sq);
        dot = fmaf(x, float(gate[i]), dot);
    }
    part[t] = make_float2(sq, dot);
    __syncthreads();
    for (unsigned d = 128; d; d /= 2) {
        if (t < d) {
            part[t].x += part[t + d].x;
            part[t].y += part[t + d].y;
        }
        __syncthreads();
    }
    constexpr float EPS = 1.1920929e-7f;
    const float z = part[0].y * rsqrtf(part[0].x / GLM54_H + EPS) + float(bias[0]);
    const float beta = 1.f / (1.f + expf(-z));
    for (unsigned i = t; i < GLM54_H; i += 256) {
        const float x = float(in[i]);
        h[i] = x + beta * (h[i] - x);
    }
}

// Q8_0 value i of a row-major matrix whose rows are whole blocks.
__device__ __forceinline__ float q8(const byte *row, unsigned k) {
    const byte *block = row + k / 32 * 34;
    return __half2float(*(const __half *)block) * float(((const int8_t *)(block + 2))[k % 32]);
}
enum { KV_B_ROW = GLM54_LATENT_D / 32 * 34 };

// One row's Q through kv_b's key rows: [heads][512] BF16. A warp owns 32 latent columns.
__global__ void __launch_bounds__(256) absorb(bf *out, const float *q, const byte *w) {
    const unsigned h = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    #pragma unroll
    for (unsigned half = 0; half < 2; half++) {
        const unsigned k = (warp + 8 * half) * 32 + lane;
        float sum = 0.f;
        for (unsigned j = 0; j < GLM54_NOPE; j++) {
            const byte *row = w + ((size_t)h * GLM54_KV_B + j) * KV_B_ROW;
            sum = fmaf(q8(row, k), q[h * GLM54_QK + j], sum);
        }
        out[h * GLM54_LATENT_D + k] = __float2bfloat16_rn(sum);
    }
}
// Attention output through kv_b's value rows: [heads][256] F32, a warp per row.
__global__ void value(float *out, const bf *latent, const byte *w) {
    const unsigned h = blockIdx.y, r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    const byte *row = w + ((size_t)h * GLM54_KV_B + GLM54_NOPE + r) * KV_B_ROW;
    float sum = 0.f;
    #pragma unroll
    for (unsigned b = 0; b < GLM54_LATENT_D / 32; b++) {
        sum = fmaf(q8(row, b * 32 + lane), float(latent[h * GLM54_LATENT_D + b * 32 + lane]), sum);
    }
    sum = xing41::warp_sum(sum);
    if (!lane) { out[h * GLM54_VALUE + r] = sum; }
}

// Routed pairs of one token inside a batch: `count` entries of `pairs` from `first`.
struct token_run { uint32_t token, first, count; };
struct pair_ref { uint32_t row; float weight; };

// h[token] += weight * down[pair], pair after pair: how a layer's experts
// split into batches leaves the sum alone. One block column per run.
__global__ void scatter(float *h, const bf *down, const token_run *runs, const pair_ref *pairs) {
    const token_run r = runs[blockIdx.y];
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    h += (size_t)r.token * GLM54_H + i;
    float v = *h;
    for (unsigned k = 0; k < r.count; k++) {
        const pair_ref p = pairs[r.first + k];
        v = fmaf(p.weight, float(down[(size_t)p.row * GLM54_H + i]), v);
    }
    *h = v;
}

__global__ void count_ids(uint32_t *out, unsigned first) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = first + i;
}
__global__ void set_id(uint32_t *out, unsigned id) { *out = id; }

// The experts as flash_tiles runs them; 12-bit records read a zero plane.
struct experts {
    enum : uint32_t { FFN = GLM54_EXPERT_FFN, DIM = GLM54_H };
    static constexpr bool RESIDUAL = false;
    static constexpr glmvq_clamp CLAMP = GLMVQ_CLAMP_SILU;
};

/* Into the FFN, one block per row: h += the attention's output, then x =
 * w . rms(h) in BF16 and as the experts' S8 rows. */
__global__ void enter(float *h, const float *branch, const bf *w, bf *x, byte *codes, float *scales) {
    constexpr unsigned THREADS = 256, FOURS = GLM54_H / THREADS / 4;
    __shared__ float2 part[THREADS / 32];   // sum of squares, peak
    const unsigned t = threadIdx.x;
    const size_t row = (size_t)blockIdx.x * GLM54_H;
    float v[FOURS][4], g[FOURS][4], sum = 0.f, peak = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < FOURS; i++) {
        const size_t at = (i * THREADS + t) * 4;
        const float4 a = *(const float4 *)(h + row + at), b = *(const float4 *)(branch + row + at);
        *(float4 *)v[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        *(float4 *)(h + row + at) = *(const float4 *)v[i];
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            g[i][k] = float(w[at + k]);
            sum = fmaf(v[i][k], v[i][k], sum);
            peak = fmaxf(peak, fabsf(v[i][k] * g[i][k]));
        }
    }
    for (unsigned s = 16; s; s >>= 1) {
        sum += __shfl_xor_sync(~0u, sum, s);
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, s));
    }
    if (!(t & 31u)) { part[t / 32] = make_float2(sum, peak); }
    __syncthreads();
    sum = 0.f;
    for (const float2 &p : part) {
        sum += p.x;
        peak = fmaxf(peak, p.y);
    }
    const float inv = rsqrtf(sum / GLM54_H + 1e-5f), top = fmaxf(peak * inv, flash_tiles::TINY);
    #pragma unroll
    for (unsigned i = 0; i < FOURS; i++) {
        const unsigned at = (i * THREADS + t) * 4;
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) { v[i][k] *= inv * g[i][k]; }
        auto *to = (__nv_bfloat162 *)(x + row + at);
        to[0] = __floats2bfloat162_rn(v[i][0], v[i][1]);
        to[1] = __floats2bfloat162_rn(v[i][2], v[i][3]);
        *(uint32_t *)(codes + row + beam_w_perm(at)) = flash_tiles::code4(v[i], flash_tiles::S8_MAX / top);
    }
    if (!t) { scales[blockIdx.x] = top / flash_tiles::S8_MAX; }
}

// One launch of gate and up, one of down, over pairs grouped by expert.
struct expert_run {
    mw_item *items;                  // gate's, up's and down's, `capacity` each
    unsigned capacity;
    const uint32_t *count;
    const uint32_t *book;
    const byte *x;                   // S8 rows and scales by token, as encode leaves them
    const float *x_scale;
    const uint32_t *token;           // of a pair
    byte *mid;
    float *mid_scale, *part_scale;
    bf *out;                         // [pair][6144]
};
static cudaError_t run_experts(const expert_run &r, unsigned sms, cudaStream_t st) {
    using namespace flash_tiles;
    static const cudaError_t ready = [] {
        const cudaError_t err = cudaFuncSetAttribute(project<HIDDEN, experts>, cudaFuncAttributeMaxDynamicSharedMemorySize, ring::BYTES);
        return err != cudaSuccess ? err
            : cudaFuncSetAttribute(project<DOWN, experts>, cudaFuncAttributeMaxDynamicSharedMemorySize, ring::BYTES);
    }();
    if (ready != cudaSuccess) { return ready; }
    // The activation is not clamped.
    project<HIDDEN, experts><<<sms, THREADS, ring::BYTES, st>>>(job{r.items, r.items + r.capacity, r.count, r.book, r.x, r.x_scale,
        r.token, r.mid, r.mid_scale, r.part_scale, INFINITY});
    project<DOWN, experts><<<sms, THREADS, ring::BYTES, st>>>(job{r.items + 2 * r.capacity, nullptr, r.count, r.book, r.mid,
        r.mid_scale, nullptr, nullptr, nullptr, nullptr, 0.f, r.out});
    return cudaGetLastError();
}

/* One token's experts, as flash_row runs INTELLECT-4's: books by cp.async,
 * 2,048 weights at a time and AHEAD blocks asked for while one is summed. A
 * row of gate or up takes three blocks, a row of down one. */
namespace one_row {
using namespace flash_row;
enum { BOOKS = 8192 * GLMVQ_VECTOR, ROW_BLOCKS = GLM54_H / BLOCK, HIDDEN_SLOTS = 2 * ROW_BLOCKS };

struct job {
    const byte *record[GLM54_USED];
    const byte *book;
    const float *x;                  // gate's and up's input
    bf *mid;                         // [8][2048]
    const float *shared, *weights;   // the shared expert's output and the routes'
    float *h;
};
struct hidden_room { byte books[BOOKS]; bf x[GLM54_H]; };
struct down_room { byte books[BOOKS]; bf x[GLM54_USED * GLM54_EXPERT_FFN], y[]; };   // `total` rounds y to BF16

// Bytes from gate to up and from up to down, as glm54_record_part has them.
template <uint32_t BITS> constexpr uint64_t PART =
    (GLM54_GVQ_HEAD + 2ull * GLM54_EXPERT_FFN + (uint64_t)GLM54_H * GLM54_EXPERT_FFN / 64 * BITS + GLM54_RECORD_ALIGN - 1) /
    GLM54_RECORD_ALIGN * GLM54_RECORD_ALIGN;

// Block b of projection m, gate, up or down, of a record.
template <uint32_t BITS>
__device__ __forceinline__ piece ask(const byte *record, uint32_t m, uint32_t b) {
    constexpr uint32_t WEIGHTS = GLM54_H * GLM54_EXPERT_FFN;
    const uint32_t rows = m == 2 ? GLM54_H : GLM54_EXPERT_FFN;
    const byte *gain = record + m * PART<BITS> + GLM54_GVQ_HEAD, *low = gain + 2 * rows, *high = low + WEIGHTS / 16 * 3;
    return {glmvq_decode_load<BITS>((const uint32_t *)low + b * 96, (const uint32_t *)high + b * 8),
            ((const __half *)gain)[m == 2 ? b : b / ROW_BLOCKS]};
}

__device__ __forceinline__ float dot(const glmvq_decode_block &b, const byte *book, const bf *x, float sum) {
    #pragma unroll
    for (uint32_t k = 0; k < BLOCK / 256; k++) {
        const uint4 values = *(const uint4 *)(x + k * 256 + (threadIdx.x & 31u) * GLMVQ_VECTOR);
        sum = glmvq_decode_word8<GLMVQ_GAIN_DOT>(((const uint2 *)book)[index(b, k)], values, 1.f, sum);
    }
    return sum;
}

// SwiGLU of gate and up: 8 x 2,048 hidden values. A task is a row of both.
template <uint32_t BITS>
__global__ void __launch_bounds__(THREADS, 1) hidden(job j) {
    extern __shared__ __align__(16) byte room[];
    auto &at = *(hidden_room *)room;
    fetch(at.books, j.book, BOOKS);
    for (uint32_t i = threadIdx.x; i < GLM54_H; i += THREADS) { at.x[i] = __float2bfloat16_rn(j.x[i]); }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    constexpr uint32_t TASKS = GLM54_USED * GLM54_EXPERT_FFN;
    const uint32_t stride = gridDim.x * WARPS;
    const auto next = [&](uint32_t task, uint32_t i) {
        return ask<BITS>(j.record[task / GLM54_EXPERT_FFN], i / ROW_BLOCKS, task % GLM54_EXPERT_FFN * ROW_BLOCKS + i % ROW_BLOCKS);
    };
    uint32_t task = blockIdx.x * WARPS + (threadIdx.x >> 5);
    piece slot[HIDDEN_SLOTS];
    #pragma unroll
    for (uint32_t i = 0; i < AHEAD; i++) { slot[i] = next(task, i); }
    for (; task < TASKS; task += stride) {
        float y[2] = {};
        #pragma unroll
        for (uint32_t i = 0; i < HIDDEN_SLOTS; i++) {
            const uint32_t then = i + AHEAD, of = then < HIDDEN_SLOTS ? task : task + stride;
            if (of < TASKS) { slot[then % HIDDEN_SLOTS] = next(of, then % HIDDEN_SLOTS); }
            float &sum = y[i / ROW_BLOCKS];
            sum = dot(slot[i].index, at.books, at.x + i % ROW_BLOCKS * BLOCK, sum);
            if (i % ROW_BLOCKS == ROW_BLOCKS - 1) { sum = total(sum, slot[i].gain); }
        }
        if (!(threadIdx.x & 31u)) { j.mid[task] = __float2bfloat16_rn(glmvq_swiglu_value<GLMVQ_CLAMP_SILU>(y[0], y[1], INFINITY)); }
    }
}

// h += shared + the hidden values through down, by route weight. Products are dealt as in flash_row::down.
template <uint32_t BITS>
__global__ void __launch_bounds__(THREADS, 1) down(job j) {
    extern __shared__ __align__(16) byte room[];
    auto &at = *(down_room *)room;
    fetch(at.books, j.book, BOOKS);
    fetch(at.x, j.mid, sizeof at.x);
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    const uint32_t rows = (GLM54_H - 1 - blockIdx.x) / gridDim.x + 1, products = rows * GLM54_USED;
    const auto next = [&](uint32_t p) { return ask<BITS>(j.record[p % GLM54_USED], 2, blockIdx.x + p / GLM54_USED * gridDim.x); };
    uint32_t p = threadIdx.x >> 5;
    piece slot[SLOTS];
    #pragma unroll
    for (uint32_t i = 0; i < AHEAD; i++) { slot[i] = next(p + i * WARPS); }
    while (p < products) {
        #pragma unroll
        for (uint32_t i = 0; i < SLOTS && p < products; i++, p += WARPS) {
            if (p + AHEAD * WARPS < products) { slot[(i + AHEAD) % SLOTS] = next(p + AHEAD * WARPS); }
            const float y = total(dot(slot[i].index, at.books, at.x + p % GLM54_USED * GLM54_EXPERT_FFN, 0.f), slot[i].gain);
            if (!(threadIdx.x & 31u)) { at.y[p] = __float2bfloat16_rn(y); }
        }
    }
    __syncthreads();
    if (threadIdx.x >= rows) { return; }
    const uint32_t row = blockIdx.x + threadIdx.x * gridDim.x;
    float sum = 0.f;
    #pragma unroll
    for (uint32_t k = 0; k < GLM54_USED; k++) { sum = fmaf(j.weights[k], __bfloat162float(at.y[threadIdx.x * GLM54_USED + k]), sum); }
    j.h[row] += sum + j.shared[row];
}

template <uint32_t BITS>
static cudaError_t run(const job &j, unsigned sms, cudaStream_t st) {
    // A block's share of down's rows has to fit its shared memory and its threads.
    const unsigned blocks = sms > DOWN_BLOCKS ? sms : (unsigned)DOWN_BLOCKS;
    const unsigned bytes = sizeof(down_room) + ((GLM54_H - 1) / blocks + 1) * GLM54_USED * sizeof(bf);
    static const cudaError_t ready = [&] {
        const cudaError_t err = cudaFuncSetAttribute(hidden<BITS>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(hidden_room));
        return err != cudaSuccess ? err : cudaFuncSetAttribute(down<BITS>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    }();
    if (ready != cudaSuccess) { return ready; }
    hidden<BITS><<<sms, THREADS, sizeof(hidden_room), st>>>(j);
    down<BITS><<<blocks, THREADS, bytes, st>>>(j);
    return cudaGetLastError();
}
}  // namespace one_row

struct trunk_shape { enum { HEADS = GLM54_HEADS, KEY = GLM54_QK, NOPE = GLM54_NOPE, LOOP = 0 }; };
struct loop_shape { enum { HEADS = GLM54_HEADS, KEY = GLM54_QK, NOPE = GLM54_NOPE, LOOP = GLM54_WINDOW }; };

/* Sparse MLA for a few rows, where xing_fa8 would give each row one SM of 48.
 * The selected keys, then with LOOP the row's own window, become a dense BF16
 * matrix; cuBLAS then takes both products on every SM:
 *
 *   mla_keys, mla_query -> S = K Q^T -> mla_softmax -> P K */
enum : unsigned { MLA_SLOTS = GLM54_TOPK + GLM54_WINDOW, MLA_WIDTH = GLM54_LATENT_D + GLM54_ROPE };

struct mla_rows {
    const byte *latent;
    const uint32_t *selected;        // of the row, once it sees more than TOPK
    const byte *own;                 // ring of the row's own window
    unsigned position, shared, slots;
    __device__ __forceinline__ const byte *at(unsigned slot) const {
        if (slot < shared) { return latent + (size_t)(position < GLM54_TOPK ? slot : selected[slot]) * GLM54_LATENT; }
        return own + (size_t)((position - (slot - shared)) % GLM54_WINDOW_ROWS) * GLM54_LATENT;
    }
};

__global__ void mla_keys(bf *out, mla_rows rows) {
    constexpr unsigned WORDS = MLA_WIDTH / 4;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows.slots * WORDS; i += gridDim.x * blockDim.x) {
        const unsigned slot = i / WORDS, w = i % WORDS;
        const byte *row = rows.at(slot);
        uint2 *to = (uint2 *)(out + (size_t)slot * MLA_WIDTH) + w;
        if (w >= GLM54_LATENT_D / 4) {
            *to = ((const uint2 *)(row + GLM54_LATENT_D + 16))[w - GLM54_LATENT_D / 4];
            continue;
        }
        const uint32_t codes = ((const uint32_t *)row)[w];
        const float scale = ((const float *)(row + GLM54_LATENT_D))[w / 32];
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) { ((bf *)to)[k] = __float2bfloat16_rn(xing41::f8(codes >> 8 * k) * scale); }
    }
}

__global__ void mla_query(bf *out, const float *q, const bf *qabs, const float2 *phases) {
    const unsigned h = blockIdx.x, k = threadIdx.x;
    out += (size_t)h * MLA_WIDTH;
    for (unsigned i = k; i < GLM54_LATENT_D; i += blockDim.x) { out[i] = qabs[(size_t)h * GLM54_LATENT_D + i]; }
    if (k >= GLM54_ROPE / 2) { return; }
    const float *pair = q + (size_t)h * GLM54_QK + GLM54_NOPE + 2 * k;
    const float2 turn = phases[k];
    out[GLM54_LATENT_D + 2 * k] = __float2bfloat16_rn(pair[0] * turn.x - pair[1] * turn.y);
    out[GLM54_LATENT_D + 2 * k + 1] = __float2bfloat16_rn(pair[0] * turn.y + pair[1] * turn.x);
}

// A head per block of 256.
__global__ void mla_softmax(bf *out, const float *scores, unsigned slots) {
    __shared__ float parts[8];
    const unsigned t = threadIdx.x, lane = t % 32;
    scores += (size_t)blockIdx.x * slots;
    out += (size_t)blockIdx.x * slots;
    const auto fold = [&](float v, auto op) {
        for (unsigned d = 16; d; d /= 2) { v = op(v, __shfl_xor_sync(~0u, v, d)); }
        if (!lane) { parts[t / 32] = v; }
        __syncthreads();
        v = parts[0];
        for (unsigned w = 1; w < 8; w++) { v = op(v, parts[w]); }
        __syncthreads();
        return v;
    };
    float top = -INFINITY, sum = 0.f;
    for (unsigned i = t; i < slots; i += 256) { top = fmaxf(top, scores[i]); }
    top = fold(top, [](float a, float b) { return fmaxf(a, b); });
    for (unsigned i = t; i < slots; i += 256) { sum += expf(scores[i] - top); }
    sum = fold(sum, [](float a, float b) { return a + b; });
    for (unsigned i = t; i < slots; i += 256) { out[i] = __float2bfloat16_rn(expf(scores[i] - top) / sum); }
}

// att [64][512] of one row: `work` holds the scores, keys, shares and queries.
static cublasStatus_t attend_row(cublasHandle_t blas, const mla_rows &rows, const float *q, const bf *qabs, const float2 *phases,
                                 float *work, bf *att, unsigned sms, cudaStream_t st) {
    const int slots = rows.slots, width = MLA_WIDTH, heads = GLM54_HEADS;
    bf *keys = (bf *)(work + (size_t)heads * MLA_SLOTS), *share = keys + (size_t)MLA_SLOTS * width;
    bf *query = share + (size_t)heads * MLA_SLOTS;
    mla_keys<<<4 * sms, 256, 0, st>>>(keys, rows);
    mla_query<<<heads, 128, 0, st>>>(query, q, qabs, phases);
    const float scale = MLA_SCALE, one = 1.f, zero = 0.f;
    const cublasStatus_t scored = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, slots, heads, width, &scale, keys, CUDA_R_16BF, width,
        query, CUDA_R_16BF, width, &zero, work, CUDA_R_32F, slots, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (scored != CUBLAS_STATUS_SUCCESS) { return scored; }
    mla_softmax<<<heads, 256, 0, st>>>(share, work, slots);
    return cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, GLM54_LATENT_D, heads, slots, &one, keys, CUDA_R_16BF, width, share,
        CUDA_R_16BF, slots, &zero, att, CUDA_R_16BF, GLM54_LATENT_D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

} // namespace glm54
#endif
