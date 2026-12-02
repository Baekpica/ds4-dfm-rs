#ifndef DS4_XING41_KERNELS_CUH
#define DS4_XING41_KERNELS_CUH
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>
#include "../ds4_xing41.h"
#include "q4_k.cuh"

namespace xing41 {
using byte = uint8_t;
using bf = __nv_bfloat16;

__device__ inline float warp_sum(float x) {
    for (int s = 16; s; s /= 2)
        x += __shfl_down_sync(0xffffffff, x, s);
    return x;
}

// The first top-k positions attend to the entire causal prefix and have no index list.
__global__ void selected_bits(uint32_t *mask, const uint32_t *indices, unsigned pos, unsigned words) {
    const unsigned r = blockIdx.x;
    uint32_t *bits = mask + (size_t)r * words;
    const bool dense = pos + r < XING_TOPK;
    for (unsigned i = threadIdx.x; i < words; i += blockDim.x) { bits[i] = dense ? UINT32_MAX : 0; }
    if (dense) { return; }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < XING_TOPK; i += blockDim.x) {
        const unsigned key = indices[(size_t)r * XING_TOPK + i];
        atomicOr(bits + key / 32, 1u << (key & 31));
    }
}

// One 256-thread CTA for each independent norm. Supports out==input.
template <typename Norm>
__global__ void rms(float *out, const float *input, const Norm *weight, unsigned n, float eps,
                    unsigned input_stride = 0, unsigned output_stride = 0) {
    input += size_t(blockIdx.x) * input_stride;
    out += size_t(blockIdx.x) * output_stride;
    __shared__ float sum[256];
    const unsigned i = threadIdx.x;
    float a = 0;
    for (unsigned j = i; j < n; j += 256)
        a = fmaf(input[j], input[j], a);
    sum[i] = a;
    __syncthreads();
    for (unsigned d = 128; d; d /= 2) {
        if (i < d)
            sum[i] += sum[i + d];
        __syncthreads();
    }
    const float inv = rsqrtf(sum[0] / n + eps);
    for (unsigned j = i; j < n; j += 256)
        out[j] = input[j] * inv * float(weight[j]);
}

__device__ inline float q8(const byte *w, size_t i) {
    const byte *block = w + i / 32 * 34;
    return __half2float(*reinterpret_cast<const __half *>(block)) *
           float(reinterpret_cast<const int8_t *>(block + 2)[i % 32]);
}
// Weight i of a row-major Q8_0 or Q4_K matrix (XING_Q8_0, XING_Q4_K).
__device__ inline float quant(const byte *w, size_t i, unsigned type) {
    if (type == XING_Q4_K) { return ds4_q4_k_value(w + i / DS4_Q4_K_BLOCK * DS4_Q4_K_BYTES, i % DS4_Q4_K_BLOCK); }
    return q8(w, i);
}
__global__ void bf16_weights(bf *out, const byte *w, unsigned type) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    out[i] = __float2bfloat16_rn(quant(w, i, type));
}

// Typed weight reads, FP32 accumulator and residual path as in the portable oracle.
template <typename W>
__global__ void matvec(float *out, const W *w, const float *x, unsigned m, unsigned k, unsigned type = XING_Q8_0) {
    x += size_t(blockIdx.y) * k;
    out += size_t(blockIdx.y) * m;
    const unsigned lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= m)
        return;
    float acc = 0;
    for (unsigned j = lane; j < k; j += 32) {
        const size_t slot = size_t(row) * k + j;
        float value;
        if constexpr (std::is_same<W, byte>::value)
            value = quant(w, slot, type);
        else
            value = float(w[slot]);
        acc = fmaf(x[j], value, acc);
    }
    acc = warp_sum(acc);
    if (!lane)
        out[row] = acc;
}
// BF16 or F32 rows with K % 256 == 0: one 16-byte weight load per lane and step.
template <typename W> __global__ void matvec16(float *out, const W *w, const float *x, unsigned m, unsigned k) {
    constexpr unsigned per = 16 / sizeof(W);
    x += size_t(blockIdx.y) * k;
    out += size_t(blockIdx.y) * m;
    const unsigned lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= m)
        return;
    float acc = 0;
    for (unsigned j = lane * per; j < k; j += 32 * per) {
        const uint4 packed = *reinterpret_cast<const uint4 *>(w + size_t(row) * k + j);
        const W *v = reinterpret_cast<const W *>(&packed);
#pragma unroll
        for (unsigned e = 0; e < per; ++e)
            acc = fmaf(x[j + e], float(v[e]), acc);
    }
    acc = warp_sum(acc);
    if (!lane)
        out[row] = acc;
}
__global__ void embed(float *x, const bf *w, unsigned count = XING_H) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < count) { x[j] = float(w[j]); }
}
__global__ void add(float *x, const float *y, unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n)
        x[j] += y[j];
}
__global__ void swiglu(float *gate, const float *up, unsigned n) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n)
        gate[j] = (gate[j] / (1.f + expf(-gate[j]))) * up[j];
}

// YaRN x32, base 100000, correction interval [14,24] from config.json.
__device__ inline float2 yarn_phase(unsigned j, unsigned pos) {
    const double ramp = fmin(1., fmax(0., (double(j) - 14.) / 10.));
    const double f = pow(100000., -double(j) / 32.) * (1. - ramp + ramp / 32.);
    double sine, cosine;
    sincos(f * pos, &sine, &cosine);
    return make_float2(float(cosine), float(sine));
}
__global__ void rope_phases(float2 *out, unsigned pos) {
    out[blockIdx.x * 32 + threadIdx.x] = yarn_phase(threadIdx.x, pos + blockIdx.x);
}
__global__ void rope(float *x, unsigned stride, unsigned pos, bool half_split, unsigned row_stride = 0,
                     const float2 *phases = nullptr) {
    const unsigned j = threadIdx.x, row = blockIdx.y;
    x += size_t(row) * row_stride + size_t(blockIdx.x) * stride;
    const unsigned l = half_split ? j : 2 * j, r = half_split ? j + 32 : 2 * j + 1;
    const float2 cs = phases ? phases[row * 32 + j] : yarn_phase(j, pos + row);
    const float a = x[l], b = x[r];
    x[l] = a * cs.x - b * cs.y;
    x[r] = a * cs.y + b * cs.x;
}

__global__ void index_norm(float *key, const float *w, const float *b) {
    key += blockIdx.x * 128;
    __shared__ float v[128];
    const unsigned i = threadIdx.x;
    const float x = key[i];
    v[i] = x;
    __syncthreads();
    for (int d = 64; d; d /= 2) {
        if (i < (unsigned)d)
            v[i] += v[i + d];
        __syncthreads();
    }
    const float z = x - v[0] / 128.f;
    __syncthreads();
    v[i] = z * z;
    __syncthreads();
    for (int d = 64; d; d /= 2) {
        if (i < (unsigned)d)
            v[i] += v[i + d];
        __syncthreads();
    }
    key[i] = z * rsqrtf(v[0] / 128.f + 1e-6f) * w[i] + b[i];
}

__device__ inline float block_scale(float x, float *work) {
    const unsigned i = threadIdx.x;
    work[i] = fabsf(x);
    __syncthreads();
    for (int d = 64; d; d /= 2) {
        if (i < (unsigned)d)
            work[i] = fmaxf(work[i], work[i + d]);
        __syncthreads();
    }
    return fmaxf(work[0], 1e-4f) / 448.f;
}

// 128 E4M3FN codes plus one exact float scale (key). For queries the same scaled codes
// can be unpacked in registers; no change of scale convention at the scoring boundary.
// ROPE turns dims j and j + 32 (j < 32) first, as rope(half_split = true) on row blockIdx.y.
template<bool FOLD = false, bool ROPE = false>
__global__ void index_pack(byte *out, const float *input, float *weights = nullptr, const float2 *phases = nullptr,
                           unsigned pos = 0) {
    __shared__ float v[128];
    const unsigned i = threadIdx.x;
    const unsigned h = blockIdx.y * gridDim.x + blockIdx.x;
    float x = input[h * 128 + i];
    if constexpr (ROPE) {
        const unsigned j = i & 31u;
        const float2 cs = phases ? phases[blockIdx.y * 32 + j] : yarn_phase(j, pos + blockIdx.y);
        const float other = i < 64 ? input[h * 128 + (i ^ 32u)] : 0.f;
        if (i < 32) {
            x = x * cs.x - other * cs.y;
        } else if (i < 64) {
            x = other * cs.y + x * cs.x;
        }
    }
    for (int d = 1; d < 128; d *= 2) {
        v[i] = x;
        __syncthreads();
        const float other = v[i ^ d];
        __syncthreads();
        x = (i & d) ? other - x : x + other;
    }
    x *= 0.08838834764831845f;
    const float s = block_scale(x, v);
    out += h * (FOLD ? 128 : 132);
    out[i] = __nv_fp8_e4m3(x / s).__x;
    if (!i) {
        if constexpr (FOLD) { weights[h] *= s * (1.f / sqrtf(64.f * 128.f)); }
        else { *reinterpret_cast<float *>(out + 128) = s; }
    }
}

__global__ void latent_pack(byte *out, const float *kv) {
    __shared__ float v[128];
    const unsigned i = threadIdx.x, group = blockIdx.x;
    kv += blockIdx.y * 576;
    out += blockIdx.y * 656;
    const float x = kv[group * 128 + i], s = block_scale(x, v);
    out[group * 128 + i] = __nv_fp8_e4m3(x / s).__x;
    if (!i)
        reinterpret_cast<float *>(out + 512)[group] = s;
    if (!group && i < 64)
        reinterpret_cast<bf *>(out + 528)[i] = __float2bfloat16_rn(kv[512 + i]);
}
__device__ inline float f8(byte u) {
    __nv_fp8_e4m3 t;
    t.__x = u;
    return float(t);
}
__device__ inline float latent(const byte *p, unsigned k) {
    return f8(p[k]) * reinterpret_cast<const float *>(p + 512)[k / 128];
}
__global__ void index_scores(float *scores, const byte *query, const byte *keys, const float *weights, unsigned n) {
    // One warp scores one key against 64 index heads. FP32 ReLU precedes the signed head weight.
    const unsigned key = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (key >= n)
        return;
    const byte *k = keys + size_t(key) * 132;
    float a = 0;
    for (unsigned h = 0; h < 64; ++h) {
        const byte *q = query + h * 132;
        float s = 0;
        for (unsigned j = lane; j < 128; j += 32)
            s = fmaf(f8(k[j]), f8(q[j]), s);
        s = warp_sum(s);
        if (!lane)
            a += fmaxf(0, s) * (*reinterpret_cast<const float *>(q + 128)) * weights[h];
    }
    if (!lane)
        scores[key] = a * (*reinterpret_cast<const float *>(k + 128)) * (1.f / sqrtf(64.f * 128.f));
}

__global__ void consecutive(uint32_t *ids, unsigned n) {
    const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n)
        ids[i] = i;
}
// Wkv_b [heads,128+128,512]. Consume its K projection transposed and V projection as stored.
__global__ void absorb(float *lat, const float *q, const byte *w, unsigned type) {
    const unsigned h = blockIdx.y, k = blockIdx.x * 128 + threadIdx.x;
    float sum = 0;
    for (unsigned j = 0; j < 128; ++j)
        sum = fmaf(quant(w, (size_t(h) * 256 + j) * 512 + k, type), q[h * 192 + j], sum);
    lat[h * 512 + k] = sum;
}
__global__ void value_proj(float *v, const float *lat, const byte *w, unsigned type) {
    const unsigned h = blockIdx.y, r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float sum = 0;
    for (unsigned k = lane; k < 512; k += 32)
        sum = fmaf(quant(w, (size_t(h) * 256 + 128 + r) * 512 + k, type), lat[h * 512 + k], sum);
    sum = warp_sum(sum);
    if (!lane)
        v[h * 128 + r] = sum;
}
// Sixteen Q4_K weights j0..j0+15 of one block (j0 % 16 == 0) share a scale:
// weight e = a * code(e) - b with a = d * scale and b = dmin * min.
struct q4k16 {
    float a, b;
    uint4 codes;
    bool high;
};
__device__ inline q4k16 q4k_slice(const byte *block, unsigned j0) {
    const unsigned group = j0 / 32;
    const byte *s = block + 4;
    const unsigned scale = group < 4 ? s[group] & 63u : (s[group + 4] & 15u) | ((s[group - 4] >> 6) << 4);
    const unsigned min = group < 4 ? s[group + 4] & 63u : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
    const __half2 dm = *reinterpret_cast<const __half2 *>(block);
    return {__low2float(dm) * scale, __high2float(dm) * min,
            *reinterpret_cast<const uint4 *>(block + 16 + group / 2 * 32 + j0 % 32), (group & 1) != 0};
}
__device__ inline float q4k_code(const q4k16 &w, unsigned e) {
    const unsigned byte = (&w.codes.x)[e / 4] >> (8 * (e % 4)) & 255u;
    return float(w.high ? byte >> 4 : byte & 15u);
}
// Q4_K W_UK: warp w sums key rows 16w..16w+15 of one head, lane L owns latent columns 16L..16L+15.
__global__ void __launch_bounds__(256) absorb_q4k(float *lat, const float *q, const byte *w) {
    __shared__ float part[8][512];
    const unsigned h = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, k0 = lane * 16;
    float acc[16] = {};
#pragma unroll
    for (unsigned r = 0; r < 16; ++r) {
        const unsigned j = warp * 16 + r;
        const q4k16 v = q4k_slice(w + ((size_t(h) * 256 + j) * 2 + k0 / 256) * DS4_Q4_K_BYTES, k0 % 256);
        const float x = q[h * 192 + j];
#pragma unroll
        for (unsigned e = 0; e < 16; ++e)
            acc[e] = fmaf(fmaf(v.a, q4k_code(v, e), -v.b), x, acc[e]);
    }
#pragma unroll
    for (unsigned e = 0; e < 16; ++e)
        part[warp][k0 + e] = acc[e];
    __syncthreads();
    for (unsigned k = threadIdx.x; k < 512; k += 256) {
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            sum += part[i][k];
        lat[h * 512 + k] = sum;
    }
}
// Q4_K W_UV: one warp per value row, lane L owns latent columns 16L..16L+15.
__global__ void value_q4k(float *v, const float *lat, const byte *w) {
    const unsigned h = blockIdx.y, r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, k0 = lane * 16;
    const q4k16 s = q4k_slice(w + ((size_t(h) * 256 + 128 + r) * 2 + k0 / 256) * DS4_Q4_K_BYTES, k0 % 256);
    const float4 *x = reinterpret_cast<const float4 *>(lat + h * 512 + k0);
    float sum = 0;
#pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
        const float4 t = x[c];
        sum = fmaf(fmaf(s.a, q4k_code(s, 4 * c), -s.b), t.x, sum);
        sum = fmaf(fmaf(s.a, q4k_code(s, 4 * c + 1), -s.b), t.y, sum);
        sum = fmaf(fmaf(s.a, q4k_code(s, 4 * c + 2), -s.b), t.z, sum);
        sum = fmaf(fmaf(s.a, q4k_code(s, 4 * c + 3), -s.b), t.w, sum);
    }
    sum = warp_sum(sum);
    if (!lane)
        v[h * 128 + r] = sum;
}
__global__ void gather(byte *rows, const byte *pool, const uint32_t *ids, unsigned hot, unsigned oldest) {
    unsigned i = blockIdx.x, t = ids[i];
    if (t < oldest)
        return; // the caller populated this row in the staging buffer
    const uint32_t *p = reinterpret_cast<const uint32_t *>(pool) + size_t(t % hot) * 164;
    uint32_t *o = reinterpret_cast<uint32_t *>(rows) + size_t(i) * 164;
    for (unsigned j = threadIdx.x; j < 164; j += blockDim.x)
        o[j] = p[j];
}
// YaRN factor 32 and mscale_all_dim 1 from the released configuration.
constexpr float mla_scale = 0.13086079996295005f;
__global__ void mla_scores(float *scores, const byte *rows, const float *ql, const float *q, unsigned n) {
    const unsigned i = blockIdx.x * 8 + threadIdx.x / 32, h = blockIdx.y, lane = threadIdx.x % 32;
    if (i >= n)
        return;
    const byte *row = rows + size_t(i) * 656;
    float s = 0;
    for (unsigned k = lane; k < 512; k += 32)
        s = fmaf(ql[h * 512 + k], latent(row, k), s);
    for (unsigned k = lane; k < 64; k += 32)
        s = fmaf(q[h * 192 + 128 + k], float(reinterpret_cast<const bf *>(row + 528)[k]), s);
    s = warp_sum(s);
    if (!lane)
        scores[h * n + i] = s * mla_scale;
}
__global__ void softmax(float *scores, unsigned n) {
    scores += size_t(blockIdx.x) * n;
    const unsigned t = threadIdx.x;
    __shared__ float v[256];
    float maximum = -INFINITY;
    for (unsigned i = t; i < n; i += 256)
        maximum = fmaxf(maximum, scores[i]);
    v[t] = maximum;
    __syncthreads();
    for (int k = 128; k; k /= 2) {
        if (t < (unsigned)k)
            v[t] = fmaxf(v[t], v[t + k]);
        __syncthreads();
    }
    maximum = v[0];
    __syncthreads();
    float sum = 0;
    for (unsigned i = t; i < n; i += 256) {
        scores[i] = expf(scores[i] - maximum);
        sum += scores[i];
    }
    v[t] = sum;
    __syncthreads();
    for (int k = 128; k; k /= 2) {
        if (t < (unsigned)k)
            v[t] += v[t + k];
        __syncthreads();
    }
    for (unsigned i = t; i < n; i += 256)
        scores[i] /= v[0];
}
__global__ void attend(float *out, const byte *rows, const float *scores, unsigned n) {
    const unsigned h = blockIdx.y, k = blockIdx.x * 128 + threadIdx.x;
    float sum = 0;
    for (unsigned i = 0; i < n; ++i)
        sum = fmaf(scores[h * n + i], latent(rows + size_t(i) * 656, k), sum);
    out[h * 512 + k] = sum;
}

__global__ void route(uint32_t *ids, float *weight, const float *logits, const float *bias) {
    ids += blockIdx.x * XING_USED;
    weight += blockIdx.x * XING_USED;
    logits += blockIdx.x * XING_EXPERTS;
    // 256 source sigmoid scores. The correction bias selects IDs only.
    __shared__ float s[256], rank[256];
    __shared__ unsigned top[XING_USED];
    const unsigned i = threadIdx.x;
    s[i] = 1.f / (1.f + expf(-logits[i]));
    const float r = s[i] + bias[i];
    rank[i] = r == r ? r : -INFINITY;
    __syncthreads();
    // Each expert finds its place: higher rank first, ties to the lower ID (a serial argmax's order).
    unsigned place = 0;
    for (unsigned j = 0; j < XING_EXPERTS; ++j)
        place += rank[j] > rank[i] || (rank[j] == rank[i] && j < i);
    if (place < XING_USED)
        top[place] = i;
    __syncthreads();
    if (!i) {
        float total = 0;
        for (unsigned k = 0; k < XING_USED; ++k)
            total += s[top[k]];
        for (unsigned k = 0; k < XING_USED; ++k) {
            ids[k] = top[k];
            weight[k] = s[top[k]] * (2.5f / (total + 1e-20f));
        }
    }
}
struct expert {
    const byte *slot[6]; // Gate, up and down, then their three residuals.
};
template <unsigned P>
__global__ void vq_dot(float *out, const float *x, const expert *table, const uint32_t *ids, const byte *book,
                       const byte *rbook) {
    constexpr unsigned cols = P == 2 ? 2048 : 4096, rows = P == 2 ? 4096 : 2048;
    const unsigned r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, slot = blockIdx.y;
    const expert &e = table[ids[slot]];
    const byte *b = e.slot[P], *res = e.slot[P + 3] + 128;
    // The Rust reader and native binder require canonical R13 geometry.
    constexpr unsigned header = 128, gain_bytes = 2 * rows, low_bytes = rows * cols * 3 / 16;
    const float gain = float(reinterpret_cast<const __half *>(b + header)[r]);
    const byte *low = b + header + gain_bytes, *hi = low + low_bytes;
    x += P == 2 ? slot * cols : 0;
    float sum = 0;
    for (unsigned j = lane; j < cols / 8; j += 32) {
        const unsigned k = r * (cols / 8) + j;
        const byte *p = low + 3 * (k / 2);
        unsigned id = (k & 1) ? (unsigned(p[1]) >> 4 | unsigned(p[2]) << 4) : (p[0] | (p[1] & 15) << 8);
        id |= unsigned((hi[k / 8] >> (k % 8)) & 1) << 12;
        for (unsigned v = 0; v < 8; ++v) {
            const float value = gain * (f8(book[id * 8 + v]) + f8(rbook[unsigned(res[k]) * 8 + v]));
            sum = fmaf(x[j * 8 + v], value, sum);
        }
    }
    sum = warp_sum(sum);
    if (!lane)
        out[slot * rows + r] = sum;
}
__global__ void combine(float *h, const float *shared, const float *parts, const float *p) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    float v = 0;
    for (unsigned k = 0; k < 8; ++k)
        v = fmaf(p[k], parts[k * 4096 + i], v);
    h[i] += v + shared[i];
}
} // namespace xing41
#endif
