/* HYV4FlashHyperConnection, Engram and attention, Transformers c2ec8505.
 * All leaf launches run on the calling graph's stream. */
#include "ds4_hy4.h"
#include "cuda/hy4_moe.cuh"
#include "cuda/axk2_topk.cuh"
#include <cub/block/block_radix_sort.cuh>

namespace hy4 {
using bf16 = __nv_bfloat16;
__device__ inline float bf(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float e4m3(uint8_t x) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3)));
}
__device__ inline float warp_sum(float x) {
    for (int d = 16; d; d /= 2) {
        x += __shfl_xor_sync(0xffffffffu, x, d);
    }
    return x;
}
__device__ inline float sum(float x) {
    __shared__ float partial[32];
    x = warp_sum(x);
    if (!(threadIdx.x & 31)) {
        partial[threadIdx.x >> 5] = x;
    }
    __syncthreads();
    x = warp_sum((threadIdx.x & 31) < blockDim.x / 32 ? partial[threadIdx.x & 31] : 0.f);
    __syncthreads();
    return x;
}
__device__ inline float max_block(float x) {
    __shared__ float partial[32];
    for (int d = 16; d; d /= 2) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
    }
    if (!(threadIdx.x & 31)) {
        partial[threadIdx.x >> 5] = x;
    }
    __syncthreads();
    x = (threadIdx.x & 31) < blockDim.x / 32 ? partial[threadIdx.x & 31] : -INFINITY;
    for (int d = 16; d; d /= 2) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
    }
    __syncthreads();
    return x;
}

__global__ void embed(float *streams, const bf16 *input) {
    const uint32_t row = blockIdx.y, stream = blockIdx.x;
    for (unsigned d = threadIdx.x; d < 3072; d += blockDim.x) {
        streams[(row * 4 + stream) * 3072 + d] = __bfloat162float(input[row * 3072 + d]);
    }
}

__global__ void hc(float *out, float *post, const float *streams, const float *mix, const float *scale,
                   const float *base) {
    const uint32_t row = blockIdx.x;
    const float *x = streams + row * 12288;
    float sq = 0;
    for (unsigned d = threadIdx.x; d < 12288; d += blockDim.x) {
        sq += x[d] * x[d];
    }
    const float inv = rsqrtf(sum(sq) / 12288.f + 1e-5f);
    __shared__ float pre[4];
    if (threadIdx.x < 4) {
        const uint32_t c = threadIdx.x, i = row * (post ? 8 : 4) + c;
        pre[c] = sigmoid(mix[i] * inv * scale[0] + base[c]) + 1e-6f;
        if (post) {
            post[row * 4 + c] = 2.f * sigmoid(mix[i + 4] * inv * scale[1] + base[c + 4]) + 1e-6f;
        }
    }
    __syncthreads();
    for (unsigned d = threadIdx.x; d < 3072; d += blockDim.x) {
        float v = 0;
        for (unsigned c = 0; c < 4; c++) {
            v += x[c * 3072 + d] * pre[c];
        }
        out[row * 3072 + d] = bf(v);
    }
}
/* The preceding branch's residual (when `branch` is set), the iHC mix with
 * exact F32 dots (decode's GEMV arithmetic, not prefill's TF32 GEMM), its
 * combine and the next RMSNorm in one pass. Thread t owns stream values
 * t + 256k, which are all four streams of columns t + 256j, so the combine
 * and the norm stay in registers; their sums keep hc's and the RMSNorm's
 * orders. post is read for the residual before the new weights land. */
template <bool RESIDUAL>
__global__ void __launch_bounds__(256) hc_step(float *streams, float *post, const float *branch, const float *fn,
                                               const float *scale, const float *base, const float *norm_w,
                                               float *norm, bf16 *norm_bf16) {
    const uint32_t row = blockIdx.x, t = threadIdx.x;
    float *x = streams + (uint64_t)row * 12288;
    float v[48];
    #pragma unroll
    for (uint32_t k = 0; k < 48; k++) {
        float s = x[t + 256 * k];
        if constexpr (RESIDUAL) {
            s = bf(s + post[row * 4 + k / 12] * branch[(uint64_t)row * 3072 + t + 256 * (k % 12)]);
            x[t + 256 * k] = s;
        }
        v[k] = s;
    }
    float sq = 0, mix[8] = {};
    #pragma unroll
    for (uint32_t k = 0; k < 48; k++) {
        sq += v[k] * v[k];
        #pragma unroll
        for (uint32_t c = 0; c < 8; c++) {
            mix[c] += v[k] * fn[c * 12288 + t + 256 * k];
        }
    }
    const float inv = rsqrtf(sum(sq) / 12288.f + 1e-5f);
    #pragma unroll
    for (uint32_t c = 0; c < 8; c++) {
        mix[c] = sum(mix[c]);
    }
    __shared__ float pre[4];
    if (t < 4) {
        pre[t] = sigmoid(mix[t] * inv * scale[0] + base[t]) + 1e-6f;
        post[row * 4 + t] = 2.f * sigmoid(mix[t + 4] * inv * scale[1] + base[t + 4]) + 1e-6f;
    }
    __syncthreads();
    float o[12], ss = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 12; j++) {
        float a = 0;
        #pragma unroll
        for (uint32_t c = 0; c < 4; c++) {
            a += v[12 * c + j] * pre[c];
        }
        o[j] = bf(a);
        ss += o[j] * o[j];
    }
    __shared__ float partial[256];
    partial[t] = ss;
    __syncthreads();
    for (uint32_t stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) {
            partial[t] += partial[t + stride];
        }
        __syncthreads();
    }
    const float sc = rsqrtf(partial[0] / 3072.f + 1e-5f);
    #pragma unroll
    for (uint32_t j = 0; j < 12; j++) {
        const uint32_t d = t + 256 * j;
        const float y = bf(o[j] * sc * norm_w[d]);
        norm[(uint64_t)row * 3072 + d] = y;
        if (norm_bf16) {
            norm_bf16[(uint64_t)row * 3072 + d] = __float2bfloat16_rn(y);
        }
    }
}
/* q * sigmoid(gate) in place (solar_sigmoid_gate's expression) and the
 * attn_output GEMM's Q8_0 operand: 144-byte blocks of four F32 scales and
 * 128 int8, block (k / 128) * rows + row, with quantize_mmq_q8_1<D4>'s lane
 * mapping, shuffles and rounding. */
template <bool KEEP>
__global__ void gate_q8(float *q, const float *gate, uint8_t *out, unsigned width, unsigned rows) {
    const unsigned col = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (col >= width) {
        return;
    }
    const unsigned row = blockIdx.x;
    float4 *qp = (float4 *)(q + (uint64_t)row * width + col);
    const float4 x = *qp, g = *(const float4 *)(gate + (uint64_t)row * width + col);
    const float4 v = make_float4(x.x / (1.0f + expf(-g.x)), x.y / (1.0f + expf(-g.y)), x.z / (1.0f + expf(-g.z)),
                                 x.w / (1.0f + expf(-g.w)));
    if constexpr (KEEP) { *qp = v; }
    float amax = fabsf(v.x);
    amax = fmaxf(amax, fabsf(v.y));
    amax = fmaxf(amax, fabsf(v.z));
    amax = fmaxf(amax, fabsf(v.w));
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
    }
    const float d_inv = 127.0f / amax;
    char4 c;
    c.x = roundf(v.x * d_inv);
    c.y = roundf(v.y * d_inv);
    c.z = roundf(v.z * d_inv);
    c.w = roundf(v.w * d_inv);
    uint8_t *block = out + ((uint64_t)(col / 128) * rows + row) * 144;
    ((char4 *)(block + 16))[(col % 128) / 4] = c;
    if (col % 32 == 0) {
        ((float *)block)[(col % 128) / 32] = 1.0f / d_inv;
    }
}
// A few rows of RMSNorm. Load once and finish the 256-way sum inside the first warp.
template <unsigned WIDTH>
__global__ void small_norm(float *out, const float *x, const float *w) {
    constexpr unsigned items = WIDTH / 256;
    const unsigned base = blockIdx.x * WIDTH, t = threadIdx.x;
    float v[items], sq = 0;
    #pragma unroll
    for (unsigned i = 0; i < items; i++) {
        v[i] = x[base + t + i * 256];
        sq += v[i] * v[i];
    }
    __shared__ float partial[256];
    partial[t] = sq;
    __syncthreads();
    if (t < 128) { partial[t] += partial[t + 128]; }
    __syncthreads();
    if (t < 64) { partial[t] += partial[t + 64]; }
    __syncthreads();
    if (t < 32) {
        float sum = partial[t] + partial[t + 32];
        for (int d = 16; d; d >>= 1) { sum += __shfl_down_sync(0xffffffffu, sum, d); }
        if (!t) { partial[0] = rsqrtf(sum / WIDTH + 1e-5f); }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < items; i++) {
        const unsigned d = t + i * 256;
        out[base + d] = bf(v[i] * partial[0] * w[d]);
    }
}

// One block for each pre/post coefficient. Unroll the four 3072-wide streams.
__global__ void mix_row(float *mix, const float *streams, const float *fn) {
    constexpr uint32_t width = 4 * 3072;
    float v = 0;
    #pragma unroll
    for (uint32_t i = threadIdx.x; i < width; i += 256) {
        v += streams[i] * fn[blockIdx.x * width + i];
    }
    v = block_reduce_sum_256(v);
    if (!threadIdx.x) { mix[blockIdx.x] = v; }
}

__global__ void residual(float *streams, const float *branch, const float *post) {
    const uint32_t row = blockIdx.y, c = blockIdx.x, i = row * 4 + c;
    for (unsigned d = blockIdx.z * blockDim.x + threadIdx.x; d < 3072; d += gridDim.z * blockDim.x) {
        streams[i * 3072 + d] = bf(streams[i * 3072 + d] + post[i] * branch[row * 3072 + d]);
    }
}

__global__ void unpack(float *out, const uint8_t *records, const float *norm) {
    const unsigned h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const uint8_t *p = records + (row * 16 + h) * 98;
    const float x = d < 96 ? bf(e4m3(p[d]) * __bfloat162float(*(const bf16 *)(p + 96))) : 0;
    // nn.RMSNorm(eps=None) uses the FP32 opmath epsilon for BF16 inputs.
    const float inv = rsqrtf(sum(x * x) / 96.f + 0x1p-23f);
    if (d < 96) {
        out[(row * 16 + h) * 96 + d] = bf(bf(x * inv) * norm[h * 96 + d]);
    }
}
// Hy4.1 rows are the checkpoint's BF16 values; its reference rounds once, after the weight.
__global__ void unpack_bf16(float *out, const bf16 *records, const float *norm) {
    const unsigned h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const float x = d < 96 ? __bfloat162float(records[(row * 16 + h) * 96 + d]) : 0;
    const float inv = rsqrtf(sum(x * x) / 96.f + 0x1p-23f);
    if (d < 96) {
        out[(row * 16 + h) * 96 + d] = bf(x * inv * norm[h * 96 + d]);
    }
}
__global__ void engram(float *streams, const float *kv, const int *ids, const float *bias, const float *wk,
                       const float *wq, const float *gamma, const float *scales) {
    const uint32_t row = blockIdx.y, c = blockIdx.x;
    if (ids[row] == 120002 || ids[row] == 120120 || ids[row] == 120124) {
        return;
    }
    float *x = streams + (row * 4 + c) * 3072;
    const float *k = kv + (row * 5 + c) * 3072, *v = kv + (row * 5 + 4) * 3072;
    float kk = 0, qq = 0, vv = 0;
    for (unsigned d = threadIdx.x; d < 3072; d += blockDim.x) {
        const float key = bf(k[d] + bias[c * 3072 + d]), value = bf(v[d] + bias[4 * 3072 + d]);
        kk += key * key;
        qq += x[d] * x[d];
        vv += value * value;
    }
    const float ik = rsqrtf(sum(kk) / 3072.f + 0x1p-23f);
    const float iq = rsqrtf(sum(qq) / 3072.f + 0x1p-23f);
    const float iv = rsqrtf(sum(vv) / 3072.f + 0x1p-23f);
    float dot = 0;
    for (unsigned d = threadIdx.x; d < 3072; d += blockDim.x) {
        float key = bf(bf(bf(k[d] + bias[c * 3072 + d]) * ik) * wk[c * 3072 + d]);
        float query = bf(bf(x[d] * iq) * wq[c * 3072 + d]);
        dot += bf(key * query);
    }
    dot = bf(bf(sum(dot)) * rsqrtf(3072.f));
    const float gate = dot == 0.f ? .5f : bf(sigmoid(copysignf(bf(sqrtf(fmaxf(fabsf(dot), 1e-6f))), dot)));
    for (unsigned d = threadIdx.x; d < 3072; d += blockDim.x) {
        const float signal = bf(gamma[d] * bf(bf(v[d] + bias[4 * 3072 + d]) * iv));
        x[d] = bf(x[d] + bf(bf(gate * signal) + bf(scales[c * 3072 + d] * signal)));
    }
}
__global__ void swiglu(float *out, const float *gate, const float *up, uint32_t n, float limit) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = fminf(bf(gate[i]), limit), u = fmaxf(-limit, fminf(bf(up[i]), limit));
        out[i] = bf(bf(g * sigmoid(g)) * u);
    }
}
template <typename T> __global__ void moe_sum(float *out, const T *down, const float *weights) {
    const uint32_t r = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= 1536) {
        return;
    }
    // Non-finite expert rows read as zero, so the down MMQ skips its scrub.
    float v = 0;
    for (unsigned e = 0; e < 16; e++) {
        const float x = (float)down[(r * 16 + e) * 1536 + d];
        v += bf(isfinite(x) ? x : 0.f) * weights[r * 16 + e];
    }
    out[r * 1536 + d] = bf(v);
}

__device__ inline void rotate(float &a, float &b, unsigned f, const int *position, float theta) {
    const unsigned axis = f < 30 ? f % 3 : 0;
    const float angle = position[axis] * powf(theta, -float(f) / 32.f);
    float s, c;
    sincosf(angle, &s, &c);
    const float x = bf(a), y = bf(b);
    s = bf(s);
    c = bf(c);
    a = bf(x * c - y * s);
    b = bf(y * c + x * s);
}
__global__ void rope(float *x, const int *positions, unsigned heads, unsigned stride, unsigned tail,
                     float theta) {
    const uint32_t r = blockIdx.y, h = blockIdx.x, f = threadIdx.x;
    float *p = x + (r * heads + h) * stride + tail + 2 * f;
    float a = p[0], b = p[1];
    rotate(a, b, f, positions + 3 * r, theta);
    p[0] = a;
    p[1] = b;
}
__global__ void store(void *latent, bf16 *rope, const float *raw, const float *w, unsigned cap,
                      unsigned pos, bool fp8) {
    const unsigned r = blockIdx.x, slot = (pos + r) % cap, d = threadIdx.x;
    const float *p = raw + r * 576;
    const float a = bf(p[d]), b = bf(p[256 + d]);
    const float inv = rsqrtf(sum(a * a + b * b) / 512.f + 1e-5f);
    const float v0 = bf(w[d] * bf(a * inv)), v1 = bf(w[d + 256] * bf(b * inv));
    if (fp8) {
        const int e = l31_latent_exp(max_block(fmaxf(fabsf(v0), fabsf(v1))));
        const float scale = l31_pow2(-e);
        uint8_t *dst = (uint8_t *)latent + (uint64_t)slot * 512;
        dst[d] = __nv_cvt_float_to_fp8(v0 * scale, __NV_SATFINITE, __NV_E4M3);
        dst[d + 256] = __nv_cvt_float_to_fp8(v1 * scale, __NV_SATFINITE, __NV_E4M3);
        if (!d) {
            ((int8_t *)latent)[(uint64_t)cap * 512 + slot] = (int8_t)e;
        }
    } else {
        bf16 *dst = (bf16 *)latent + (uint64_t)slot * 512;
        dst[d] = __float2bfloat16(v0);
        dst[d + 256] = __float2bfloat16(v1);
    }
    if (d < 64) {
        rope[(uint64_t)slot * 64 + d] = __float2bfloat16(p[512 + d]);
    }
}
} // namespace hy4

extern "C" const float *ds4_gpu_hy4_weight(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    return map && off <= size && bytes <= size - off
               ? (const float *)cuda_model_range_ptr(map, off, bytes, "Hy4 weight")
               : nullptr;
}
extern "C" int ds4_gpu_hy4_embed(ds4_gpu_tensor *s, const ds4_gpu_tensor *x, uint32_t n) {
    hy4::embed<<<dim3(4, n), 256, 0, ds4_current_stream()>>>((float *)s->ptr, (const hy4::bf16 *)x->ptr);
    return cuda_ok(cudaGetLastError(), "Hy4 embedding");
}
extern "C" int ds4_gpu_hy4_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const float *w, uint32_t width,
                                uint32_t n) {
    if (!w || (width != 3072 && width != 1024) || !n || n > 4) { return 0; }
    cuda_norm_q8_invalidate(out->ptr);
    auto kernel = width == 3072 ? hy4::small_norm<3072> : hy4::small_norm<1024>;
    kernel<<<n, 256, 0, ds4_current_stream()>>>((float *)out->ptr, (const float *)x->ptr, w);
    return cuda_ok(cudaGetLastError(), "Hy4.1 narrow RMSNorm");
}
extern "C" int ds4_gpu_hy4_mix(ds4_gpu_tensor *mix, ds4_gpu_tensor *streams, const ds4_gpu_tensor *branch,
                               const ds4_gpu_tensor *post, const float *fn) {
    if (!fn) { return 0; }
    const cudaStream_t st = ds4_current_stream();
    if (branch) {
        // A single token has only four streams. Split their independent columns across the SMs.
        hy4::residual<<<dim3(4, 1, 3072 / 256), 256, 0, st>>>(
            (float *)streams->ptr, (const float *)branch->ptr, (const float *)post->ptr);
    }
    hy4::mix_row<<<8, 256, 0, st>>>((float *)mix->ptr, (const float *)streams->ptr, fn);
    return cuda_ok(cudaGetLastError(), "Hy4.1 decode mix");
}
extern "C" int ds4_gpu_hy4_hc(ds4_gpu_tensor *out, ds4_gpu_tensor *post, const ds4_gpu_tensor *s,
                              const ds4_gpu_tensor *mix, const float *scale, const float *base,
                              uint32_t n) {
    if (!scale || !base) {
        return 0;
    }
    hy4::hc<<<n, 256, 0, ds4_current_stream()>>>((float *)out->ptr, post ? (float *)post->ptr : nullptr,
                                                 (const float *)s->ptr, (const float *)mix->ptr, scale,
                                                 base);
    return cuda_ok(cudaGetLastError(), "Hy4 iHC");
}
extern "C" int ds4_gpu_hy4_hc_step(ds4_gpu_tensor *streams, ds4_gpu_tensor *post, const ds4_gpu_tensor *branch,
                                   const float *fn, const float *scale, const float *base, const float *norm_w,
                                   ds4_gpu_tensor *norm, ds4_gpu_tensor *norm_bf16, uint32_t n) {
    if (!fn || !scale || !base || !norm_w) {
        return 0;
    }
    auto kernel = branch ? hy4::hc_step<true> : hy4::hc_step<false>;
    kernel<<<n, 256, 0, ds4_current_stream()>>>(
        (float *)streams->ptr, (float *)post->ptr, branch ? (const float *)branch->ptr : nullptr, fn, scale, base,
        norm_w, (float *)norm->ptr, norm_bf16 ? (hy4::bf16 *)norm_bf16->ptr : nullptr);
    return cuda_ok(cudaGetLastError(), "Hy4 residual and iHC");
}
// Only the MMQ consumer needs these rows. Leave q untouched for a declined projection.
extern "C" int ds4_gpu_hy4_gate_out(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *gate,
                                    const void *weight, uint32_t rows, uint32_t width) {
    const char *env = getenv("DS4_HY41_GATE_OUT");
    if (!out || !q || !gate || !weight || (width != 8192 && width != 16384) ||
        out->bytes < (uint64_t)rows * 3072 * sizeof(float) || q->bytes < (uint64_t)rows * width * sizeof(float) ||
        gate->bytes < (uint64_t)rows * width * sizeof(float)) { return -1; }
    if (!ds4_cuda_use_mmq() || getenv("DS4_MMQ_DENSE_D2R_MAX_K") || (env && !strcmp(env, "0"))) {
        return -1;
    }
    size_t payload = 0;
    char *q8 = cuda_norm_q8_prepare(rows, width, &payload);
    if (!q8) { return -1; }

    // Reuse the shared operand buffer without publishing the old F32 source.
    g_norm_q8_reg.src = nullptr;
    hy4::gate_q8<false><<<dim3(rows, width / 512), 128, 0, ds4_current_stream()>>>(
        (float *)q->ptr, (const float *)gate->ptr, (uint8_t *)q8, width, rows);
    if (!cuda_ok(cudaGetLastError(), "Hy4.1 gate operand")) { return 0; }

    return ds4_mmq_q8_0_dense_preq(weight, q8, g_norm_q8_cap, (float *)out->ptr, 3072, rows, width,
                                    ds4_mmq_stream_for_call()) == 0 ? 1 : -1;
}
/* Prefill gates the attention output and publishes its Q8 operand for the
 * attn_output GEMM, which then skips its own quantize pass; decode rows (and
 * DS4_CUDA_NO_NORM_Q8EMIT) take the plain gate. */
extern "C" int ds4_gpu_hy4_gate(ds4_gpu_tensor *q, const ds4_gpu_tensor *gate, uint32_t rows, uint32_t width) {
    size_t payload = 0;
    char *q8 = cuda_norm_q8_prepare(rows, width, &payload);
    if (!q8) {
        return ds4_gpu_solar_sigmoid_gate_tensor(q, q, gate, (uint64_t)rows * width);
    }
    hy4::gate_q8<true><<<dim3(rows, (width + 511) / 512), 128, 0, ds4_current_stream()>>>(
        (float *)q->ptr, (const float *)gate->ptr, (uint8_t *)q8, width, rows);
    if (!cuda_ok(cudaGetLastError(), "Hy4 gate and Q8")) {
        return 0;
    }
    cuda_norm_q8_publish(q->ptr, rows, width);
    return 1;
}
extern "C" int ds4_gpu_hy4_residual(ds4_gpu_tensor *s, const ds4_gpu_tensor *b, const ds4_gpu_tensor *p,
                                    uint32_t n) {
    hy4::residual<<<dim3(4, n), 256, 0, ds4_current_stream()>>>((float *)s->ptr, (const float *)b->ptr,
                                                                (const float *)p->ptr);
    return cuda_ok(cudaGetLastError(), "Hy4 residual");
}
extern "C" int ds4_gpu_hy4_unpack(ds4_gpu_tensor *out, const ds4_gpu_tensor *records, const float *w,
                                  uint32_t layer, uint32_t n, uint32_t record) {
    if (!w) {
        return 0;
    }
    const uint8_t *rows = (const uint8_t *)records->ptr + (uint64_t)layer * n * 16 * record;
    if (record == 96 * sizeof(hy4::bf16)) {
        hy4::unpack_bf16<<<dim3(16, n), 128, 0, ds4_current_stream()>>>((float *)out->ptr, (const hy4::bf16 *)rows, w);
    } else {
        hy4::unpack<<<dim3(16, n), 128, 0, ds4_current_stream()>>>((float *)out->ptr, rows, w);
    }
    return cuda_ok(cudaGetLastError(), "Hy4 Engram unpack");
}
extern "C" int ds4_gpu_hy4_engram(ds4_gpu_tensor *s, const ds4_gpu_tensor *kv, const ds4_gpu_tensor *ids,
                                  const float *bias, const float *wk, const float *wq, const float *gamma,
                                  const float *scales, uint32_t n) {
    if (!bias || !wk || !wq || !gamma || !scales) {
        return 0;
    }
    hy4::engram<<<dim3(4, n), 256, 0, ds4_current_stream()>>>(
        (float *)s->ptr, (const float *)kv->ptr, (const int *)ids->ptr, bias, wk, wq, gamma, scales);
    return cuda_ok(cudaGetLastError(), "Hy4 Engram residual");
}
extern "C" int ds4_gpu_hy4_swiglu(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate, const ds4_gpu_tensor *up,
                                  uint32_t n, float limit) {
    hy4::swiglu<<<(n + 255) / 256, 256, 0, ds4_current_stream()>>>(
        (float *)out->ptr, (const float *)gate->ptr, (const float *)up->ptr, n, limit);
    return cuda_ok(cudaGetLastError(), "Hy4 SwiGLU");
}
/* Prefill experts on FP16 tensor cores (cuda/hy4_moe.cuh): gate and up over
 * the token rows, the clamped SwiGLU as FP16 into `mid`, the down into `gate`
 * as BF16 rows (DS4_HY4_DOWN_BF16=0: F32), the type returned. A tensor whose
 * scales leave the folded FP16 range keeps MMQ. -1 refuses before any GPU
 * work (decode widths, DS4_HY4_FP16_MOE=0). */
extern "C" int ds4_gpu_hy4_experts(ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
                                   const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids, const void *map,
                                   uint64_t size, const ds4_hy4_experts *w, uint32_t tokens) {
    // From two rows: three verify rows streamed their expert union 22 % faster
    // than MMQ; one decode row runs even, so it keeps the vec kernels.
    enum { DIM = 1536, EXPERTS = 512, USED = 16, MIN_TOKENS = 2, Q4_K = 12, Q5_K = 13, HSS4 = 0x48535334 };
    const char *env = getenv("DS4_HY4_FP16_MOE");
    // HSS4 has no MMQ form: every width decodes on this path.
    const bool hss = w->type[0] == HSS4;
    if (!hss && (tokens < MIN_TOKENS || (env && strcmp(env, "0") == 0) || w->type[0] != w->type[1])) {
        return -1;
    }
    const uint8_t *weight[3];
    const uint32_t *tables = nullptr;
    if (hss) {
        const hy4m_hss_layout l = hy4m_hss(DIM, DIM);
        const uint8_t *span = (const uint8_t *)cuda_model_range_ptr(map, w->offset[0], w->bytes[0], "Hy4.1 experts");
        // Rust checked the span's 512 records; the kernel loads aligned words.
        if (!span || (uintptr_t)span % sizeof(uint2) || !w->books ||
            w->books->bytes < 3 * HY4M_HSS_TABLE) {
            fprintf(stderr, "ds4: Hy4.1 expert span or books are not bound\n");
            return 0;
        }
        for (uint32_t i = 0; i < 3; i++) {
            weight[i] = span + i * l.matrix;
        }
        tables = (const uint32_t *)w->books->ptr;
    }
    static std::unordered_map<uint64_t, bool> fits;
    for (uint32_t i = 0; i < 3 && !hss; i++) {
        const uint32_t bpb = w->type[i] == Q5_K ? HY4M_Q5 : w->type[i] == Q4_K ? HY4M_Q4 : 0;
        const uint64_t blocks = (uint64_t)EXPERTS * DIM * (DIM / 256);
        if (!bpb || w->bytes[i] < blocks * bpb) {
            return -1;
        }
        weight[i] = (const uint8_t *)cuda_model_range_ptr(map, w->offset[i], w->bytes[i], "Hy4 FP16 experts");
        if (!weight[i]) {
            return -1;
        }
        // One scale-range scan per tensor and process.
        const uint64_t key = (uint64_t)(uintptr_t)weight[i];
        auto known = fits.find(key);
        if (known == fits.end()) {
            uint32_t *bad = (uint32_t *)cuda_tmp_alloc(sizeof(uint32_t), "Hy4 expert scale check");
            uint32_t found = 1;
            if (!bad || cudaMemsetAsync(bad, 0, sizeof(uint32_t), ds4_current_stream()) != cudaSuccess) {
                return 0;
            }
            if (bpb == HY4M_Q5) {
                hy4m_check<HY4M_Q5><<<(blocks + 255) / 256, 256, 0, ds4_current_stream()>>>(weight[i], blocks, bad);
            } else {
                hy4m_check<HY4M_Q4><<<(blocks + 255) / 256, 256, 0, ds4_current_stream()>>>(weight[i], blocks, bad);
            }
            if (cudaMemcpyAsync(&found, bad, sizeof(found), cudaMemcpyDeviceToHost, ds4_current_stream()) != cudaSuccess ||
                cudaStreamSynchronize(ds4_current_stream()) != cudaSuccess) {
                return 0;
            }
            known = fits.emplace(key, found == 0).first;
        }
        if (!known->second) {
            return -1;
        }
    }
    using kernel = void (*)(const uint8_t *, const uint8_t *, const __half *, const uint32_t *, const float *, void *,
                            const uint32_t *, const uint4 *, const uint32_t *, uint32_t, uint32_t, const uint32_t *);
    enum { HSS_DYNAMIC = 2, HSS_FIXED, HSS_PREFETCH, TYPES };
    constexpr uint32_t AHEAD = 2;
    static const kernel kernels[TYPES][3] = {
        {hy4m_gemm<HY4M_Q4, HY4M_F32>, hy4m_gemm<HY4M_Q4, HY4M_BF16>, hy4m_gemm<HY4M_Q4, HY4M_GLU>},
        {hy4m_gemm<HY4M_Q5, HY4M_F32>, hy4m_gemm<HY4M_Q5, HY4M_BF16>, hy4m_gemm<HY4M_Q5, HY4M_GLU>},
        {hy4m_gemm<HY4M_HSS, HY4M_F32>, hy4m_gemm<HY4M_HSS, HY4M_BF16>, hy4m_gemm<HY4M_HSS, HY4M_GLU>},
        {hy4m_gemm<HY4M_HSS, HY4M_F32, DIM>, hy4m_gemm<HY4M_HSS, HY4M_BF16, DIM>, hy4m_gemm<HY4M_HSS, HY4M_GLU, DIM>},
        {hy4m_gemm<HY4M_HSS, HY4M_F32, DIM>, hy4m_gemm<HY4M_HSS, HY4M_BF16, DIM, AHEAD>,
         hy4m_gemm<HY4M_HSS, HY4M_GLU, DIM, AHEAD>}};
    static const bool ready = [] {
        for (uint32_t t = 0; t < TYPES; t++) {
            for (uint32_t o = 0; o < 3; o++) {
                const uint32_t smem = hy4m_smem(t >= HSS_DYNAMIC ? HY4M_HSS : HY4M_Q4, (hy4m_out)o);
                if (cudaFuncSetAttribute(kernels[t][o], cudaFuncAttributeMaxDynamicSharedMemorySize, smem) !=
                    cudaSuccess) {
                    return false;
                }
            }
        }
        return true;
    }();
    int sms = 0;
    if (!ready || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) {
        return 0;
    }
    // GLU items cover 64 outputs of gate and up each: twice the down's tiles.
    const char *glu_env = getenv("DS4_HY4_GLU_FUSED"), *bf16_env = getenv("DS4_HY4_DOWN_BF16");
    const hy4m_out mode = glu_env && strcmp(glu_env, "0") == 0 ? HY4M_F32 : HY4M_GLU;
    const hy4m_out down = bf16_env && strcmp(bf16_env, "0") == 0 ? HY4M_F32 : HY4M_BF16;
    const uint32_t rows = tokens * USED, cap = DIM / HY4M_BM * (rows / HY4M_BN + EXPERTS);
    const uint64_t xh_bytes = ((uint64_t)tokens * DIM * sizeof(__half) + 255) / 256 * 256;
    const uint64_t words = (uint64_t)tokens + 3u * EXPERTS + 3 + 5u * rows;
    uint8_t *base = (uint8_t *)cuda_tmp_alloc(xh_bytes + words * 4 + 3ull * cap * sizeof(uint4), "Hy4 FP16 experts");
    if (!base || mid->bytes < (uint64_t)rows * DIM * sizeof(__half) || gate->bytes < (uint64_t)rows * DIM * 4 ||
        up->bytes < (uint64_t)rows * DIM * 4) {
        return 0;
    }
    __half *xh = (__half *)base;
    uint4 *items = (uint4 *)(base + xh_bytes), *glu_items = items + cap;
    uint32_t *wp = (uint32_t *)(glu_items + 2 * cap);
    float *xscale = (float *)wp;
    uint32_t *count = wp + tokens, *bounds = count + EXPERTS, *cursor = bounds + EXPERTS + 1;
    uint32_t *n_items = cursor + EXPERTS, *n_glu = n_items + 1, *sorted = n_glu + 1, *src = sorted + rows;
    float *scale = (float *)(src + rows);
    uint32_t *mid_src = (uint32_t *)(scale + rows);
    float *mid_row_scale = (float *)(mid_src + rows);
    const cudaStream_t st = ds4_current_stream();
    const int32_t *route = (const int32_t *)ids->ptr;
    float *g = (float *)gate->ptr, *u = (float *)up->ptr;
    __half *mh = (__half *)mid->ptr;
    if (cudaMemsetAsync(count, 0, EXPERTS * 4, st) != cudaSuccess || cudaMemsetAsync(n_items, 0, 8, st) != cudaSuccess) {
        return 0;
    }
    hy4m_count<<<(rows + 255) / 256, 256, 0, st>>>(count, route, rows);
    hy4m_scan<<<1, EXPERTS, 0, st>>>(bounds, cursor, count, EXPERTS);
    hy4m_scatter<<<(rows + 255) / 256, 256, 0, st>>>(sorted, cursor, route, rows);
    hy4m_items<<<EXPERTS, 128, 0, st>>>(items, n_items, bounds, DIM / HY4M_BM);
    glmvq_q4p_prep<float><<<tokens, GLMVQ_Q4P_PREP, 0, st>>>((const float *)x->ptr, xh, xscale, DIM);
    hy4m_rows<<<(rows + 255) / 256, 256, 0, st>>>(src, scale, sorted, xscale, rows, USED);
    static const auto hss_wide = [] {
        const char *hint = getenv("DS4_HY41_HSS_PREFETCH");
        return hint && !strcmp(hint, "0") ? HSS_FIXED : HSS_PREFETCH;
    }();
    const char *fixed = getenv("DS4_HY41_HSS_FIXED");
    const uint32_t hss_kernel = fixed && !strcmp(fixed, "0") ? HSS_DYNAMIC : tokens < HY4M_BN ? HSS_FIXED : hss_wide;
    auto gemm = [&](uint32_t i, hy4m_out out_mode, const __half *in, const uint32_t *in_src, const float *in_scale,
                    void *out, const uint4 *list, const uint32_t *n) {
        kernels[hss ? hss_kernel : w->type[i] == Q5_K][out_mode]<<<
            sms, HY4M_THREADS, hy4m_smem(hss ? HY4M_HSS : HY4M_Q4, out_mode), st>>>(
            weight[i], weight[1], in, in_src, in_scale, out, sorted, list, n, DIM, DIM,
            hss ? tables + i * (HY4M_HSS_TABLE / sizeof(uint32_t)) : nullptr);
    };
    if (mode == HY4M_GLU) {
        hy4m_items<<<EXPERTS, 128, 0, st>>>(glu_items, n_glu, bounds, DIM / (HY4M_BM / 2));
        gemm(0, HY4M_GLU, xh, src, scale, mh, glu_items, n_glu);
        hy4m_rows<<<(rows + 255) / 256, 256, 0, st>>>(mid_src, mid_row_scale, sorted, nullptr, rows, 1);
    } else {
        gemm(0, HY4M_F32, xh, src, scale, g, items, n_items);
        gemm(1, HY4M_F32, xh, src, scale, u, items, n_items);
        hy4m_swiglu_prep<<<rows, GLMVQ_Q4P_PREP, 0, st>>>(g, u, mh, DIM);
        hy4m_rows<<<(rows + 255) / 256, 256, 0, st>>>(mid_src, mid_row_scale, sorted, nullptr, rows, 1);
    }
    gemm(2, down, mh, mid_src, mid_row_scale, g, items, n_items);
    if (!cuda_ok(cudaGetLastError(), "Hy4 FP16 experts")) {
        return 0;
    }
    return down == HY4M_BF16 ? DS4_HY4_ROWS_BF16 : DS4_HY4_ROWS_F32;
}
// Gate, up and down books in hy4m_hss_block's element order; `words` residuals each.
static ds4_gpu_tensor *hy4m_books(const uint8_t *const book[3], const uint8_t *const residual[3], uint32_t words) {
    const uint32_t stride = HY4M_HSS_BOOK + 2 * words;
    std::vector<uint32_t> table(3 * stride);
    auto half = [](uint8_t v) { return (uint32_t)__nv_cvt_fp8_to_halfraw(v, __NV_E4M3).x; };
    for (uint32_t p = 0; p < 3; p++) {
        uint32_t *t = table.data() + p * stride;
        for (uint32_t i = 0; i < HY4M_HSS_BOOK; i++) {
            const uint8_t *c = book[p] + 4 * i;
            t[i] = c[0] | c[2] << 8 | c[1] << 16 | (uint32_t)c[3] << 24;
        }
        for (uint32_t i = 0; i < words; i++) {
            const uint8_t *r = residual[p] + 4 * i;
            t[HY4M_HSS_BOOK + 2 * i] = half(r[0]) | half(r[2]) << 16;
            t[HY4M_HSS_BOOK + 2 * i + 1] = half(r[1]) | half(r[3]) << 16;
        }
    }
    const uint64_t bytes = table.size() * sizeof(uint32_t);
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    if (t && !ds4_gpu_tensor_write(t, 0, table.data(), bytes)) {
        ds4_gpu_tensor_free(t);
        return NULL;
    }
    return t;
}
extern "C" ds4_gpu_tensor *ds4_gpu_hy4_books(const uint8_t *const book[3], const uint8_t *const residual[3]) {
    return hy4m_books(book, residual, HY4M_HSS_RES);
}
extern "C" int ds4_gpu_hy4_moe_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *down,
                                   const ds4_gpu_tensor *weights, uint32_t n, ds4_hy4_rows type) {
    if (type == DS4_HY4_ROWS_BF16) {
        hy4::moe_sum<<<dim3(6, n), 256, 0, ds4_current_stream()>>>(
            (float *)out->ptr, (const hy4::bf16 *)down->ptr, (const float *)weights->ptr);
    } else {
        hy4::moe_sum<<<dim3(6, n), 256, 0, ds4_current_stream()>>>((float *)out->ptr, (const float *)down->ptr,
                                                                   (const float *)weights->ptr);
    }
    return cuda_ok(cudaGetLastError(), "Hy4 expert sum");
}
extern "C" int ds4_gpu_hy4_rope(ds4_gpu_tensor *x, const ds4_gpu_tensor *positions, uint32_t n, uint32_t h,
                                uint32_t stride, uint32_t tail, float theta) {
    hy4::rope<<<dim3(h, n), 32, 0, ds4_current_stream()>>>((float *)x->ptr, (const int *)positions->ptr, h,
                                                           stride, tail, theta);
    return cuda_ok(cudaGetLastError(), "Hy4 interleaved M-RoPE");
}
namespace hy4 {
/* Verify rows (2-4) of a BF16 projection. A warp reads its weight row once
 * for every row's dot, and each dot keeps decode's one-row order (lane-strided
 * bf16x8 FMAs, then the warp reduction), so a verify row equals its decode row. */
template <unsigned N>
__global__ void __launch_bounds__(256) rows_bf16(float *out, const bf16 *w, const bf16 *x, unsigned in,
                                                 unsigned outs) {
    const unsigned lane = threadIdx.x & 31u, row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= outs) {
        return;
    }
    const uint4 *wr = (const uint4 *)(w + (uint64_t)row * in);
    const unsigned vecs = in >> 3;
    float sum[N] = {};
    for (unsigned i = lane; i < vecs; i += 32u) {
        const uint4 wv = wr[i];
        #pragma unroll
        for (unsigned t = 0; t < N; t++) {
            sum[t] += bf16x8_dot(wv, ((const uint4 *)(x + (uint64_t)t * in))[i]);
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < N; t++) {
        for (int off = 16; off > 0; off >>= 1) {
            sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], off);
        }
        if (!lane) {
            out[(uint64_t)t * outs + row] = sum[t];
        }
    }
}
} // namespace hy4
/* BF16 projections of 2-4 verify rows on the rows kernel instead of a cuBLAS
 * GEMM (196 GB/s at three rows). -1 leaves other widths, shapes and
 * DS4_HY4_BF16_ROWS=0 to the caller. */
extern "C" int ds4_gpu_hy4_rows_bf16(ds4_gpu_tensor *out, const void *map, uint64_t size, uint64_t offset,
                                     uint32_t in, uint32_t outs, const ds4_gpu_tensor *x, ds4_hy4_rows input,
                                     uint32_t n) {
    static const char *env = getenv("DS4_HY4_BF16_ROWS");
    static const bool off = env && strcmp(env, "0") == 0;
    if (off || n < 2 || n > 4 || in % 8 || !out || !x) {
        return -1;
    }
    const uint64_t bytes = (uint64_t)in * outs * sizeof(hy4::bf16);
    if (offset > size || bytes > size - offset) {
        return -1;
    }
    const auto *w = (const hy4::bf16 *)cuda_resolve_weight_ptr(map, offset, bytes, 0, "Hy4 BF16 rows");
    if (!w || ((uintptr_t)w & 15u) || out->bytes < (uint64_t)n * outs * sizeof(float)) {
        return -1;
    }
    const hy4::bf16 *xb = (const hy4::bf16 *)x->ptr;
    if (input == DS4_HY4_ROWS_F32) {
        auto *tmp = (hy4::bf16 *)cuda_tmp_alloc((uint64_t)n * in * sizeof(hy4::bf16), "Hy4 BF16 rows input");
        if (!tmp) {
            return 0;
        }
        f32_to_bf16_kernel<<<(n * in + 255u) / 256u, 256, 0, ds4_current_stream()>>>(tmp, (const float *)x->ptr,
                                                                                    (uint64_t)n * in);
        xb = tmp;
    }
    if ((uintptr_t)xb & 15u) {
        return -1;
    }
    const unsigned blocks = (outs + 7u) / 8u;
    float *o = (float *)out->ptr;
    switch (n) {
    case 2: hy4::rows_bf16<2><<<blocks, 256, 0, ds4_current_stream()>>>(o, w, xb, in, outs); break;
    case 3: hy4::rows_bf16<3><<<blocks, 256, 0, ds4_current_stream()>>>(o, w, xb, in, outs); break;
    default: hy4::rows_bf16<4><<<blocks, 256, 0, ds4_current_stream()>>>(o, w, xb, in, outs); break;
    }
    return cuda_ok(cudaGetLastError(), "Hy4 BF16 rows");
}
namespace hy4 {
/* DFly2 draft head: the BF16 output head as Q8_0-style blocks of 32 values
 * (int8 quants per row, one F16 scale d = amax / 127 per block, SoA so a
 * lane's 16 quants are one aligned load). Drafting reads 394 MB per draft
 * token instead of 742; the target's verify head stays BF16. */
enum { HEAD_ROWS = 120832, HEAD_COLS = 3072, HEAD_BLOCKS = HEAD_COLS / 32 };
__global__ void head_quant(int8_t *q, __half *d, const bf16 *w) {
    const uint64_t block = (uint64_t)blockIdx.x * blockDim.x / 32 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x & 31u;
    if (block >= (uint64_t)HEAD_ROWS * HEAD_BLOCKS) {
        return;
    }
    const float v = __bfloat162float(w[block * 32 + lane]);
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const __half scale = __float2half(amax / 127.0f);
    const float inv = __half2float(scale) > 0.0f ? 1.0f / __half2float(scale) : 0.0f;
    q[block * 32 + lane] = (int8_t)fmaxf(-127.0f, fminf(127.0f, rintf(v * inv)));
    if (!lane) {
        d[block] = scale;
    }
}
/* One warp per vocabulary row; lane c takes 16-quant chunks c, c + 32, ... */
__global__ void __launch_bounds__(256) head_q8(float *out, const int8_t *q, const __half *d, const float *x) {
    const unsigned lane = threadIdx.x & 31u, row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= HEAD_ROWS) {
        return;
    }
    const int4 *qr = (const int4 *)(q + (uint64_t)row * HEAD_COLS);
    const __half *dr = d + (uint64_t)row * HEAD_BLOCKS;
    float sum = 0.0f;
    #pragma unroll
    for (unsigned k = 0; k < HEAD_COLS / 16 / 32; k++) {
        const unsigned c = lane + 32u * k;
        const int4 packed = __ldg(qr + c);
        const int8_t *v = (const int8_t *)&packed;
        const float4 *xs = (const float4 *)(x + c * 16);
        float part = 0.0f;
        #pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            const float4 xv = xs[j];
            part = fmaf((float)v[4 * j], xv.x, part);
            part = fmaf((float)v[4 * j + 1], xv.y, part);
            part = fmaf((float)v[4 * j + 2], xv.z, part);
            part = fmaf((float)v[4 * j + 3], xv.w, part);
        }
        sum = fmaf(__half2float(dr[c / 2]), part, sum);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    if (!lane) {
        out[row] = sum;
    }
}
} // namespace hy4
/* Builds the DFly2 draft head from the BF16 output head at load; NULL keeps
 * the BF16 head (DS4_HY4_DRAFT_HEAD_Q8=0 or a failed allocation). */
namespace hy4 {
/* MQ-Q5-Q8 router logits: BF16 weights (the values MQ-Q5 widened to F32) and
 * F32 rows in the F32 GEMV's order, four lane-strided FMAs per 4-value vector
 * and the warp tree, so a row equals the F32 router's bit for bit. */
template <unsigned N>
__global__ void __launch_bounds__(256) router_rows(float *out, const bf16 *w, const float *x, unsigned in,
                                                   unsigned outs) {
    const unsigned lane = threadIdx.x & 31u, row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= outs) {
        return;
    }
    const uint2 *wr = (const uint2 *)(w + (uint64_t)row * in);
    float sum[N] = {};
    for (unsigned i = lane; i < in / 4; i += 32u) {
        const uint2 packed = wr[i];
        const float2 lo = __bfloat1622float2(*(const __nv_bfloat162 *)&packed.x);
        const float2 hi = __bfloat1622float2(*(const __nv_bfloat162 *)&packed.y);
        #pragma unroll
        for (unsigned t = 0; t < N; t++) {
            const float4 b = ((const float4 *)(x + (uint64_t)t * in))[i];
            sum[t] = fmaf(lo.x, b.x, sum[t]);
            sum[t] = fmaf(lo.y, b.y, sum[t]);
            sum[t] = fmaf(hi.x, b.z, sum[t]);
            sum[t] = fmaf(hi.y, b.w, sum[t]);
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < N; t++) {
        for (int off = 16; off > 0; off >>= 1) {
            sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], off);
        }
        if (!lane) {
            out[(uint64_t)t * outs + row] = sum[t];
        }
    }
}
__global__ void widen_bf16(float *out, const bf16 *in, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __bfloat162float(in[i]);
    }
}
} // namespace hy4
/* Router logits of a BF16 router. One to four rows use the F32 GEMV's
 * arithmetic; prefill widens the weights back to the F32 matrix MQ-Q5 stores
 * and runs its SGEMM, so both match the F32 router. */
extern "C" int ds4_gpu_hy4_router(ds4_gpu_tensor *out, const void *map, uint64_t size, uint64_t offset,
                                  const ds4_gpu_tensor *x, uint32_t n) {
    enum { IN = 3072, OUTS = 512 };
    const uint64_t values = (uint64_t)IN * OUTS;
    if (!out || !x || !n || offset > size || values * 2 > size - offset ||
        out->bytes < (uint64_t)n * OUTS * sizeof(float) || x->bytes < (uint64_t)n * IN * sizeof(float) ||
        ((uintptr_t)x->ptr & 15u)) {
        return 0;
    }
    const auto *w = (const hy4::bf16 *)cuda_resolve_weight_ptr(map, offset, values * 2, 0, "Hy4 BF16 router");
    if (!w || ((uintptr_t)w & 7u)) {
        return 0;
    }
    float *o = (float *)out->ptr;
    const float *xp = (const float *)x->ptr;
    const cudaStream_t st = ds4_current_stream();
    switch (n) {
    case 1: hy4::router_rows<1><<<OUTS / 8, 256, 0, st>>>(o, w, xp, IN, OUTS); return cuda_ok(cudaGetLastError(), "Hy4 router");
    case 2: hy4::router_rows<2><<<OUTS / 8, 256, 0, st>>>(o, w, xp, IN, OUTS); return cuda_ok(cudaGetLastError(), "Hy4 router");
    case 3: hy4::router_rows<3><<<OUTS / 8, 256, 0, st>>>(o, w, xp, IN, OUTS); return cuda_ok(cudaGetLastError(), "Hy4 router");
    case 4: hy4::router_rows<4><<<OUTS / 8, 256, 0, st>>>(o, w, xp, IN, OUTS); return cuda_ok(cudaGetLastError(), "Hy4 router");
    default: break;
    }
    auto *wide = (float *)cuda_tmp_alloc(values * sizeof(float), "Hy4 router F32");
    if (!wide || !g_cublas_ready) {
        return 0;
    }
    hy4::widen_bf16<<<(unsigned)((values + 255) / 256), 256, 0, st>>>(wide, w, values);
    const float alpha = 1.f, beta = 0.f;
    return cublas_ok(cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, OUTS, (int)n, IN, &alpha, wide, IN, xp, IN, &beta,
                                 o, OUTS),
                     "Hy4 router");
}
extern "C" ds4_gpu_tensor *ds4_gpu_hy4_draft_head(const void *map, uint64_t size, uint64_t offset) {
    using namespace hy4;
    const char *env = getenv("DS4_HY4_DRAFT_HEAD_Q8");
    const uint64_t weights = (uint64_t)HEAD_ROWS * HEAD_COLS, blocks = (uint64_t)HEAD_ROWS * HEAD_BLOCKS;
    if ((env && strcmp(env, "0") == 0) || offset > size || weights * sizeof(bf16) > size - offset) {
        return NULL;
    }
    const auto *w = (const bf16 *)cuda_resolve_weight_ptr(map, offset, weights * sizeof(bf16), 0, "Hy4 draft head");
    ds4_gpu_tensor *head = w ? ds4_gpu_tensor_alloc(weights + blocks * sizeof(__half)) : NULL;
    if (!head) {
        return NULL;
    }
    head_quant<<<(unsigned)(blocks / 8), 256, 0, ds4_current_stream()>>>(
        (int8_t *)head->ptr, (__half *)((int8_t *)head->ptr + weights), w);
    if (!cuda_ok(cudaGetLastError(), "Hy4 draft head")) {
        ds4_gpu_tensor_free(head);
        return NULL;
    }
    return head;
}
extern "C" int ds4_gpu_hy4_draft_logits(ds4_gpu_tensor *logits, const ds4_gpu_tensor *head,
                                        const ds4_gpu_tensor *x) {
    using namespace hy4;
    if (!logits || !head || !x || logits->bytes < HEAD_ROWS * sizeof(float) || ((uintptr_t)x->ptr & 15u)) {
        return 0;
    }
    const int8_t *q = (const int8_t *)head->ptr;
    head_q8<<<HEAD_ROWS / 8, 256, 0, ds4_current_stream()>>>(
        (float *)logits->ptr, q, (const __half *)(q + (uint64_t)HEAD_ROWS * HEAD_COLS), (const float *)x->ptr);
    return cuda_ok(cudaGetLastError(), "Hy4 draft logits");
}
namespace hy4 {
/* DFly2.1's logit correction: logits[v] += scale[slot] * (out_proj[v] . low),
 * out_proj rows of 128 values as four Q8_0 blocks (Q8) or BF16. */
enum { CORRECT_RANK = 128, Q8_0_BLOCK = 34 };
template <bool Q8>
__global__ void correct(float *logits, const uint8_t *w, const float *low, const float *scale, uint32_t slot) {
    __shared__ float x[CORRECT_RANK];
    if (threadIdx.x < CORRECT_RANK) {
        x[threadIdx.x] = low[threadIdx.x];
    }
    __syncthreads();
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= HEAD_ROWS) {
        return;
    }
    float acc = 0.f;
    if constexpr (Q8) {
        const uint8_t *row = w + (uint64_t)v * (CORRECT_RANK / 32) * Q8_0_BLOCK;
        for (uint32_t b = 0; b < CORRECT_RANK / 32; b++) {
            const uint8_t *p = row + b * Q8_0_BLOCK;
            float part = 0.f;
            for (uint32_t i = 0; i < 32; i++) {
                part += (float)(int8_t)p[2 + i] * x[b * 32 + i];
            }
            acc += __half2float(__ushort_as_half((unsigned short)(p[0] | p[1] << 8))) * part;
        }
    } else {
        const bf16 *row = (const bf16 *)w + (uint64_t)v * CORRECT_RANK;
        for (uint32_t i = 0; i < CORRECT_RANK; i++) {
            acc += __bfloat162float(row[i]) * x[i];
        }
    }
    logits[v] += scale[slot] * acc;
}

// Score the normed hidden row and raw rank-128 correction without concatenating them.
__global__ void confidence(ds4_hy4_pick *pick, const float *h, const float *low, const bf16 *w, const float *bias) {
    const unsigned t = threadIdx.x;
    float v = t < CORRECT_RANK ? low[t] * __bfloat162float(w[HEAD_COLS + t]) : 0.f;
    for (unsigned i = t; i < HEAD_COLS; i += blockDim.x) {
        v += h[i] * __bfloat162float(w[i]);
    }
    const float dot = sum(v);
    if (!t) { pick->score = sigmoid(dot + *bias); }
}
} // namespace hy4

extern "C" int ds4_gpu_hy4_confidence(ds4_gpu_tensor *pick, const ds4_gpu_tensor *hidden,
                                       const ds4_gpu_tensor *low, const void *weight, const float *bias) {
    using namespace hy4;
    if (!pick || !hidden || !low || !weight || !bias || pick->bytes < sizeof(ds4_hy4_pick) ||
        hidden->bytes < HEAD_COLS * sizeof(float) || low->bytes < CORRECT_RANK * sizeof(float)) {
        return 0;
    }
    confidence<<<1, 256, 0, ds4_current_stream()>>>((ds4_hy4_pick *)pick->ptr, (const float *)hidden->ptr,
                                                   (const float *)low->ptr, (const bf16 *)weight, bias);
    return cuda_ok(cudaGetLastError(), "DFly2.1 confidence");
}
extern "C" int ds4_gpu_hy4_correct(ds4_gpu_tensor *logits, const void *map, uint64_t size, uint64_t offset,
                                   uint32_t type, const ds4_gpu_tensor *low, const float *slot_scale,
                                   uint32_t slot) {
    using namespace hy4;
    enum { Q8_0 = 8, BF16 = 30 };
    const uint64_t bytes = (uint64_t)HEAD_ROWS * (type == Q8_0 ? CORRECT_RANK / 32 * Q8_0_BLOCK : CORRECT_RANK * 2);
    if (!logits || !low || !slot_scale || (type != Q8_0 && type != BF16) || offset > size || bytes > size - offset ||
        logits->bytes < HEAD_ROWS * sizeof(float) || low->bytes < CORRECT_RANK * sizeof(float)) {
        return 0;
    }
    const auto *w = (const uint8_t *)cuda_resolve_weight_ptr(map, offset, bytes, 0, "Hy4.1 logit correction");
    if (!w) {
        return 0;
    }
    const cudaStream_t st = ds4_current_stream();
    if (type == Q8_0) {
        correct<true><<<HEAD_ROWS / 256, 256, 0, st>>>((float *)logits->ptr, w, (const float *)low->ptr, slot_scale, slot);
    } else {
        correct<false><<<HEAD_ROWS / 256, 256, 0, st>>>((float *)logits->ptr, w, (const float *)low->ptr, slot_scale, slot);
    }
    return cuda_ok(cudaGetLastError(), "Hy4.1 logit correction");
}
namespace hy4 {
/* Decode and verify rows of a Q8_0 per-head projection (MQ-Q5-Q8's k_b and
 * v_b). A CTA stages 32 or 64 consecutive weight rows of one head, with 16-byte
 * copies where the span allows (Q8_0 blocks are 34 bytes), and each warp dots
 * four or eight with every row's BF16 input, loading each input block once for
 * all of them. Weights round to BF16 like the prefill GEMM's widened copy. */
enum { HEAD_Q8_ROWS = 64, HEAD_Q8_SMALL = 32, HEAD_Q8_WARPS = 8, HEAD_Q8_MAX_N = 4, Q8_0_TYPE = 8 };
template <unsigned N, unsigned TILE>
__global__ void __launch_bounds__(HEAD_Q8_WARPS * 32) head_q8(void *out, const uint8_t *w, const bf16 *x, unsigned h,
                                                              unsigned in, unsigned stride, unsigned width,
                                                              bool bf16_out) {
    constexpr unsigned R = TILE / HEAD_Q8_WARPS;
    extern __shared__ uint4 stage[];
    const unsigned head = blockIdx.x, row0 = blockIdx.y * TILE, blocks = in / 32, rowbytes = blocks * 34;
    const unsigned rows = min((unsigned)TILE, width - row0), bytes = rows * rowbytes;
    const uint8_t *src = w + ((uint64_t)head * width + row0) * rowbytes;

    // Hy4's tile spans are in x 17/16 bytes: 16-byte copies. 4 bytes otherwise.
    if (((uintptr_t)src & 15u) == 0 && bytes % 16u == 0) {
        for (unsigned i = threadIdx.x; i < bytes / 16; i += blockDim.x) {
            stage[i] = __ldg((const uint4 *)src + i);
        }
    } else {
        for (unsigned i = threadIdx.x; i < bytes / 4; i += blockDim.x) {
            ((uint32_t *)stage)[i] = __ldg((const uint32_t *)src + i);
        }
    }
    __syncthreads();

    // Row warp + 8k of the CTA, accumulated over blocks in order as one row at a time.
    const uint8_t *s = (const uint8_t *)stage;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    float sum[R][N] = {};
    #pragma unroll (TILE == HEAD_Q8_SMALL ? 2 : 1)
    for (unsigned b = 0; b < blocks; b++) {
        float xv[N];
        #pragma unroll
        for (unsigned t = 0; t < N; t++) {
            xv[t] = __bfloat162float(x[((uint64_t)t * h + head) * stride + b * 32 + lane]);
        }
        #pragma unroll
        for (unsigned k = 0; k < R; k++) {
            const uint8_t *r = s + (warp + k * HEAD_Q8_WARPS) * rowbytes + b * 34;
            const float wv = bf(__half2float(*(const __half *)r) * (float)(int8_t)r[2 + lane]);
            #pragma unroll
            for (unsigned t = 0; t < N; t++) {
                sum[k][t] = fmaf(wv, xv[t], sum[k][t]);
            }
        }
    }

    #pragma unroll
    for (unsigned k = 0; k < R; k++) {
        const unsigned j = warp + k * HEAD_Q8_WARPS;
        #pragma unroll
        for (unsigned t = 0; t < N; t++) {
            float v = sum[k][t];
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane || j >= rows) {
                continue;
            }
            const uint64_t at = ((uint64_t)t * h + head) * width + row0 + j;
            if (bf16_out) {
                ((bf16 *)out)[at] = __float2bfloat16(v);
            } else {
                ((float *)out)[at] = v;
            }
        }
    }
}
// Prefill: the BF16 weights the batched GEMM reads, from Q8_0 blocks.
__global__ void head_q8_widen(bf16 *out, const uint8_t *w, uint64_t values) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < values) {
        const uint8_t *block = w + i / 32 * 34;
        out[i] = __float2bfloat16(__half2float(*(const __half *)block) * (float)(int8_t)block[2 + i % 32]);
    }
}
} // namespace hy4
extern "C" int ds4_gpu_hy4_head_mm(ds4_gpu_tensor *out, ds4_gpu_tensor *pack, const ds4_gpu_tensor *x,
                                   const void *map, uint64_t size, uint64_t offset, uint32_t n, uint32_t h,
                                   uint32_t in, uint32_t stride, uint32_t width, ds4_hy4_head_input input,
                                   ds4_hy4_head_output output, uint32_t type, ds4_hy4_family family) {
    const bool q8 = type == hy4::Q8_0_TYPE;
    const uint64_t values = (uint64_t)h * in * width, bytes = q8 ? values / 32 * 34 : values * 2;
    const void *weight = ds4_gpu_hy4_weight(map, size, offset, bytes);
    if (!weight || !g_cublas_ready || (q8 && in % 32) ||
        (input == DS4_HY4_HEAD_F32 && !ds4_gpu_f32_to_bf16(pack, x, (uint64_t)n * h * stride))) {
        return 0;
    }
    const cudaStream_t st = ds4_current_stream();
    if (q8 && n && n <= hy4::HEAD_Q8_MAX_N) {
        // Halving the staged rows gives GB10 more resident blocks, especially at K=512.
        const char *env = getenv("DS4_HY41_HEAD_TILE");
        const bool small = g_cuda_sm121 && family == DS4_HY41_VQ && (!env || strcmp(env, "0"));
        const unsigned tile = small ? hy4::HEAD_Q8_SMALL : hy4::HEAD_Q8_ROWS;
        const dim3 grid(h, (width + tile - 1) / tile);
        const size_t smem = (size_t)tile * (in / 32) * 34;
        const auto *codes = (const uint8_t *)weight;
        const auto *xb = (const hy4::bf16 *)pack->ptr;
        const bool bf16_out = output == DS4_HY4_HEAD_OUT_BF16;
        const unsigned threads = hy4::HEAD_Q8_WARPS * 32;
        constexpr unsigned wide = hy4::HEAD_Q8_ROWS, half = hy4::HEAD_Q8_SMALL;
        static const decltype(&hy4::head_q8<1, wide>) kernels[][hy4::HEAD_Q8_MAX_N] = {
            {hy4::head_q8<1, wide>, hy4::head_q8<2, wide>, hy4::head_q8<3, wide>, hy4::head_q8<4, wide>},
            {hy4::head_q8<1, half>, hy4::head_q8<2, half>, hy4::head_q8<3, half>, hy4::head_q8<4, half>}};
        kernels[small][n - 1]<<<grid, threads, smem, st>>>(out->ptr, codes, xb, h, in, stride, width, bf16_out);
        return cuda_ok(cudaGetLastError(), "Hy4 Q8_0 head projection");
    }
    if (q8) {
        auto *wide = (hy4::bf16 *)cuda_tmp_alloc(values * 2, "Hy4 Q8_0 head weights");
        if (!wide) {
            return 0;
        }
        hy4::head_q8_widen<<<(unsigned)((values + 255) / 256), 256, 0, st>>>(wide, (const uint8_t *)weight, values);
        weight = wide;
    }
    const float alpha = 1.f, beta = 0.f;
    if (cublasSetStream(g_cublas, ds4_current_stream()) != CUBLAS_STATUS_SUCCESS) {
        return 0;
    }
    cuda_cublas_ws_prep(ds4_current_stream());
    const cublasStatus_t status = cublasGemmStridedBatchedEx(
        g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, width, n, in, &alpha, weight, CUDA_R_16BF, in,
        (long long)in * width, pack->ptr, CUDA_R_16BF, h * stride, stride, &beta, out->ptr,
        output == DS4_HY4_HEAD_OUT_BF16 ? CUDA_R_16BF : CUDA_R_32F, h * width, width, h, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return status == CUBLAS_STATUS_SUCCESS;
}
/* Prefill rows of MQ-Q5-Q8's Q8_0 dense matrices as the BF16 GEMMs MQ-Q5
 * ran, on codes widened per call. Below 2,048 outputs (q_a, kv_a, the shared
 * gate/up, routed_down) or above 4,096 inputs MMQ, not D2R, took them, at
 * ~1.6x the cuBLAS time with an activation quantize per GEMM; D2R shapes stay.
 * -1 refuses: DS4_HY4_Q8_WIDE=0 keeps MMQ, =all widens D2R shapes too. */
extern "C" int ds4_gpu_hy4_q8_wide(ds4_gpu_tensor *out, const void *map, uint64_t size, uint64_t offset, uint32_t in,
                                   uint32_t outs, const ds4_gpu_tensor *x, ds4_hy4_rows input, uint32_t n) {
    static const char *env = getenv("DS4_HY4_Q8_WIDE");
    static const bool off = env && strcmp(env, "0") == 0, all = env && strcmp(env, "all") == 0;
    // Shapes the D2R kernel takes (M >= 2048, K <= 4096) stay on it.
    const bool d2r = outs >= 2048 && outs % 128 == 0 && in % 128 == 0 && in <= 4096;
    const uint64_t values = (uint64_t)in * outs, bytes = values / 32 * 34;
    if (off || (d2r && !all) || in % 32 || !g_cublas_ready) {
        return -1;
    }
    if (!out || !x || offset > size || bytes > size - offset || out->bytes < (uint64_t)n * outs * sizeof(float)) {
        return 0;
    }
    // cuda_tmp_alloc hands every caller the same scratch: one block holds the
    // widened weights and, behind them, a BF16 copy of F32 input rows.
    const uint64_t wide_bytes = (values * 2 + 255) / 256 * 256;
    const uint64_t rows_bytes = input == DS4_HY4_ROWS_F32 ? (uint64_t)n * in * 2 : 0;
    const auto *codes = (const uint8_t *)cuda_resolve_weight_ptr(map, offset, bytes, 0, "Hy4 Q8_0 dense");
    auto *wide = (hy4::bf16 *)cuda_tmp_alloc(wide_bytes + rows_bytes, "Hy4 Q8_0 dense");
    if (!codes || !wide) {
        return 0;
    }
    const cudaStream_t st = ds4_current_stream();
    hy4::head_q8_widen<<<(unsigned)((values + 255) / 256), 256, 0, st>>>(wide, codes, values);
    const hy4::bf16 *xb = (const hy4::bf16 *)x->ptr;
    if (input == DS4_HY4_ROWS_F32) {
        auto *rows = (hy4::bf16 *)((uint8_t *)wide + wide_bytes);
        f32_to_bf16_kernel<<<(unsigned)(((uint64_t)n * in + 255) / 256), 256, 0, st>>>(rows, (const float *)x->ptr,
                                                                                       (uint64_t)n * in);
        xb = rows;
    }
    if (cublasSetStream(g_cublas, st) != CUBLAS_STATUS_SUCCESS) {
        return 0;
    }
    cuda_cublas_ws_prep(st);
    const float alpha = 1.f, beta = 0.f;
    return cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, outs, n, in, &alpha, wide, CUDA_R_16BF, in, xb,
                                  CUDA_R_16BF, in, &beta, out->ptr, CUDA_R_32F, outs, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "Hy4 Q8_0 dense");
}
extern "C" int ds4_gpu_hy4_store(ds4_hy4_cache *c, const ds4_gpu_tensor *raw, const float *norm,
                                 uint32_t pos, uint32_t n) {
    if (!norm) {
        return 0;
    }
    hy4::store<<<n, 256, 0, ds4_current_stream()>>>(c->latent->ptr, (hy4::bf16 *)c->rope->ptr,
                                                    (const float *)raw->ptr, norm, c->cap, pos, c->fp8);
    return cuda_ok(cudaGetLastError(), "Hy4 MLA cache");
}

namespace hy4 {
// Store FP32 pool operands and the three spatial positions of each slot.
// A partial four-token group may start in the preceding prefill chunk.
__global__ void stage_group(float *recent, const float *v, const float *g, const int *positions,
                            unsigned cap, unsigned pos) {
    const unsigned r = blockIdx.x, d = threadIdx.x;
    float *s = recent + (uint64_t)((pos + r) % cap) * 259;
    s[d] = v[r * 128 + d];
    s[128 + d] = g[r * 128 + d];
    if (d < 3) {
        ((int *)(s + 256))[d] = positions[r * 3 + d];
    }
}
__global__ void pool(bf16 *groups, const float *recent, const float *ape, const float *norm, unsigned cap,
                     unsigned first) {
    const unsigned group = first + blockIdx.x, d = threadIdx.x;
    float g[4], v[4], peak = -INFINITY;
    for (unsigned j = 0; j < 4; j++) {
        const float *s = recent + (uint64_t)((4 * group + j) % cap) * 259;
        g[j] = s[128 + d] + ape[j * 128 + d];
        v[j] = s[d];
        peak = fmaxf(peak, g[j]);
    }
    float z = 0, pooled = 0;
    for (unsigned j = 0; j < 4; j++) {
        const float w = expf(g[j] - peak);
        z += w;
        pooled += w * v[j];
    }
    pooled /= z;
    float inv = rsqrtf(sum(pooled * pooled) / 128.f + 1e-5f);
    __shared__ float key[128];
    key[d] = bf(pooled * inv * norm[d]);
    __syncthreads();
    if (d < 64) {
        groups[(uint64_t)group * 128 + d] = __float2bfloat16(key[d]);
    }
    if (d < 32) {
        const int *p = (const int *)(recent + (uint64_t)((4 * group) % cap) * 259 + 256);
        float a = key[64 + 2 * d], b = key[65 + 2 * d];
        rotate(a, b, d, p, 1e7f);
        groups[(uint64_t)group * 128 + 64 + 2 * d] = __float2bfloat16(a);
        groups[(uint64_t)group * 128 + 65 + 2 * d] = __float2bfloat16(b);
    }
}

__global__ void index_scores(float *tile, const float *q, const float *weights, const bf16 *groups,
                             unsigned pos, unsigned first) {
    const unsigned lane = threadIdx.x % 32, j = blockIdx.x * 8 + threadIdx.x / 32, row = blockIdx.y,
                   group = first + j;
    float score = -INFINITY;
    if (group < (pos + row) / 4) {
        float key[4];
        for (unsigned i = 0; i < 4; i++) {
            key[i] = __bfloat162float(groups[(uint64_t)group * 128 + i * 32 + lane]);
        }
        score = 0;
        for (unsigned h = 0; h < 16; h++) {
            const float *qh = q + (row * 16 + h) * 128;
            float dot = 0;
            for (unsigned i = 0; i < 4; i++) {
                dot += key[i] * bf(qh[i * 32 + lane]);
            }
            dot = warp_sum(dot);
            score += fmaxf(0.f, dot) * weights[row * 16 + h];
        }
    }
    if (!lane) {
        tile[row * (gridDim.x * 8) + j] = score;
    }
}
// Wide radix selection orders ties by group ID. Restore score order for
// attention and draft seeds. The last slot in each 512-entry row is padding.
__global__ void index_order(int *ids, const float *tile, unsigned stride) {
    using Sort = cub::BlockRadixSort<float, 128, 4, int>;
    __shared__ typename Sort::TempStorage scratch;
    ids += 512 * blockIdx.x;
    tile += stride * blockIdx.x;
    float scores[4];
    int keys[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        keys[i] = ids[4 * threadIdx.x + i];
        scores[i] = tile[keys[i]];
    }
    Sort(scratch).SortDescending(scores, keys);
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        ids[4 * threadIdx.x + i] = keys[i];
    }
}

__global__ void __launch_bounds__(GLMVQ_IDX_THREADS) index_mma(float *tile, const float *q,
        const float *w, const bf16 *groups, unsigned count, unsigned rows, unsigned pos, unsigned first) {
    glmvq_index_tile<bf16, true>(tile, q, w, groups + (uint64_t)first * 128, count, rows, pos, first);
}

__global__ void __launch_bounds__(GLMVQ_IDW_THREADS, 1) index_walk(float *tile, const float *q,
        const float *w, const bf16 *groups, unsigned count, unsigned rows, unsigned pos, unsigned first) {
    glmvq_walk_rows<true>(tile, q, w, groups + (uint64_t)first * 128, count, rows, pos,
                          1024 / GLMVQ_IDW_POOLS, first);
}

// The older 511 entries are sorted and precede this slice on ties. Only
// strict improvements can displace them. Rank a short list directly, or
// leave the original rows untouched for the stable block sort.
__device__ __forceinline__ bool index_insert(int *ids, float *best, const float *tile, unsigned first) {
    constexpr unsigned limit = 32;
    __shared__ unsigned count, added[limit];
    __shared__ float top[limit];
    const unsigned t = threadIdx.x;
    if (!t) { count = 0; }
    const float floor = best[510];
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned j = i * 128 + t;
        const float v = tile[j];
        if (v > floor) {
            const unsigned k = atomicAdd(&count, 1u);
            if (k < limit) {
                top[k] = v;
                added[k] = first + j;
            }
        }
    }
    __syncthreads();
    const unsigned n = count;
    if (n > limit) { return false; }
    if (!n) { return true; }

    unsigned rank = 511;
    if (t < n) {
        unsigned lo = 0, hi = 511;
        const float v = top[t];
        #pragma unroll
        for (unsigned k = 0; k < 9; ++k) {
            const unsigned mid = (lo + hi) / 2;
            if (best[mid] >= v) { lo = mid + 1; } else { hi = mid; }
        }
        rank = lo;
        for (unsigned i = 0; i < n; ++i) {
            rank += top[i] > v || (top[i] == v && added[i] < added[t]);
        }
    }
    float old[4];
    int keys[4];
    unsigned pos[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned j = t + 128 * i;
        old[i] = j < 511 ? best[j] : -INFINITY;
        keys[i] = j < 511 ? ids[j] : -1;
        pos[i] = j;
    }
    for (unsigned k = 0; k < n; ++k) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            pos[i] += top[k] > old[i];
        }
    }
    __syncthreads();
    if (rank < 511) {
        best[rank] = top[t];
        ids[rank] = (int)added[t];
    }
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        if (pos[i] < 511) {
            best[pos[i]] = old[i];
            ids[pos[i]] = keys[i];
        }
    }
    return true;
}

template <bool Insert>
__global__ void index_merge(int *ids, float *best, const float *tile, unsigned first) {
    using Sort = cub::BlockRadixSort<float, 128, 12, int>;
    __shared__ typename Sort::TempStorage scratch;
    const unsigned r = blockIdx.x;
    if (Insert && index_insert(ids + r * 512, best + r * 512, tile + r * 1024, first)) {
        return;
    }
    float scores[12];
    int values[12];
    for (unsigned i = 0; i < 12; i++) {
        const unsigned j = threadIdx.x * 12 + i;
        if (j < 512) {
            scores[i] = first && j < 511 ? best[r * 512 + j] : -INFINITY;
            values[i] = first && j < 511 ? ids[r * 512 + j] : -1;
        } else {
            scores[i] = tile[r * 1024 + j - 512];
            values[i] = (int)(first + j - 512);
        }
    }
    Sort(scratch).SortDescending(scores, values);
    for (unsigned i = 0; i < 12; i++) {
        const unsigned j = threadIdx.x * 12 + i;
        if (j < 511) {
            best[r * 512 + j] = scores[i];
            ids[r * 512 + j] = values[i];
        }
    }
}

// The selector keeps the current incomplete group after 511 completed groups.
template <unsigned HEADS> struct FlashKeys {
    static constexpr unsigned heads = HEADS, query_dim = 256;
    static constexpr bool contiguous = false, has_sinks = true;
    unsigned pos0, cap;
    const int *groups;
    const float *sinks;
    __device__ unsigned count(unsigned at) const {
        if constexpr (HEADS == 64) {
            return min(at + 1, 512u);
        }
        return at < 2048 ? at + 1 : 511 * 4 + at % 4 + 1;
    }
    __device__ unsigned at(unsigned row, unsigned position, unsigned slot) const {
        if constexpr (HEADS == 64) {
            return (position + 1 - count(position) + slot) % cap;
        }
        if (position < 2048) {
            return slot;
        }
        const unsigned group = slot < 511 * 4 ? groups[row * 512 + slot / 4] : position / 4;
        return group * 4 + slot % 4;
    }
};
/* DFly2 draft rows: each reads the last committed row's selection (one list
 * of 511 groups and its tail group) and the draft keys from pos0 to its own
 * position, as `attend` with DRAFT walks them. */
struct DraftKeys {
    static constexpr unsigned heads = 32, query_dim = 256;
    static constexpr bool contiguous = false, has_sinks = true;
    unsigned pos0, cap;
    const int *groups;
    const float *sinks;
    __device__ unsigned history() const {
        const unsigned base = pos0 - 1;
        return base < 2048 ? pos0 : 511 * 4 + base % 4 + 1;
    }
    __device__ unsigned count(unsigned at) const { return history() + at - pos0 + 1; }
    __device__ unsigned at(unsigned, unsigned, unsigned slot) const {
        const unsigned base = pos0 - 1, keep = history();
        if (slot >= keep) {
            return pos0 + slot - keep;
        }
        if (base < 2048) {
            return slot;
        }
        return (slot < 511 * 4 ? groups[slot / 4] : base / 4) * 4 + slot % 4;
    }
};
// `partial` set: this CTA covers key tiles [y * per, y * per + per) of its row.
template <class Keys, bool FP8>
__global__ void __launch_bounds__(Keys::heads * 4, 1)
    flash(bf16 *out, float *partial, float *stats, const bf16 *qa, const float *q, const void *latent,
          const int8_t *exps, const bf16 *rope, Keys keys, unsigned per) {
    l31_fa_tile<FP8>(out, partial, stats, q, qa, latent, exps, rope, keys, per, 0.0625f);
}
// One row's key splits merged (l31_fa_combine with HEADS heads and BF16 rows).
template <unsigned HEADS>
__global__ void combine(bf16 *out, const float *partial, const float *stats, unsigned splits) {
    const unsigned row = blockIdx.x, head = blockIdx.y, col = threadIdx.x * 2;
    float peak = -INFINITY;
    for (unsigned s = 0; s < splits; s++) {
        peak = fmaxf(peak, stats[(((uint64_t)row * splits + s) * HEADS + head) * 2]);
    }
    const float ref = peak == -INFINITY ? 0.0f : peak;
    float sum = 0.0f, a = 0.0f, b = 0.0f;
    for (unsigned s = 0; s < splits; s++) {
        const uint64_t at = ((uint64_t)row * splits + s) * HEADS + head;
        const float w = exp2f(stats[at * 2] - ref);
        sum += w * stats[at * 2 + 1];
        const float2 v = *(const float2 *)(partial + at * 512 + col);
        a += w * v.x;
        b += w * v.y;
    }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    *(__nv_bfloat162 *)(out + ((uint64_t)row * HEADS + head) * 512 + col) = __floats2bfloat162_rn(a * inv, b * inv);
}
/* Prefill rows take one CTA each. Decode and verify rows split their keys
 * over the SMs (Ling-3.1's scheme), and `combine` writes the BF16 rows: one
 * row of 512 window or 2,048 selected keys is too little work for one CTA. */
enum { FLASH_ROWS = 16, FLASH_SPLITS = 48 };
// keys_max bounds every row's key count (a draft row adds its draft keys).
template <class Keys, bool FP8>
static bool launch_flash(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *q,
                         const ds4_hy4_cache *c, Keys keys, unsigned rows, unsigned keys_max) {
    constexpr unsigned HEADS = Keys::heads, bytes = FP8 ? L31_FA8_SMEM : L31_FA_SMEM;
    static const cudaError_t setup =
        cudaFuncSetAttribute(flash<Keys, FP8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (setup != cudaSuccess) {
        return false;
    }
    const unsigned pos = keys.pos0;
    const auto *exps = FP8 ? (const int8_t *)c->latent->ptr + (size_t)c->cap * 512 : nullptr;
    unsigned splits = 1, per = UINT32_MAX;
    float *partial = nullptr, *stats = nullptr;
    if (rows < FLASH_ROWS) {
        const unsigned tiles = (std::min(pos + rows, keys_max) + GLMVQ_FA_KEYS - 1) / GLMVQ_FA_KEYS;
        const unsigned want = std::max(1u, std::min(tiles, FLASH_SPLITS / rows));
        per = (tiles + want - 1) / want;
        splits = (tiles + per - 1) / per;
        if (splits > 1) {
            partial = (float *)cuda_tmp_alloc((uint64_t)rows * splits * HEADS * (512 + 2) * sizeof(float),
                                              "Hy4 flash splits");
            if (!partial) {
                return false;
            }
            stats = partial + (uint64_t)rows * splits * HEADS * 512;
        } else {
            per = UINT32_MAX;
        }
    }
    flash<Keys, FP8><<<dim3(rows, splits), HEADS * 4, bytes, ds4_current_stream()>>>(
        (bf16 *)out->ptr, partial, stats, (const bf16 *)a->ptr, (const float *)q->ptr, c->latent->ptr, exps,
        (const bf16 *)c->rope->ptr, keys, per);
    if (partial) {
        combine<HEADS><<<dim3(rows, HEADS), 256, 0, ds4_current_stream()>>>((bf16 *)out->ptr, partial, stats,
                                                                         splits);
    }
    return true;
}

template <bool FP8, bool DRAFT>
__global__ void attend(float *out, const float *q_abs, const float *q, const void *latent, const bf16 *rope,
                       const int *groups, const float *sinks, unsigned cap, unsigned pos, unsigned heads) {
    const unsigned h = blockIdx.x, r = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned at = DRAFT ? pos - 1 : pos + r, group = at / 4;
    const bool window = heads == 64, indexed = !window && at >= 2048;
    const unsigned history = window ? min(at + 1, 512u) : indexed ? 511 * 4 + at % 4 + 1 : at + 1;
    const unsigned count = history + (DRAFT ? r + 1 : 0);
    const unsigned start = window ? at + 1 - history : 0;
    const float *qrow = q_abs + (r * heads + h) * 512;
    const float *qrot = q + (r * heads + h) * 256 + 192;
    float query[16], accum[16] = {};
    for (unsigned i = 0; i < 16; i++) {
        query[i] = qrow[i * 32 + lane];
    }
    float peak = sinks[h], z = warp ? 0.f : 1.f;
    for (unsigned j = warp; j < count; j += 8) {
        const unsigned token =
            DRAFT && j >= history ? pos + (j - history)
            : indexed
                ? ((j < 511 * 4 ? (unsigned)groups[(DRAFT ? 0 : r * 512) + j / 4] : group) * 4 + j % 4)
                : start + j;
        const unsigned slot = token % cap;
        const float scale = FP8 ? l31_pow2(((const int8_t *)latent)[(uint64_t)cap * 512 + slot]) : 1.f;
        float val[16], dot = 0;
        for (unsigned i = 0; i < 16; i++) {
            const uint64_t k = (uint64_t)slot * 512 + i * 32 + lane;
            val[i] = FP8 ? e4m3(((const uint8_t *)latent)[k]) * scale
                         : __bfloat162float(((const bf16 *)latent)[k]);
            dot += query[i] * val[i];
        }
        for (unsigned i = lane; i < 64; i += 32) {
            dot += qrot[i] * __bfloat162float(rope[(uint64_t)slot * 64 + i]);
        }
        dot = warp_sum(dot) * 0.0625f;
        const float next = fmaxf(peak, dot), prior = expf(peak - next), weight = expf(dot - next);
        z = z * prior + weight;
        for (unsigned i = 0; i < 16; i++) {
            accum[i] = accum[i] * prior + val[i] * weight;
        }
        peak = next;
    }
    __shared__ float peaks[8], totals[8], parts[8][512];
    if (!lane) {
        peaks[warp] = peak;
        totals[warp] = z;
    }
    for (unsigned i = 0; i < 16; i++) {
        parts[warp][i * 32 + lane] = accum[i];
    }
    __syncthreads();
    float maximum = peaks[0];
    for (unsigned w = 1; w < 8; w++) {
        maximum = fmaxf(maximum, peaks[w]);
    }
    float den = 0, scale[8];
    for (unsigned w = 0; w < 8; w++) {
        scale[w] = expf(peaks[w] - maximum);
        den += totals[w] * scale[w];
    }
    for (unsigned d = threadIdx.x; d < 512; d += blockDim.x) {
        float v = 0;
        for (unsigned w = 0; w < 8; w++) {
            v += parts[w][d] * scale[w];
        }
        out[(r * heads + h) * 512 + d] = v / den;
    }
}
} // namespace hy4

extern "C" int ds4_gpu_hy4_pool(ds4_hy4_cache *c, const ds4_gpu_tensor *v, const ds4_gpu_tensor *g,
                                const ds4_gpu_tensor *p, const float *ape, const float *norm, uint32_t pos,
                                uint32_t rows) {
    if (!ape || !norm || !c->recent || !c->groups) {
        return 0;
    }
    hy4::stage_group<<<rows, 128, 0, ds4_current_stream()>>>((float *)c->recent->ptr, (const float *)v->ptr,
                                                             (const float *)g->ptr, (const int *)p->ptr,
                                                             c->recent_cap, pos);
    const uint32_t first = pos / 4, end = (pos + rows) / 4;
    if (end > first) {
        hy4::pool<<<end - first, 128, 0, ds4_current_stream()>>>(
            (hy4::bf16 *)c->groups->ptr, (const float *)c->recent->ptr, ape, norm, c->recent_cap, first);
    }
    return cuda_ok(cudaGetLastError(), "Hy4 IndexPool");
}
extern "C" int ds4_gpu_hy4_index(ds4_gpu_tensor *ids, ds4_gpu_tensor *tile, ds4_gpu_tensor *best,
                                 const ds4_gpu_tensor *q, const ds4_gpu_tensor *w, const ds4_hy4_cache *c,
                                 uint32_t pos, uint32_t rows, ds4_hy4_family family) {
    constexpr unsigned smem = (GLMVQ_IDX_ROWS * 16 + GLMVQ_IDX_POOLS) * GLMVQ_IDX_PITCH *
                              sizeof(hy4::bf16) + GLMVQ_IDX_ROWS * 16 * sizeof(float);
    static const bool supported = cudaFuncSetAttribute(hy4::index_mma, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       smem) == cudaSuccess;
    const char *env = getenv("DS4_HY4_INDEX_MMA");
    const bool mma = supported && rows >= 16 && !(env && strcmp(env, "0") == 0);
    // A CTA walks all eight pool tiles with the same queries. Short
    // batches need the older grid to fill the SMs.
    static const bool walk_smem = g_cuda_sm121 &&
        cudaFuncSetAttribute(hy4::index_walk, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             GLMVQ_IDW_SMEM) == cudaSuccess;
    const char *hint = getenv("DS4_HY41_INDEX_WALK");
    const bool walk = g_cuda_sm121 && family == DS4_HY41_VQ && rows >= 512 && walk_smem &&
                      (!hint || strcmp(hint, "0"));
    const dim3 grid = walk ? dim3((rows + GLMVQ_IDW_ROWS - 1) / GLMVQ_IDW_ROWS)
                           : dim3(1024 / GLMVQ_IDX_POOLS, (rows + GLMVQ_IDX_ROWS - 1) / GLMVQ_IDX_ROWS);
    const auto score = walk ? hy4::index_walk : hy4::index_mma;
    const char *insert = getenv("DS4_HY41_INDEX_INSERT");
    const bool sparse = g_cuda_sm121 && family == DS4_HY41_VQ && rows >= 512 && (!insert || strcmp(insert, "0"));
    const uint32_t groups = (pos + rows - 1) / 4;
    // Decode can fit the full score row in prefill scratch. Select once
    // across the history instead of serializing a sort per 1,024 groups.
    constexpr unsigned parts = 32;
    const unsigned stride = (groups + 7) / 8 * 8;
    const char *wide = getenv("DS4_HY41_INDEX_WIDE");
    if (g_cuda_sm121 && family == DS4_HY41_VQ && rows <= 8 && groups >= 8192 &&
        tile->bytes >= (uint64_t)rows * stride * sizeof(float) &&
        best->bytes >= (uint64_t)rows * axk2_topk_wide_words(parts) * sizeof(uint32_t) &&
        (!wide || strcmp(wide, "0"))) {
        const auto stream = ds4_current_stream();
        hy4::index_scores<<<dim3(stride / 8, rows), 256, 0, stream>>>(
            (float *)tile->ptr, (const float *)q->ptr, (const float *)w->ptr,
            (const hy4::bf16 *)c->groups->ptr, pos, 0);
        if (!cuda_ok(axk2_topk_wide<512>((uint32_t *)ids->ptr, (float *)tile->ptr, rows, groups, stride,
                                        (uint32_t *)best->ptr, parts, stream), "Hy4.1 index select")) {
            return 0;
        }
        hy4::index_order<<<rows, 128, 0, stream>>>((int *)ids->ptr, (float *)tile->ptr, stride);
        return cuda_ok(cudaGetLastError(), "Hy4.1 index order");
    }
    for (uint32_t first = 0; first < groups; first += 1024) {
        if (mma) {
            score<<<grid, GLMVQ_IDX_THREADS, walk ? GLMVQ_IDW_SMEM : smem, ds4_current_stream()>>>(
                (float *)tile->ptr, (const float *)q->ptr, (const float *)w->ptr,
                (const hy4::bf16 *)c->groups->ptr, std::min(1024u, groups - first), rows, pos, first);
        } else {
            hy4::index_scores<<<dim3(128, rows), 256, 0, ds4_current_stream()>>>(
                (float *)tile->ptr, (const float *)q->ptr, (const float *)w->ptr,
                (const hy4::bf16 *)c->groups->ptr, pos, first);
        }
        const auto merge = sparse && first >= 16384 ? hy4::index_merge<true> : hy4::index_merge<false>;
        merge<<<rows, 128, 0, ds4_current_stream()>>>((int *)ids->ptr, (float *)best->ptr,
                                                       (const float *)tile->ptr, first);
    }
    return cuda_ok(cudaGetLastError(), "Hy4 top complete groups");
}
extern "C" int ds4_gpu_hy4_flash(uint32_t rows, int draft) {
    static const char *flash = getenv("DS4_HY4_FLASH"), *decode = getenv("DS4_HY4_FLASH_DECODE"),
                      *drafts = getenv("DS4_HY4_FLASH_DRAFT");
    static const bool off = flash && strcmp(flash, "0") == 0, decode_off = decode && strcmp(decode, "0") == 0,
                      draft_off = drafts && strcmp(drafts, "0") == 0;
    return !(draft && draft_off) && !off && (rows >= hy4::FLASH_ROWS || !decode_off);
}
/* Target and draft rows (ds4_gpu_hy4_flash) go through the tiled kernel,
 * reading BF16 q_abs, straight into `pack` as the v_b projection's BF16
 * operand (DS4_HY4_HEAD_PACKED); draft rows under DS4_HY4_FLASH_DRAFT=0, and
 * decode rows under DS4_HY4_FLASH_DECODE=0, read F32 q_abs and write F32
 * `out` (DS4_HY4_HEAD_F32). Returns -1 on failure. */
extern "C" int ds4_gpu_hy4_attention(ds4_gpu_tensor *out, ds4_gpu_tensor *pack, const ds4_gpu_tensor *a,
                                     const ds4_gpu_tensor *q, const ds4_hy4_cache *c, const ds4_gpu_tensor *ids,
                                     const float *sinks, uint32_t pos, uint32_t rows, uint32_t heads, int draft) {
    if (!sinks) {
        return -1;
    }
    if (ds4_gpu_hy4_flash(rows, draft)) {
        const int *groups = ids ? (const int *)ids->ptr : nullptr;
        const hy4::FlashKeys<64> window{pos, c->cap, groups, sinks};
        const hy4::FlashKeys<32> sparse{pos, c->cap, groups, sinks};
        const hy4::DraftKeys drafted{pos, c->cap, groups, sinks};
        // DFly2 taps only sparse layers.
        const bool launched =
            draft ? heads == 32 && (c->fp8 ? hy4::launch_flash<hy4::DraftKeys, true>(pack, a, q, c, drafted, rows, 2048 + rows)
                                           : hy4::launch_flash<hy4::DraftKeys, false>(pack, a, q, c, drafted, rows, 2048 + rows))
            : heads == 64 ? hy4::launch_flash<hy4::FlashKeys<64>, false>(pack, a, q, c, window, rows, 512)
            : c->fp8      ? hy4::launch_flash<hy4::FlashKeys<32>, true>(pack, a, q, c, sparse, rows, 2048)
                          : hy4::launch_flash<hy4::FlashKeys<32>, false>(pack, a, q, c, sparse, rows, 2048);
        // q_abs is BF16 here, so the F32 kernels cannot stand in.
        return launched && cuda_ok(cudaGetLastError(), "Hy4 flash MLA") ? DS4_HY4_HEAD_PACKED : -1;
    }
    auto kernel = draft ? (c->fp8 ? hy4::attend<true, true> : hy4::attend<false, true>)
                        : (c->fp8 ? hy4::attend<true, false> : hy4::attend<false, false>);
    kernel<<<dim3(heads, rows), 256, 0, ds4_current_stream()>>>(
        (float *)out->ptr, (const float *)a->ptr, (const float *)q->ptr, c->latent->ptr,
        (const hy4::bf16 *)c->rope->ptr, ids ? (const int *)ids->ptr : nullptr, sinks, c->cap, pos, heads);
    return cuda_ok(cudaGetLastError(), "Hy4 absorbed MLA") ? DS4_HY4_HEAD_F32 : -1;
}

// Vision uses a learned 128² grid with the source's fractional scale factor.
__global__ static void hy4_vision_pos(float *x, const __nv_bfloat16 *table, uint32_t gh, uint32_t gw) {
    const uint32_t row = blockIdx.x;
    const float y = fmaxf(0.f, (row / gw + 0.5f) * 128.f / (gh + 0.1f) - 0.5f);
    const float col = fmaxf(0.f, (row % gw + 0.5f) * 128.f / (gw + 0.1f) - 0.5f);
    const uint32_t y0 = (uint32_t)y, x0 = (uint32_t)col, y1 = min(y0 + 1, 127u), x1 = min(x0 + 1, 127u);
    for (uint32_t d = threadIdx.x; d < 1152; d += blockDim.x) {
        const float a = __bfloat162float(table[(y0 * 128 + x0) * 1152 + d]),
                    b = __bfloat162float(table[(y0 * 128 + x1) * 1152 + d]);
        const float c = __bfloat162float(table[(y1 * 128 + x0) * 1152 + d]),
                    e = __bfloat162float(table[(y1 * 128 + x1) * 1152 + d]);
        const float top = fmaf(col - x0, b - a, a), bottom = fmaf(col - x0, e - c, c);
        x[row * 1152 + d] = hy4::bf(x[row * 1152 + d] + hy4::bf(fmaf(y - y0, bottom - top, top)));
    }
}
// SigLIP2 has the same 16 x 72 full-frame attention as Ling-3.2. Its idle
// FFN buffer holds all three BF16 planes until the output projection.
extern "C" int ds4_gpu_hy4_vision_attn(ds4_gpu_tensor *out, const ds4_gpu_tensor *qkv, ds4_gpu_tensor *mid,
                                        uint32_t rows) {
    const uint64_t plane = (uint64_t)rows * L32_VIT_WIDTH;
    if (!rows || rows > 16384 || !out || !qkv || out->bytes < plane * sizeof(float) ||
        qkv->bytes < 3 * plane * sizeof(float)) {
        return 0;
    }
    if (!g_cuda_sm121 || !mid || mid->bytes < 3 * plane * sizeof(hy4::bf16)) {
        return ds4_gpu_v41_dense_attn_tensor(out, qkv, rows, 16, 72);
    }
    auto *q = (hy4::bf16 *)mid->ptr;
    return cuda_ok(l32_vit_flash((float *)out->ptr, (const float *)qkv->ptr, q, q + plane, rows, 0, rows,
                                 ds4_current_stream()), "Hy4.1 vision attention");
}

extern "C" int ds4_gpu_hy4_vision_pos(ds4_gpu_tensor *x, const ds4_gpu_tensor *table, uint32_t gh,
                                      uint32_t gw) {
    if (!gh || !gw || (uint64_t)gh * gw > 16384 || !x || !table) {
        return 0;
    }
    hy4_vision_pos<<<gh * gw, 256, 0, ds4_current_stream()>>>((float *)x->ptr,
                                                              (const __nv_bfloat16 *)table->ptr, gh, gw);
    return cuda_ok(cudaGetLastError(), "Hy4 vision position embedding");
}

__global__ static void hy4_branch_add(float *out, const float *a, const float *b, const float *gate,
                                      uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = hy4::bf(b[i]);
        out[i] = hy4::bf(hy4::bf(a[i]) + (gate ? hy4::bf(v * gate[i % 3072]) : v));
    }
}
extern "C" int ds4_gpu_hy4_add(ds4_gpu_tensor *out, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
                               const float *gate, uint32_t n) {
    hy4_branch_add<<<(n + 255) / 256, 256, 0, ds4_current_stream()>>>(
        (float *)out->ptr, (const float *)a->ptr, (const float *)b->ptr, gate, n);
    return cuda_ok(cudaGetLastError(), "Hy4 residual add");
}
