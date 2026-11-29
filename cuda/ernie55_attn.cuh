#include <algorithm>
#include <cublas_v2.h>

/* Interleaved RoPE for attention, NeoX for the DSA index. The HCA YaRN
 * correction range is floor/ceil(correction_dim(32/1)) = 15..25. */
__device__ __forceinline__ void ernie_angle(int pair, int pos, bool yarn, float &s, float &c) {
    float freq = powf(yarn ? 160000.f : 8000000.f, -float(pair) / 32.f);
    if (yarn) {
        freq *= 1.f - .9375f * fminf(1.f, fmaxf(0.f, float(pair - 15) * .1f));
    }
    sincosf(float(pos) * freq, &s, &c);
}
__global__ void ernie_rope(float *x, int width, int heads, int pos, bool yarn, bool inverse) {
    const int head = blockIdx.x, row = blockIdx.y, pair = threadIdx.x;
    x += ((size_t)row * heads + head) * width + width - 64 + pair * 2;
    float s, c;
    ernie_angle(pair, pos + row, yarn, s, c);
    if (inverse) {
        s = -s;
    }
    float a = x[0], b = x[1];
    x[0] = glmvq_round(a * c - b * s);
    x[1] = glmvq_round(a * s + b * c);
}
__global__ void ernie_hca_write(ernie_bf *raw, float *partial, const float *kv, const float *keys,
                                const float *scores, const float *ape, int pos, int ring) {
    int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    int at = (pos + t) % ring;
    raw[at * 512 + d] = __float2bfloat16_rn(kv[t * 512 + d]);
    if (partial) {
        partial[at * 1024 + d] = keys[t * 512 + d];
        partial[at * 1024 + 512 + d] = scores[t * 512 + d] + ape[((pos + t) % 128) * 512 + d];
    }
}
__global__ void ernie_compress(ernie_bf *cache, const float *partial, const ernie_bf *norm, int first,
                               int ring) {
    int block = first + blockIdx.x, pos = block * 128;
    __shared__ float value[512];
    float ss = 0.f;
    for (int d = threadIdx.x; d < 512; d += blockDim.x) {
        float high = -INFINITY;
        for (int i = 0; i < 128; i++) {
            high = fmaxf(high, partial[((pos + i) % ring) * 1024 + 512 + d]);
        }
        float sum = 0.f, z = 0.f;
        for (int i = 0; i < 128; i++) {
            const float *p = partial + ((pos + i) % ring) * 1024;
            float w = expf(p[512 + d] - high);
            sum = fmaf(w, p[d], sum);
            z += w;
        }
        float v = sum / z;
        value[d] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(ernie_sum(ss) / 512.f + 1e-6f);
    for (int d = threadIdx.x; d < 512; d += blockDim.x) {
        value[d] *= inv * float(norm[d]);
    }
    __syncthreads();
    for (int d = threadIdx.x; d < 512; d += blockDim.x) {
        float v = value[d];
        if (d >= 448) {
            float s, c;
            ernie_angle((d - 448) / 2, pos, true, s, c);
            v = v * c + (d % 2 ? s : -s) * value[d ^ 1];
        }
        cache[block * 512 + d] = __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ float ernie_scale(float x) { return exp2f(ceilf(log2f(fmaxf(x, 1e-10f) / 448.f))); }
__device__ __forceinline__ float ernie_wmax(float x) {
    for (int d = 16; d; d >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
    }
    return x;
}
__global__ void ernie_mla_store(uint8_t *cache, const float *kv, int pos) {
    int t = blockIdx.x, lane = threadIdx.x % 32, group = threadIdx.x / 32;
    auto *p = cache + (size_t)(pos + t) * 656;
    kv += t * 576;
    float peak = 0.f;
    for (int i = 0; i < 4; i++) {
        peak = fmaxf(peak, fabsf(kv[group * 128 + i * 32 + lane]));
    }
    const float scale = ernie_scale(ernie_wmax(peak));
    for (int i = 0; i < 4; i++) {
        int d = group * 128 + i * 32 + lane;
        p[d] = __nv_fp8_e4m3(kv[d] / scale).__x;
    }
    if (!lane) {
        ((float *)(p + 512))[group] = scale;
    }
    if (threadIdx.x < 64) {
        ((ernie_bf *)(p + 528))[threadIdx.x] = __float2bfloat16_rn(kv[512 + threadIdx.x]);
    }
}
template <bool KEY>
__global__ void ernie_index_prepare(float *values, uint8_t *cache, const ernie_bf *w, const ernie_bf *bias,
                                    int pos) {
    const int t = blockIdx.y, head = blockIdx.x, d = threadIdx.x;
    values += (t * (KEY ? 1 : 64) + head) * 128;
    __shared__ float state[128];
    float v = values[d];
    if (KEY) {
        float mean = ernie_sum(v) / 128.f;
        float dv = v - mean;
        float inv = rsqrtf(ernie_sum(dv * dv) / 128.f + 1e-6f);
        v = glmvq_round(dv * inv * float(w[d]) + float(bias[d]));
    }
    state[d] = v;
    __syncthreads();
    if (d < 64) {
        float s, c;
        ernie_angle(d % 32, pos + t, false, s, c);
        v = glmvq_round(v * c + (d < 32 ? -s : s) * state[d ^ 32]);
    }
    for (int stride = 1; stride < 128; stride <<= 1) {
        __syncthreads();
        state[d] = v;
        __syncthreads();
        float other = state[d ^ stride];
        v = d & stride ? other - v : other + v;
    }
    v = glmvq_round(v * .08838834764831844f);
    float peak = ernie_wmax(fabsf(v));
    __syncthreads();
    if (!(d % 32)) {
        state[d / 32] = peak;
    }
    __syncthreads();
    const float scale = ernie_scale(fmaxf(fmaxf(state[0], state[1]), fmaxf(state[2], state[3])));
    const uint8_t b = __nv_fp8_e4m3(v / scale).__x;
    if (KEY) {
        uint8_t *p = cache + (size_t)(pos + t) * 132;
        p[d] = b;
        if (!d) {
            *(float *)(p + 128) = scale;
        }
    } else {
        values[d] = glmvq_e4m3(b) * scale;
    }
}

__global__ void ernie_index_scores(float *scores, const float *queries, const float *weights,
                                   const uint8_t *keys, int pos, int nkeys, int stride) {
    int lane = threadIdx.x % 32, k = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, t = blockIdx.y;
    if (k >= nkeys) {
        return;
    }
    float total = -INFINITY;
    if (k < pos + t - 127) {
        const uint8_t *p = keys + (size_t)k * 132;
        float key[4];
        for (int d = 0; d < 4; d++) {
            key[d] = glmvq_e4m3(p[d * 32 + lane]) * *(const float *)(p + 128);
        }
        total = 0;
        for (int h = 0; h < 64; h++) {
            const float *q = queries + (t * 64 + h) * 128;
            float v = 0;
            for (int d = 0; d < 4; d++) {
                v = fmaf(key[d], q[d * 32 + lane], v);
            }
            v = ernie_wsum(v);
            total = fmaf(fmaxf(v, 0.f), weights[t * 64 + h], total);
        }
        total *= .011048543456039806f;
    }
    if (!lane) {
        scores[(size_t)t * stride + k] = total;
    }
}

__device__ __forceinline__ float ernie_q8_value(const uint8_t *row, int k) {
    const uint8_t *block = row + (k / 32) * 34;
    return __half2float(*(const __half *)block) * float(((const int8_t *)(block + 2))[k % 32]);
}
__global__ void ernie_group_weights(ernie_bf *out, const uint8_t *w, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        out[i] = __float2bfloat16_rn(ernie_q8_value(w, i));
    }
}

// HCA output head mix in FP32, as tools/ernie55_ref.py: out[h][d] = sum_g
// mix[h][g] * in[g][d] after the inverse RoPE of dims 448-511, stored as the
// grouped projection's BF16 operand. A thread holds one dim of a row's 64
// heads; the pair (d, d + 1) of a rotation sits in adjacent lanes.
template <typename IN>
__global__ void __launch_bounds__(128) ernie_hca_vha(ernie_bf *out, const IN *in, const float *mix, int pos,
                                                     bool yarn) {
    __shared__ float4 weights[64 * 16];
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = threadIdx.x; i < 64 * 16; i += blockDim.x) {
        weights[i] = ((const float4 *)mix)[i];
    }
    in += (size_t)t * 32768 + d;
    float v[64];
#pragma unroll
    for (int g = 0; g < 64; g++) {
        v[g] = float(in[g * 512]);
    }
    // Warp-uniform: 128-thread blocks split the row at multiples of 32 dims.
    if (d >= 448) {
        float s, c;
        ernie_angle((d - 448) / 2, pos + t, yarn, s, c);
        s = -s;
#pragma unroll
        for (int g = 0; g < 64; g++) {
            const float other = __shfl_xor_sync(0xffffffffu, v[g], 1);
            v[g] = d & 1 ? glmvq_round(other * s + v[g] * c) : glmvq_round(v[g] * c - other * s);
        }
    }
    __syncthreads();
    out += (size_t)t * 32768 + d;
#pragma unroll 2
    for (int h = 0; h < 64; h++) {
        float acc = 0.f;
#pragma unroll
        for (int g = 0; g < 16; g++) {
            const float4 w = weights[h * 16 + g];
            acc = fmaf(w.x, v[4 * g], acc);
            acc = fmaf(w.y, v[4 * g + 1], acc);
            acc = fmaf(w.z, v[4 * g + 2], acc);
            acc = fmaf(w.w, v[4 * g + 3], acc);
        }
        out[h * 512] = __float2bfloat16_rn(acc);
    }
}

// Column-major BLAS sees adjacent token groups as interleaved columns. Up to
// eight decoded weight groups fit in the query slab released by attention.
static cublasStatus_t ernie_group_gemm(cublasHandle_t handle, cudaStream_t stream, float *out, const ernie_bf *input,
                                      const uint8_t *w, ernie_bf *weights, int rows, int groups_per_batch) {
    constexpr int groups = 8, k = 4096, m = 1024, matrix = k * m;
    const float one = 1, zero = 0;
    for (int g = 0; g < groups; g += groups_per_batch) {
        const int batch = std::min(groups - g, groups_per_batch);
        ernie_group_weights<<<batch * matrix / 256, 256, 0, stream>>>(
            weights, w + (size_t)g * matrix / 32 * 34, batch * matrix);
        auto rc = cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, rows, k,
                                             &one, weights, CUDA_R_16BF, k, matrix,
                                             input + g * k, CUDA_R_16BF, groups * k, k,
                                             &zero, out + g * m, CUDA_R_32F, groups * m, m, batch,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (rc != CUBLAS_STATUS_SUCCESS) {
            return rc;
        }
    }
    return CUBLAS_STATUS_SUCCESS;
}

constexpr int ERNIE_MLA_WEIGHTS = 64 * 448 * 512;

// Each head stores 192 key rows followed by 256 value rows. Both products
// reuse the same expanded weights across the attention operation.
template <bool VALUE>
static cublasStatus_t ernie_mla_gemm(cublasHandle_t handle, cudaStream_t stream, float *out, const float *x,
                                    ernie_bf *input, const ernie_bf *weights, int rows) {
    constexpr int m = VALUE ? 256 : 512, k = VALUE ? 512 : 192, stride = VALUE ? 512 : 256;
    const float one = 1, zero = 0;
    ernie_pack<<<rows * 64 * stride / 256, 256, 0, stream>>>(input, x, rows * 64 * stride);
    return cublasGemmStridedBatchedEx(handle, VALUE ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m, rows, k,
                                     &one, weights + (VALUE ? 192 * 512 : 0), CUDA_R_16BF, 512, 448 * 512,
                                     input, CUDA_R_16BF, 64 * stride, stride, &zero, out, CUDA_R_32F, 64 * m, m,
                                     64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// W_UK maps 192 no-position coordinates onto the 512 cached MLA dimensions.
__global__ void ernie_absorb(float *out, const float *q, const uint8_t *w) {
    int h = blockIdx.x, t = blockIdx.y, d = blockIdx.z * blockDim.x + threadIdx.x;
    q += (t * 64 + h) * 256;
    w += (size_t)h * 448 * 544;
    float v = 0.f;
    for (int k = 0; k < 192; k++) {
        v = fmaf(q[k], glmvq_round(ernie_q8_value(w + k * 544, d)), v);
    }
    out[(t * 64 + h) * 512 + d] = v;
}
template <bool MLA> __global__ void ernie_grouped(float *out, const float *x, const uint8_t *w) {
    constexpr int K = MLA ? 512 : 4096, M = MLA ? 256 : 1024, GROUPS = MLA ? 64 : 8;
    int t = blockIdx.y, group = blockIdx.z, row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int wr = MLA ? group * 448 + 192 + row : group * M + row;
    const uint8_t *weight = w + (size_t)wr * (K / 32) * 34;
    x += (t * GROUPS + group) * K;
    float sum = 0.f;
    for (int k = threadIdx.x % 32; k < K; k += 32) {
        sum = fmaf(x[k], glmvq_round(ernie_q8_value(weight, k)), sum);
    }
    sum = ernie_wsum(sum);
    if (!(threadIdx.x % 32)) {
        out[(t * GROUPS + group) * M + row] = MLA ? sum : glmvq_round(sum);
    }
}

enum ernie_att_kind { ERNIE_HCA, ERNIE_MLA, ERNIE_DRAFT };
template <ernie_att_kind KIND>
__global__ void ernie_attention(float *out, const float *q, const float *q_rope, const void *sinks,
                                const uint8_t *raw, const ernie_bf *comp, const uint32_t *selected,
                                const float *query_kv, int pos, int n, int ring) {
    constexpr int WARPS = 8;
    int h = blockIdx.x, t = blockIdx.y, p = pos + t, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int window_start = max(0, p - 127);
    int window = KIND == ERNIE_DRAFT ? max(0, pos - window_start) : p - window_start + 1;
    int extra = KIND == ERNIE_HCA ? (p + 1) / 128 : KIND == ERNIE_DRAFT ? n : min(window_start, 2048);
    float sink = KIND == ERNIE_MLA ? float(((const ernie_bf *)sinks)[h]) : ((const float *)sinks)[h];
    float high = sink, denom = warp == 0 ? 1.f : 0.f, a[16] = {}, query[16];
    for (int i = 0; i < 16; i++) {
        query[i] = q[(t * 64 + h) * 512 + i * 32 + lane];
    }
    for (int j = warp; j < window + extra; j += WARPS) {
        float key[16], score = 0.f;
        if constexpr (KIND == ERNIE_MLA) {
            int at = j < window             ? window_start + j
                     : window_start <= 2048 ? j - window
                                            : selected[t * 2048 + j - window];
            const uint8_t *row = raw + (size_t)at * 656;
            for (int i = 0; i < 16; i++) {
                key[i] = glmvq_e4m3(row[i * 32 + lane]) * ((const float *)(row + 512))[i / 4];
            }
            for (int i = 0; i < 2; i++) {
                score += q_rope[(t * 64 + h) * 256 + 192 + i * 32 + lane] *
                         float(((const ernie_bf *)(row + 528))[i * 32 + lane]);
            }
        } else {
            const ernie_bf *row = (const ernie_bf *)raw + ((window_start + j) % ring) * 512;
            if (KIND == ERNIE_HCA && j >= window) {
                row = comp + (j - window) * 512;
            }
            for (int i = 0; i < 16; i++) {
                key[i] = KIND == ERNIE_DRAFT && j >= window ? query_kv[(j - window) * 512 + i * 32 + lane]
                                                            : float(row[i * 32 + lane]);
            }
        }
        for (int i = 0; i < 16; i++) {
            score = fmaf(query[i], key[i], score);
        }
        score = ernie_wsum(score) * (KIND == ERNIE_MLA ? .0625f : .04419417382415922f);
        float peak = fmaxf(high, score), past = expf(high - peak), add = expf(score - peak);
        denom = denom * past + add;
        for (int i = 0; i < 16; i++) {
            a[i] = a[i] * past + add * key[i];
        }
        high = peak;
    }
    __shared__ float partial[WARPS][512], highs[WARPS], sums[WARPS];
    if (!lane) {
        highs[warp] = high;
        sums[warp] = denom;
    }
    for (int i = 0; i < 16; i++) {
        partial[warp][i * 32 + lane] = a[i];
    }
    __syncthreads();
    float peak = highs[0], z = 0.f, factors[WARPS];
    for (int w = 1; w < WARPS; w++) {
        peak = fmaxf(peak, highs[w]);
    }
    for (int w = 0; w < WARPS; w++) {
        factors[w] = expf(highs[w] - peak);
        z += sums[w] * factors[w];
    }
    for (int d = threadIdx.x; d < 512; d += blockDim.x) {
        float v = 0.f;
        for (int w = 0; w < WARPS; w++) {
            v = fmaf(partial[w][d], factors[w], v);
        }
        out[(t * 64 + h) * 512 + d] = KIND == ERNIE_MLA ? v / z : glmvq_round(v / z);
    }
}
