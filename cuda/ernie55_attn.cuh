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
// ernie_norm<<<n * 64, 128>>> (no weight) and the query's ernie_rope in one
// pass: from BF16 q_up rows into F32 or BF16 queries, or in place over F32
// rows at decode widths. Block = (row, head) as in the norm; dims 448-511
// are x[3] of threads 64-127, each pair in adjacent lanes.
template <typename IN, typename OUT = float>
__global__ void __launch_bounds__(128) ernie_qnorm_rope(OUT *query, const IN *product, int pos, bool yarn) {
    const size_t base = (size_t)blockIdx.x * 512;
    float x[4], ss = 0.f;
    for (int i = 0; i < 4; i++) {
        x[i] = float(product[base + threadIdx.x + i * 128]);
        ss = fmaf(x[i], x[i], ss);
    }
    const float gain = rsqrtf(ernie_sum(ss) / 512 + 1e-6f);
    for (int i = 0; i < 4; i++) {
        x[i] = glmvq_round(x[i] * gain * 1.f);
    }
    const float other = __shfl_xor_sync(0xffffffffu, x[3], 1);
    if (threadIdx.x >= 64) {
        float s, c;
        ernie_angle((threadIdx.x - 64) / 2, pos + blockIdx.x / 64, yarn, s, c);
        x[3] = threadIdx.x & 1 ? glmvq_round(other * s + x[3] * c) : glmvq_round(x[3] * c - other * s);
    }
    for (int i = 0; i < 4; i++) {
        query[base + threadIdx.x + i * 128] = glmvq_cast<OUT>(x[i]);
    }
}
// HCA's q and kv latent norms in one launch: blocks [0, rows) take the
// 1,024-wide q rows, the rest the 512-wide kv rows, whose dims 448-511 then
// take ernie_rope (x[1] of threads 192-255, pairs in adjacent lanes). Each
// row keeps ernie_norm's order.
__global__ void __launch_bounds__(256) ernie_qkv_norm(float *q, const ernie_bf *q_weight, float *kv,
                                                       const ernie_bf *kv_weight, int rows, int pos, bool yarn) {
    const bool latent = blockIdx.x >= rows;
    const int t = latent ? blockIdx.x - rows : blockIdx.x, width = latent ? 512 : 1024;
    float *x = (latent ? kv : q) + (size_t)t * width;
    const ernie_bf *weight = latent ? kv_weight : q_weight;
    float v[4], ss = 0.f;
    for (int i = 0; i < 4; i++) {
        const int d = threadIdx.x + i * 256;
        v[i] = d < width ? x[d] : 0.f;
        if (d < width) {
            ss = fmaf(v[i], v[i], ss);
        }
    }
    const float gain = rsqrtf(ernie_sum(ss) / width + 1e-6f);
    for (int i = 0; i < 4; i++) {
        const int d = threadIdx.x + i * 256;
        if (d < width) {
            v[i] = glmvq_round(v[i] * gain * float(weight[d]));
        }
    }
    if (latent) {
        const float other = __shfl_xor_sync(0xffffffffu, v[1], 1);
        if (threadIdx.x >= 192) {
            float s, c;
            ernie_angle((threadIdx.x - 192) / 2, pos + t, yarn, s, c);
            v[1] = threadIdx.x & 1 ? glmvq_round(other * s + v[1] * c) : glmvq_round(v[1] * c - other * s);
        }
    }
    for (int i = 0; i < 4; i++) {
        const int d = threadIdx.x + i * 256;
        if (d < width) {
            x[d] = v[i];
        }
    }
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
// Queries with `cache` set store their E4M3 codes there and fold the head's
// scale into its weight: wq = w s_q / sqrt(128) / 8 (ernie_score_fp8).
template <bool KEY>
__global__ void ernie_index_prepare(float *values, uint8_t *cache, const ernie_bf *w, const ernie_bf *bias,
                                    int pos, const float *weights = nullptr, float *wq = nullptr) {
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
    } else if (cache) {
        cache[(t * 64 + head) * 128 + d] = b;
        if (!d) {
            wq[t * 64 + head] = weights[t * 64 + head] * scale * .011048543456039806f;
        }
    } else {
        values[d] = glmvq_e4m3(b) * scale;
    }
}

/* Index scores on FP8 tensor cores. Query and key codes are E4M3 with
 * power-of-two scales, so mma.m16n8k32.e4m3 forms the exact code products
 * and the scales apply exactly after it: score = s_k sum_h wq_h relu(c_h).
 * Eight warps take 16 keys each. A lane loads bytes 8q..8q+7 of each 32-byte
 * k block and A and B both read them as k 4q..4q+3 and 16+4q..16+4q+3, so
 * the dot is the same sum. Grid x walks the row groups, so CTAs resident
 * together read the same keys from L2. */
enum { ERNIE_SC_WARPS = 8, ERNIE_SC_KEYS = 16 * ERNIE_SC_WARPS };

template <uint32_t ROWS, uint32_t HEADS = 64>
static constexpr uint32_t ernie_score_smem() {
    return ROWS * HEADS * (128 + 4);
}

__device__ __forceinline__ void ernie_mma_e4m3(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Reduce the rectified head scores and mask the keys after this query.
template <uint32_t TILES>
__device__ __forceinline__ void ernie_score_store(float *dst, const float *w, const float (&c)[TILES][4],
        float s_lo, float s_hi, unsigned key0, unsigned position, unsigned keys) {
    float lo = 0.f, hi = 0.f;   // keys g and g + 8
    #pragma unroll
    for (uint32_t nt = 0; nt < TILES; nt++) {
        lo = fmaf(w[nt * 8], fmaxf(c[nt][0], 0.f), lo);
        lo = fmaf(w[nt * 8 + 1], fmaxf(c[nt][1], 0.f), lo);
        hi = fmaf(w[nt * 8], fmaxf(c[nt][2], 0.f), hi);
        hi = fmaf(w[nt * 8 + 1], fmaxf(c[nt][3], 0.f), hi);
    }
    for (uint32_t s = 1; s < 4; s <<= 1) {
        lo += __shfl_xor_sync(0xffffffffu, lo, s);
        hi += __shfl_xor_sync(0xffffffffu, hi, s);
    }
    const unsigned qd = threadIdx.x & 3;
    const uint32_t k_lo = key0 + (threadIdx.x & 31) / 4, k_hi = k_lo + 8;

    if (qd == 0 && k_lo < keys) {
        dst[k_lo] = k_lo <= position ? lo * s_lo : -INFINITY;
    }
    if (qd == 1 && k_hi < keys) {
        dst[k_hi] = k_hi <= position ? hi * s_hi : -INFINITY;
    }
}

template <uint32_t ROWS, bool LIST = false, uint32_t HEADS = 64>
__global__ void __launch_bounds__(ERNIE_SC_WARPS * 32)
    ernie_score_fp8(float *scores, const uint8_t *codes, const float *wq, const uint8_t *cache, uint32_t rows,
                    uint32_t pos0, uint32_t keys, uint32_t stride, const uint32_t *ids = nullptr) {
    static_assert(!LIST || ROWS == 1, "each ranked query has its own physical candidates");
    extern __shared__ __align__(16) uint8_t sc8[];
    auto *ws = (float *)(sc8 + ROWS * HEADS * 128);
    glmvq_pdl_open();
    glmvq_pdl_wait();
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
    const uint32_t r0 = blockIdx.x * ROWS, nrows = min(ROWS, rows - r0);

    // Chunk c (8 bytes) of head h lands at c ^ 4(h & 3): a B load (chunk
    // 4kb + q of eight consecutive heads) then touches every bank once.
    for (uint32_t i = tid; i < ROWS * HEADS * 16; i += ERNIE_SC_WARPS * 32) {
        const uint32_t r = i / (HEADS * 16), h = i / 16 % HEADS, c = i % 16;
        const uint2 v = r < nrows ? *(const uint2 *)(codes + ((size_t)(r0 + r) * HEADS + h) * 128 + c * 8)
                                  : make_uint2(0, 0);
        *(uint2 *)(sc8 + (r * HEADS + h) * 128 + (c ^ 4 * (h & 3)) * 8) = v;
    }
    for (uint32_t i = tid; i < ROWS * HEADS; i += ERNIE_SC_WARPS * 32) {
        ws[i] = i / HEADS < nrows ? wq[(size_t)r0 * HEADS + i] : 0.f;
    }
    __syncthreads();

    const uint32_t last = pos0 + r0 + nrows - 1;   // the group's highest causal key
    const uint32_t tiles = (keys + ERNIE_SC_KEYS - 1) / ERNIE_SC_KEYS;
    for (uint32_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
        const uint32_t key0 = tile * ERNIE_SC_KEYS + warp * 16;
        if (key0 >= keys) {
            continue;
        }
        if (key0 > last) {
            for (uint32_t i = lane; i < 16 * nrows; i += 32) {
                const uint32_t key = key0 + i % 16;
                if (key < keys) {
                    scores[(size_t)(r0 + i / 16) * stride + key] = -INFINITY;
                }
            }
            continue;
        }

        // A: keys key0 + g and + 8, straight from the 132-byte rows.
        unsigned lo = min(key0 + g, keys - 1), hi = min(key0 + g + 8, keys - 1);
        if constexpr (LIST) {
            lo = ids[(size_t)r0 * keys + lo]; hi = ids[(size_t)r0 * keys + hi];
        }
        const uint8_t *lo_row = cache + (size_t)lo * 132;
        const uint8_t *hi_row = cache + (size_t)hi * 132;
        uint32_t a[4][4];
        #pragma unroll
        for (uint32_t kb = 0; kb < 4; kb++) {
            const auto *lo = (const uint32_t *)(lo_row + kb * 32 + qd * 8);
            const auto *hi = (const uint32_t *)(hi_row + kb * 32 + qd * 8);
            a[kb][0] = lo[0];
            a[kb][1] = hi[0];
            a[kb][2] = lo[1];
            a[kb][3] = hi[1];
        }
        const float s_lo = *(const float *)(lo_row + 128), s_hi = *(const float *)(hi_row + 128);

        for (uint32_t r = 0; r < nrows; r++) {
            // Groups of eight heads accumulate side by side; each chain is four MMAs.
            float c[HEADS / 8][4] = {};
            const uint8_t *qrow = sc8 + (r * HEADS + g) * 128;
            #pragma unroll
            for (uint32_t kb = 0; kb < 4; kb++) {
                #pragma unroll
                for (uint32_t nt = 0; nt < HEADS / 8; nt++) {
                    const uint2 b = *(const uint2 *)(qrow + nt * 1024 + ((4 * kb + qd) ^ 4 * (g & 3)) * 8);
                    ernie_mma_e4m3(c[nt], a[kb], b.x, b.y);
                }
            }
            ernie_score_store(scores + (size_t)(r0 + r) * stride, ws + r * HEADS + 2 * qd, c,
                              s_lo, s_hi, key0, pos0 + r0 + r, keys);
        }
    }
}

template <uint32_t ROWS, uint32_t HEADS = 64>
static cudaError_t ernie_score_launch(float *scores, const uint8_t *codes, const float *wq, const uint8_t *cache,
                                      uint32_t rows, uint32_t pos0, uint32_t keys, uint32_t stride, uint32_t sms,
                                      cudaStream_t stream) {
    const uint32_t groups = (rows + ROWS - 1) / ROWS, tiles = (keys + ERNIE_SC_KEYS - 1) / ERNIE_SC_KEYS;
    const uint32_t across = max(1u, min(tiles, (4u * sms + groups - 1) / groups));
    ernie_score_fp8<ROWS, false, HEADS><<<dim3(groups, across), ERNIE_SC_WARPS * 32, ernie_score_smem<ROWS, HEADS>(), stream>>>(
        scores, codes, wq, cache, rows, pos0, keys, stride);
    return cudaGetLastError();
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

/* DSpark Markov logits: base + W2 x embedding, one warp per 272-byte Q8_0
 * vocabulary row. STAGED CTAs first copy their eight rows to shared memory in
 * 16-byte pieces (lanes' byte loads held the kernel at 146 GB/s); each lane
 * keeps its FMA order and the warp sum is unchanged. */
enum ernie_row_load { ERNIE_ROW_DIRECT, ERNIE_ROW_STAGED };
enum { ERNIE_MARKOV_ROW = 272, ERNIE_MARKOV_WARPS = 8 };
template <ernie_row_load LOAD>
__global__ void __launch_bounds__(ERNIE_MARKOV_WARPS * 32)
    ernie_markov_logits(float *out, const float *base, const float *embedding, const uint8_t *w2, int rows) {
    __shared__ __align__(16) uint8_t staged[LOAD == ERNIE_ROW_STAGED ? ERNIE_MARKOV_WARPS * ERNIE_MARKOV_ROW : 16];
    const int warp = threadIdx.x / 32, row = blockIdx.x * ERNIE_MARKOV_WARPS + warp;
    const uint8_t *weight = w2 + (size_t)row * ERNIE_MARKOV_ROW;
    if constexpr (LOAD == ERNIE_ROW_STAGED) {
        const int first = blockIdx.x * ERNIE_MARKOV_WARPS, count = min(ERNIE_MARKOV_WARPS, rows - first);
        const auto *src = (const uint4 *)(w2 + (size_t)first * ERNIE_MARKOV_ROW);
        for (int i = threadIdx.x; i < count * ERNIE_MARKOV_ROW / 16; i += blockDim.x) {
            ((uint4 *)staged)[i] = src[i];
        }
        __syncthreads();
        weight = staged + warp * ERNIE_MARKOV_ROW;
    }
    if (row >= rows) {
        return;
    }
    float v = 0.f;
    for (int k = threadIdx.x % 32; k < 256; k += 32) {
        v = fmaf(embedding[k], glmvq_round(ernie_q8_value(weight, k)), v);
    }
    v = ernie_wsum(v);
    if (!(threadIdx.x % 32)) {
        out[row] = base[row] + v;
    }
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
/* Decode and verify rows of the MLA projections from a staged weight slice:
 * a CTA copies its rows once by cp.async and serves every query row, where
 * ernie_absorb and ernie_grouped<true> read 34-byte blocks in strided pieces
 * and again for each row. Each output keeps their FMA order and reduction. */
enum { ERNIE_MLA_ROW = 544, ERNIE_MLA_QUARTER = 136, ERNIE_MLA_CHUNK = 32 };
// Key absorption: CTA (head, quarter) stages 192 rows x 136 bytes; thread d.
__global__ void __launch_bounds__(128) ernie_absorb_rows(float *out, const float *q, const uint8_t *w, int rows) {
    __shared__ __align__(16) uint8_t slice[192 * ERNIE_MLA_QUARTER];
    const int h = blockIdx.x, quarter = blockIdx.y, d = quarter * 128 + threadIdx.x;
    const uint8_t *src = w + (size_t)h * 448 * ERNIE_MLA_ROW + quarter * ERNIE_MLA_QUARTER;
    for (int i = threadIdx.x; i < 192 * ERNIE_MLA_QUARTER / 8; i += blockDim.x) {
        const int k = i / (ERNIE_MLA_QUARTER / 8), piece = i % (ERNIE_MLA_QUARTER / 8);
        const uint32_t to = (uint32_t)__cvta_generic_to_shared(slice + k * ERNIE_MLA_QUARTER + piece * 8);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(to), "l"(src + k * ERNIE_MLA_ROW + piece * 8)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int local = threadIdx.x;
    for (int t = 0; t < rows; t++) {
        const float *qt = q + (t * 64 + h) * 256;
        float v = 0.f;
        for (int k = 0; k < 192; k++) {
            v = fmaf(qt[k], glmvq_round(ernie_q8_value(slice + k * ERNIE_MLA_QUARTER, local)), v);
        }
        out[(t * 64 + h) * 512 + d] = v;
    }
}
// Value expansion: CTA (head, 32-row chunk) stages 32 rows x 544 bytes; a warp per row.
__global__ void __launch_bounds__(256) ernie_value_rows(float *out, const float *x, const uint8_t *w, int rows) {
    __shared__ __align__(16) uint8_t chunk[ERNIE_MLA_CHUNK * ERNIE_MLA_ROW];
    const int h = blockIdx.x, first = blockIdx.y * ERNIE_MLA_CHUNK, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const uint8_t *src = w + ((size_t)h * 448 + 192 + first) * ERNIE_MLA_ROW;
    for (int i = threadIdx.x; i < ERNIE_MLA_CHUNK * ERNIE_MLA_ROW / 16; i += blockDim.x) {
        const uint32_t to = (uint32_t)__cvta_generic_to_shared(chunk + i * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(to), "l"(src + i * 16) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for (int r = warp; r < ERNIE_MLA_CHUNK; r += blockDim.x / 32) {
        const uint8_t *weight = chunk + r * ERNIE_MLA_ROW;
        for (int t = 0; t < rows; t++) {
            const float *xt = x + (t * 64 + h) * 512;
            float sum = 0.f;
            for (int k = lane; k < 512; k += 32) {
                sum = fmaf(xt[k], glmvq_round(ernie_q8_value(weight, k)), sum);
            }
            sum = ernie_wsum(sum);
            if (!lane) {
                out[(t * 64 + h) * 256 + first + r] = sum;
            }
        }
    }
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

// Decode rows of the HCA grouped output projection, 8 groups of 1,024 x
// 4,096 Q8_0 over Q8_0 activations with F32 scales. The retained kernel read
// each lane's 34-byte blocks a byte at a time (228 GB/s). A warp now stages
// its row by 16-byte copies; lane l still takes blocks l + 32j, so every
// integer dot, its F32 order and the shuffle reduction are unchanged.
enum { ERNIE_GQ_WARPS = 8, ERNIE_GQ_BLOCKS = 128, ERNIE_GQ_ROW = ERNIE_GQ_BLOCKS * 34, ERNIE_GQ_ROWS = 8192 };
// Each token's 32 quantized inputs per block: eight 4-byte or two 16-byte
// reads (one L1 wavefront per eight lanes' words); same values, same dot.
enum ernie_x_load { ERNIE_X_WORDS, ERNIE_X_VECTORS };
template <int NT, ernie_x_load X = ERNIE_X_WORDS>
__global__ void __launch_bounds__(ERNIE_GQ_WARPS * 32)
    ernie_group_q8_rows(float *low, const uint8_t *w, const int8_t *xq, const float *xscale) {
    __shared__ __align__(16) uint8_t rows[ERNIE_GQ_WARPS][ERNIE_GQ_ROW];
    const uint32_t lane = threadIdx.x & 31, warp = threadIdx.x / 32, row = blockIdx.x * ERNIE_GQ_WARPS + warp;
    const uint32_t group = row / 1024;
    uint8_t *mine = rows[warp];
    const uint8_t *src = w + (size_t)row * ERNIE_GQ_ROW;
    for (uint32_t i = lane; i < ERNIE_GQ_ROW / 16; i += 32) {
        const uint32_t to = (uint32_t)__cvta_generic_to_shared(mine + i * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(to), "l"(src + i * 16) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) {
        acc[t] = 0.0f;
    }
    for (uint32_t b = lane; b < ERNIE_GQ_BLOCKS; b += 32) {
        const uint8_t *block = mine + b * 34;
        const uint16_t *half = (const uint16_t *)(block + 2);
        int q[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            q[i] = int(uint32_t(half[2 * i]) | uint32_t(half[2 * i + 1]) << 16);
        }
        const float ws = __half2float(*(const __half *)block);
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const uint32_t xrow = t * 8 + group;
            const int8_t *xb = xq + ((size_t)xrow * ERNIE_GQ_BLOCKS + b) * 32;
            int x[8];
            if constexpr (X == ERNIE_X_VECTORS) {
                const int4 lo = ((const int4 *)xb)[0], hi = ((const int4 *)xb)[1];
                x[0] = lo.x, x[1] = lo.y, x[2] = lo.z, x[3] = lo.w, x[4] = hi.x, x[5] = hi.y, x[6] = hi.z, x[7] = hi.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    x[i] = ((const int *)xb)[i];
                }
            }
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                dot = __dp4a(q[i], x[i], dot);
            }
            acc[t] += ws * xscale[xrow * ERNIE_GQ_BLOCKS + b] * (float)dot;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[t] += __shfl_down_sync(0xffffffffu, acc[t], offset);
        }
        if (!lane) {
            low[(size_t)t * ERNIE_GQ_ROWS + row] = acc[t];
        }
    }
}
template <ernie_x_load X>
static void ernie_group_q8_launch(float *low, const uint8_t *w, const int8_t *xq, const float *xscale, int n,
                                  cudaStream_t stream) {
    const dim3 grid(ERNIE_GQ_ROWS / ERNIE_GQ_WARPS), block(ERNIE_GQ_WARPS * 32);
    switch (n) {
    case 1: ernie_group_q8_rows<1, X><<<grid, block, 0, stream>>>(low, w, xq, xscale); break;
    case 2: ernie_group_q8_rows<2, X><<<grid, block, 0, stream>>>(low, w, xq, xscale); break;
    case 3: ernie_group_q8_rows<3, X><<<grid, block, 0, stream>>>(low, w, xq, xscale); break;
    case 4: ernie_group_q8_rows<4, X><<<grid, block, 0, stream>>>(low, w, xq, xscale); break;
    case 5: ernie_group_q8_rows<5, X><<<grid, block, 0, stream>>>(low, w, xq, xscale); break;
    case 6: ernie_group_q8_rows<6, X><<<grid, block, 0, stream>>>(low, w, xq, xscale); break;
    case 7: ernie_group_q8_rows<7, X><<<grid, block, 0, stream>>>(low, w, xq, xscale); break;
    default: ernie_group_q8_rows<8, X><<<grid, block, 0, stream>>>(low, w, xq, xscale); break;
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
