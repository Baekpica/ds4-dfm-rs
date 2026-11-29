/* ERNIE source boundaries (tools/ernie55_ref.py): block mixing and routers
 * accumulate in FP32. RMS, the projections and SiTU return BF16. */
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
__global__ void ernie_broadcast(float *hidden, const ernie_bf *embedding) {
    const int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float x = float(embedding[t * 4096 + d]);
    for (int h = 0; h < 4; h++) {
        hidden[(t * 4 + h) * 4096 + d] = x;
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
__global__ void ernie_hc_post(float *h, const float *f, const float *mix) {
    const int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float old[4];
    h += t * 16384 + d;
    mix += t * 24;
    for (int i = 0; i < 4; i++) {
        old[i] = h[i * 4096];
    }
    for (int j = 0; j < 4; j++) {
        float v = mix[4 + j] * f[t * 4096 + d];
        for (int i = 0; i < 4; i++) {
            v = fmaf(old[i], mix[8 + i * 4 + j], v);
        }
        h[j * 4096] = glmvq_round(v);
    }
}
// ROUND: the gated value is a projection still to be rounded to BF16.
template <bool ROUND> __global__ void ernie_apply_gate(float *x, const float *gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = glmvq_round((ROUND ? glmvq_round(x[i]) : x[i]) * glmvq_sigmoid(gate[i]));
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
__global__ void ernie_router(int *ids, float *probs, const float *a, const float *b, const float *bias,
                             const float *scale) {
    int e = threadIdx.x, t = blockIdx.x;
    __shared__ float peak[16], sum, scores[10];
    __shared__ int selected[10], winner[16];
    float score = glmvq_sigmoid(a[t * 512 + e]) + glmvq_sigmoid(b[t * 512 + e]);
    float rank = score + bias[e];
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
__global__ void ernie_reduce(float *out, const float *down, const float *weight) {
    int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float sum = 0.f;
    for (int i = 0; i < 10; i++) {
        sum = fmaf(weight[t * 10 + i], down[(t * 10 + i) * 2048 + d], sum);
    }
    out[t * 2048 + d] = glmvq_round(sum);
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
__global__ void ernie_aux(float *aux, const float *h, int slot) {
    int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float v = 0.f;
    for (int i = 0; i < 4; i++) {
        v += h[(t * 4 + i) * 4096 + d];
    }
    aux[(t * 3 + slot) * 4096 + d] = glmvq_round(v * .25f);
}
