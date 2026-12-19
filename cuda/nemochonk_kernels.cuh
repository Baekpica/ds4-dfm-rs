#ifndef DS4_NEMOCHONK_KERNELS_CUH
#define DS4_NEMOCHONK_KERNELS_CUH

#include "axk2_topk.cuh"
#include "glm_vq_q4f8.cuh"

/* NemoChonk-Flash row kernels. Every position carries three BF16 residual
 * streams; a sublayer reads their mix, and writes its update back into each.
 *
 *   read   x        = sum_s f_s stream_s
 *   write  stream_s = stream_s keep_s + update gain_s
 *
 * Mixers are GDP (a gated delta rule over a [64, 128] state per head) or DSA
 * (one shared 256-d key and value row per token, top-2,048 by index score). */
namespace nemo {

using bf = __nv_bfloat16;

constexpr unsigned H = 5632, STREAMS = 3;
constexpr unsigned GDP_HEADS = 40, GDP_K = 128, GDP_V = 64, GDP_STEPS = 3;
constexpr unsigned GDP_Q = GDP_HEADS * GDP_K, GDP_KD = GDP_Q * GDP_STEPS, GDP_VD = GDP_HEADS * GDP_STEPS * GDP_V;
constexpr unsigned GDP_IN = GDP_Q + GDP_KD + GDP_VD, GDP_O = GDP_HEADS * GDP_V, GDP_TAPS = 4;
constexpr unsigned GDP_GATES = GDP_HEADS * (1 + GDP_STEPS);
constexpr unsigned GDP_BLOCKS = GDP_IN / 128, GDP_NORMED = (GDP_Q + GDP_KD) / 128;
constexpr unsigned DSA_HEADS = 32, DSA_D = 256, DSA_Q = DSA_HEADS * DSA_D, TOPK = 2048;
constexpr unsigned KV_CODES = 2 * DSA_D, KV_ROW = KV_CODES + 4 * sizeof(float);
constexpr unsigned IDX_HEADS = 8, IDX_D = 128, IDX_Q = IDX_HEADS * IDX_D, KEY_ROW = IDX_D + sizeof(float);
constexpr unsigned EXPERTS = 512, USED = 10, LATENT = 1536, FFN = 7168, DENSE = 22528;
constexpr float EPS = 1e-5f, IDX_EPS = 1e-6f, L2_EPS = 1e-6f, IDX_FLOOR = 1e-10f;
constexpr float ROUTED_SCALE = 3.16f, CLAMP = 16.f, E4M3_MAX = 448.f;

struct mix { float f[STREAMS]; };

__device__ __forceinline__ float round_bf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (unsigned s = 16; s; s >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, s); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (unsigned s = 16; s; s >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, s)); }
    return v;
}

// Sum over a block of `warps` warps; `part` holds one float per warp.
__device__ __forceinline__ float block_sum(float v, float *part, unsigned warps) {
    v = warp_sum(v);
    if (!(threadIdx.x & 31)) { part[threadIdx.x >> 5] = v; }
    __syncthreads();
    float total = 0.f;
    for (unsigned w = 0; w < warps; w++) { total += part[w]; }
    __syncthreads();
    return total;
}

// Max over a block of `warps` warps; `part` holds one float per warp.
__device__ __forceinline__ float block_max(float v, float *part, unsigned warps) {
    v = warp_max(v);
    if (!(threadIdx.x & 31)) { part[threadIdx.x >> 5] = v; }
    __syncthreads();
    float peak = 0.f;
    for (unsigned w = 0; w < warps; w++) { peak = fmaxf(peak, part[w]); }
    __syncthreads();
    return peak;
}

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }

// relu(16 tanh(x / 16))^2, the clamp rounded to BF16 as in the checkpoint's forward.
__device__ __forceinline__ float act(float x) {
    const float c = fmaxf(round_bf(CLAMP * tanhf(x / CLAMP)), 0.f);
    return c * c;
}

// The FP8 caches' scale: amax / 448 rounded up to a power of two.
__device__ __forceinline__ float pow2_scale(float amax) {
    return __uint_as_float((__float_as_uint(amax / E4M3_MAX) + 0x007FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint32_t e4m3x4(float4 v, float inv) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}

__device__ __forceinline__ float4 e4m3_decode(uint32_t codes, float scale) {
    return make_float4(glmvq_e4m3(codes & 255u) * scale, glmvq_e4m3((codes >> 8) & 255u) * scale,
                       glmvq_e4m3((codes >> 16) & 255u) * scale, glmvq_e4m3(codes >> 24) * scale);
}

__device__ __forceinline__ float4 round_bf(float4 v) {
    return make_float4(round_bf(v.x), round_bf(v.y), round_bf(v.z), round_bf(v.w));
}

__device__ __forceinline__ float abs_max(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// The embedding row seeds all three streams.
__global__ void embed(bf *st, const bf *rows) {
    const size_t t = blockIdx.x;
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) {
        const bf v = rows[t * H + d];
        for (unsigned s = 0; s < STREAMS; s++) { st[(t * STREAMS + s) * H + d] = v; }
    }
}

/* Row passes: a block owns a row and a thread ROW_QUADS quads of four
 * columns, so F32 rows move in 16-byte and the streams in 8-byte accesses. */
enum { ROW_THREADS = 128, ROW_QUADS = H / (4 * ROW_THREADS) };
static_assert(ROW_QUADS * 4 * ROW_THREADS == H, "quads tile a row");
static_assert((unsigned)ROW_THREADS == (unsigned)GLMVQ_Q4P_PREP, "glmvq_q4f8_token's quad lanes");

__device__ __forceinline__ float4 bf4(uint2 v) {
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                       __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}

__device__ __forceinline__ uint2 bf4_pack(float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    return make_uint2(*(const uint32_t *)&lo, *(const uint32_t *)&hi);
}

__device__ __forceinline__ float4 fma4(float4 a, float b, float4 c) {
    return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z), fmaf(a.w, b, c.w));
}

__device__ __forceinline__ float sq4(float4 a, float ss) {
    return fmaf(a.w, a.w, fmaf(a.z, a.z, fmaf(a.y, a.y, fmaf(a.x, a.x, ss))));
}

/* A read's outputs: F32 and BF16 rows, and E4M3 rows that glmvq_q4f8 takes
 * as glmvq_q4f8_prepare would write them from the F32 rows. Each is
 * optional (null). */
struct stream_read {
    float *x;
    bf *xb;
    mix f;
    const bf *weight;
    glmvq_q4f8_input e8;
};

// Row quads of RMSNorm(v) * weight, BF16-rounded, into the read's outputs.
__device__ __forceinline__ void norm_out(const stream_read &o, float4 (&v)[ROW_QUADS], float inv, float *part) {
    const size_t t = blockIdx.x;
    float peak = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < ROW_QUADS; j++) {
        const unsigned q = threadIdx.x + j * ROW_THREADS;
        const float4 w = bf4(((const uint2 *)o.weight)[q]);
        const uint2 y = bf4_pack(make_float4(v[j].x * inv * w.x, v[j].y * inv * w.y, v[j].z * inv * w.z, v[j].w * inv * w.w));
        v[j] = bf4(y);
        peak = fmaxf(peak, abs_max(v[j]));
        if (o.x) { ((float4 *)(o.x + t * H))[q] = v[j]; }
        if (o.xb) { ((uint2 *)(o.xb + t * H))[q] = y; }
    }
    if (!o.e8.xe) { return; }

    // glmvq_q4f8_token's bytes, sub-block sums and scale: quads 8m..8m+7 (eight lanes) form sub-block m.
    const float scale = block_max(peak, part, ROW_THREADS / 32) / GLMVQ_Q4F8_E4M3_MAX;
    constexpr unsigned STAGE_QUADS = GLMVQ_Q4P_BK / 4;
    uint32_t *row = (uint32_t *)o.e8.xe + t * STAGE_QUADS;
    #pragma unroll
    for (unsigned j = 0; j < ROW_QUADS; j++) {
        const unsigned i = threadIdx.x + j * ROW_THREADS;
        const unsigned at = ((i >> 1) & 3u) << 2 | ((i >> 3) & 1u) << 1 | (i & 1u);
        const uint64_t stage = (uint64_t)(i / STAGE_QUADS) * gridDim.x;
        float sum = glmvq_q4f8_quad(v[j], scale, row + stage * STAGE_QUADS + at);
        for (unsigned s = 1; s < 8; s <<= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, s); }
        if (!(threadIdx.x & 7)) { o.e8.xsum[(stage + t) * 2 + (i / 8 % 2)] = __float2half_rn(sum); }
    }
    if (!threadIdx.x) { o.e8.xscale[t] = scale / (1u << GLMVQ_Q4P_SHIFT); }
}

// The read's RMSNorm(read) * weight rows.
__global__ void __launch_bounds__(ROW_THREADS) read_norm(const bf *st, stream_read o) {
    __shared__ float part[ROW_THREADS / 32];
    const size_t t = blockIdx.x;
    float4 v[ROW_QUADS];
    float ss = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < ROW_QUADS; j++) {
        const unsigned q = threadIdx.x + j * ROW_THREADS;
        float4 a = {};
        for (unsigned s = 0; s < STREAMS; s++) { a = fma4(bf4(((const uint2 *)(st + (t * STREAMS + s) * H))[q]), o.f.f[s], a); }
        v[j] = a;
        ss = sq4(a, ss);
    }
    norm_out(o, v, rsqrtf(block_sum(ss, part, ROW_THREADS / 32) / H + EPS), part);
}

__global__ void write_streams(bf *st, const float *update, mix keep, mix gain) {
    const size_t t = blockIdx.x;
    for (unsigned d = threadIdx.x; d < H; d += blockDim.x) {
        const float u = round_bf(update[t * H + d]);
        for (unsigned s = 0; s < STREAMS; s++) {
            bf *p = st + (t * STREAMS + s) * H + d;
            *p = __float2bfloat16_rn(fmaf(float(*p), keep.f[s], u * gain.f[s]));
        }
    }
}

/* A write and the reads that follow it in one pass over the row's streams
 * (a chunk's streams, 138 MB at 4,096 rows, do not fit L2): write_streams of
 * update (+ add), then read_norm into each of `out`. A thread reads its
 * columns before any output is written, so out[i].x may be update or add. */
template <unsigned READS>
struct stream_reads { stream_read r[READS]; };

// `update` holds F32 or BF16 rows (U); either is rounded to BF16 before the write.
template <unsigned READS, class U>
__global__ void __launch_bounds__(ROW_THREADS) write_read(bf *st, const U *update, const float *add, mix keep,
                                                          mix gain, stream_reads<READS> out) {
    __shared__ float part[ROW_THREADS / 32];
    const size_t t = blockIdx.x;
    float4 v[READS][ROW_QUADS];
    float ss[READS] = {};
    #pragma unroll
    for (unsigned j = 0; j < ROW_QUADS; j++) {
        const unsigned q = threadIdx.x + j * ROW_THREADS;
        float4 u = ::glmvq_q4p_quad(update + t * H, q);
        if (add) {
            const float4 b = ((const float4 *)(add + t * H))[q];
            u = make_float4(u.x + b.x, u.y + b.y, u.z + b.z, u.w + b.w);
        }
        u = round_bf(u);
        uint2 *p[STREAMS], old[STREAMS];
        #pragma unroll
        for (unsigned s = 0; s < STREAMS; s++) {
            p[s] = (uint2 *)(st + (t * STREAMS + s) * H) + q;
            old[s] = *p[s];
        }
        float4 a[READS] = {};
        #pragma unroll
        for (unsigned s = 0; s < STREAMS; s++) {
            const float4 x = bf4(old[s]), g = make_float4(u.x * gain.f[s], u.y * gain.f[s], u.z * gain.f[s], u.w * gain.f[s]);
            const uint2 w = bf4_pack(fma4(x, keep.f[s], g));
            *p[s] = w;
            #pragma unroll
            for (unsigned i = 0; i < READS; i++) { a[i] = fma4(bf4(w), out.r[i].f.f[s], a[i]); }
        }
        #pragma unroll
        for (unsigned i = 0; i < READS; i++) {
            v[i][j] = a[i];
            ss[i] = sq4(a[i], ss[i]);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < READS; i++) { norm_out(out.r[i], v[i], rsqrtf(block_sum(ss[i], part, ROW_THREADS / 32) / H + EPS), part); }
}

__global__ void act_rows(float *x, size_t count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { x[i] = round_bf(act(round_bf(x[i]))); }
}

// F32 FFN rows the wide Q4_K paths read through act: act_rows in their preparation.
struct act_row { float v; };

__device__ __forceinline__ float4 glmvq_q4p_quad(const act_row *x, uint32_t i) {
    const float4 v = ((const float4 *)x)[i];
    return make_float4(round_bf(act(round_bf(v.x))), round_bf(act(round_bf(v.y))), round_bf(act(round_bf(v.z))),
                       round_bf(act(round_bf(v.w))));
}

// The same rows written as BF16: act_row's first rounding already done.
struct act_bf { bf v; };

__device__ __forceinline__ float4 glmvq_q4p_quad(const act_bf *x, uint32_t i) {
    const float4 v = ::glmvq_q4p_quad((const bf *)x, i);
    return make_float4(round_bf(act(v.x)), round_bf(act(v.y)), round_bf(act(v.z)), round_bf(act(v.w)));
}

__global__ void add_rows(float *x, const float *y, size_t count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { x[i] += y[i]; }
}

__global__ void bf_rows(bf *out, const float *x, size_t count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { out[i] = __float2bfloat16_rn(x[i]); }
}

// LayerNorm over H with bias (the index query's input norm).
__global__ void layer_norm(float *out, const float *x, const bf *weight, const bf *bias) {
    constexpr unsigned T = 256, V = H / T;
    __shared__ float part[T / 32];
    const size_t t = blockIdx.x;
    float v[V], sum = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < V; j++) {
        v[j] = x[t * H + threadIdx.x + j * T];
        sum += v[j];
    }
    const float mean = block_sum(sum, part, T / 32) / H;
    float ss = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < V; j++) {
        v[j] -= mean;
        ss = fmaf(v[j], v[j], ss);
    }
    const float inv = rsqrtf(block_sum(ss, part, T / 32) / H + IDX_EPS);
    #pragma unroll
    for (unsigned j = 0; j < V; j++) {
        const unsigned d = threadIdx.x + j * T;
        out[t * H + d] = round_bf(v[j] * inv * float(weight[d]) + float(bias[d]));
    }
}

/* A projection's rows. Their readers round to BF16, so the E4M3 path writes
 * BF16 itself: half the bytes of a chunk's rows, which do not fit L2. */
enum proj_type { PROJ_F32, PROJ_BF16 };

__device__ __forceinline__ float proj_value(const void *rows, proj_type type, size_t i) {
    return type == PROJ_BF16 ? float(((const bf *)rows)[i]) : round_bf(((const float *)rows)[i]);
}

/* GDP inputs. y holds the q | k | v projections of one row, each channel
 * convolved over its last four rows; `tail` carries the three rows before
 * the chunk. */
struct gdp_in {
    const void *y[3];
    const bf *tap[3];
    proj_type type;
};

__device__ __forceinline__ unsigned gdp_part(unsigned channel) {
    return channel < GDP_Q ? 0u : channel < GDP_Q + GDP_KD ? 1u : 2u;
}

__device__ __forceinline__ unsigned gdp_width(unsigned part) {
    return part == 0 ? GDP_Q : part == 1 ? GDP_KD : GDP_VD;
}

__device__ __forceinline__ unsigned gdp_first(unsigned part) {
    return part == 0 ? 0u : part == 1 ? GDP_Q : GDP_Q + GDP_KD;
}

// One warp per 128 channels: conv + SiLU, then l2 norm on q and each key (q also * 128^-0.5).
__global__ void gdp_prep(float *out, gdp_in in, const float *tail, unsigned n) {
    const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned lane = threadIdx.x & 31, block = warp % GDP_BLOCKS;
    const size_t t = warp / GDP_BLOCKS;
    if (t >= n) { return; }
    const unsigned channel = block * 128 + lane * 4, part = gdp_part(channel);
    const unsigned width = gdp_width(part), col = channel - gdp_first(part);
    float v[4], ss = 0.f;
    #pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        float acc = 0.f;
        #pragma unroll
        for (unsigned w = 0; w < GDP_TAPS; w++) {
            const long row = (long)t + w - (GDP_TAPS - 1);
            const float x = row >= 0 ? proj_value(in.y[part], in.type, (size_t)row * width + col + i)
                                     : round_bf(tail[(size_t)(row + GDP_TAPS - 1) * GDP_IN + channel + i]);
            acc = fmaf(x, float(in.tap[part][(col + i) * GDP_TAPS + w]), acc);
        }
        v[i] = silu(acc);
        ss = fmaf(v[i], v[i], ss);
    }
    float scale = 1.f;
    if (block < GDP_NORMED) {
        scale = rsqrtf(warp_sum(ss) + L2_EPS) * (part == 0 ? 0.08838834764831845f : 1.f);
    }
    *(float4 *)(out + t * GDP_IN + channel) = make_float4(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale);
}

// The chunk's last three pre-conv rows replace the tail.
__global__ void gdp_tail(float *tail, gdp_in in, unsigned n, float *cuts) {
    const unsigned channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= GDP_IN) { return; }
    const unsigned part = gdp_part(channel), width = gdp_width(part), col = channel - gdp_first(part);
    // Record the pre-convolution tail of every possible accepted prefix.
    if (cuts) {
        for (unsigned count = 1; count < n; count++) {
            for (unsigned r = 0; r < GDP_TAPS - 1; r++) {
                const int row = (int)(count + r) - (int)(GDP_TAPS - 1);
                cuts[(size_t)r * GDP_IN + channel] = row >= 0 ? proj_value(in.y[part], in.type, (size_t)row * width + col)
                    : tail[(size_t)(count + r) * GDP_IN + channel];
            }
            cuts += NEMO_GDP * NEMO_GDP_FLOATS + H;
        }
    }
    float keep[GDP_TAPS - 1];
    for (unsigned r = 0; r < GDP_TAPS - 1; r++) {
        const long row = (long)n + r - (GDP_TAPS - 1);
        keep[r] = row >= 0 ? proj_value(in.y[part], in.type, (size_t)row * width + col)
                           : tail[(size_t)(row + GDP_TAPS - 1) * GDP_IN + channel];
    }
    for (unsigned r = 0; r < GDP_TAPS - 1; r++) { tail[(size_t)r * GDP_IN + channel] = keep[r]; }
}

// gates: decay logits [40] | beta logits [120] -> exp(log decay) | sigmoid.
__global__ void gdp_gates(float *gates, const bf *a_log, const bf *dt_bias, unsigned n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned g = i % GDP_GATES;
    if (i / GDP_GATES >= n) { return; }
    const float x = round_bf(gates[i]);
    if (g >= GDP_HEADS) {
        gates[i] = 1.f / (1.f + expf(-x));
        return;
    }
    const float z = x + float(dt_bias[g]), softplus = z > 20.f ? z : log1pf(expf(z));
    gates[i] = expf(fmaxf(-expf(float(a_log[g])) * softplus, -20.f));
}

/* The recurrence. Rows of S are independent, so a warp owns one [128] row
 * in registers (four values a lane) and walks the chunk's tokens:
 *
 *   S <- decay S;  S <- S + beta_j (v_j - S k_j) k_j^T  (j = 0..2);  out = S q
 *
 * A block takes 16 of a head's 64 rows; every warp of a head reads the same
 * q and k, so only the first misses L1. */
enum { GDP_ROWS_PER_BLOCK = 16 };

template<bool SAVE = false>
__global__ void __launch_bounds__(GDP_ROWS_PER_BLOCK * 32)
gdp_step(float *state, float *out, const float *prep, const float *gates, unsigned n, float *cuts = nullptr) {
    const unsigned head = blockIdx.x, row = blockIdx.y * GDP_ROWS_PER_BLOCK + (threadIdx.x >> 5);
    const unsigned lane = threadIdx.x & 31;
    float4 *slot = (float4 *)(state + ((size_t)head * GDP_V + row) * GDP_K) + lane;
    float4 s = *slot;
    for (size_t t = 0; t < n; t++) {
        const float *p = prep + t * GDP_IN, *g = gates + t * GDP_GATES;
        const float decay = g[head];
        s = make_float4(s.x * decay, s.y * decay, s.z * decay, s.w * decay);
        #pragma unroll
        for (unsigned j = 0; j < GDP_STEPS; j++) {
            const unsigned hj = head * GDP_STEPS + j;
            const float4 k = *((const float4 *)(p + GDP_Q + hj * GDP_K) + lane);
            const float dot = warp_sum(s.x * k.x + s.y * k.y + s.z * k.z + s.w * k.w);
            const float u = (p[GDP_Q + GDP_KD + hj * GDP_V + row] - dot) * g[GDP_HEADS + hj];
            s = make_float4(fmaf(u, k.x, s.x), fmaf(u, k.y, s.y), fmaf(u, k.z, s.z), fmaf(u, k.w, s.w));
        }
        const float4 q = *((const float4 *)(p + head * GDP_K) + lane);
        const float o = warp_sum(s.x * q.x + s.y * q.y + s.z * q.z + s.w * q.w);
        if (!lane) { out[t * GDP_O + head * GDP_V + row] = o; }
        if constexpr (SAVE) {
            if (t + 1 < n) {
                float *p = cuts + t * (NEMO_GDP * NEMO_GDP_FLOATS + H);
                ((float4 *)p)[slot - (float4 *)state] = s;
            }
        }
    }
    *slot = s;
}

// The two adjacent output rows share all keys and the query. Keeping
// both states live hides the dependent dot products in a single wave.
enum { GDP_PAIR_WARPS = 8 };
__global__ void __launch_bounds__(GDP_PAIR_WARPS * 32)
gdp_pair(float *state, float *out, const float *__restrict__ prep, const float *__restrict__ gates, unsigned n) {
    const unsigned head = blockIdx.x, row = 2 * (blockIdx.y * GDP_PAIR_WARPS + (threadIdx.x >> 5)), lane = threadIdx.x & 31;
    float4 *slot = (float4 *)(state + ((size_t)head * GDP_V + row) * GDP_K) + lane;
    float4 a = slot[0], b = slot[GDP_K / 4];
    #pragma unroll 1
    for (size_t t = 0; t < n; t++) {
        const float *p = prep + t * GDP_IN, *g = gates + t * GDP_GATES;
        const float decay = g[head];
        a = make_float4(a.x * decay, a.y * decay, a.z * decay, a.w * decay);
        b = make_float4(b.x * decay, b.y * decay, b.z * decay, b.w * decay);
        #pragma unroll
        for (unsigned j = 0; j < GDP_STEPS; j++) {
            const unsigned hj = head * GDP_STEPS + j;
            const float4 k = *((const float4 *)(p + GDP_Q + hj * GDP_K) + lane);
            const float2 v = *(const float2 *)(p + GDP_Q + GDP_KD + hj * GDP_V + row);
            const float x = (v.x - warp_sum(a.x * k.x + a.y * k.y + a.z * k.z + a.w * k.w)) * g[GDP_HEADS + hj];
            const float y = (v.y - warp_sum(b.x * k.x + b.y * k.y + b.z * k.z + b.w * k.w)) * g[GDP_HEADS + hj];
            a = make_float4(fmaf(x, k.x, a.x), fmaf(x, k.y, a.y), fmaf(x, k.z, a.z), fmaf(x, k.w, a.w));
            b = make_float4(fmaf(y, k.x, b.x), fmaf(y, k.y, b.y), fmaf(y, k.z, b.z), fmaf(y, k.w, b.w));
        }
        const float4 q = *((const float4 *)(p + head * GDP_K) + lane);
        const float x = warp_sum(a.x * q.x + a.y * q.y + a.z * q.z + a.w * q.w);
        const float y = warp_sum(b.x * q.x + b.y * q.y + b.z * q.z + b.w * q.w);
        if (!lane) { *(float2 *)(out + t * GDP_O + head * GDP_V + row) = make_float2(x, y); }
    }
    slot[0] = a;
    slot[GDP_K / 4] = b;
}

/* gdp_prep and gdp_pair in one pass, equal bit for bit. A block owns a
 * head. Four maker warps convolve its q, k and v channels of the next
 * GDP_TILE rows into shared memory while the walker warps run the
 * recurrence over the current tile, so the [n, 28,160] F32 prep rows
 * (461 MB at 4,096 rows) are neither written nor read back.
 *
 * A walker lane holds two rows' columns of GDP_PART lanes of gdp_pair's
 * view (lane c: lanes c, c + 8, c + 16, c + 24), so the xor-16 and xor-8
 * levels of warp_sum add in registers and three shuffle, and a warp reads
 * each operand once for eight rows, not two. Walkers alone take 2.9 of the
 * 3.1 ms at 4,096 rows (prep + pair: 10.4 ms). */
enum {
    GDP_TILE = 16, GDP_WROWS = 2, GDP_LANES = 8, GDP_PART = 32 / GDP_LANES,
    GDP_WALKERS = GDP_V / (32 / GDP_LANES * GDP_WROWS), GDP_MAKERS = 4,
    GDP_FUSED_THREADS = (GDP_WALKERS + GDP_MAKERS) * 32
};

struct gdp_tile {
    float q[GDP_TILE][GDP_K];
    float k[GDP_TILE][GDP_STEPS][GDP_K];
    float v[GDP_TILE][GDP_STEPS][GDP_V];
    float4 g[GDP_TILE];   // decay, beta 0..2
};

// Makers and walkers meet once per tile, from their own call sites.
__device__ __forceinline__ void gdp_barrier() {
    asm volatile("bar.sync 1, %0;" :: "r"((unsigned)GDP_FUSED_THREADS) : "memory");
}

// gdp_pair's per-lane partials and warp_sum tree: xor 16 .. GDP_LANES in registers, the rest shuffled.
__device__ __forceinline__ float gdp_dot(const float4 (&s)[GDP_PART], const float4 (&k)[GDP_PART]) {
    float p[GDP_PART];
    #pragma unroll
    for (unsigned i = 0; i < GDP_PART; i++) { p[i] = s[i].x * k[i].x + s[i].y * k[i].y + s[i].z * k[i].z + s[i].w * k[i].w; }
    #pragma unroll
    for (unsigned h = GDP_PART / 2; h; h >>= 1) {
        #pragma unroll
        for (unsigned i = 0; i < h; i++) { p[i] = p[i] + p[i + h]; }
    }
    float d = p[0];
    #pragma unroll
    for (unsigned m = GDP_LANES / 2; m; m >>= 1) { d += __shfl_xor_sync(0xffffffffu, d, m); }
    return d;
}

// W projection values from index i, as proj_value reads them.
template <proj_type TYPE, unsigned W>
__device__ __forceinline__ void proj_values(const void *rows, size_t i, float (&x)[W]) {
    if constexpr (TYPE == PROJ_BF16) {
        const __nv_bfloat162 *h = (const __nv_bfloat162 *)((const bf *)rows + i);
        __nv_bfloat162 u[W / 2];
        if constexpr (W == 4) { *(uint2 *)u = *(const uint2 *)h; }
        else { *(uint32_t *)u = *(const uint32_t *)h; }
        #pragma unroll
        for (unsigned j = 0; j < W / 2; j++) {
            x[2 * j] = __low2float(u[j]);
            x[2 * j + 1] = __high2float(u[j]);
        }
    } else {
        #pragma unroll
        for (unsigned j = 0; j < W; j++) { x[j] = round_bf(((const float *)rows)[i + j]); }
    }
}

/* Maker lane state: channels `col` .. `col + W - 1` of one projection part,
 * the three rows before the tile, the tile's raw rows and the taps. A tile's
 * loads are all in flight before its first row is convolved: one row at a
 * time left the makers a DRAM latency behind every row. */
template <unsigned W>
struct gdp_maker {
    float hist[GDP_TAPS - 1][W], tap[W][GDP_TAPS], raw[GDP_TILE][W];
    const void *y;
    unsigned col, width, channel;

    __device__ void init(const gdp_in &in, const float *tail, unsigned part, unsigned c) {
        y = in.y[part];
        width = gdp_width(part);
        col = c;
        channel = gdp_first(part) + c;
        #pragma unroll
        for (unsigned i = 0; i < W; i++) {
            #pragma unroll
            for (unsigned w = 0; w < GDP_TAPS; w++) { tap[i][w] = float(in.tap[part][(col + i) * GDP_TAPS + w]); }
            #pragma unroll
            for (unsigned r = 0; r < GDP_TAPS - 1; r++) { hist[r][i] = round_bf(tail[(size_t)r * GDP_IN + channel + i]); }
        }
    }

    // The next tile's rows head for L2 while this one is convolved: the loads
    // below wait on L2, not DRAM. `bytes` lanes per row, W values each.
    template <proj_type TYPE>
    __device__ void prefetch(size_t t0, unsigned rows, unsigned lane) {
        constexpr unsigned LINE = 128, ROW = 32 * W * (TYPE == PROJ_BF16 ? 2 : 4), LINES = ROW / LINE;
        const unsigned tt = lane / LINES;
        const size_t at = ((t0 + tt) * width + col - (lane % 32) * W) * (TYPE == PROJ_BF16 ? 2 : 4) + lane % LINES * LINE;
        if (tt < rows) { asm volatile("prefetch.global.L2 [%0];" :: "l"((const char *)y + at)); }
    }

    template <proj_type TYPE>
    __device__ void load(size_t t0, unsigned rows) {
        #pragma unroll
        for (unsigned tt = 0; tt < GDP_TILE; tt++) {
            if (tt < rows) { proj_values<TYPE>(y, (t0 + tt) * width + col, raw[tt]); }
        }
    }

    // Tile row tt convolved and SiLU-activated; its raw row joins the history.
    __device__ void next(unsigned tt, float (&v)[W]) {
        #pragma unroll
        for (unsigned i = 0; i < W; i++) {
            const float x = raw[tt][i];
            float acc = 0.f;
            #pragma unroll
            for (unsigned w = 0; w < GDP_TAPS; w++) { acc = fmaf(w < GDP_TAPS - 1 ? hist[w][i] : x, tap[i][w], acc); }
            v[i] = silu(acc);
            #pragma unroll
            for (unsigned r = 0; r + 1 < GDP_TAPS - 1; r++) { hist[r][i] = hist[r + 1][i]; }
            hist[GDP_TAPS - 2][i] = x;
        }
    }
};

__global__ void __launch_bounds__(GDP_FUSED_THREADS)
gdp_fused(float *state, float *out, gdp_in in, const float *tail, const float *gates, unsigned n) {
    extern __shared__ __align__(16) uint8_t gdp_memory[];
    gdp_tile *tiles = (gdp_tile *)gdp_memory;
    const unsigned head = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned count = (n + GDP_TILE - 1) / GDP_TILE;
    if (warp >= GDP_WALKERS) {
        // Maker m: vector m (q, then k 0..2) and, for m < 3, v of step m; maker 3 also copies the gates.
        const unsigned m = warp - GDP_WALKERS;
        gdp_maker<4> vec;
        gdp_maker<2> val;
        vec.init(in, tail, m ? 1u : 0u, m ? (head * GDP_STEPS + m - 1) * GDP_K + lane * 4 : head * GDP_K + lane * 4);
        if (m < GDP_STEPS) { val.init(in, tail, 2u, (head * GDP_STEPS + m) * GDP_V + lane * 2); }
        for (unsigned i = 0; i < count; i++) {
            gdp_tile &T = tiles[i & 1];
            const unsigned t0 = i * GDP_TILE, rows = min(GDP_TILE, n - t0);
            if (in.type == PROJ_BF16) {
                if (i + 1 < count) {
                    const unsigned next = min(GDP_TILE, n - t0 - GDP_TILE);
                    vec.prefetch<PROJ_BF16>(t0 + GDP_TILE, next, lane);
                    if (m < GDP_STEPS) { val.prefetch<PROJ_BF16>(t0 + GDP_TILE, next, lane); }
                }
                vec.load<PROJ_BF16>(t0, rows);
                if (m < GDP_STEPS) { val.load<PROJ_BF16>(t0, rows); }
            } else {
                vec.load<PROJ_F32>(t0, rows);
                if (m < GDP_STEPS) { val.load<PROJ_F32>(t0, rows); }
            }
            #pragma unroll
            for (unsigned tt = 0; tt < GDP_TILE; tt++) {
                if (tt >= rows) { break; }
                float v[4], ss = 0.f;
                vec.next(tt, v);
                #pragma unroll
                for (unsigned c = 0; c < 4; c++) { ss = fmaf(v[c], v[c], ss); }
                const float scale = rsqrtf(warp_sum(ss) + L2_EPS) * (m ? 1.f : 0.08838834764831845f);
                const float4 o = make_float4(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale);
                *(float4 *)(m ? &T.k[tt][m - 1][lane * 4] : &T.q[tt][lane * 4]) = o;
                if (m < GDP_STEPS) {
                    float u[2];
                    val.next(tt, u);
                    *(float2 *)&T.v[tt][m][lane * 2] = make_float2(u[0] * 1.f, u[1] * 1.f);
                }
            }
            if (m == GDP_STEPS && lane < rows) {
                const float *g = gates + (size_t)(t0 + lane) * GDP_GATES;
                const unsigned b = GDP_HEADS + head * GDP_STEPS;
                T.g[lane] = make_float4(g[head], g[b], g[b + 1], g[b + 2]);
            }
            // Tile i is ready; tile i + 1 overwrites tile i - 1, which the walkers left.
            gdp_barrier();
        }
        return;
    }
    constexpr unsigned R = GDP_WROWS;
    const unsigned g = lane / GDP_LANES, c = lane % GDP_LANES, row = (32 / GDP_LANES) * R * warp + R * g;
    float4 *slot = (float4 *)(state + ((size_t)head * GDP_V + row) * GDP_K);
    float4 s[R][GDP_PART];
    #pragma unroll
    for (unsigned r = 0; r < R; r++) {
        #pragma unroll
        for (unsigned i = 0; i < GDP_PART; i++) { s[r][i] = slot[r * (GDP_K / 4) + c + GDP_LANES * i]; }
    }
    for (unsigned i = 0; i < count; i++) {
        gdp_barrier();
        const gdp_tile &T = tiles[i & 1];
        const unsigned t0 = i * GDP_TILE, rows = min(GDP_TILE, n - t0);
        #pragma unroll 1
        for (unsigned tt = 0; tt < rows; tt++) {
            const float4 gt = T.g[tt];
            const float beta[GDP_STEPS] = {gt.y, gt.z, gt.w};
            #pragma unroll
            for (unsigned r = 0; r < R; r++) {
                #pragma unroll
                for (unsigned i = 0; i < GDP_PART; i++) {
                    s[r][i] = make_float4(s[r][i].x * gt.x, s[r][i].y * gt.x, s[r][i].z * gt.x, s[r][i].w * gt.x);
                }
            }
            #pragma unroll
            for (unsigned j = 0; j < GDP_STEPS; j++) {
                float4 k[GDP_PART];
                #pragma unroll
                for (unsigned i = 0; i < GDP_PART; i++) { k[i] = ((const float4 *)T.k[tt][j])[c + GDP_LANES * i]; }
                float x[R];
                #pragma unroll
                for (unsigned r = 0; r < R; r++) { x[r] = (T.v[tt][j][row + r] - gdp_dot(s[r], k)) * beta[j]; }
                #pragma unroll
                for (unsigned r = 0; r < R; r++) {
                    #pragma unroll
                    for (unsigned i = 0; i < GDP_PART; i++) {
                        s[r][i] = make_float4(fmaf(x[r], k[i].x, s[r][i].x), fmaf(x[r], k[i].y, s[r][i].y),
                                              fmaf(x[r], k[i].z, s[r][i].z), fmaf(x[r], k[i].w, s[r][i].w));
                    }
                }
            }
            float4 q[GDP_PART];
            #pragma unroll
            for (unsigned i = 0; i < GDP_PART; i++) { q[i] = ((const float4 *)T.q[tt])[c + GDP_LANES * i]; }
            float o[R];
            #pragma unroll
            for (unsigned r = 0; r < R; r++) { o[r] = gdp_dot(s[r], q); }
            if (!c) {
                #pragma unroll
                for (unsigned r = 0; r < R; r++) { out[(size_t)(t0 + tt) * GDP_O + head * GDP_V + row + r] = o[r]; }
            }
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < R; r++) {
        #pragma unroll
        for (unsigned i = 0; i < GDP_PART; i++) { slot[r * (GDP_K / 4) + c + GDP_LANES * i] = s[r][i]; }
    }
}

// o = RMSNorm_64(out * silu(gate)) * o_norm, a warp per head.
__global__ void gdp_out(float *o, const void *gate, proj_type type, const bf *weight, unsigned n) {
    const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32, t = warp / GDP_HEADS;
    if (t >= n) { return; }
    const unsigned d = (warp % GDP_HEADS) * GDP_V + (threadIdx.x & 31) * 2;
    float2 *p = (float2 *)(o + t * GDP_O + d);
    const float a = p->x * silu(proj_value(gate, type, t * GDP_O + d));
    const float b = p->y * silu(proj_value(gate, type, t * GDP_O + d + 1));
    const float inv = rsqrtf(warp_sum(a * a + b * b) / GDP_V + EPS);
    *p = make_float2(round_bf(a * inv * float(weight[d])), round_bf(b * inv * float(weight[d + 1])));
}

/* gdp_out's rows as go's E4M3 input, the bytes glmvq_q4f8_prepare writes
 * from them: a block per token, each warp a head (one k64 stage) in turn.
 * Lane L holds values 2L, 2L + 1, half of quad L / 2. */
__global__ void __launch_bounds__(ROW_THREADS) gdp_out8(glmvq_q4f8_input e8, const float *o, const void *gate,
                                                        proj_type type, const bf *weight) {
    constexpr unsigned WARPS = ROW_THREADS / 32, HEADS = GDP_HEADS / WARPS;
    static_assert(HEADS * WARPS == GDP_HEADS && GDP_V == (unsigned)GLMVQ_Q4P_BK, "a head per warp and stage");
    __shared__ float part[WARPS];
    const size_t t = blockIdx.x;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float2 v[HEADS];
    float peak = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < HEADS; j++) {
        const size_t d = t * GDP_O + (warp + j * WARPS) * GDP_V + lane * 2;
        const float2 p = *(const float2 *)(o + d);
        const float a = p.x * silu(proj_value(gate, type, d)), b = p.y * silu(proj_value(gate, type, d + 1));
        const float inv = rsqrtf(warp_sum(a * a + b * b) / GDP_V + EPS);
        const unsigned w = (warp + j * WARPS) * GDP_V + lane * 2;
        v[j] = make_float2(round_bf(a * inv * float(weight[w])), round_bf(b * inv * float(weight[w + 1])));
        peak = fmaxf(peak, fmaxf(fabsf(v[j].x), fabsf(v[j].y)));
    }
    const float scale = block_max(peak, part, WARPS) / GLMVQ_Q4F8_E4M3_MAX;
    const bool live = scale > 0.f;

    // Value 32n + 8c + r of a stage sits at byte 16c + 8n + r.
    const unsigned at = lane % 16 / 4 * 16 + lane / 16 * 8 + lane % 4 * 2;
    #pragma unroll
    for (unsigned j = 0; j < HEADS; j++) {
        const uint64_t row = (uint64_t)(warp + j * WARPS) * gridDim.x + t;
        const float2 q = live ? make_float2(__fdiv_rn(v[j].x, scale), __fdiv_rn(v[j].y, scale)) : make_float2(0.f, 0.f);
        const __nv_fp8x2_storage_t b = __nv_cvt_float2_to_fp8x2(q, __NV_SATFINITE, __NV_E4M3);
        *(__nv_fp8x2_storage_t *)(e8.xe + row * GLMVQ_Q4P_BK + at) = b;
        const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(b, __NV_E4M3);
        const float2 f = __half22float2(*(const __half2 *)&h);
        float sum = f.x + f.y;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        for (unsigned s = 2; s < 16; s <<= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, s); }
        if (!(lane & 15)) { e8.xsum[row * 2 + lane / 16] = __float2half_rn(sum); }
    }
    if (!threadIdx.x) { e8.xscale[t] = scale / (1u << GLMVQ_Q4P_SHIFT); }
}

/* DSA cache rows. K | V: 512 E4M3 codes and one scale per 128 values; the
 * row of position p sits in ring slot p % hot. A warp packs one group. */
__global__ void kv_pack(uint8_t *pool, const float *kv, unsigned pos, unsigned hot, unsigned n) {
    const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32, t = warp / 4;
    if (t >= n) { return; }
    const unsigned group = warp % 4, lane = threadIdx.x & 31;
    const float4 v = round_bf(*(const float4 *)(kv + t * KV_CODES + group * 128 + lane * 4));
    const float scale = pow2_scale(warp_max(abs_max(v)));
    uint8_t *row = pool + (size_t)((pos + t) % hot) * KV_ROW;
    *(uint32_t *)(row + group * 128 + lane * 4) = e4m3x4(v, scale > 0.f ? 1.f / scale : 0.f);
    if (!lane) { *(float *)(row + KV_CODES + group * sizeof(float)) = scale; }
}

// Index key: LayerNorm(128) then E4M3 with one scale, 132 bytes at its position.
__global__ void index_key(uint8_t *keys, const float *ik, const bf *weight, const bf *bias, unsigned pos, unsigned n) {
    const size_t t = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (t >= n) { return; }
    const unsigned lane = threadIdx.x & 31;
    float4 v = round_bf(*(const float4 *)(ik + t * IDX_D + lane * 4));
    const float mean = warp_sum(v.x + v.y + v.z + v.w) / IDX_D;
    v = make_float4(v.x - mean, v.y - mean, v.z - mean, v.w - mean);
    const float inv = rsqrtf(warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) / IDX_D + IDX_EPS);
    const float4 w = make_float4(float(weight[lane * 4]), float(weight[lane * 4 + 1]), float(weight[lane * 4 + 2]),
                                 float(weight[lane * 4 + 3]));
    v = make_float4(v.x * inv * w.x + float(bias[lane * 4]), v.y * inv * w.y + float(bias[lane * 4 + 1]),
                    v.z * inv * w.z + float(bias[lane * 4 + 2]), v.w * inv * w.w + float(bias[lane * 4 + 3]));
    const float scale = pow2_scale(fmaxf(warp_max(abs_max(v)), IDX_FLOOR));
    uint8_t *row = keys + (size_t)(pos + t) * KEY_ROW;
    *(uint32_t *)(row + lane * 4) = e4m3x4(v, 1.f / scale);
    if (!lane) { *(float *)(row + IDX_D) = scale; }
}

// Index query head: E4M3 codes, its scale and the 1024^-0.5 score factor folded into the head weight.
__global__ void index_query(uint8_t *codes, float *wq, const float *iq, const float *iw, unsigned n) {
    const size_t head = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (head >= (size_t)n * IDX_HEADS) { return; }
    const unsigned lane = threadIdx.x & 31;
    const float4 v = round_bf(*(const float4 *)(iq + head * IDX_D + lane * 4));
    const float scale = pow2_scale(fmaxf(warp_max(abs_max(v)), IDX_FLOOR));
    *(uint32_t *)(codes + head * IDX_D + lane * 4) = e4m3x4(v, 1.f / scale);
    if (!lane) { wq[head] = round_bf(iw[head]) * scale * 0.03125f; }
}

/* Index scores on E4M3 tensor cores (ERNIE's kernel with one n8 tile: the
 * eight heads are the MMA's columns). score = s_k sum_h wq_h relu(c_h); keys
 * after the query's position score -inf. Eight warps take 16 keys each and
 * hold them in registers across the block's queries. Query codes sit in
 * shared memory by 32-dim step, then lane: a warp's B operand is 256
 * contiguous bytes (head-major rows put eight lanes on one bank, and the
 * shared-memory pipe then set the MMA rate at a quarter of its peak).
 *
 * A wide append at a long context never writes its score rows (4 bytes a
 * key, read five times by the radix select: DRAM-bound past L2):
 *
 *   SAMPLE  one key in PICK_STEP, jittered     -> floor = PICK_RANK-th score
 *   PICK    every key; score >= floor is kept  -> ~PICK_RANK * PICK_STEP pairs
 *   pick_select: exact top-k of the kept pairs, in the full selection's order
 *
 * Grid: x a block of SCORE_ROWS queries, y a contiguous stripe of keys. One
 * PICK launch takes the whole append stripe by stripe (x runs first), so
 * every query block meets a PICK_STRIPE of keys while it sits in L2. */
enum { SCORE_WARPS = 8, SCORE_KEYS = 16 * SCORE_WARPS, SCORE_ROWS = 16 };
enum { PICK_STEP = 32, PICK_RANK = 128, PICK_CAP = 8192, PICK_THREADS = 512, PICK_WARPS = PICK_THREADS / 32,
       PICK_STRIPE = 32768 };
enum score_mode { SCORE_STORE, SCORE_SAMPLE, SCORE_PICK };

// STORE and SAMPLE write `scores` rows of `stride`; PICK appends (score bits, key) pairs per row.
struct score_sink {
    float *scores;
    unsigned stride;
    const float *floor;
    uint32_t *count;
    uint2 *picked;
};

// A sampled column's key: one per PICK_STEP keys, offset by a hash so periodic text does not alias.
template <score_mode MODE>
__device__ __forceinline__ unsigned score_key(unsigned column, unsigned nkeys) {
    if constexpr (MODE != SCORE_SAMPLE) { return column; }
    return min(column * PICK_STEP + ((column * 0x9E3779B1u) >> 27), nkeys - 1);
}

template <score_mode MODE>
__global__ void __launch_bounds__(SCORE_WARPS * 32)
score_fp8(score_sink sink, const uint8_t *codes, const float *wq, const uint8_t *keys, unsigned rows, unsigned pos0,
          unsigned nkeys) {
    __shared__ __align__(16) uint8_t qc[SCORE_ROWS * IDX_Q];
    __shared__ float ws[SCORE_ROWS * IDX_HEADS];
    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, qd = lane & 3;
    const unsigned r0 = blockIdx.x * SCORE_ROWS, nrows = min((unsigned)SCORE_ROWS, rows - r0);
    // Unit i of a row: head i / 16, step (i % 16) / 4, lane part i % 4.
    for (unsigned i = tid; i < SCORE_ROWS * IDX_Q / 8; i += SCORE_WARPS * 32) {
        const unsigned r = i / (IDX_Q / 8), unit = i % (IDX_Q / 8), head = unit / 16, step = unit % 16 / 4;
        *(uint2 *)(qc + ((r * 4 + step) * 32 + head * 4 + unit % 4) * 8) =
            r < nrows ? *(const uint2 *)(codes + (size_t)r0 * IDX_Q + i * 8) : make_uint2(0, 0);
    }
    for (unsigned i = tid; i < SCORE_ROWS * IDX_HEADS; i += SCORE_WARPS * 32) {
        ws[i] = i / IDX_HEADS < nrows ? wq[(size_t)r0 * IDX_HEADS + i] : 0.f;
    }
    __syncthreads();

    float floor[SCORE_ROWS] = {};
    if constexpr (MODE == SCORE_PICK) {
        for (unsigned r = 0; r < nrows; r++) { floor[r] = sink.floor[r0 + r]; }
    }
    constexpr unsigned STEP = MODE == SCORE_SAMPLE ? PICK_STEP : 1;
    const unsigned columns = (nkeys + STEP - 1) / STEP;
    const unsigned last = pos0 + r0 + nrows - 1, tiles = (columns + SCORE_KEYS - 1) / SCORE_KEYS;
    const unsigned stripe = (tiles + gridDim.y - 1) / gridDim.y, end = min(tiles, (blockIdx.y + 1) * stripe);
    for (unsigned tile = blockIdx.y * stripe; tile < end; tile++) {
        const unsigned key0 = tile * SCORE_KEYS + warp * 16;
        if (key0 >= columns) { continue; }
        if (key0 * STEP > last) {
            if constexpr (MODE != SCORE_PICK) {
                for (unsigned i = lane; i < 16 * nrows; i += 32) {
                    const unsigned key = key0 + i % 16;
                    if (key < columns) { sink.scores[(size_t)(r0 + i / 16) * sink.stride + key] = -INFINITY; }
                }
            }
            continue;
        }
        // A: keys key0 + g and + 8. Both operands read bytes 8qd..8qd+7 of a k block as k 4qd.. and 16+4qd..
        const unsigned col_lo = key0 + g, col_hi = col_lo + 8;
        const unsigned k_lo = score_key<MODE>(min(col_lo, columns - 1), nkeys);
        const unsigned k_hi = score_key<MODE>(min(col_hi, columns - 1), nkeys);
        const uint8_t *lo_row = keys + (size_t)k_lo * KEY_ROW, *hi_row = keys + (size_t)k_hi * KEY_ROW;
        uint32_t a[4][4];
        #pragma unroll
        for (unsigned kb = 0; kb < 4; kb++) {
            const auto *lo = (const uint32_t *)(lo_row + kb * 32 + qd * 8);
            const auto *hi = (const uint32_t *)(hi_row + kb * 32 + qd * 8);
            a[kb][0] = lo[0];
            a[kb][1] = hi[0];
            a[kb][2] = lo[1];
            a[kb][3] = hi[1];
        }
        const float s_lo = *(const float *)(lo_row + IDX_D), s_hi = *(const float *)(hi_row + IDX_D);
        for (unsigned r = 0; r < nrows; r++) {
            float c[4] = {};
            #pragma unroll
            for (unsigned kb = 0; kb < 4; kb++) {
                const uint2 b = *(const uint2 *)(qc + ((r * 4 + kb) * 32 + lane) * 8);
                ernie_mma_e4m3(c, a[kb], b.x, b.y);
            }
            // c[0..1]: key g, heads 2qd and 2qd + 1; c[2..3]: key g + 8.
            const float *w = ws + r * IDX_HEADS + 2 * qd;
            float lo = fmaf(w[0], fmaxf(c[0], 0.f), w[1] * fmaxf(c[1], 0.f));
            float hi = fmaf(w[0], fmaxf(c[2], 0.f), w[1] * fmaxf(c[3], 0.f));
            for (unsigned s = 1; s < 4; s <<= 1) {
                lo += __shfl_xor_sync(0xffffffffu, lo, s);
                hi += __shfl_xor_sync(0xffffffffu, hi, s);
            }
            if (qd > 1) { continue; }
            const unsigned position = pos0 + r0 + r, column = qd ? col_hi : col_lo, key = qd ? k_hi : k_lo;
            const float score = qd ? hi * s_hi : lo * s_lo;
            if (column >= columns) { continue; }
            if constexpr (MODE == SCORE_PICK) {
                if (key > position || !(score >= floor[r])) { continue; }
                const uint32_t slot = atomicAdd(sink.count + r0 + r, 1u);
                if (slot < PICK_CAP) {
                    sink.picked[(size_t)(r0 + r) * PICK_CAP + slot] = make_uint2(__float_as_uint(score), key);
                }
            } else {
                sink.scores[(size_t)(r0 + r) * sink.stride + column] = key <= position ? score : -INFINITY;
            }
        }
    }
}

// Warp 0 of a radix pass: the digit holding the `need`-th largest key, bins from the top, eight per lane.
__device__ __forceinline__ void pick_digit(const uint32_t *total, uint32_t need, uint32_t lane, uint32_t *digit,
                                           uint32_t *left) {
    uint32_t count[8], local = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8; j++) {
        count[j] = total[255u - (lane * 8u + j)];
        local += count[j];
    }
    const uint32_t incl = axk2_warp_scan(local, lane), excl = incl - local;
    if (excl >= need || need > incl) { return; }
    uint32_t run = excl;
    #pragma unroll
    for (uint32_t j = 0; j < 8; j++) {
        if (run + count[j] >= need) {
            *digit = 255u - (lane * 8u + j);
            *left = need - run;
            return;
        }
        run += count[j];
    }
}

// floor[row] = the PICK_RANK-th largest of a row's `n` sampled scores.
__global__ void __launch_bounds__(256) pick_floor(float *floor, const float *scores, uint32_t n, uint32_t stride) {
    constexpr uint32_t WARPS = 8;
    __shared__ uint32_t hist[WARPS][256], total[256], digit, left;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const float *row = scores + (size_t)blockIdx.x * stride;
    uint32_t prefix = 0, mask = 0, need = PICK_RANK;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t b = lane; b < 256; b += 32) { hist[warp][b] = 0; }
        __syncwarp();
        for (uint32_t i = t; i < n; i += WARPS * 32) {
            const uint32_t key = axk2_topk_key(row[i]);
            if ((key & mask) == prefix) { atomicAdd(&hist[warp][(key >> shift) & 255u], 1u); }
        }
        __syncthreads();
        uint32_t c = 0;
        for (uint32_t w = 0; w < WARPS; w++) { c += hist[w][t]; }
        total[t] = c;
        __syncthreads();
        if (warp == 0) { pick_digit(total, need, lane, &digit, &left); }
        __syncthreads();
        prefix |= digit << shift;
        need = left;
        mask |= 255u << shift;
    }
    // Undo axk2_topk_key.
    if (!t) { floor[blockIdx.x] = __uint_as_float(prefix & 0x80000000u ? prefix ^ 0x80000000u : ~prefix); }
}

constexpr uint32_t pick_bytes() {
    return PICK_CAP * sizeof(uint64_t) + (PICK_WARPS + 1) * 256 * sizeof(uint32_t) + TOPK * sizeof(uint32_t);
}

/* Exact top-k of a row's kept pairs, a block per row. Pairs arrive in any
 * order, so the select runs on unique (score, lowest key first) words and
 * the winners are sorted: keys above the k-th score by position, then the
 * ties at it, as axk2_topk_kernel writes them. A row whose floor kept fewer
 * than TOPK pairs or overflowed PICK_CAP sets `failed`. */
__global__ void __launch_bounds__(PICK_THREADS)
pick_select(uint32_t *selected, uint32_t *failed, const uint32_t *count, const uint2 *picked) {
    extern __shared__ __align__(8) uint8_t memory[];
    __shared__ uint32_t digit, left, cursor;
    auto *word = (uint64_t *)memory;
    auto *hist = (uint32_t *)(word + PICK_CAP), *total = hist + PICK_WARPS * 256, *chosen = total + 256;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5, n = count[blockIdx.x];
    if (n < TOPK || n > PICK_CAP) {
        if (!t) { atomicOr(failed, 1u); }
        return;
    }
    const uint2 *src = picked + (size_t)blockIdx.x * PICK_CAP;
    for (uint32_t i = t; i < n; i += PICK_THREADS) {
        word[i] = (uint64_t)axk2_topk_key(__uint_as_float(src[i].x)) << 32 | (0xFFFFFFFFu - src[i].y);
    }
    if (!t) { cursor = 0; }
    __syncthreads();

    uint64_t prefix = 0, mask = 0;
    uint32_t need = TOPK;
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (uint32_t b = lane; b < 256; b += 32) { hist[warp * 256 + b] = 0; }
        __syncwarp();
        for (uint32_t i = t; i < n; i += PICK_THREADS) {
            if ((word[i] & mask) == prefix) { atomicAdd(&hist[warp * 256 + ((word[i] >> shift) & 255u)], 1u); }
        }
        __syncthreads();
        if (t < 256) {
            uint32_t c = 0;
            for (uint32_t w = 0; w < PICK_WARPS; w++) { c += hist[w * 256 + t]; }
            total[t] = c;
        }
        __syncthreads();
        if (warp == 0) { pick_digit(total, need, lane, &digit, &left); }
        __syncthreads();
        prefix |= (uint64_t)digit << shift;
        need = left;
        mask |= 255ull << shift;
    }

    // `prefix` is the k-th word: exactly TOPK words reach it. Bit 31 marks a tie at its score.
    for (uint32_t i = t; i < n; i += PICK_THREADS) {
        if (word[i] < prefix) { continue; }
        const uint32_t tie = (word[i] >> 32) == (prefix >> 32);
        chosen[atomicAdd(&cursor, 1u)] = tie << 31 | (0xFFFFFFFFu - (uint32_t)word[i]);
    }
    __syncthreads();
    // Bitonic sort, ascending: comparator c of a stage pairs i (bit j clear) with i | j.
    for (uint32_t k = 2; k <= TOPK; k <<= 1) {
        for (uint32_t j = k >> 1; j; j >>= 1) {
            for (uint32_t c = t; c < TOPK / 2; c += PICK_THREADS) {
                const uint32_t i = (c & ~(j - 1)) << 1 | (c & (j - 1)), a = chosen[i], b = chosen[i | j];
                if ((a > b) != ((i & k) != 0)) {
                    chosen[i] = b;
                    chosen[i | j] = a;
                }
            }
            __syncthreads();
        }
    }
    uint32_t *out = selected + (size_t)blockIdx.x * TOPK;
    for (uint32_t i = t; i < TOPK; i += PICK_THREADS) { out[i] = chosen[i] & 0x7FFFFFFFu; }
}

/* Candidate rows as BF16 K and V tiles of [TOPK][256] per query: positions
 * 0..p while p < TOPK, the index selection after. Unused slots are zero. A
 * warp expands one 128-value group. `cold` holds a query's selected rows
 * that left the ring (in selection order), read back from the spill file. */
__global__ void kv_gather(bf *k, bf *v, const uint8_t *pool, const uint8_t *cold, const uint32_t *selected,
                          unsigned pos, unsigned hot, unsigned oldest, unsigned queries) {
    const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const size_t slot = warp / 4, t = slot / TOPK;
    if (t >= queries) { return; }
    const unsigned group = warp % 4, j = slot % TOPK, lane = threadIdx.x & 31, p = pos + t;
    bf *dst = (group < 2 ? k : v) + slot * DSA_D + (group & 1) * 128 + lane * 4;
    if (p < TOPK && j > p) {
        *(uint2 *)dst = make_uint2(0, 0);
        return;
    }
    const unsigned row = p < TOPK ? j : selected[slot];
    const uint8_t *src = row < oldest ? cold + slot * KV_ROW : pool + (size_t)(row % hot) * KV_ROW;
    const float4 x = e4m3_decode(*(const uint32_t *)(src + group * 128 + lane * 4),
                                 *(const float *)(src + KV_CODES + group * sizeof(float)));
    dst[0] = __float2bfloat16_rn(x.x);
    dst[1] = __float2bfloat16_rn(x.y);
    dst[2] = __float2bfloat16_rn(x.z);
    dst[3] = __float2bfloat16_rn(x.w);
}

// One drafter query. Step-one rows precede the private recursive steps.
__global__ void draft_gather(bf *k, bf *v, const bf *pool, const uint32_t *chosen, unsigned cols) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols * DSA_D / 8) { return; }
    const unsigned slot = i / (DSA_D / 8), row = chosen ? chosen[slot] : slot;
    const uint4 *p = (const uint4 *)(pool + (size_t)row * KV_CODES) + i % (DSA_D / 8);
    ((uint4 *)k)[i] = p[0];
    ((uint4 *)v)[i] = p[DSA_D / 8];
}

// The first `keys` ring rows as BF16 K and V (a causal prefix shared by every query).
__global__ void kv_expand(bf *k, bf *v, const uint8_t *pool, unsigned keys) {
    const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32, row = warp / 4;
    if (row >= keys) { return; }
    const unsigned group = warp % 4, lane = threadIdx.x & 31;
    const uint8_t *src = pool + row * KV_ROW;
    const float4 x = e4m3_decode(*(const uint32_t *)(src + group * 128 + lane * 4),
                                 *(const float *)(src + KV_CODES + group * sizeof(float)));
    bf *dst = (group < 2 ? k : v) + row * DSA_D + (group & 1) * 128 + lane * 4;
    dst[0] = __float2bfloat16_rn(x.x);
    dst[1] = __float2bfloat16_rn(x.y);
    dst[2] = __float2bfloat16_rn(x.z);
    dst[3] = __float2bfloat16_rn(x.w);
}

// P = softmax(S / 16) over a query's causal columns (at most TOPK); the rest are zero. A block per (query, head).
__global__ void softmax(bf *p, const float *s, unsigned cols, unsigned pos) {
    __shared__ float part[8];
    const size_t row = blockIdx.x;
    const unsigned count = min(pos + (unsigned)(row / DSA_HEADS) + 1, cols);
    const float *in = s + row * cols;
    float peak = -INFINITY;
    for (unsigned j = threadIdx.x; j < count; j += blockDim.x) { peak = fmaxf(peak, in[j]); }
    peak = warp_max(peak);
    if (!(threadIdx.x & 31)) { part[threadIdx.x >> 5] = peak; }
    __syncthreads();
    peak = part[0];
    for (unsigned w = 1; w < blockDim.x / 32; w++) { peak = fmaxf(peak, part[w]); }
    __syncthreads();
    float sum = 0.f;
    for (unsigned j = threadIdx.x; j < count; j += blockDim.x) { sum += expf((in[j] - peak) * 0.0625f); }
    const float inv = 1.f / block_sum(sum, part, blockDim.x / 32);
    for (unsigned j = threadIdx.x; j < cols; j += blockDim.x) {
        p[row * cols + j] = __float2bfloat16_rn(j < count ? expf((in[j] - peak) * 0.0625f) * inv : 0.f);
    }
}

// Top-10 of logits + bias by rank; weights are the chosen sigmoids normalized to 3.16.
__global__ void route(int *ids, float *weights, const float *logits, const float *bias) {
    __shared__ float key[EXPERTS], chosen[USED];
    const size_t t = blockIdx.x;
    const unsigned e = threadIdx.x;
    const float logit = round_bf(logits[t * EXPERTS + e]);
    key[e] = logit + bias[e];
    __syncthreads();
    unsigned rank = 0;
    for (unsigned j = 0; j < EXPERTS; j++) { rank += key[j] > key[e] || (key[j] == key[e] && j < e); }
    if (rank < USED) {
        ids[t * USED + rank] = e;
        chosen[rank] = 1.f / (1.f + expf(-logit));
    }
    __syncthreads();
    if (e >= USED) { return; }
    float sum = 0.f;
    for (unsigned j = 0; j < USED; j++) { sum += chosen[j]; }
    weights[t * USED + e] = chosen[e] / sum * ROUTED_SCALE;
}

// GVQ1 w1 and w2 and, on residual layers, their GVR8 tensors.
struct expert { const uint8_t *slot[4]; };

/* Group (token, k) pairs by expert for mw_kernel: runs of at most MW_BT
 * pairs per expert, w1 items then w2 items. `inverse` maps a pair to its
 * grouped slot for the weighted sum. */
__global__ void route_items(mw_item *items, uint32_t capacity, uint32_t *nitems, uint32_t *tokens, uint32_t *inverse,
                            const int *ids, const expert *experts, int pairs) {
    __shared__ uint2 offsets[EXPERTS];
    __shared__ uint32_t cursors[EXPERTS];
    const unsigned e = threadIdx.x;
    cursors[e] = 0;
    __syncthreads();
    for (int i = e; i < pairs; i += EXPERTS) { atomicAdd(cursors + ids[i], 1u); }
    __syncthreads();
    const unsigned count = cursors[e], tiles = (count + MW_BT - 1) / MW_BT;
    offsets[e] = make_uint2(count, tiles);
    for (unsigned step = 1; step < EXPERTS; step <<= 1) {
        __syncthreads();
        const uint2 prev = e >= step ? offsets[e - step] : make_uint2(0, 0);
        __syncthreads();
        offsets[e].x += prev.x;
        offsets[e].y += prev.y;
    }
    const uint32_t first_pair = offsets[e].x - count, first_item = offsets[e].y - tiles;
    cursors[e] = first_pair;
    if (e + 1 == EXPERTS) { *nitems = offsets[e].y; }
    for (uint32_t j = 0; j < tiles; j++) {
        for (unsigned m = 0; m < 2; m++) {
            const unsigned rows = m ? LATENT : FFN, cols = m ? FFN : LATENT;
            const uint8_t *w = experts[e].slot[m], *low = w + 128 + 2 * rows;
            items[m * capacity + first_item + j] = {first_pair + j * MW_BT, min((unsigned)MW_BT, count - j * MW_BT),
                                                    (const __half *)(w + 128), low, low + rows * cols * 3 / 16,
                                                    experts[e].slot[m + 2] + 128, 0};
        }
    }
    __syncthreads();
    for (int i = e; i < pairs; i += EXPERTS) {
        const uint32_t packed = atomicAdd(cursors + ids[i], 1u);
        inverse[i] = packed;
        tokens[packed] = i / USED;
    }
}

// mw_kernel's activation: its gate epilogue then writes what act_quant would.
struct expert_act {
    static __device__ __forceinline__ float apply(float x) { return act(x); }
};

// w2's input: act(w1 rows) as E4M3 in mw_kernel's k order, one scale per (pair, 128 values).
__global__ void act_quant(uint8_t *mid8, float *scales, const bf *gate, uint32_t pairs) {
    constexpr unsigned BLOCKS = FFN / GLMVQ_MMA8_K;
    const uint64_t warp = ((uint64_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp >= (uint64_t)pairs * BLOCKS) { return; }
    const uint64_t pair = warp / BLOCKS;
    const unsigned lane = threadIdx.x & 31, block = warp % BLOCKS, c = block * GLMVQ_MMA8_K + lane * 4;
    const bf *g = gate + pair * FFN + c;
    const float4 v = make_float4(act(float(g[0])), act(float(g[1])), act(float(g[2])), act(float(g[3])));
    const float peak = warp_max(abs_max(v)), scale = peak / E4M3_MAX;
    const uint32_t codes = e4m3x4(v, peak > 0.f ? 1.f / scale : 0.f);
    *(uint16_t *)(mid8 + pair * FFN + beam_w_perm(c)) = (uint16_t)codes;
    *(uint16_t *)(mid8 + pair * FFN + beam_w_perm(c + 2)) = (uint16_t)(codes >> 16);
    if (!lane) { scales[pair * BLOCKS + block] = scale; }
}

/* latent = RMSNorm(sum_k w_k w2 rows) * weight, as F32 rows (may be null)
 * and, with e8.xe, as up's E4M3 rows that glmvq_q4f8_prepare would write
 * from them. */
__global__ void routed_norm(float *latent, glmvq_q4f8_input e8, const bf *down, const uint32_t *inverse,
                            const float *weights, const bf *norm) {
    constexpr unsigned T = 256, V = LATENT / T;
    __shared__ float part[T / 32];
    const size_t t = blockIdx.x;
    float v[V] = {}, ss = 0.f;
    for (unsigned k = 0; k < USED; k++) {
        const bf *row = down + (size_t)inverse[t * USED + k] * LATENT;
        const float w = weights[t * USED + k];
        #pragma unroll
        for (unsigned j = 0; j < V; j++) { v[j] = fmaf(w, float(row[threadIdx.x + j * T]), v[j]); }
    }
    #pragma unroll
    for (unsigned j = 0; j < V; j++) { ss = fmaf(v[j], v[j], ss); }
    const float inv = rsqrtf(block_sum(ss, part, T / 32) / LATENT + EPS);
    float peak = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < V; j++) {
        const unsigned d = threadIdx.x + j * T;
        v[j] = round_bf(v[j] * inv * float(norm[d]));
        peak = fmaxf(peak, fabsf(v[j]));
        if (latent) { latent[t * LATENT + d] = v[j]; }
    }
    if (!e8.xe) { return; }

    /* glmvq_q4f8_token's bytes, sums and scale. A warp's 32 values are one
     * sub-block and lanes 4c..4c+3 a quad: two shuffles give the quad's
     * (a + b) + (c + d), lanes 4, 8, 16 apart its quad butterfly. */
    const float scale = block_max(peak, part, T / 32) / GLMVQ_Q4F8_E4M3_MAX;
    #pragma unroll
    for (unsigned j = 0; j < V; j++) {
        const unsigned d = threadIdx.x + j * T, at = d % GLMVQ_Q4P_BK;
        const uint64_t row = (uint64_t)(d / GLMVQ_Q4P_BK) * gridDim.x + t;
        const __nv_fp8_storage_t q =
            __nv_cvt_float_to_fp8(scale > 0.f ? __fdiv_rn(v[j], scale) : 0.f, __NV_SATFINITE, __NV_E4M3);
        e8.xe[row * GLMVQ_Q4P_BK + at % 32 / 8 * 16 + at / 32 * 8 + at % 8] = q;   // value 32n + 8c + r at 16c + 8n + r
        const __half_raw h = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
        float sum = __half2float(*(const __half *)&h);
        for (unsigned s = 1; s < 32; s <<= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, s); }
        if (!(threadIdx.x & 31)) { e8.xsum[row * 2 + at / 32] = __float2half_rn(sum); }
    }
    if (!threadIdx.x) { e8.xscale[t] = scale / (1u << GLMVQ_Q4P_SHIFT); }
}

}  // namespace nemo

#endif
