#ifndef DS4_GLM_VQ_Q4F8_CUH
#define DS4_GLM_VQ_Q4F8_CUH

#include <cuda_fp8.h>
#include "glm_vq_q4p.cuh"

/* Prefill Q4_K GEMM on E4M3 tensor cores, twice q4p's FP16 MMA rate:
 *
 *   y = s/64 * (sum_s 2^15 S_s sum_k (q_k / 512) e_k - sum_s fp16(64 M_s) fp16(E_s))
 *   S_s = d sc_s, M_s = dmin m_s, e = e4m3(x / s), s = max|x| / 448,
 *   E_s = sum of e over sub-block s
 *
 * The E4M3 byte 0x0q is q / 512 for every nibble q (eight subnormals, then
 * the first binade at the same step), so a masked qs word is the A operand.
 * S_s stays F32: only activations round, to E4M3 with one scale per token,
 * as the routed experts read them (beam_w_quant); a scale per 64 values cut
 * the operand error 3x but not the prefill KL, for 13% more time. One k32
 * MMA covers one sub-block; its F32 partial takes 2^15 S_s in one FFMA per
 * accumulator.
 * The minimum term is a GEMM over sub-blocks: every 16, one FP16 m16n8k16
 * MMA adds -64 M x E to the same accumulators.
 *
 *   Tile, persistent CTAs and warp roles as q4p: 128 rows x 128 tokens,
 *   warps 0-7 compute 32 rows x 64 tokens, warps 8-11 copy and scale. A
 *   stage is one 32-byte qs chunk (sub-blocks 2p, 2p+1) of every row, the
 *   rows' S and the tokens' 64 E4M3 bytes. -64 M and E collect over 16
 *   sub-blocks (a window of 8 stages) in two alternating buffers; a buffer
 *   is rewritten two windows later, after every consumer released the
 *   window's last stage. */
enum { GLMVQ_Q4F8_STAGES = 5, GLMVQ_Q4F8_WINDOW = 8, GLMVQ_Q4F8_EROW = GLMVQ_Q4P_BN + 8 };
// Launch gives 168 registers a thread; copy warps hand theirs to the MMA
// warps (8 x 216 + 4 x 72 = 12 x 168), whose 64 accumulators spill at 168.
enum { GLMVQ_Q4F8_MMA_REGS = 216, GLMVQ_Q4F8_LOAD_REGS = 72 };
// Stage: A [row][32 qs bytes], B [token][c 4][sub-block 2][8 bytes],
// S [sub-block 2][m tile 8][g 8][row g, g + 8].
static constexpr uint32_t GLMVQ_Q4F8_QS = 32;
static constexpr uint32_t GLMVQ_Q4F8_A = GLMVQ_Q4P_BM * GLMVQ_Q4F8_QS;
static constexpr uint32_t GLMVQ_Q4F8_B = GLMVQ_Q4P_BN * GLMVQ_Q4P_BK;
static constexpr uint32_t GLMVQ_Q4F8_S = 2u * GLMVQ_Q4P_BM * sizeof(float);
static constexpr uint32_t GLMVQ_Q4F8_STAGE = GLMVQ_Q4F8_A + GLMVQ_Q4F8_B + GLMVQ_Q4F8_S;
// Window: M [m tile 8][sub-block pair 8][g 8] x (row g, row g + 8) half2,
// E [sub-block pair 8][token, padded] half2.
static constexpr uint32_t GLMVQ_Q4F8_M = 8u * GLMVQ_Q4F8_WINDOW * 8u * sizeof(uint2);
static constexpr uint32_t GLMVQ_Q4F8_E = GLMVQ_Q4F8_WINDOW * GLMVQ_Q4F8_EROW * sizeof(uint32_t);
static constexpr uint32_t GLMVQ_Q4F8_SMEM = GLMVQ_Q4F8_STAGES * GLMVQ_Q4F8_STAGE +
    2u * (GLMVQ_Q4F8_M + GLMVQ_Q4F8_E) + 2u * GLMVQ_Q4F8_STAGES * sizeof(uint64_t);
// Window w + 2 starts len(w + 1) >= 4 stages after w ends (a tail window is
// one Q4_K block); its slot wait frees stage start(w + 2) - STAGES.
static_assert(GLMVQ_Q4F8_STAGES <= GLMVQ_Q4F8_WINDOW / 2 + 1, "window buffer reused before it is read");
static constexpr float GLMVQ_Q4F8_E4M3_MAX = 448.0f;
static constexpr float GLMVQ_Q4F8_Q = 512.0f;   // E4M3 byte 0x0q = q / 512
static constexpr uint32_t GLMVQ_Q4F8_NIBBLES = 0x0F0F0F0Fu;

struct glmvq_q4f8_input { uint8_t *xe; __half *xsum; float *xscale; };

static glmvq_q4f8_input glmvq_q4f8_layout(void *scratch, uint32_t tokens, uint32_t cols) {
    uint8_t *xe = (uint8_t *)scratch;
    __half *xsum = (__half *)(xe + ((uint64_t)tokens * cols + 255) / 256 * 256);
    float *xscale = (float *)((uint8_t *)xsum + ((uint64_t)tokens * (cols / 32) * sizeof(__half) + 255) / 256 * 256);
    return {xe, xsum, xscale};
}

// E4M3 bytes of v / scale (natural order) into *out; returns their sum.
__device__ __forceinline__ float glmvq_q4f8_quad(float4 v, float scale, uint32_t *out) {
    const bool live = scale > 0.0f;
    const float a = live ? __fdiv_rn(v.x, scale) : 0.0f, b = live ? __fdiv_rn(v.y, scale) : 0.0f;
    const float c = live ? __fdiv_rn(v.z, scale) : 0.0f, d = live ? __fdiv_rn(v.w, scale) : 0.0f;
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    *out = (uint32_t)lo | ((uint32_t)hi << 16);
    const __half2_raw rl = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3), rh = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
    const float2 fl = __half22float2(*(const __half2 *)&rl), fh = __half22float2(*(const __half2 *)&rh);
    return (fl.x + fl.y) + (fh.x + fh.y);
}

/* One CTA per token: E4M3 values, their per-sub-block sums and s / 64.
 * QUAD(i) yields values 4i..4i+3; it runs twice (the peak, then the bytes).
 * A k64 stage stores all tokens together, so a producer warp can fetch
 * adjacent rows and sums. Within each token, value 32n + 8c + r lies at
 * 16c + 8n + r, so MMA lane c reads both sub-blocks in one 16-byte load. */
template <typename QUAD>
__device__ __forceinline__ void glmvq_q4f8_token(QUAD quad, uint8_t *xe, __half *xsum, float *xscale,
        uint32_t cols) {
    __shared__ float peaks[GLMVQ_Q4P_PREP / 32];
    const uint32_t token = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float peak = 0.0f;
    for (uint32_t i = threadIdx.x; i < cols / 4; i += GLMVQ_Q4P_PREP) {
        const float4 v = quad(i);
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (uint32_t s = 16; s; s >>= 1) { peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, s)); }
    if (!lane) { peaks[warp] = peak; }
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    const float scale = peak / GLMVQ_Q4F8_E4M3_MAX;

    // Quads 8j..8j+7 (eight neighbouring lanes) form sub-block j.
    constexpr uint32_t quads = GLMVQ_Q4P_BK / 4;
    uint32_t *row = (uint32_t *)xe + token * quads;
    for (uint32_t i = threadIdx.x; i < cols / 4; i += GLMVQ_Q4P_PREP) {
        const uint32_t at = ((i >> 1) & 3u) << 2 | ((i >> 3) & 1u) << 1 | (i & 1u);
        const uint64_t stage = (uint64_t)(i / quads) * gridDim.x;
        float sum = glmvq_q4f8_quad(quad(i), scale, row + stage * quads + at);
        for (uint32_t s = 1; s < 8; s <<= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, s); }
        if (!(lane & 7)) { xsum[(stage + token) * 2 + (i / 8 % 2)] = __float2half_rn(sum); }
    }
    if (!threadIdx.x) { xscale[token] = scale / (1u << GLMVQ_Q4P_SHIFT); }
}

template <typename T>
__global__ void __launch_bounds__(GLMVQ_Q4P_PREP) glmvq_q4f8_prep(const T *input, uint8_t *xe, __half *xsum,
        float *xscale, uint32_t cols) {
    const T *x = input + (uint64_t)blockIdx.x * cols;
    glmvq_q4f8_token([&](uint32_t i) { return glmvq_q4p_quad(x, i); }, xe, xsum, xscale, cols);
}

__device__ __forceinline__ void glmvq_q4f8_mma(float d[4], const uint4 &a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "f"(0.0f));
}

/* y[token][row] for rows multiple of 128 and cols of 256, as F32 or BF16.
 * Fragment lane (g, c) owns elements 8c..8c+7 of every sub-block: A
 * registers 0/1 hold rows g/g + 8 at 8c..8c+3 and registers 2/3 at
 * 8c+4..8c+7, B register 0 and 1 the token's same elements. */
template <bool TAIL, typename OUT>
__global__ void __launch_bounds__(GLMVQ_Q4P_THREADS, 1) glmvq_q4f8(const uint8_t *weight,
        const uint8_t *xe, const __half *xsum, const float *xscale, OUT *out, uint32_t rows, uint32_t cols,
        uint32_t tokens) {
    constexpr uint32_t BM = GLMVQ_Q4P_BM, BN = GLMVQ_Q4P_BN, STAGES = GLMVQ_Q4F8_STAGES, WIN = GLMVQ_Q4F8_WINDOW;
    constexpr uint32_t NT = GLMVQ_Q4P_NT, CONSUMERS = GLMVQ_Q4P_CONSUMERS, PRODUCERS = GLMVQ_Q4P_PRODUCERS;
    // Nothing to wait for: only a product of the same input launches early.
    glmvq_pdl_open();
    extern __shared__ __align__(16) uint8_t q4f8_shared[];
    uint8_t *ring = q4f8_shared, *mwin = ring + STAGES * GLMVQ_Q4F8_STAGE, *ewin = mwin + 2 * GLMVQ_Q4F8_M;
    uint64_t *full = (uint64_t *)(ewin + 2 * GLMVQ_Q4F8_E), *empty = full + STAGES;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    const uint32_t m_tiles = rows / BM, n_tiles = (tokens + BN - 1) / BN, tiles = m_tiles * n_tiles;
    const uint32_t steps = cols / GLMVQ_Q4P_BK, windows = (steps + WIN - 1) / WIN;
    const uint64_t row_bytes = (uint64_t)cols / GLMVQ_Q4_BLOCK * GLMVQ_Q4_BYTES;
    auto origin = [&](uint32_t t, uint32_t &m0, uint32_t &n0) {
        const uint32_t per = GLMVQ_Q4P_GROUP * m_tiles, group = t / per, local = t % per;
        const uint32_t first = group * GLMVQ_Q4P_GROUP, width = min((uint32_t)GLMVQ_Q4P_GROUP, n_tiles - first);
        m0 = local / width * BM;
        n0 = (first + local % width) * BN;
    };

    if (!tid) {
        for (uint32_t s = 0; s < STAGES; s++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(glmvq_q4p_smem(full + s)), "r"(2u * PRODUCERS) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(glmvq_q4p_smem(empty + s)), "r"(CONSUMERS / 32) : "memory");
        }
    }
    __syncthreads();

    if (tid >= CONSUMERS) {
#ifdef DS4_CUDA_HAVE_MXF4
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"((int)GLMVQ_Q4F8_LOAD_REGS));
#endif
        // Copy lane pl moves qs halves pl, pl + 128 (row pl / 2 + 64j, half pl & 1),
        // token chunks pl + 128i, E of token pl. It scales items pl, pl + 128:
        // item = (m tile, g, c), row 16mt + g + 8hr (hr = c >> 1), sub-block 2p + (c & 1).
        const uint32_t pl = tid - CONSUMERS, c = pl & 3, hr = c >> 1, nib = c & 1, g = (pl >> 2) & 7;
        const uint32_t chunk = pl & 3, t0 = pl >> 2;
        uint32_t ring_i = 0, win = 0;
        for (uint32_t tile = blockIdx.x; tile < tiles; tile += gridDim.x, win += windows) {
            uint32_t m0, n0;
            origin(tile, m0, n0);
            const uint8_t *qrow[2], *hrow[2];
            #pragma unroll
            for (uint32_t i = 0; i < 2; i++) {
                qrow[i] = weight + (uint64_t)(m0 + (pl >> 1) + 64 * i) * row_bytes + 16 * (pl & 1);
                hrow[i] = weight + (uint64_t)(m0 + 16 * ((pl + PRODUCERS * i) >> 5) + g + 8 * hr) * row_bytes;
            }
            // Headers one block ahead.
            uint4 h[2], hn[2];
            #pragma unroll
            for (uint32_t i = 0; i < 2; i++) { h[i] = __ldg((const uint4 *)hrow[i]); }
            for (uint32_t kt = 0; kt < steps; kt++, ring_i++) {
                const uint32_t s = ring_i % STAGES, use = ring_i / STAGES, p = kt & 3, wp = kt % WIN;
                const uint32_t buf = (win + kt / WIN) & 1, block = kt >> 2;
                if (p == 0 && kt + 4 < steps) {
                    #pragma unroll
                    for (uint32_t i = 0; i < 2; i++) { hn[i] = __ldg((const uint4 *)(hrow[i] + (block + 1) * GLMVQ_Q4_BYTES)); }
                }
                if (use) { glmvq_q4p_wait(empty + s, (use - 1) & 1); }
                uint8_t *stage = ring + s * GLMVQ_Q4F8_STAGE;
                #pragma unroll
                for (uint32_t i = 0; i < 2; i++) {
                    const uint32_t dst = glmvq_q4p_smem(stage + ((pl >> 1) + 64 * i) * GLMVQ_Q4F8_QS + 16 * (pl & 1));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                        "r"(dst), "l"(qrow[i] + block * GLMVQ_Q4_BYTES + 16 + GLMVQ_Q4F8_QS * p) : "memory");
                }
                #pragma unroll
                for (uint32_t i = 0; i < BN * 4 / PRODUCERS; i++) {
                    const uint32_t t = t0 + 32 * i;
                    const bool live = !TAIL || n0 + t < tokens;
                    const uint32_t dst = glmvq_q4p_smem(stage + GLMVQ_Q4F8_A + t * 64 + chunk * 16);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                        "r"(dst), "l"(live ? xe + ((uint64_t)kt * tokens + n0 + t) * GLMVQ_Q4P_BK + chunk * 16 : xe),
                        "r"(live ? 16 : 0) : "memory");
                }
                {
                    // E of sub-blocks 2kt, 2kt + 1 for token pl.
                    const bool live = !TAIL || n0 + pl < tokens;
                    const uint32_t dst = glmvq_q4p_smem(ewin + buf * GLMVQ_Q4F8_E + (wp * GLMVQ_Q4F8_EROW + pl) * 4);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
                        "r"(dst), "l"(live ? xsum + ((uint64_t)kt * tokens + n0 + pl) * 2 : xsum),
                        "r"(live ? 4 : 0) : "memory");
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(glmvq_q4p_smem(full + s)) : "memory");
                #pragma unroll
                for (uint32_t i = 0; i < 2; i++) {
                    const uint32_t mt = (pl + PRODUCERS * i) >> 5;
                    float sc, mn;
                    glmvq_q4_scales(h[i], 2 * p + nib, &sc, &mn);
                    const float d = __half2float(__ushort_as_half(h[i].x & 65535u));
                    const float dmin = __half2float(__ushort_as_half(h[i].x >> 16));
                    float *srow = (float *)(stage + GLMVQ_Q4F8_A + GLMVQ_Q4F8_B);
                    srow[((nib * 8 + mt) * 8 + g) * 2 + hr] = d * sc * ((1u << GLMVQ_Q4P_SHIFT) * GLMVQ_Q4F8_Q);
                    __half *mrow = (__half *)(mwin + buf * GLMVQ_Q4F8_M + ((mt * WIN + wp) * 8 + g) * sizeof(uint2));
                    mrow[hr * 2 + nib] = __float2half_rn(-dmin * mn * (1u << GLMVQ_Q4P_SHIFT));
                }
                glmvq_q4p_arrive(full + s);
                if (p == 3) {
                    #pragma unroll
                    for (uint32_t i = 0; i < 2; i++) { h[i] = hn[i]; }
                }
            }
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        return;
    }

#ifdef DS4_CUDA_HAVE_MXF4
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"((int)GLMVQ_Q4F8_MMA_REGS));
#endif
    const uint32_t g = lane >> 2, c = lane & 3, wm = warp & 3, wn = warp >> 2;
    uint32_t ring_i = 0, win = 0;
    for (uint32_t tile = blockIdx.x; tile < tiles; tile += gridDim.x, win += windows) {
        uint32_t m0, n0;
        origin(tile, m0, n0);
        float acc[2][NT][4] = {};
        for (uint32_t kt = 0; kt < steps; kt++, ring_i++) {
            const uint32_t stage_i = ring_i % STAGES;
            glmvq_q4p_wait(full + stage_i, (ring_i / STAGES) & 1);
            const uint8_t *stage = ring + stage_i * GLMVQ_Q4F8_STAGE;
            // qs bytes 8c..8c+7 of rows g, g + 8: low nibbles sub-block 0, high 1.
            uint4 a[2][2];
            #pragma unroll
            for (uint32_t mt = 0; mt < 2; mt++) {
                const uint32_t row = wm * 32 + mt * 16 + g;
                const uint2 lo = *(const uint2 *)(stage + row * GLMVQ_Q4F8_QS + 8 * c);
                const uint2 hi = *(const uint2 *)(stage + (row + 8) * GLMVQ_Q4F8_QS + 8 * c);
                a[mt][0] = make_uint4(lo.x & GLMVQ_Q4F8_NIBBLES, hi.x & GLMVQ_Q4F8_NIBBLES,
                    lo.y & GLMVQ_Q4F8_NIBBLES, hi.y & GLMVQ_Q4F8_NIBBLES);
                a[mt][1] = make_uint4((lo.x >> 4) & GLMVQ_Q4F8_NIBBLES, (hi.x >> 4) & GLMVQ_Q4F8_NIBBLES,
                    (lo.y >> 4) & GLMVQ_Q4F8_NIBBLES, (hi.y >> 4) & GLMVQ_Q4F8_NIBBLES);
            }
            #pragma unroll
            for (uint32_t j = 0; j < NT; j++) {
                const uint32_t t = wn * NT * 8 + 8 * j + g;
                const uint4 b = *(const uint4 *)(stage + GLMVQ_Q4F8_A + t * 64 + c * 16);
                #pragma unroll
                for (uint32_t n = 0; n < 2; n++) {
                    #pragma unroll
                    for (uint32_t mt = 0; mt < 2; mt++) {
                        const uint32_t m = wm * 2 + mt;
                        const float2 sc = *(const float2 *)(stage + GLMVQ_Q4F8_A + GLMVQ_Q4F8_B + ((n * 8 + m) * 8 + g) * 8);
                        float part[4];
                        glmvq_q4f8_mma(part, a[mt][n], n ? make_uint2(b.z, b.w) : make_uint2(b.x, b.y));
                        acc[mt][j][0] = fmaf(sc.x, part[0], acc[mt][j][0]);
                        acc[mt][j][1] = fmaf(sc.x, part[1], acc[mt][j][1]);
                        acc[mt][j][2] = fmaf(sc.y, part[2], acc[mt][j][2]);
                        acc[mt][j][3] = fmaf(sc.y, part[3], acc[mt][j][3]);
                    }
                }
            }
            // A window's last stage: -64 M x E over its 16 (or 8) sub-blocks.
            const uint32_t wp = kt % WIN;
            if (wp == WIN - 1 || kt + 1 == steps) {
                const uint32_t buf = (win + kt / WIN) & 1;
                const bool part = wp < WIN / 2;
                const uint8_t *mw = mwin + buf * GLMVQ_Q4F8_M;
                const uint32_t *ew = (const uint32_t *)(ewin + buf * GLMVQ_Q4F8_E);
                uint4 am[2];
                #pragma unroll
                for (uint32_t mt = 0; mt < 2; mt++) {
                    const uint32_t m = wm * 2 + mt;
                    const uint2 lo = *(const uint2 *)(mw + ((m * WIN + c) * 8 + g) * sizeof(uint2));
                    const uint2 hi = part ? make_uint2(0u, 0u) : *(const uint2 *)(mw + ((m * WIN + c + 4) * 8 + g) * sizeof(uint2));
                    am[mt] = make_uint4(lo.x, lo.y, hi.x, hi.y);
                }
                #pragma unroll
                for (uint32_t j = 0; j < NT; j++) {
                    const uint32_t t = wn * NT * 8 + 8 * j + g;
                    const uint32_t b0 = ew[c * GLMVQ_Q4F8_EROW + t], b1 = part ? 0u : ew[(c + 4) * GLMVQ_Q4F8_EROW + t];
                    #pragma unroll
                    for (uint32_t mt = 0; mt < 2; mt++) { glmvq_q4p_mma(acc[mt][j], am[mt], b0, b1); }
                }
            }
            __syncwarp();
            if (!lane) { glmvq_q4p_arrive(empty + stage_i); }
        }

        #pragma unroll
        for (uint32_t j = 0; j < NT; j++) {
            #pragma unroll
            for (uint32_t e = 0; e < 2; e++) {
                const uint32_t token = n0 + wn * NT * 8 + 8 * j + 2 * c + e;
                if (TAIL && token >= tokens) { continue; }
                const float s = xscale[token];
                #pragma unroll
                for (uint32_t mt = 0; mt < 2; mt++) {
                    const unsigned row = m0 + wm * 32 + 16 * mt + g;
                    OUT *dst = out + (size_t)token * rows + row;
                    dst[0] = glmvq_cast<OUT>(acc[mt][j][e] * s);
                    dst[8] = glmvq_cast<OUT>(acc[mt][j][e + 2] * s);
                }
            }
        }
    }
}

// Prepared-input bytes for `tokens` rows of `cols`: E4M3 values, sums, scales.
static uint64_t glmvq_q4f8_bytes(uint32_t tokens, uint32_t cols) {
    return ((uint64_t)tokens * cols + 255) / 256 * 256 +
        ((uint64_t)tokens * (cols / 32) * sizeof(__half) + 255) / 256 * 256 + (uint64_t)tokens * sizeof(float);
}

template <typename T>
static cudaError_t glmvq_q4f8_prepare(const glmvq_q4f8_input &in, const T *input,
        uint32_t tokens, uint32_t cols, cudaStream_t stream) {
    glmvq_q4f8_prep<<<tokens, GLMVQ_Q4P_PREP, 0, stream>>>(input, in.xe, in.xsum, in.xscale, cols);
    return cudaGetLastError();
}

/* GLMVQ_LAUNCH_PDL: the launch before this one is another matrix's product of
 * the same input, so this one's blocks start on the SMs that the other's last
 * round leaves idle. The chain ends at a plain launch. */
template <typename OUT>
static cudaError_t glmvq_q4f8_gemm(const uint8_t *weight, const glmvq_q4f8_input &in, OUT *out,
        uint32_t rows, uint32_t cols, uint32_t tokens, cudaStream_t stream, glmvq_launch mode = GLMVQ_LAUNCH_PLAIN) {
    int device = 0, sms = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) { return cudaErrorUnknown; }
    const uint32_t tiles = rows / GLMVQ_Q4P_BM * ((tokens + GLMVQ_Q4P_BN - 1) / GLMVQ_Q4P_BN);
    const uint32_t ctas = min(tiles, (uint32_t)sms);
    auto *kernel = tokens % GLMVQ_Q4P_BN ? glmvq_q4f8<true, OUT> : glmvq_q4f8<false, OUT>;
    return glmvq_launch_kernel(mode, kernel, dim3(ctas), dim3(GLMVQ_Q4P_THREADS), GLMVQ_Q4F8_SMEM, stream,
        weight, in.xe, in.xsum, in.xscale, out, rows, cols, tokens);
}

static cudaError_t glmvq_q4f8_init(void) {
    const void *kernels[] = {(const void *)glmvq_q4f8<true, float>, (const void *)glmvq_q4f8<false, float>,
        (const void *)glmvq_q4f8<true, __nv_bfloat16>, (const void *)glmvq_q4f8<false, __nv_bfloat16>};
    for (const void *kernel : kernels) {
        const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GLMVQ_Q4F8_SMEM);
        if (e != cudaSuccess) { return e; }
    }
    return cudaSuccess;
}

#endif
