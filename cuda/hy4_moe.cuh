#ifndef DS4_HY4_MOE_CUH
#define DS4_HY4_MOE_CUH

#include "glm_vq_q4p.cuh"

/* Hy4 routed Q4_K / Q5_K experts on FP16 tensor cores (prefill and verify).
 *
 * The compact MMQ worklist scales every k32 partial by its weight and
 * activation scales; at Hy4's ~64 routed rows per expert in a 2,048-row
 * chunk it streamed the expert weights at under half the DRAM rate. As in
 * glmvq_q4p, producer warps dequantize each weight once into FP16 A
 * fragments and consumers run a plain FP16 GEMM, here over the gathered
 * rows routed to one expert:
 *
 *   y[r] = 2^(e-6) * sum_k fp16(fp16(q_k S_s) - M_s) x'_k
 *
 * q has 4 bits (Q4_K) or 5 (Q5_K: the qh bit ORed into the 1024+q magic).
 * Tile: 128 weight rows x 64 routed rows of one expert; the work list keeps
 * an expert's column tiles adjacent so concurrent CTAs share its weight
 * tiles in L2. Each routed row's dot product is independent of the tile it
 * lands in, so the (atomic) routing order does not change any value. */
enum { HY4M_BM = 128, HY4M_BN = 64, HY4M_BK = 64, HY4M_STAGES = 4, HY4M_NT = 4,
       HY4M_CONSUMERS = 256, HY4M_PRODUCERS = 256, HY4M_THREADS = HY4M_CONSUMERS + HY4M_PRODUCERS,
       HY4M_Q4 = 144, HY4M_Q5 = 176 };
/* F32: out[r][M] F32. BF16: the same values rounded to BF16, the moe_sum's
 * read boundary. GLU: a tile's 128 weight rows alternate 16-row blocks of
 * gate and up over the same 64 outputs, and the epilogue writes the clamped
 * SwiGLU as the down's FP16 operand, so neither F32 result reaches DRAM. */
enum hy4m_out { HY4M_F32, HY4M_BF16, HY4M_GLU };
static constexpr uint32_t HY4M_A = HY4M_BM * HY4M_BK * sizeof(__half);
static constexpr uint32_t HY4M_B = HY4M_BN * HY4M_BK * sizeof(__half);

// Routed rows grouped by expert: bounds[e]..bounds[e + 1] index `rows`.
__global__ void hy4m_count(uint32_t *count, const int32_t *ids, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { atomicAdd(count + ids[i], 1u); }
}
__global__ void hy4m_scan(uint32_t *bounds, uint32_t *cursor, const uint32_t *count, uint32_t experts) {
    __shared__ uint32_t part[1024];
    const uint32_t t = threadIdx.x;
    uint32_t v = t < experts ? count[t] : 0;
    part[t] = v;
    __syncthreads();
    for (uint32_t d = 1; d < blockDim.x; d <<= 1) {
        const uint32_t add = t >= d ? part[t - d] : 0;
        __syncthreads();
        part[t] += add;
        __syncthreads();
    }
    if (t < experts) {
        bounds[t + 1] = part[t];
        cursor[t] = part[t] - v;
    }
    if (!t) { bounds[0] = 0; }
}
__global__ void hy4m_scatter(uint32_t *rows, uint32_t *cursor, const int32_t *ids, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { rows[atomicAdd(cursor + ids[i], 1u)] = i; }
}
// One item per (expert, 128-row weight tile, 64-row routed tile):
// {expert, weight tile, first sorted row, routed rows in the tile}.
__global__ void hy4m_items(uint4 *items, uint32_t *count, const uint32_t *bounds, uint32_t m_tiles) {
    const uint32_t e = blockIdx.x, first = bounds[e], rows = bounds[e + 1] - first;
    const uint32_t cols = (rows + HY4M_BN - 1) / HY4M_BN, n = cols * m_tiles;
    if (!n) { return; }
    __shared__ uint32_t base;
    if (!threadIdx.x) { base = atomicAdd(count, n); }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t j0 = i % cols * HY4M_BN;
        items[base + i] = make_uint4(e, i / cols, first + j0, min((uint32_t)HY4M_BN, rows - j0));
    }
}
// Per sorted row: its prepped source row and output scale, so no tile
// boundary waits on a routing -> scale chain.
// No xscale: the SwiGLU rows' fixed 2^-6.
__global__ void hy4m_rows(uint32_t *src, float *scale, const uint32_t *sorted, const float *xscale,
        uint32_t n, uint32_t shift) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t r = sorted[i] / shift;
        src[i] = r;
        scale[i] = xscale ? xscale[r] : ldexpf(1.0f, -GLMVQ_Q4P_SHIFT);
    }
}

// Agnes's experts weigh their output here: a mid row's scale is its route weight.
__global__ void hy4m_weighted_rows(uint32_t *src, float *scale, const uint32_t *sorted, const float *weights,
        uint32_t n, float fold) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t r = sorted[i];
        src[i] = r;
        scale[i] = weights[r] * fold;
    }
}

/* Hy4's SwiGLU of one output (hy4::swiglu: limit 10, BF16 boundaries).
 * |SwiGLU| < 2^7, so every row keeps the 2^-6 output scale. */
__device__ __forceinline__ __half hy4m_glu(float gate, float up) {
    constexpr float limit = 10.0f;
    const float g = fminf(__bfloat162float(__float2bfloat16(gate)), limit);
    const float u = fmaxf(-limit, fminf(__bfloat162float(__float2bfloat16(up)), limit));
    const float silu = __bfloat162float(__float2bfloat16(g * (1.f / (1.f + expf(-g)))));
    return __float2half_rn(__bfloat162float(__float2bfloat16(silu * u)));
}

// Q5_K's fifth bit for the nibbles at bits 0-3 and 16-19, as the 16s of 1024+q.
__device__ __forceinline__ uint32_t hy4m_weight(uint32_t v, uint32_t high, const glmvq_q4p_scale &k) {
    uint32_t magic;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(magic) : "r"(v), "r"(0x000F000Fu), "r"(0x64006400u));
    magic |= (high & 0x00010001u) << 4;
    const __half2 w = __hsub2(__hfma2(*(const __half2 *)&magic, k.s, k.bias), k.m);
    return *(const uint32_t *)&w;
}

/* Hy4.1 HSS4 experts (hVQ): every four weights of a row share one magnitude
 * codeword, their four signs and one residual codeword, scaled by a gain per
 * 128 columns:
 *
 *   W[r][4j + d] = gain[r][j / 32] * ((s_d ? -C[i][d] : C[i][d]) + R[k][d])
 *
 *   payload: 128-byte header | F16 gain[M][K / 128]
 *            | u16 word[M][K / 4] = i | s << 12 | u8 nibble[M][K / 8] = k_even | k_odd << 4
 *
 * A layer stores its matrices as [512 experts][gate, up, down], each padded
 * to 4 KiB. `tables` holds a projection's books in the MMA element order
 * (ds4_gpu_hy4_books): C as E4M3 bytes (c0, c2, c1, c3), so one XOR flips
 * the four signs and each 16-bit half converts to an FP16 register pair, then
 * R as FP16 pairs {(r0, r2), (r1, r3)}. The fragment is
 * fp16(fp16(+-C + R) * fp16(64 gain)); a gain past the FP16 range saturates
 * to an infinity the logits check reports.
 *
 * GB10 gives a block 99 KiB of shared memory: the tables take the place of
 * tile stages (HSS4 GLU: 2 stages and two tables, otherwise 3 and one). */
enum { HY4M_HSS = 0, HY4M_HSS_BOOK = 4096, HY4M_HSS_RES = 16,
       HY4M_HSS_TABLE = HY4M_HSS_BOOK * sizeof(uint32_t) + HY4M_HSS_RES * sizeof(uint2),
       HY4M_HSS_HEAD = 128, HY4M_HSS_GROUP = 128, HY4M_HSS_ALIGN = 4096 };
/* HSS6 is HSS4 version 3 (Agnes-3.1-Pro): a residual book of 64 words whose
 * 6-bit indices pack four to three bytes, K * 3 / 16 bytes a row. Its
 * experts are 640 x 2560 (gate, up) and 2560 x 640 (down), its SwiGLU is
 * unclamped and the FP16 operand between them holds it times 2^-4. */
enum { HY4M_HSS6 = 1, HY4M_HSS6_RES = 64, HY4M_HSS6_HIDDEN = 2560, HY4M_HSS6_FF = 640, HY4M_HSS6_SHIFT = 4,
       HY4M_HSS6_TABLE = HY4M_HSS_BOOK * sizeof(uint32_t) + HY4M_HSS6_RES * sizeof(uint2) };
// Shared bytes of one projection's books; 0 for the K-quants.
__host__ __device__ constexpr uint32_t hy4m_table(uint32_t bytes) {
    return bytes == HY4M_HSS ? HY4M_HSS_TABLE : bytes == HY4M_HSS6 ? HY4M_HSS6_TABLE : 0;
}
// Tile stages and shared memory of hy4m_gemm<BYTES, OUT>.
__host__ __device__ constexpr uint32_t hy4m_stages(uint32_t bytes, hy4m_out out) {
    return !hy4m_table(bytes) ? HY4M_STAGES : out == HY4M_GLU ? 2 : 3;
}
__host__ __device__ constexpr uint32_t hy4m_smem(uint32_t bytes, hy4m_out out) {
    return hy4m_stages(bytes, out) * (HY4M_A + HY4M_B + 2 * (uint32_t)sizeof(uint64_t)) +
           (out == HY4M_GLU ? 2 : 1) * hy4m_table(bytes);
}
// Offsets of one HSS4 matrix's planes and the stride to the next matrix.
struct hy4m_hss_layout { uint64_t gains, words, nibbles, matrix; };
__host__ __device__ __forceinline__ hy4m_hss_layout hy4m_hss(uint32_t M, uint32_t K) {
    hy4m_hss_layout l;
    l.gains = HY4M_HSS_HEAD;
    l.words = l.gains + (uint64_t)M * (K / HY4M_HSS_GROUP) * sizeof(uint16_t);
    l.nibbles = l.words + (uint64_t)M * (K / 4) * sizeof(uint16_t);
    l.matrix = (l.nibbles + (uint64_t)M * (K / 8) + HY4M_HSS_ALIGN - 1) / HY4M_HSS_ALIGN * HY4M_HSS_ALIGN;
    return l;
}
__host__ __device__ __forceinline__ hy4m_hss_layout hy4m_hss6(uint32_t M, uint32_t K) {
    hy4m_hss_layout l = hy4m_hss(M, K);
    l.matrix = (l.nibbles + (uint64_t)M * (K / 16 * 3) + HY4M_HSS_ALIGN - 1) / HY4M_HSS_ALIGN * HY4M_HSS_ALIGN;
    return l;
}
// Qwen's SwiGLU as the down's folded FP16 operand, saturating past 2^19.
__device__ __forceinline__ __half hy4m_silu(float gate, float up) {
    const float v = gate / (1.f + expf(-gate)) * up * (1.0f / (1u << HY4M_HSS6_SHIFT));
    return __float2half_rn(fmaxf(-65504.0f, fminf(v, 65504.0f)));
}
// The block's weights 0, 2 (x) and 1, 3 (y) as FP16 pairs times `gain`; `word` is 16 bits.
__device__ __forceinline__ uint2 hy4m_hss_block(const uint32_t *table, uint32_t word, uint32_t k, __half2 gain) {
    const uint2 r = ((const uint2 *)(table + HY4M_HSS_BOOK))[k];
    // Sign bit 12 + d of the word onto the E4M3 sign of weight d: bytes 0, 2, 1, 3.
    const uint32_t c = table[word & (HY4M_HSS_BOOK - 1)] ^ ((word >> 12) * 0x10402080u & 0x80808080u);
    const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)c, __NV_E4M3);
    const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(c >> 16), __NV_E4M3);
    const __half2 x = __hmul2(__hadd2(*(const __half2 *)&lo, *(const __half2 *)&r.x), gain);
    const __half2 y = __hmul2(__hadd2(*(const __half2 *)&hi, *(const __half2 *)&r.y), gain);
    return make_uint2(*(const uint32_t *)&x, *(const uint32_t *)&y);
}

// try_wait with CUTLASS's suspend hint parks the warp instead of spinning;
// the four-operand form is sm_90+. Below that the loop tests the barrier each
// iteration (test_wait, sm_80), the same protocol without the park hint, as
// glmvq_q4p_wait does (cuda/glm_vq_q4p.cuh:120).
__device__ __forceinline__ void hy4m_wait(const uint64_t *bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("{\n .reg .pred done;\n HY4M_WAIT%=:\n"
        " mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
        " @!done bra HY4M_WAIT%=;\n}" :: "r"(glmvq_q4p_smem(bar)), "r"(parity), "r"(0x989680u) : "memory");
#else
    asm volatile("{\n .reg .pred done;\n HY4M_WAIT%=:\n"
        " mbarrier.test_wait.parity.shared.b64 done, [%0], %1;\n"
        " @!done bra HY4M_WAIT%=;\n}" :: "r"(glmvq_q4p_smem(bar)), "r"(parity) : "memory");
#endif
}

/* out[r][M] for every routed row r: weights [experts][M][K] in `BYTES`-byte
 * super-blocks (GLU: gate in weight, up in weight2), xh the prepped source
 * rows (src[s] for sorted row s) and scale[s] its 2^(e-6). The stage loop is
 * unrolled per super-block so every sub-block index is a constant. */
/* The HSS4 producer of hy4m_gemm: lane (mt, g, c) decodes rows 16 mt + g and
 * + 8 of the tile, blocks 16 kt + 8 n + 2 c + kh of stage kt. A GLU tile
 * takes its odd 16-row blocks from the up matrix and its table. */
template <hy4m_out OUT, uint32_t AHEAD>
__device__ __forceinline__ void hy4m_hss_produce(const uint8_t *weight, const __half *xh, const uint32_t *src,
        const uint4 *items, uint32_t n_items, uint32_t M, uint32_t K, uint8_t *sa, uint8_t *sb, uint64_t *full,
        uint64_t *empty, const uint32_t *tables) {
    constexpr uint32_t STAGES = hy4m_stages(HY4M_HSS, OUT), PRODUCERS = HY4M_PRODUCERS, ROWS = HY4M_BN * 8 / PRODUCERS;
    constexpr uint32_t REGIONS = OUT == HY4M_GLU ? 2 : 1, TILE_ROWS = HY4M_BM / REGIONS;
    const uint32_t pl = threadIdx.x - HY4M_CONSUMERS, c = pl & 3, mt = pl >> 5, g = (pl >> 2) & 7;
    const uint32_t steps = K / HY4M_BK, groups = K / HY4M_HSS_GROUP, word_row = K / 2, nibble_row = K / 8;
    const hy4m_hss_layout l = hy4m_hss(M, K);
    const uint32_t slot = pl / 32 * 4 * 512 + (pl & 31) * 16;
    const uint32_t chunk = pl & 7, t0 = pl >> 3;
    const uint32_t b_dst = glmvq_q4p_smem(sb + t0 * 128 + ((chunk ^ glmvq_q4p_swz(t0)) << 4));
    const uint32_t region = REGIONS == 2 ? mt & 1 : 0;
    const uint32_t *table = tables + region * (HY4M_HSS_TABLE / sizeof(uint32_t));
    // Matrix `r` (GLU: gate, up) of an item's expert, three matrices per record.
    auto matrix = [&](const uint4 &item, uint32_t r) { return weight + ((uint64_t)item.x * 3 + r) * l.matrix; };
    auto rows_of = [&](const uint4 &item, uint32_t r[ROWS]) {
        #pragma unroll
        for (uint32_t i = 0; i < ROWS; i++) {
            const uint32_t t = t0 + PRODUCERS / 8 * i;
            r[i] = t < item.w ? __ldg(src + item.z + t) : UINT32_MAX;
        }
    };
    /* A tile's rows are contiguous in each plane: the next item's words
     * (lanes 0-1), nibbles (2-3) and gains (4) stream into L2 one piece per
     * stage, as the Q4_K producer's tile does. */
    auto prefetch = [&](const uint4 &item, uint32_t kt) {
        if (pl > 4 || !item.w) { return; }
        const uint32_t per = steps / REGIONS, r = kt / per, i = kt % per;
        const uint8_t *base = matrix(item, r);
        const uint64_t row = (uint64_t)item.y * TILE_ROWS;
        uint32_t piece = TILE_ROWS * groups * (uint32_t)sizeof(uint16_t);
        if (pl < 2) {
            piece = TILE_ROWS * word_row / per / 2;
            base += l.words + row * word_row + ((uint64_t)i * 2 + pl) * piece;
        } else if (pl < 4) {
            piece = TILE_ROWS * nibble_row / per / 2;
            base += l.nibbles + row * nibble_row + ((uint64_t)i * 2 + pl - 2) * piece;
        } else if (!i) {
            base += l.gains + row * groups * sizeof(uint16_t);
        } else {
            return;
        }
        // A hint with no architectural effect; the instruction is sm_90+.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base), "r"(piece) : "memory");
#else
        (void)base;
        (void)piece;
#endif
    };
    uint4 cur = blockIdx.x < n_items ? items[blockIdx.x] : make_uint4(0, 0, 0, 0);
    uint32_t rows_cur[ROWS];
    rows_of(cur, rows_cur);
    uint32_t ring = 0;
    for (uint32_t it = blockIdx.x; it < n_items; it += gridDim.x) {
        const uint32_t next = it + gridDim.x;
        const uint4 nxt = next < n_items ? items[next] : make_uint4(0, 0, 0, 0);
        const uint8_t *base = matrix(cur, region);
        const uint64_t row = REGIONS == 2 ? (uint64_t)cur.y * TILE_ROWS + 16 * (mt >> 1) + g
                                          : (uint64_t)cur.y * TILE_ROWS + 16 * mt + g;
        // Per row (and + 8): gains of two groups, this lane's words, a stage's nibbles.
        const uint32_t *gp[2], *wp[2];
        const uint2 *np[2];
        #pragma unroll
        for (uint32_t r = 0; r < 2; r++) {
            const uint64_t at = row + 8 * r;
            gp[r] = (const uint32_t *)(base + l.gains + at * groups * sizeof(uint16_t));
            wp[r] = (const uint32_t *)(base + l.words + at * word_row) + c;
            np[r] = (const uint2 *)(base + l.nibbles + at * nibble_row);
        }
        const __half *b_src[ROWS];
        #pragma unroll
        for (uint32_t i = 0; i < ROWS; i++) {
            b_src[i] = rows_cur[i] != UINT32_MAX ? xh + (uint64_t)rows_cur[i] * K + chunk * 8 : nullptr;
        }
        // Stage kt: words 16 kt + 8 n + 2 c + {0, 1} as one u32 per n, nibble bytes 8 kt..+7.
        auto raw = [&](uint32_t kt, uint32_t w[2][2], uint2 nb[2]) {
            #pragma unroll
            for (uint32_t r = 0; r < 2; r++) {
                w[r][0] = __ldg(wp[r] + 8 * kt);
                w[r][1] = __ldg(wp[r] + 8 * kt + 4);
                nb[r] = __ldg(np[r] + kt);
            }
        };
        if (it == blockIdx.x) {
            for (uint32_t kt = 0; kt < steps; kt++) { prefetch(cur, kt); }
        }
        // Raw bytes two stages ahead, gains one pair of groups ahead.
        uint32_t w[4][2][2], gq[2], gqn[2] = {};
        uint2 nb[4][2];
        __half2 gain[2];
        raw(0, w[0], nb[0]);
        raw(1, w[1], nb[1]);
        gq[0] = __ldg(gp[0]);
        gq[1] = __ldg(gp[1]);
        for (uint32_t kq = 0; kq < steps / 4; kq++) {
            if (4 * kq + 4 < steps) {
                gqn[0] = __ldg(gp[0] + kq + 1);
                gqn[1] = __ldg(gp[1] + kq + 1);
            }
            #pragma unroll
            for (uint32_t p = 0; p < 4; p++, ring++) {
                const uint32_t kt = 4 * kq + p, s = ring % STAGES, use = ring / STAGES;
                if (kt + 2 < steps) { raw(kt + 2, w[(p + 2) & 3], nb[(p + 2) & 3]); }
                // One lane per source row brings its next 128-byte stage into L2.
                if (AHEAD && !chunk && kt + AHEAD < steps) {
                    #pragma unroll
                    for (uint32_t i = 0; i < ROWS; i++) {
                        if (b_src[i]) {
                            asm volatile("prefetch.global.L2 [%0];" :: "l"(b_src[i] + (kt + AHEAD) * HY4M_BK));
                        }
                    }
                }
                prefetch(nxt, kt);
                if (kt == 3) { rows_of(nxt, rows_cur); }
                if (use) { hy4m_wait(empty + s, (use - 1) & 1); }
                #pragma unroll
                for (uint32_t i = 0; i < ROWS; i++) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                        "r"(b_dst + s * HY4M_B + i * PRODUCERS / 8 * 128),
                        "l"(b_src[i] ? b_src[i] + kt * HY4M_BK : xh), "r"(b_src[i] ? 16 : 0) : "memory");
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(glmvq_q4p_smem(full + s)) : "memory");
                if (!(p & 1)) {
                    #pragma unroll
                    for (uint32_t r = 0; r < 2; r++) {
                        const __half raw_gain = __ushort_as_half((unsigned short)(gq[r] >> (8 * p)));
                        gain[r] = __float2half2_rn(__half2float(raw_gain) * (1u << GLMVQ_Q4P_SHIFT));
                    }
                }
                #pragma unroll
                for (uint32_t n = 0; n < 2; n++) {
                    #pragma unroll
                    for (uint32_t kh = 0; kh < 2; kh++) {
                        uint2 v[2];
                        #pragma unroll
                        for (uint32_t r = 0; r < 2; r++) {
                            const uint32_t pair = n ? nb[p][r].y : nb[p][r].x;
                            v[r] = hy4m_hss_block(table, (w[p][r][n] >> (16 * kh)) & 0xffffu,
                                                  (pair >> (8 * c + 4 * kh)) & 15u, gain[r]);
                        }
                        *(uint4 *)(sa + s * HY4M_A + slot + (n * 2 + kh) * 512) = make_uint4(v[0].x, v[1].x, v[0].y, v[1].y);
                    }
                }
                glmvq_q4p_arrive(full + s);
            }
            gq[0] = gqn[0];
            gq[1] = gqn[1];
        }
        cur = nxt;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

/* The HSS6 producer: hy4m_hss_produce's lanes, rows and blocks. A stage's 16
 * residual indices are three aligned u32 of the row; block 8 n + 2 c + kh
 * sits at bit 48 n + 12 c + 6 kh. The down's ten stages end half way through
 * a group of four. */
template <hy4m_out OUT>
__device__ __forceinline__ void hy4m_hss6_produce(const uint8_t *weight, const __half *xh, const uint32_t *src,
        const uint4 *items, uint32_t n_items, uint8_t *sa, uint8_t *sb, uint64_t *full, uint64_t *empty,
        const uint32_t *tables) {
    constexpr uint32_t STAGES = hy4m_stages(HY4M_HSS6, OUT), PRODUCERS = HY4M_PRODUCERS, ROWS = HY4M_BN * 8 / PRODUCERS;
    constexpr uint32_t REGIONS = OUT == HY4M_GLU ? 2 : 1, TILE_ROWS = HY4M_BM / REGIONS;
    constexpr uint32_t K = OUT == HY4M_GLU ? HY4M_HSS6_HIDDEN : HY4M_HSS6_FF, M = HY4M_HSS6_HIDDEN * HY4M_HSS6_FF / K;
    constexpr uint32_t steps = K / HY4M_BK, groups = K / HY4M_HSS_GROUP, word_row = K / 2, res_row = K / 16 * 3;
    const uint32_t pl = threadIdx.x - HY4M_CONSUMERS, c = pl & 3, mt = pl >> 5, g = (pl >> 2) & 7;
    const hy4m_hss_layout l = hy4m_hss6(M, K);
    const uint32_t slot = pl / 32 * 4 * 512 + (pl & 31) * 16;
    const uint32_t chunk = pl & 7, t0 = pl >> 3;
    const uint32_t b_dst = glmvq_q4p_smem(sb + t0 * 128 + ((chunk ^ glmvq_q4p_swz(t0)) << 4));
    const uint32_t region = REGIONS == 2 ? mt & 1 : 0;
    const uint32_t *table = tables + region * (HY4M_HSS6_TABLE / sizeof(uint32_t));
    const bool upper = c >= 2;
    const uint32_t odd = 12 * (c & 1);
    auto matrix = [&](const uint4 &item, uint32_t r) { return weight + ((uint64_t)item.x * 3 + r) * l.matrix; };
    auto rows_of = [&](const uint4 &item, uint32_t r[ROWS]) {
        #pragma unroll
        for (uint32_t i = 0; i < ROWS; i++) {
            const uint32_t t = t0 + PRODUCERS / 8 * i;
            r[i] = t < item.w ? __ldg(src + item.z + t) : UINT32_MAX;
        }
    };
    // The next item's planes stream into L2 one piece per stage.
    auto prefetch = [&](const uint4 &item, uint32_t kt) {
        if (pl > 4 || !item.w) { return; }
        constexpr uint32_t per = steps / REGIONS;
        const uint32_t r = kt / per, i = kt % per;
        const uint8_t *base = matrix(item, r);
        const uint64_t row = (uint64_t)item.y * TILE_ROWS;
        uint32_t piece = TILE_ROWS * groups * (uint32_t)sizeof(uint16_t);
        if (pl < 2) {
            piece = TILE_ROWS * word_row / per / 2;
            base += l.words + row * word_row + ((uint64_t)i * 2 + pl) * piece;
        } else if (pl < 4) {
            piece = TILE_ROWS * res_row / per / 2;
            base += l.nibbles + row * res_row + ((uint64_t)i * 2 + pl - 2) * piece;
        } else if (!i) {
            base += l.gains + row * groups * sizeof(uint16_t);
        } else {
            return;
        }
        // A hint with no architectural effect; the instruction is sm_90+.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base), "r"(piece) : "memory");
#else
        (void)base;
        (void)piece;
#endif
    };

    uint4 cur = blockIdx.x < n_items ? items[blockIdx.x] : make_uint4(0, 0, 0, 0);
    uint32_t rows_cur[ROWS];
    rows_of(cur, rows_cur);
    uint32_t ring = 0;
    for (uint32_t it = blockIdx.x; it < n_items; it += gridDim.x) {
        const uint32_t next = it + gridDim.x;
        const uint4 nxt = next < n_items ? items[next] : make_uint4(0, 0, 0, 0);
        const uint8_t *base = matrix(cur, region);
        const uint64_t row = (uint64_t)cur.y * TILE_ROWS + 16 * (REGIONS == 2 ? mt >> 1 : mt) + g;
        const uint16_t *gp[2];
        const uint32_t *wp[2], *rp[2];
        #pragma unroll
        for (uint32_t r = 0; r < 2; r++) {
            const uint64_t at = row + 8 * r;
            gp[r] = (const uint16_t *)(base + l.gains) + at * groups;
            wp[r] = (const uint32_t *)(base + l.words + at * word_row) + c;
            rp[r] = (const uint32_t *)(base + l.nibbles + at * res_row);
        }
        const __half *b_src[ROWS];
        #pragma unroll
        for (uint32_t i = 0; i < ROWS; i++) {
            b_src[i] = rows_cur[i] != UINT32_MAX ? xh + (uint64_t)rows_cur[i] * K + chunk * 8 : nullptr;
        }
        auto raw = [&](uint32_t kt, uint32_t w[2][2], uint32_t res[2][3]) {
            #pragma unroll
            for (uint32_t r = 0; r < 2; r++) {
                w[r][0] = __ldg(wp[r] + 8 * kt);
                w[r][1] = __ldg(wp[r] + 8 * kt + 4);
                #pragma unroll
                for (uint32_t i = 0; i < 3; i++) { res[r][i] = __ldg(rp[r] + 3 * kt + i); }
            }
        };
        if (it == blockIdx.x) {
            for (uint32_t kt = 0; kt < steps; kt++) { prefetch(cur, kt); }
        }

        // Raw words two stages ahead, a group's gain one group ahead.
        uint32_t w[4][2][2], res[4][2][3];
        uint16_t gq[2], gqn[2] = {};
        __half2 gain[2];
        raw(0, w[0], res[0]);
        raw(1, w[1], res[1]);
        gq[0] = __ldg(gp[0]);
        gq[1] = __ldg(gp[1]);
        for (uint32_t kq = 0; 4 * kq < steps; kq++) {
            #pragma unroll
            for (uint32_t p = 0; p < 4; p++, ring++) {
                const uint32_t kt = 4 * kq + p, s = ring % STAGES, use = ring / STAGES;
                if (steps % 4 && p == 2 && kt == steps) { break; }
                if (kt + 2 < steps) { raw(kt + 2, w[(p + 2) & 3], res[(p + 2) & 3]); }
                if (!(p & 1) && kt + 2 < steps) {
                    gqn[0] = __ldg(gp[0] + kt / 2 + 1);
                    gqn[1] = __ldg(gp[1] + kt / 2 + 1);
                }
                prefetch(nxt, kt);
                if (kt == 3) { rows_of(nxt, rows_cur); }
                if (use) { hy4m_wait(empty + s, (use - 1) & 1); }
                #pragma unroll
                for (uint32_t i = 0; i < ROWS; i++) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                        "r"(b_dst + s * HY4M_B + i * PRODUCERS / 8 * 128),
                        "l"(b_src[i] ? b_src[i] + kt * HY4M_BK : xh), "r"(b_src[i] ? 16 : 0) : "memory");
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(glmvq_q4p_smem(full + s)) : "memory");
                if (!(p & 1)) {
                    #pragma unroll
                    for (uint32_t r = 0; r < 2; r++) {
                        gain[r] = __float2half2_rn(__half2float(__ushort_as_half(gq[r])) * (1u << GLMVQ_Q4P_SHIFT));
                    }
                }
                #pragma unroll
                for (uint32_t n = 0; n < 2; n++) {
                    uint32_t k[2];
                    #pragma unroll
                    for (uint32_t r = 0; r < 2; r++) {
                        const uint32_t *v = res[p][r];
                        k[r] = (n ? __funnelshift_r(upper ? v[2] : v[1], v[2], upper ? 8 : 16)
                                  : __funnelshift_r(v[0], v[1], upper ? 24 : 0)) >> odd;
                    }
                    #pragma unroll
                    for (uint32_t kh = 0; kh < 2; kh++) {
                        uint2 v[2];
                        #pragma unroll
                        for (uint32_t r = 0; r < 2; r++) {
                            v[r] = hy4m_hss_block(table, (w[p][r][n] >> (16 * kh)) & 0xffffu,
                                                  (k[r] >> (6 * kh)) & (HY4M_HSS6_RES - 1), gain[r]);
                        }
                        *(uint4 *)(sa + s * HY4M_A + slot + (n * 2 + kh) * 512) = make_uint4(v[0].x, v[1].x, v[0].y, v[1].y);
                    }
                }
                glmvq_q4p_arrive(full + s);
                if (p & 1) {
                    gq[0] = gqn[0];
                    gq[1] = gqn[1];
                }
            }
        }
        cur = nxt;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

template <uint32_t BYTES, hy4m_out OUT, uint32_t DIM = 0, uint32_t AHEAD = 0>
__global__ void __launch_bounds__(HY4M_THREADS, 1) hy4m_gemm(const uint8_t *weight, const uint8_t *weight2,
        const __half *xh, const uint32_t *src, const float *scale, void *out, const uint32_t *sorted,
        const uint4 *items, const uint32_t *item_count, uint32_t M, uint32_t K, const uint32_t *tables) {
    // Fold the HSS4 plane strides and prefetch divisions for the square expert.
    if constexpr (DIM) { M = K = DIM; }
    if constexpr (BYTES == HY4M_HSS6) {
        K = OUT == HY4M_GLU ? HY4M_HSS6_HIDDEN : HY4M_HSS6_FF;
        M = HY4M_HSS6_HIDDEN * HY4M_HSS6_FF / K;
    }
    constexpr uint32_t STAGES = hy4m_stages(BYTES, OUT), NT = HY4M_NT, CONSUMERS = HY4M_CONSUMERS, PRODUCERS = HY4M_PRODUCERS;
    constexpr bool Q5 = BYTES == HY4M_Q5;
    extern __shared__ __align__(16) uint8_t hy4m_shared[];
    uint8_t *sa = hy4m_shared, *sb = sa + STAGES * HY4M_A;
    uint64_t *full = (uint64_t *)(sb + STAGES * HY4M_B), *empty = full + STAGES;
    const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t n_items = *item_count, blocks = K / 256, steps = K / HY4M_BK;
    const uint64_t row_bytes = (uint64_t)blocks * BYTES, expert_bytes = row_bytes * M;
    // Row 16 mt + g of an item's weight tile.
    auto tile_row = [&](const uint4 &item, uint32_t mt, uint32_t g) {
        const uint8_t *base = OUT == HY4M_GLU && (mt & 1) ? weight2 : weight;
        const uint32_t row = OUT == HY4M_GLU ? item.y * (HY4M_BM / 2) + 16 * (mt >> 1) + g
                                             : item.y * HY4M_BM + 16 * mt + g;
        return base + item.x * expert_bytes + (uint64_t)row * row_bytes;
    };

    if (!tid) {
        for (uint32_t s = 0; s < STAGES; s++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(glmvq_q4p_smem(full + s)), "r"(2u * PRODUCERS) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(glmvq_q4p_smem(empty + s)), "r"(CONSUMERS / 32) : "memory");
        }
    }
    // HSS4: the item's tables (GLU: gate and up) sit after the barriers.
    uint32_t *book = (uint32_t *)(empty + STAGES);
    if constexpr (hy4m_table(BYTES) != 0) {
        constexpr uint32_t WORDS = (OUT == HY4M_GLU ? 2 : 1) * hy4m_table(BYTES) / sizeof(uint32_t);
        for (uint32_t i = tid; i < WORDS; i += HY4M_THREADS) { book[i] = tables[i]; }
    }
    __syncthreads();

    if constexpr (BYTES == HY4M_HSS) {
        if (tid >= CONSUMERS) {
            hy4m_hss_produce<OUT, AHEAD>(weight, xh, src, items, n_items, M, K, sa, sb, full, empty, book);
            return;
        }
    }
    if constexpr (BYTES == HY4M_HSS6) {
        if (tid >= CONSUMERS) {
            hy4m_hss6_produce<OUT>(weight, xh, src, items, n_items, sa, sb, full, empty, book);
            return;
        }
    }
    if (tid >= CONSUMERS) {
        // Producer lane pl: fragment item pl (rows 16mt + g and + 8, qs bytes
        // 8c..8c+7 of each stage) and token chunk pl & 7 of routed rows
        // pl / 8 + 32i. Eight producer warps: a 64-column tile gives one
        // stage too little MMA work to hide four warps' dequantization.
        constexpr uint32_t ITEMS = HY4M_BM * 2 / PRODUCERS, ROWS = HY4M_BN * 8 / PRODUCERS;
        const uint32_t pl = tid - CONSUMERS, c8 = 8 * (pl & 3), qs = (Q5 ? 48 : 16) + c8;
        uint32_t slot[ITEMS];
        #pragma unroll
        for (uint32_t i = 0; i < ITEMS; i++) { slot[i] = (pl + PRODUCERS * i) / 32 * 4 * 512 + (pl & 31) * 16; }
        const uint32_t chunk = pl & 7, t0 = pl >> 3;
        const uint32_t b_dst = glmvq_q4p_smem(sb + t0 * 128 + ((chunk ^ glmvq_q4p_swz(t0)) << 4));
        // The next item's record and source rows load one item ahead.
        auto rows_of = [&](const uint4 &item, uint32_t r[ROWS]) {
            #pragma unroll
            for (uint32_t i = 0; i < ROWS; i++) {
                const uint32_t t = t0 + PRODUCERS / 8 * i;
                r[i] = t < item.w ? __ldg(src + item.z + t) : UINT32_MAX;
            }
        };
        uint4 cur = blockIdx.x < n_items ? items[blockIdx.x] : make_uint4(0, 0, 0, 0);
        uint32_t rows_cur[ROWS];
        rows_of(cur, rows_cur);
        uint32_t ring = 0;
        for (uint32_t it = blockIdx.x; it < n_items; it += gridDim.x) {
            const uint32_t next = it + gridDim.x;
            const uint4 nxt = next < n_items ? items[next] : make_uint4(0, 0, 0, 0);
            const uint8_t *rowp[ITEMS][2];
            #pragma unroll
            for (uint32_t i = 0; i < ITEMS; i++) {
                const uint32_t f = pl + PRODUCERS * i, mt = f >> 5, g = (f >> 2) & 7;
                rowp[i][0] = tile_row(cur, mt, g);
                rowp[i][1] = rowp[i][0] + 8 * row_bytes;
            }
            const __half *b_src[ROWS];
            #pragma unroll
            for (uint32_t i = 0; i < ROWS; i++) {
                b_src[i] = rows_cur[i] != UINT32_MAX ? xh + (uint64_t)rows_cur[i] * K + chunk * 8 : nullptr;
            }
            auto raw = [&](uint32_t kt, uint2 w[ITEMS][2]) {
                const uint32_t off = (kt >> 2) * BYTES + qs + 32 * (kt & 3);
                #pragma unroll
                for (uint32_t i = 0; i < ITEMS; i++) {
                    w[i][0] = __ldg((const uint2 *)(rowp[i][0] + off));
                    w[i][1] = __ldg((const uint2 *)(rowp[i][1] + off));
                }
            };
            // Super-block header (d, dmin, scales) and, for Q5_K, qh bytes 8c..8c+7.
            auto header = [&](uint32_t block, uint4 h[ITEMS][2], uint2 q[ITEMS][2]) {
                #pragma unroll
                for (uint32_t i = 0; i < ITEMS; i++) {
                    #pragma unroll
                    for (uint32_t r = 0; r < 2; r++) {
                        h[i][r] = __ldg((const uint4 *)(rowp[i][r] + block * BYTES));
                        if constexpr (Q5) { q[i][r] = __ldg((const uint2 *)(rowp[i][r] + block * BYTES + 16 + c8)); }
                    }
                }
            };
            // The stages read 32-byte pieces of rows 1 KB apart. An item's
            // tile is contiguous per matrix, so the next item's streams into
            // L2 as one sequential piece per stage (two lanes each issue
            // half): GLU 4-8 % faster than per-row super-block prefetches.
            auto prefetch_tile = [&](const uint4 &item, uint32_t kt) {
                if (pl >= 2 || !item.w) { return; }
                constexpr uint32_t REGIONS = OUT == HY4M_GLU ? 2 : 1;
                const uint32_t per = steps / REGIONS, r = kt / per, i = kt % per;
                const uint32_t piece = (uint32_t)((uint64_t)(HY4M_BM / REGIONS) * row_bytes / per) / 2;
                const uint8_t *base = tile_row(item, r, 0) + (uint64_t)i * 2 * piece + pl * piece;
                // A prefetch into L2 is a hint with no architectural effect, so
                // it is dropped below sm_90 where the instruction does not exist.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base), "r"(piece) : "memory");
#else
                (void)base;
#endif
            };
            if (it == blockIdx.x) {
                for (uint32_t kt = 0; kt < steps; kt++) { prefetch_tile(cur, kt); }
            }
            // Raw bytes two stages ahead in four sets indexed by the (constant)
            // stage, so no rotation move waits on a load just issued; one
            // stage of a 64-column tile is too little MMA work to cover a DRAM
            // round trip. Headers load one super-block ahead.
            uint2 w[4][ITEMS][2], q[ITEMS][2] = {}, qn[ITEMS][2] = {};
            uint4 h[ITEMS][2], hn[ITEMS][2];
            raw(0, w[0]);
            raw(1, w[1]);
            header(0, h, q);
            for (uint32_t kb = 0; kb < blocks; kb++) {
                if (kb + 1 < blocks) { header(kb + 1, hn, qn); }
                #pragma unroll
                for (uint32_t p = 0; p < 4; p++, ring++) {
                    const uint32_t kt = 4 * kb + p, s = ring % STAGES, use = ring / STAGES;
                    if (kt + 2 < steps) { raw(kt + 2, w[(p + 2) & 3]); }
                    prefetch_tile(nxt, kt);
                    if (kt == 3) { rows_of(nxt, rows_cur); }
                    if (use) { hy4m_wait(empty + s, (use - 1) & 1); }
                    #pragma unroll
                    for (uint32_t i = 0; i < ROWS; i++) {
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                            "r"(b_dst + s * HY4M_B + i * PRODUCERS / 8 * 128),
                            "l"(b_src[i] ? b_src[i] + kt * HY4M_BK : xh), "r"(b_src[i] ? 16 : 0) : "memory");
                    }
                    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(glmvq_q4p_smem(full + s)) : "memory");
                    // Sub-block 2p + n sits in the low (n = 0) or high (n = 1)
                    // nibbles; its fifth bits are bit 2p + n of the qh bytes.
                    #pragma unroll
                    for (uint32_t i = 0; i < ITEMS; i++) {
                        #pragma unroll
                        for (uint32_t n = 0; n < 2; n++) {
                            const glmvq_q4p_scale k0 = glmvq_q4p_scales(h[i][0], 2 * p + n);
                            const glmvq_q4p_scale k1 = glmvq_q4p_scales(h[i][1], 2 * p + n);
                            #pragma unroll
                            for (uint32_t kh = 0; kh < 2; kh++) {
                                const uint2 r0 = w[p][i][0], r1 = w[p][i][1];
                                const uint32_t u0 = kh ? r0.y : r0.x, u1 = kh ? r1.y : r1.x;
                                const uint32_t h0 = Q5 ? (kh ? q[i][0].y : q[i][0].x) >> (2 * p + n) : 0;
                                const uint32_t h1 = Q5 ? (kh ? q[i][1].y : q[i][1].x) >> (2 * p + n) : 0;
                                uint4 a;
                                a.x = hy4m_weight(u0 >> (4 * n), h0, k0);
                                a.z = hy4m_weight(u0 >> (8 + 4 * n), h0 >> 8, k0);
                                a.y = hy4m_weight(u1 >> (4 * n), h1, k1);
                                a.w = hy4m_weight(u1 >> (8 + 4 * n), h1 >> 8, k1);
                                *(uint4 *)(sa + s * HY4M_A + slot[i] + (n * 2 + kh) * 512) = a;
                            }
                        }
                    }
                    glmvq_q4p_arrive(full + s);
                }
                #pragma unroll
                for (uint32_t i = 0; i < ITEMS; i++) {
                    h[i][0] = hn[i][0];
                    h[i][1] = hn[i][1];
                    q[i][0] = qn[i][0];
                    q[i][1] = qn[i][1];
                }
            }
            cur = nxt;
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        return;
    }

    const uint32_t g = lane >> 2, c = lane & 3, wm = warp & 3, wn = warp >> 2;
    uint32_t ring = 0;
    for (uint32_t it = blockIdx.x; it < n_items; it += gridDim.x) {
        const uint4 item = items[it];
        // Output rows and scales of this lane's columns, loaded during the MMAs.
        uint32_t dst_row[NT][2];
        float dst_scale[NT][2];
        #pragma unroll
        for (uint32_t j = 0; j < NT; j++) {
            #pragma unroll
            for (uint32_t x = 0; x < 2; x++) {
                const uint32_t t = wn * NT * 8 + 8 * j + 2 * c + x;
                dst_row[j][x] = t < item.w ? __ldg(sorted + item.z + t) : UINT32_MAX;
                dst_scale[j][x] = t < item.w ? __ldg(scale + item.z + t) : 0.0f;
            }
        }
        float acc[2][NT][4] = {};
        for (uint32_t kt = 0; kt < steps; kt++, ring++) {
            const uint32_t stage = ring % STAGES;
            hy4m_wait(full + stage, (ring / STAGES) & 1);
            const uint8_t *as = sa + stage * HY4M_A + 2 * wm * 4 * 512 + lane * 16;
            #pragma unroll
            for (uint32_t n = 0; n < 2; n++) {
                uint4 a[2][2];
                #pragma unroll
                for (uint32_t mt = 0; mt < 2; mt++) {
                    #pragma unroll
                    for (uint32_t kh = 0; kh < 2; kh++) { a[mt][kh] = *(const uint4 *)(as + (mt * 4 + n * 2 + kh) * 512); }
                }
                uint32_t b[NT][4];
                #pragma unroll
                for (uint32_t j = 0; j < NT; j++) {
                    const uint32_t t = wn * NT * 8 + 8 * j + g;
                    *(uint4 *)b[j] = *(const uint4 *)(sb + stage * HY4M_B + t * 128 + (((4 * n + c) ^ glmvq_q4p_swz(t)) << 4));
                }
                #pragma unroll
                for (uint32_t kh = 0; kh < 2; kh++) {
                    #pragma unroll
                    for (uint32_t j = 0; j < NT; j++) {
                        #pragma unroll
                        for (uint32_t mt = 0; mt < 2; mt++) { glmvq_q4p_mma(acc[mt][j], a[mt][kh], b[j][2 * kh], b[j][2 * kh + 1]); }
                    }
                }
            }
            __syncwarp();
            if (!lane) { glmvq_q4p_arrive(empty + stage); }
        }
        if constexpr (OUT == HY4M_GLU) {
            // acc[0] gate, acc[1] up of outputs f0 + g (x) and f0 + g + 8 (x + 2).
            // The q4p order stores outputs 4q..4q+3 as (4q, 4q+2), (4q+1, 4q+3):
            // lanes with g & 2 clear pair f0 + g with lane ^ 8's (g + 2), the
            // others pair lane ^ 8's f0 + g + 6 with their f0 + g + 8.
            const uint32_t f0 = item.y * (HY4M_BM / 2) + 16 * wm;
            const bool first = !(g & 2);
            const uint32_t f = first ? f0 + g : f0 + 6 + g;
            __half *mid = (__half *)out;
            auto glu = [](float gate, float up) { return BYTES == HY4M_HSS6 ? hy4m_silu(gate, up) : hy4m_glu(gate, up); };
            #pragma unroll
            for (uint32_t j = 0; j < NT; j++) {
                #pragma unroll
                for (uint32_t x = 0; x < 2; x++) {
                    const float s = dst_scale[j][x];
                    const __half lo = glu(acc[0][j][x] * s, acc[1][j][x] * s);
                    const __half hi = glu(acc[0][j][x + 2] * s, acc[1][j][x + 2] * s);
                    const __half other = __shfl_xor_sync(0xffffffffu, first ? hi : lo, 8);
                    if (dst_row[j][x] == UINT32_MAX) { continue; }
                    *(uint32_t *)(mid + (uint64_t)dst_row[j][x] * M + f + (f & 1)) =
                        first ? glmvq_q4p_h2(lo, other) : glmvq_q4p_h2(other, hi);
                }
            }
        } else if constexpr (OUT == HY4M_BF16) {
            // Lane ^ 4 holds g ^ 1 of the same column: even g write outputs
            // g, g + 1, odd g outputs g + 7, g + 8, one 4-byte store each.
            const bool even = !(g & 1);
            __nv_bfloat16 *rows = (__nv_bfloat16 *)out;
            #pragma unroll
            for (uint32_t j = 0; j < NT; j++) {
                #pragma unroll
                for (uint32_t x = 0; x < 2; x++) {
                    #pragma unroll
                    for (uint32_t mt = 0; mt < 2; mt++) {
                        const float lo = acc[mt][j][x] * dst_scale[j][x], hi = acc[mt][j][x + 2] * dst_scale[j][x];
                        const float other = __shfl_xor_sync(0xffffffffu, even ? hi : lo, 4);
                        if (dst_row[j][x] == UINT32_MAX) { continue; }
                        const uint32_t f = item.y * HY4M_BM + wm * 32 + 16 * mt + (even ? g : g + 7);
                        *(__nv_bfloat162 *)(rows + (uint64_t)dst_row[j][x] * M + f) =
                            even ? __floats2bfloat162_rn(lo, other) : __floats2bfloat162_rn(other, hi);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < NT; j++) {
                #pragma unroll
                for (uint32_t x = 0; x < 2; x++) {
                    if (dst_row[j][x] == UINT32_MAX) { continue; }
                    #pragma unroll
                    for (uint32_t mt = 0; mt < 2; mt++) {
                        float *dst = (float *)out + (uint64_t)dst_row[j][x] * M + item.y * HY4M_BM + wm * 32 + 16 * mt + g;
                        dst[0] = acc[mt][j][x] * dst_scale[j][x];
                        dst[8] = acc[mt][j][x + 2] * dst_scale[j][x];
                    }
                }
            }
        }
    }
}

// The F32 path's SwiGLU into the down's FP16 operand in the q4p element order.
__global__ void __launch_bounds__(GLMVQ_Q4P_PREP) hy4m_swiglu_prep(const float *gate, const float *up,
        __half *xh, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const float *gr = gate + (uint64_t)row * cols, *ur = up + (uint64_t)row * cols;
    __half *dst = xh + (uint64_t)row * cols;
    for (uint32_t i = threadIdx.x; i < cols / 4; i += GLMVQ_Q4P_PREP) {
        const float4 g4 = ((const float4 *)gr)[i], u4 = ((const float4 *)ur)[i];
        const float gv[4] = {g4.x, g4.y, g4.z, g4.w}, uv[4] = {u4.x, u4.y, u4.z, u4.w};
        __half h[4];
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) { h[j] = hy4m_glu(gv[j], uv[j]); }
        *(uint2 *)(dst + 4 * i) = make_uint2(glmvq_q4p_h2(h[0], h[2]), glmvq_q4p_h2(h[1], h[3]));
    }
}

// Sets *bad when a Q4_K / Q5_K super-block's scales leave the folded FP16 range.
template <uint32_t BYTES>
__global__ void hy4m_check(const uint8_t *weight, uint64_t blocks, uint32_t *bad) {
    const uint64_t b = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) { return; }
    const uint4 h = *(const uint4 *)(weight + b * BYTES);
    const float d = __half2float(__ushort_as_half(h.x & 65535u)), dmin = __half2float(__ushort_as_half(h.x >> 16));
    float worst = 0.0f, minimum = 0.0f;
    for (uint32_t s = 0; s < 8; s++) {
        float sc, m;
        glmvq_q4_scales(h, s, &sc, &m);
        worst = fmaxf(worst, fabsf(d) * sc);
        minimum = fmaxf(minimum, fabsf(dmin) * m);
    }
    if (!(worst <= GLMVQ_Q4P_SCALE_MAX) || !(minimum <= GLMVQ_Q4P_MIN_MAX)) { atomicOr(bad, 1u); }
}

#endif
