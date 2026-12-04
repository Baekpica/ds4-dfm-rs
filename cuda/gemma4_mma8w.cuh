#ifndef DS4_GEMMA4_MMA8W_CUH
#define DS4_GEMMA4_MMA8W_CUH

/* Gemma-4's FP8 tensor-core gate/up for the 13-bit R13+8 GVQ1 routed experts.
 *
 * This is the family's own copy of cuda/minimax_mma8w.cuh (MiniMax's R13+8
 * warp-specialized mw_kernel), not an edit to it: the Gemma route is 704 rows
 * wide (5.5 x 128) and every sibling kernel tiles whole 128-row blocks, so the
 * copy adds the partial last tile and leaves the shared files bit-identical
 * for their own families. The producer/consumer split, the mbarrier ring, the
 * book staging and the k32 reduction order are the source's (cuda/minimax_mma8w.cuh:1-80,
 * 129-418); the deviations are the determined below.
 *
 * Why (measured on this host, 8K prefill, 2026-12-03): the two direct VQ
 * expert GEMMs are 52.5% of prefill GPU time (gate/up 40.5, down 12.0), the
 * attention pair 6.9 and the dense Q8 down 14.7. The bf16 WMMA arm rebuilds
 * bf16 weights from the E4M3 book in every fragment; a codeword is already an
 * mma.m16n8k32.e4m3 operand. ds41 measured 9.1 -> 5.1 ms per 2,048-row launch
 * on the same idea (cuda/ds41_vq_prefill_fp8.cuh:1-11).
 *
 * Deviations from the source, each named:
 *   - rows is not a multiple of MW_BM. tiles rounds up; the last tile's pad
 *     lanes read their last valid index/gain row (never past the matrix) and
 *     their outputs are masked at the store. Rows must be even so one bf16x2
 *     store covers a whole pair.
 *   - gate only. The up projection is the same kernel with a second item
 *     list; the down projection stays on the bf16 WMMA arm because its
 *     reduction is 704 wide and its activation rows come from the tanh-GELU
 *     combine below.
 *   - no mw_swiglu_quant. Gemma's routed FFN is tanh-GELU, not SwiGLU, so
 *     g4_mw_gelu_kernel applies g4_round(g4_gelu(g) * g4_round(u))
 *     (cuda/gemma4_primitives.cuh:19-36; the same expression as the WMMA
 *     epilogue at cuda/gemma_vq_prefill.cuh:315-319) from the two BF16 rows.
 *
 * Numerical contract (the arm is opt-in until gated): activations are E4M3
 * with one amax scale per (row, 128), the row gain multiplies the f32 sum and
 * the result rounds to BF16, both as cuda/ds41_vq_prefill_fp8.cuh:13-22 states.
 * The reference rounds gain*codeword to BF16 before the GEMM (glmvq_restore,
 * cuda/glm_vq.cuh:125-140); moving the gain outside the sum is the named
 * deviation, gated by the frontier logits and greedy token IDs
 * (--dump-frontier-logits-dir), never by bit identity.
 *
 * The source's own kernel is gated by tests/test_minimax_mma8w; this copy
 * reuses its measured limits: 64 KiB book + 2 KiB residual book, two stages,
 * one CTA per SM (cuda/minimax_mma8w.cuh:21-70). */

#include "minimax_mma8w.cuh"
#include "gemma4_primitives.cuh"

/* Grouped pair -> its token row: order[pair] is token * G4_USED + route
 * (ds4_gemma4_gpu.cuh, "order[token] / G4_USED is a >> 3"). */
__global__ void g4_mw_token_kernel(uint32_t *token_of, const uint32_t *order, uint32_t pairs) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pairs) { token_of[i] = order[i] >> 3; }
}

/* tanh-GELU of the routed FFN, from the two BF16 projection rows into the
 * down projection's f32 input. Same arithmetic as the WMMA GLU epilogue. */
__global__ void g4_mw_gelu_kernel(float *mid, const __nv_bfloat16 *gate,
        const __nv_bfloat16 *up, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const float g = __bfloat162float(gate[i]), u = __bfloat162float(up[i]);
    mid[i] = g4_round(g4_gelu(g) * g4_round(u));
}

/* cuda/minimax_mma8w.cuh:129-418 with the partial last tile, MODE=GATE and
 * RES as the source's template: false is this artifact's plain 13-bit payload
 * (plane, no residual stage), true a future R13+8. The producer lanes copy one
 * 32-byte index window per row on R13+8 (three 8-byte runs on R13), the
 * consumers read the plane word from the slot (R13) or the slot plus
 * residual bytes (R13+8), and the epilogue writes BF16 rows of
 * round(gain * dot). */
template <bool RES>
__global__ void __launch_bounds__(MW_THREADS, 1) g4_mw_kernel(const mw_item *items, uint32_t nitems,
        const uint8_t *book, const uint8_t *res_book, const uint8_t *act, const float *act_scale,
        const uint32_t *token_of, __nv_bfloat16 *gate, uint32_t rows, uint32_t cols) {
    constexpr uint32_t BM = MW_BM, BT = MW_BT, S = mw_stages<RES>(), C = MW_CONSUMERS, MT = MW_MT;
    constexpr uint32_t PT = MW_PRODUCERS * 32, IXB = mw_index_bytes<RES>(), ATB = BT * GLMVQ_MMA8_ROW;
    constexpr uint32_t STB = mw_stage_bytes<RES>();
    static_assert(PT == BM && PT == 2 * BT, "producer lanes: one per weight row, eight per input row");
    constexpr uint32_t BOOKS = MW_BOOK + (RES ? MW_RBOOK : 0u);
    extern __shared__ __align__(16) uint8_t memory[];
    uint8_t *ring = memory + BOOKS, *planes = ring + S * STB;
    uint64_t *full = (uint64_t *)(planes + (RES ? 0u : 2 * MW_PL)), *empty = full + S;
    constexpr uint32_t IXW = mw_ixw<RES>(), IX = mw_ix<RES>();
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    for (uint32_t i = tid * 16; i < MW_BOOK; i += MW_THREADS * 16) { glmvq_mma_copy<16>(memory + i, book + i); }
    if constexpr (RES) {
        for (uint32_t i = tid * 16; i < MW_RBOOK; i += MW_THREADS * 16) {
            glmvq_mma_copy<16>(memory + MW_BOOK + i, res_book + i);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if (tid == 0) {
        for (uint32_t s = 0; s < S; s++) {
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(full + s)), "r"(PT) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(beam_w_smem(empty + s)), "r"(C) : "memory");
        }
    }
    __syncthreads();
    /* Rounded up: Gemma's 704-row FF ends with a 64-row tile. */
    const uint32_t tiles = (rows + BM - 1u) / BM, stages = cols / GLMVQ_MMA8_K, units = nitems * tiles;
    const uint32_t main_stride = cols * 3 / 16, plane_stride = cols / 64, res_stride = cols / 8;
    if (warp >= C) {
        const uint32_t pt = tid - C * 32, chunk = pt % 8, tq = pt / 8;
        constexpr uint32_t TQ = PT / 8, TJ = BT / TQ;
        auto prefetch = [&](const uint8_t *p, uint32_t block, uint32_t piece, uint32_t pieces) {
            const uint32_t step = (block / pieces + 15) / 16 * 16, off = piece * step;
            if (pt == 0 && p && off < block) { glmvq_mma_prefetch(p + off, min(step, block - off)); }
        };
        auto source_row = [&](const mw_item &it, uint32_t t) {
            const uint32_t pair = it.offset + (t < it.tokens ? t : 0);
            return token_of[pair];
        };
        uint32_t ci = min(blockIdx.x, units - 1) / tiles;
        mw_item cur = items[ci];
        uint32_t crow = (min(blockIdx.x, units - 1) % tiles) * BM;
        uint32_t src[TJ];
        #pragma unroll
        for (uint32_t j = 0; j < TJ; j++) { src[j] = source_row(cur, tq + TQ * j); }
        for (uint32_t piece = 0; piece < MW_PF_FIRST; piece++) {
            const uint32_t plen = min(BM, rows - crow);
            prefetch(blockIdx.x < units ? cur.main + (uint64_t)crow * main_stride : nullptr, plen * main_stride, piece,
                MW_PF_FIRST);
            prefetch(blockIdx.x < units ? cur.res + (uint64_t)crow * res_stride : nullptr, plen * res_stride, piece,
                MW_PF_FIRST);
        }
        /* Index window halves of rows pt / 2 and 64 + pt / 2 (half pt % 2), the
         * plane word of row pt in the slot; pad lanes read the last valid row. */
        const uint32_t ir0 = RES ? pt / 2 : pt, ir1 = BM / 2 + pt / 2, ih = RES ? (pt % 2) * 16 : 0u;
        const uint32_t o_main0 = ir0 * IXW + ih, o_main1 = ir1 * IXW + ih;
        const uint32_t o_plane = (RES ? IX : 0u) + pt * GLMVQ_MMA8_PLANE;
        [[maybe_unused]] const uint32_t o_res = IX + MW_PL + pt * GLMVQ_MMA8_RES;
        uint32_t o_tok[TJ], o_scale[TJ];
        #pragma unroll
        for (uint32_t j = 0; j < TJ; j++) {
            o_tok[j] = IXB + beam_w_swz(tq + TQ * j, chunk);
            o_scale[j] = IXB + ATB + (tq + TQ * j) * 4;
        }
        const uint32_t ring_s = beam_w_smem(ring), planes_s = beam_w_smem(planes);
        uint32_t ringc = 0;
        for (uint32_t work = blockIdx.x; work < units; work += gridDim.x) {
            const uint32_t next = work + gridDim.x, nt = cur.tokens, padded = (nt + 15) / 16 * 16;
            const uint32_t ni = min(next, units - 1) / tiles, nrow = (min(next, units - 1) % tiles) * BM;
            const mw_item nxt = items[ni];
            uint32_t nsrc[TJ];
            const uint32_t pr0 = min(crow + ir0, rows - 1u);
            const uint32_t pr1 = min(crow + ir1, rows - 1u);
            const uint32_t prp = min(crow + pt, rows - 1u);
            const uint8_t *g_main0 = cur.main + (uint64_t)pr0 * main_stride + ih;
            const uint8_t *g_main1 = cur.main + (uint64_t)pr1 * main_stride + ih;
            const uint8_t *g_plane = cur.plane + (uint64_t)prp * plane_stride;
            const uint8_t *g_res = cur.res + (uint64_t)prp * res_stride;
            const uint8_t *g_tok[TJ];
            const float *g_scale[TJ];
            uint32_t bytes[TJ];
            bool live[TJ];
            #pragma unroll
            for (uint32_t j = 0; j < TJ; j++) {
                const uint32_t t = tq + TQ * j;
                g_tok[j] = act + (uint64_t)src[j] * cols + chunk * 16;
                g_scale[j] = act_scale + (uint64_t)src[j] * stages;
                bytes[j] = t < nt ? 16u : 0u;
                live[j] = t < padded;
            }
            for (uint32_t kt = 0; kt < stages; kt++, ringc++) {
                const uint32_t s = ringc % S, use = ringc / S;
                if (use) { beam_w_wait(empty + s, (use - 1) & 1); }
                if (kt == 1) {
                    #pragma unroll
                    for (uint32_t j = 0; j < TJ; j++) { nsrc[j] = source_row(nxt, tq + TQ * j); }
                }
                if (kt >= 1 && next < units) {
                    const uint32_t nlen = min(BM, rows - nrow);
                    prefetch(nxt.main + (uint64_t)nrow * main_stride, nlen * main_stride, kt - 1, stages - 1);
                    prefetch(nxt.res + (uint64_t)nrow * res_stride, nlen * res_stride, kt - 1, stages - 1);
                }
                const uint32_t slot = ring_s + s * STB;
                if constexpr (RES) {
                    const uint32_t win = (kt * GLMVQ_MMA8_INDEX) & ~15u;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(slot + o_main0),
                        "l"(g_main0 + win) : "memory");
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(slot + o_main1),
                        "l"(g_main1 + win) : "memory");
                } else {
                    const uint8_t *g_ix = g_main0 + kt * GLMVQ_MMA8_INDEX;
                    #pragma unroll
                    for (uint32_t k = 0; k < 3; k++) {
                        const uint32_t p = (k + pt) % 3;
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(slot + o_main0 + 8 * p),
                            "l"(g_ix + 8 * p) : "memory");
                    }
                }
                if (!(kt & 1u)) {
                    const uint32_t dst = RES ? slot + o_plane
                        : planes_s + ((ringc / 2) & 1u) * MW_PL + o_plane;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(g_plane + 4 * (kt / 2))
                        : "memory");
                }
                if constexpr (RES) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(slot + o_res),
                        "l"(g_res + kt * GLMVQ_MMA8_RES) : "memory");
                }
                #pragma unroll
                for (uint32_t j = 0; j < TJ; j++) {
                    if (!live[j]) { continue; }
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(slot + o_tok[j]),
                        "l"(g_tok[j] + kt * GLMVQ_MMA8_K), "r"(bytes[j]) : "memory");
                    if (chunk == 0) {
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(slot + o_scale[j]),
                            "l"(g_scale[j] + kt), "r"(bytes[j] / 4) : "memory");
                    }
                }
                if (kt == 0 && pt == 0) { glmvq_mma_copy<16>(ring + s * STB + STB - 16, items + ci); }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(beam_w_smem(full + s)) : "memory");
            }
            cur = nxt; ci = ni; crow = nrow;
            #pragma unroll
            for (uint32_t j = 0; j < TJ; j++) { src[j] = nsrc[j]; }
        }
        asm volatile("cp.async.wait_all;" ::: "memory");
        return;
    }
    constexpr uint32_t NT = MW_NT, WR = 8 * NT;
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t lt = (lane & 7u) + ((lane >> 3) & 1u) * 8, lk = lane >> 4;
    uint32_t ringc = 0;
    for (uint32_t work = blockIdx.x; work < units; work += gridDim.x) {
        const uint32_t row = (work % tiles) * BM;
        beam_w_wait(full + ringc % S, (ringc / S) & 1);
        const uint4 rec = *(const uint4 *)(ring + (ringc % S) * STB + STB - 16);
        const uint32_t offset = rec.x, nt = rec.y, nmt = (nt + 15) / 16;
        const __half *gain = (const __half *)((uint64_t)rec.z | (uint64_t)rec.w << 32);
        const uint32_t c0 = row + warp * WR + 2 * q;
        __half2 hg[NT];
        #pragma unroll
        for (uint32_t n = 0; n < NT; n++) {
            const uint32_t gc = min(c0 + 8 * n, rows - 2u);
            hg[n] = *(const __half2 *)(gain + gc);
        }
        float acc[MT][NT][4] = {};
        uint32_t e_odd[NT] = {};
        auto run = [&](auto count) {
            constexpr uint32_t NM = decltype(count)::value;
            for (uint32_t kt = 0; kt < stages; kt++, ringc++) {
                const uint32_t s = ringc % S;
                beam_w_wait(full + s, (ringc / S) & 1);
                const uint8_t *stage = ring + s * STB;
                const uint32_t ix = RES ? (kt * GLMVQ_MMA8_INDEX) & 15u : 0u;
                uint2 b[4][NT];
                [[maybe_unused]] uint2 rb[4][NT];
                #pragma unroll
                for (uint32_t n = 0; n < NT; n++) {
                    const uint32_t r = warp * WR + 8 * n + g;
                    uint32_t w[6];
                    #pragma unroll
                    for (uint32_t k = 0; k < 3; k++) {
                        const uint2 v = *(const uint2 *)(stage + r * IXW + ix + k * 8);
                        w[2 * k] = v.x; w[2 * k + 1] = v.y;
                    }
                    uint32_t e = e_odd[n];
                    if (!(kt & 1u)) {
                        e = *(const uint32_t *)((RES ? stage + IX
                            : planes + ((ringc / 2) & 1u) * MW_PL) + r * GLMVQ_MMA8_PLANE);
                        e_odd[n] = e >> 16;
                    }
                    b[0][n] = *(const uint2 *)(memory + (glmvq_mma8_code<0>(w, q) | ((e >> q) & 1u) << 12) * 8);
                    b[1][n] = *(const uint2 *)(memory + (glmvq_mma8_code<1>(w, q) | ((e >> (4 + q)) & 1u) << 12) * 8);
                    b[2][n] = *(const uint2 *)(memory + (glmvq_mma8_code<2>(w, q) | ((e >> (8 + q)) & 1u) << 12) * 8);
                    b[3][n] = *(const uint2 *)(memory + (glmvq_mma8_code<3>(w, q) | ((e >> (12 + q)) & 1u) << 12) * 8);
                    if constexpr (RES) {
                        /* Word K of the row's 16 residual bytes holds codes 4K..4K+3. */
                        const uint4 v = *(const uint4 *)(stage + IX + MW_PL + r * GLMVQ_MMA8_RES);
                        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
                        #pragma unroll
                        for (uint32_t k = 0; k < 4; k++) {
                            rb[k][n] = *(const uint2 *)(memory + MW_BOOK + ((words[k] >> (8 * q)) & 255u) * 8);
                        }
                    }
                }
                const uint8_t *tokens = stage + IXB;
                const float *scale = (const float *)(stage + IXB + ATB);
                #pragma unroll
                for (uint32_t m = 0; m < NM; m++) {
                    float part[NT][4] = {};
                    #pragma unroll
                    for (uint32_t k = 0; k < 4; k++) {
                        uint32_t a[4];
                        beam_w_ldsm4(a, tokens + beam_w_swz(m * 16 + lt, 2 * k + lk));
                        #pragma unroll
                        for (uint32_t n = 0; n < NT; n++) {
                            beam_w_mma(part[n], a, b[k][n]);
                            if constexpr (RES) { beam_w_mma(part[n], a, rb[k][n]); }
                        }
                    }
                    const float s0 = scale[m * 16 + g], s1 = scale[m * 16 + 8 + g];
                    #pragma unroll
                    for (uint32_t n = 0; n < NT; n++) {
                        acc[m][n][0] = fmaf(part[n][0], s0, acc[m][n][0]);
                        acc[m][n][1] = fmaf(part[n][1], s0, acc[m][n][1]);
                        acc[m][n][2] = fmaf(part[n][2], s1, acc[m][n][2]);
                        acc[m][n][3] = fmaf(part[n][3], s1, acc[m][n][3]);
                    }
                }
                __syncwarp();
                if (lane == 0) { beam_w_arrive(empty + s); }
            }
        };
        if (nmt <= 1) { run(std::integral_constant<uint32_t, 1>{}); }
        else if (nmt == 2) { run(std::integral_constant<uint32_t, 2>{}); }
        else if (nmt == 3) { run(std::integral_constant<uint32_t, 3>{}); }
        else { run(std::integral_constant<uint32_t, MT>{}); }
        float gn[NT][2];
        #pragma unroll
        for (uint32_t n = 0; n < NT; n++) {
            const float2 f = __half22float2(hg[n]);
            gn[n][0] = f.x; gn[n][1] = f.y;
        }
        #pragma unroll
        for (uint32_t m = 0; m < MT; m++) {
            if (m >= nmt) { break; }
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t t = m * 16 + h * 8 + g;
                if (t >= nt) { continue; }
                const uint64_t base = (uint64_t)(offset + t) * rows + c0;
                #pragma unroll
                for (uint32_t n = 0; n < NT; n++) {
                    /* The pad pair of the last tile is never stored. */
                    if (c0 + 8 * n >= rows) { continue; }
                    *(__nv_bfloat162 *)(gate + base + 8 * n) = __floats2bfloat162_rn(
                        glmvq_round(glmvq_mul(acc[m][n][2 * h], gn[n][0])),
                        glmvq_round(glmvq_mul(acc[m][n][2 * h + 1], gn[n][1])));
                }
            }
        }
    }
}

/* One gate or up launch. Rows must be even (the store masks whole bf16x2
 * pairs); the caller checks the geometry and the 13-bit R13+8 payload. */
template <bool RES>
static int g4_mw_launch(const mw_item *items, uint32_t nitems, const uint8_t *book,
        const uint8_t *res_book, const uint8_t *act, const float *act_scale,
        const uint32_t *token_of, __nv_bfloat16 *out, uint32_t rows, uint32_t cols,
        cudaStream_t stream) {
    static int sms = 0;
    if (!sms) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess || sms <= 0) {
            (void)cudaGetLastError();
            sms = 0;
            return 0;
        }
    }
    static cudaError_t ready = cudaFuncSetAttribute(g4_mw_kernel<RES>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, mw_bytes<RES>());
    if (ready != cudaSuccess) { return 0; }
    const uint32_t units = nitems * ((rows + MW_BM - 1u) / MW_BM);
    if (!units) { return 1; }
    g4_mw_kernel<RES><<<min(units, (uint32_t)sms), MW_THREADS, mw_bytes<RES>(), stream>>>(items, nitems,
        book, res_book, act, act_scale, token_of, out, rows, cols);
    return cuda_ok(cudaGetLastError(), "Gemma-4 FP8 gate/up");
}

/* Quantize the token rows once, map the grouped pairs to token rows, then run
 * gate and up from the same activation. Returns 0 without writing when the
 * launch fails, so the caller keeps the WMMA arm. Gate and up pass their own
 * books because the residual stage is per matrix. */
static int g4_mw_gate_up(const mw_item *items, uint32_t nitems,
        const uint8_t *gate_book, const uint8_t *gate_rbook,
        const uint8_t *up_book, const uint8_t *up_rbook, int res,
        const float *x, uint8_t *x8, float *xs, uint32_t n_tokens,
        uint32_t in, const uint32_t *order, uint32_t *token_of, uint32_t pairs,
        __nv_bfloat16 *gout, __nv_bfloat16 *uout, uint32_t rows, uint32_t cols,
        cudaStream_t stream) {
    if (!items || !nitems || !x || !x8 || !xs || !order || !token_of || !gout || !uout ||
        !in || in % GLMVQ_MMA8_K || !pairs || !gate_book || !up_book ||
        (res && (!gate_rbook || !up_rbook))) {
        return 0;
    }
    const uint64_t blocks = (uint64_t)n_tokens * in / GLMVQ_MMA8_K;
    if (!blocks || blocks > UINT32_MAX / 32u) { return 0; }
    mw_quant<<<(uint32_t)((blocks * 32u + GLMVQ_THREADS - 1u) / GLMVQ_THREADS), GLMVQ_THREADS, 0,
        stream>>>(x8, xs, x, blocks);
    g4_mw_token_kernel<<<(pairs + 255u) / 256u, 256, 0, stream>>>(token_of, order, pairs);
    if (!cuda_ok(cudaGetLastError(), "Gemma-4 FP8 quant")) { return 0; }
    if (res) {
        return g4_mw_launch<true>(items, nitems, gate_book, gate_rbook, x8, xs, token_of,
                gout, rows, cols, stream) &&
            g4_mw_launch<true>(items + nitems, nitems, up_book, up_rbook, x8, xs, token_of,
                uout, rows, cols, stream);
    }
    return g4_mw_launch<false>(items, nitems, gate_book, gate_rbook, x8, xs, token_of,
            gout, rows, cols, stream) &&
        g4_mw_launch<false>(items + nitems, nitems, up_book, up_rbook, x8, xs, token_of,
            uout, rows, cols, stream);
}

#endif /* DS4_GEMMA4_MMA8W_CUH */
