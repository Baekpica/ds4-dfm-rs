/* Included after the GVQ and A.X-K2 adapters: R13+8 dot, SiTU, Sinkhorn and
 * exact radix top-k are shared with their respective native runtimes. */
#include "ds4_ernie55.h"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_attn.cuh"
#include "cuda/ernie55_hca.cuh"

#define ERNIE_PTR(field, key) const void *field;
struct ernie_gpu_layer {
    ERNIE55_LAYER_WEIGHTS(ERNIE_PTR)
    const ernie_expert *expert;
    float *vha;
    bool tensor_experts, grouped_q8, mla_flash, mla_full, index_mma, hca_flash, hca_span, verify_grid, mla_proj, hca_vha,
        decode_experts, mla_split, score_stride, hca_split, index_fp8, score_mid, topk_wide, qup_bf16;
};
struct ernie_device_model {
    ernie_gpu_layer layer[ERNIE_BLOCKS];
    ERNIE55_HEAD_WEIGHTS(ERNIE_PTR)
    ds4_gpu_tensor *experts, *vha;
};
#undef ERNIE_PTR
struct ernie_work {
#define ERNIE_BUFFER(field, n) float *field;
    ERNIE55_ROWS(ERNIE_BUFFER)
#undef ERNIE_BUFFER
};

#include "cuda/ernie55_moe.cuh"

static bool g_ernie_hc_dots = true, g_ernie_hc_prefetch = true;
// BF16 mHC streams (HC_DOTS path only), the block mix's BF16 operand for the
// cuBLAS projections of s.input, the shared-expert add inside ernie_hc_post,
// eight prefill rows per staged mapping slice and BF16 HCA queries.
static bool g_ernie_hidden_bf16 = true, g_ernie_mix_pack = true, g_ernie_post_add = true, g_ernie_hc_rows = true,
            g_ernie_query_bf16 = true, g_ernie_gate_q8 = true;
// Decode and verify paths; each DS4_ERNIE55_* switch at 0 restores its predecessor.
static bool g_ernie_bf_gemv = true, g_ernie_norm_fuse = true, g_ernie_group_rows = true, g_ernie_mla_rows = true,
            g_ernie_x_vectors = true, g_ernie_markov_rows = true, g_ernie_router_warp = true;
static bool g_ernie_latent_norm = true;
static bool g_ernie_q8_pdl = true, g_ernie_q8_rows = true, g_ernie_expert_prefetch = true;

// Row `row` of the four mHC streams in their storage type.
static void *ernie_hidden(const ernie_work &s, size_t row) {
    return (char *)s.hidden + row * 16384 * (g_ernie_hidden_bf16 ? sizeof(ernie_bf) : sizeof(float));
}
// The BF16 copy of s.input a block mix leaves for its cuBLAS projections, if any.
static const ernie_bf *ernie_mixed_bf16(const ernie_work &s) {
    return g_ernie_hc_dots && g_ernie_mix_pack ? (const ernie_bf *)s.packed : nullptr;
}

// Decode and verify rows with 48K or more candidates split each top-k over
// CTAs: one row took 34 against 70 us at 131K and 65 against 494 at 1M.
static uint32_t ernie_topk_parts(uint32_t rows, uint32_t candidates) {
    if (rows > ERNIE_DEC_ROWS || candidates < 49152) {
        return 1;
    }
    constexpr uint32_t max_parts = 48;
    static_assert(axk2_topk_wide_words(max_parts) <= ERNIE_MID_FLOATS);
    return std::clamp(candidates / 8192, 16u, std::clamp((uint32_t)g_cuda_sm_count, 16u, max_parts));
}

extern "C" void ds4_gpu_ernie55_unbind(ernie_device_model *m) {
    if (!m) {
        return;
    }
    ds4_gpu_tensor_free(m->experts);
    ds4_gpu_tensor_free(m->vha);
    delete m;
}

extern "C" ernie_device_model *ds4_gpu_ernie55_bind(const void *map, uint64_t size,
                                                    const ds4_ernie55_weights *w) {
    auto *m = new (std::nothrow) ernie_device_model{};
    if (!m) {
        return nullptr;
    }
    bool ok = true;
    auto resolve = [&](const ernie_span &span) -> const void * {
        if (!span.bytes) {
            return nullptr;
        }
        const void *p = gvq_span(span.offset, span.bytes, size)
                            ? cuda_model_range_ptr(map, span.offset, span.bytes, "ERNIE weight")
                            : nullptr;
        if (!p) {
            ok = false;
        }
        return p;
    };
    const unsigned blocks = w->draft ? ERNIE_BLOCKS : ERNIE_LAYERS;
    std::vector<ernie_expert> tables((blocks - 1) * 512);
    m->vha = ds4_gpu_tensor_alloc((uint64_t)blocks * 64 * 64 * sizeof(float));
    m->experts = ds4_gpu_tensor_alloc(tables.size() * sizeof(ernie_expert));
    if (!m->vha || !m->experts) {
        ds4_gpu_ernie55_unbind(m);
        return nullptr;
    }
#define ERNIE_HEAD_BIND(field, name) m->field = resolve(w->field);
    ERNIE55_HEAD_WEIGHTS(ERNIE_HEAD_BIND)
#undef ERNIE_HEAD_BIND
    const char *group = getenv("DS4_ERNIE55_GROUP_Q8"), *dots = getenv("DS4_ERNIE55_HC_DOTS");
    const bool grouped_q8 = !group || strcmp(group, "0");
    g_ernie_hc_dots = !dots || strcmp(dots, "0");
    const char *prefetch = getenv("DS4_ERNIE55_HC_PREFETCH");
    g_ernie_hc_prefetch = !prefetch || strcmp(prefetch, "0");
    // Paths default on; `=0` restores the preceding kernels.
    auto on = [](const char *name) {
        const char *value = getenv(name);
        return !value || strcmp(value, "0");
    };
    g_ernie_hidden_bf16 = g_ernie_hc_dots && on("DS4_ERNIE55_HIDDEN_BF16");
    g_ernie_mix_pack = on("DS4_ERNIE55_MIX_PACK");
    g_ernie_post_add = on("DS4_ERNIE55_POST_ADD");
    g_ernie_hc_rows = on("DS4_ERNIE55_HC_ROWS");
    g_ernie_query_bf16 = on("DS4_ERNIE55_QUERY_BF16");
    g_ernie_gate_q8 = on("DS4_ERNIE55_GATE_Q8");
    g_ernie_latent_norm = on("DS4_ERNIE55_LATENT_NORM");
    g_ernie_router_warp = on("DS4_ERNIE55_ROUTER_WARP");
    g_ernie_bf_gemv = on("DS4_ERNIE55_BF_GEMV");
    g_ernie_norm_fuse = on("DS4_ERNIE55_NORM_FUSE");
    g_ernie_group_rows = on("DS4_ERNIE55_GROUP_ROWS");
    g_ernie_mla_rows = on("DS4_ERNIE55_MLA_ROWS");
    g_ernie_x_vectors = on("DS4_ERNIE55_X_VECTORS");
    g_ernie_markov_rows = on("DS4_ERNIE55_MARKOV_ROWS");
    g_ernie_q8_pdl = on("DS4_ERNIE55_Q8_PDL");
    g_ernie_q8_rows = on("DS4_ERNIE55_Q8_ROWS");
    g_ernie_expert_prefetch = on("DS4_ERNIE55_EXPERT_PREFETCH");
    const char *grid = getenv("DS4_ERNIE55_VERIFY_GRID");
    const bool verify_grid = g_cuda_sm121 && g_cuda_sm_count == 48 && (!grid || strcmp(grid, "0"));
    const char *proj = getenv("DS4_ERNIE55_MLA_PROJ");
    const char *flash = getenv("DS4_ERNIE55_MLA_FLASH"), *index = getenv("DS4_ERNIE55_INDEX_MMA");
    const char *split = getenv("DS4_ERNIE55_MLA_SPLIT"), *stride = getenv("DS4_ERNIE55_SCORE_STRIDE");
    const char *fp8 = getenv("DS4_ERNIE55_INDEX_FP8"), *mid = getenv("DS4_ERNIE55_SCORE_MID");
    const char *wide = getenv("DS4_ERNIE55_TOPK_WIDE");
    const bool index_fp8 = (!fp8 || strcmp(fp8, "0")) &&
        cudaFuncSetAttribute(ernie_score_fp8<4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ernie_score_smem<4>()) == cudaSuccess;
    const bool mla_flash = (!flash || strcmp(flash, "0")) &&
        cudaFuncSetAttribute(ax_fa_kernel<float, ax_fa_keys::ernie>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ERNIE_FA_SMEM) == cudaSuccess;
    const bool mla_full = mla_flash && on("DS4_ERNIE55_MLA_FULL") &&
        cudaFuncSetAttribute(ax_fa_kernel<float, ax_fa_keys::ernie_full>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ERNIE_FA_SMEM) == cudaSuccess;
    const bool index_mma = g_cuda_sm_count > 0 && (!index || strcmp(index, "0")) &&
        cudaFuncSetAttribute(ax_score_kernel<4, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ax_score_smem<4>()) == cudaSuccess;
    const char *hca = getenv("DS4_ERNIE55_HCA_FLASH"), *vha = getenv("DS4_ERNIE55_HCA_VHA");
    const char *hca_rows = getenv("DS4_ERNIE55_HCA_SPLIT");
    const bool hca_flash = (!hca || strcmp(hca, "0")) &&
        cudaFuncSetAttribute(ernie_hca_flash<float>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ERNIE_HCA_SMEM) == cudaSuccess &&
        cudaFuncSetAttribute(ernie_hca_flash<ernie_bf>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ERNIE_HCA_SMEM) == cudaSuccess &&
        cudaFuncSetAttribute(ernie_hca_flash<float, ernie_bf>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ERNIE_HCA_SMEM) == cudaSuccess &&
        cudaFuncSetAttribute(ernie_hca_flash<ernie_bf, ernie_bf>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ERNIE_HCA_SMEM) == cudaSuccess;
    const bool hca_span = hca_flash && on("DS4_ERNIE55_HCA_SPAN") &&
        cudaFuncSetAttribute(ernie_hca_prefill, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ERNIE_HCA_SMEM) == cudaSuccess;
    const bool hca_vha = !vha || strcmp(vha, "0");
    const bool qup_bf16 = on("DS4_ERNIE55_QUP_BF16");
    const char *dec = getenv("DS4_ERNIE55_DECODE_EXPERTS");
    const bool decode_experts = g_cuda_sm_count > 0 && (!dec || strcmp(dec, "0")) &&
        cudaFuncSetAttribute(ernie_decode_gu, cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_DEC_GU_SMEM) ==
            cudaSuccess &&
        cudaFuncSetAttribute(ernie_decode_down, cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_DEC_DOWN_SMEM) ==
            cudaSuccess;
    const char *mma = getenv("DS4_ERNIE55_EXPERT_MMA");
    const bool tensor_experts =
        g_cuda_sm_count > 0 && (!mma || strcmp(mma, "0")) &&
        cudaFuncSetAttribute(mw_kernel<GLMVQ_MMA_GATE, true, mw_device_count>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, mw_bytes<true>()) == cudaSuccess &&
        cudaFuncSetAttribute(mw_kernel<GLMVQ_MMA_DOWN, true, mw_device_count>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, mw_bytes<true>()) == cudaSuccess;
    (void)cudaGetLastError();
    for (unsigned il = 0; il < blocks && ok; il++) {
        auto &l = m->layer[il];
        l.grouped_q8 = grouped_q8;
        l.verify_grid = verify_grid;
        l.mla_proj = !proj || strcmp(proj, "0");
        l.mla_flash = mla_flash;
        l.mla_full = mla_full;
        l.mla_split = mla_flash && (!split || strcmp(split, "0"));
        l.index_mma = index_mma;
        l.score_stride = !stride || strcmp(stride, "0");
        l.index_fp8 = index_fp8;
        l.score_mid = g_cuda_sm121 && g_cuda_sm_count == 48 && (!mid || strcmp(mid, "0"));
        l.topk_wide = !wide || strcmp(wide, "0");
        l.hca_flash = hca_flash;
        l.hca_span = hca_span;
        l.hca_split = hca_flash && (!hca_rows || strcmp(hca_rows, "0"));
        l.hca_vha = hca_vha;
        l.qup_bf16 = qup_bf16;
        l.decode_experts = decode_experts;
        l.tensor_experts = tensor_experts;
        const auto &src = w->layer[il];
#define ERNIE_LAYER_BIND(field, name) l.field = resolve(src.field);
        ERNIE55_LAYER_WEIGHTS(ERNIE_LAYER_BIND)
#undef ERNIE_LAYER_BIND
        l.vha = (float *)m->vha->ptr + il * 4096;
        if (!l.vha_u || !l.vha_v || !ok) {
            ok = false;
            break;
        }
        ernie_vha_matrix<<<64, 64, 0, ds4_current_stream()>>>(l.vha, (const ernie_bf *)l.vha_u,
                                                              (const ernie_bf *)l.vha_v);
        if (!il) {
            continue;
        }
        l.expert = (const ernie_expert *)m->experts->ptr + (il - 1) * 512;
        for (unsigned e = 0; e < 512; e++) {
            auto &expert = tables[(il - 1) * 512 + e];
            for (unsigned i = 0; i < 6; i++) {
                expert.slot[i] = (const uint8_t *)resolve(src.experts[e][i]);
                ok = ok && expert.slot[i];
            }
        }
    }
    if (!ok || !ds4_gpu_tensor_write(m->experts, 0, tables.data(), tables.size() * sizeof(ernie_expert)) ||
        !cuda_ok(cudaFuncSetAttribute(ernie_experts<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 71680),
                 "ERNIE gate shared") ||
        !cuda_ok(cudaFuncSetAttribute(ernie_experts<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 71680),
                 "ERNIE down shared")) {
        ds4_gpu_ernie55_unbind(m);
        return nullptr;
    }
    return m;
}
static ernie_work ernie_workspace(ds4_ernie55_graph *g) {
    auto *p = (float *)g->scratch->ptr;
    ernie_work s;
#define ERNIE_VIEW(field, n)                                                                                   \
    s.field = p;                                                                                               \
    p += (size_t)g->row_cap * n;
    ERNIE55_ROWS(ERNIE_VIEW)
#undef ERNIE_VIEW
    return s;
}
static uint8_t *ernie_cache(ds4_ernie55_graph *g, ernie_cache_kind kind, int layer) {
    if (!g->cache[kind]) {
        return nullptr;
    }
    return (uint8_t *)g->cache[kind]->ptr +
           (size_t)layer * ernie_cache_rows(kind, g->ctx_cap, g->row_cap) * ernie_cache_stride(kind);
}
// BF16-rounded Q8_0 projections of one input. MMQ and MMVQ quantize the
// input to Q8_1 once for every matrix and round in their output writes.
static bool ernie_q8_many(float *const *out, const void *const *w, const int *m, int count, const float *x, int n,
                          int k) {
    auto stream = ds4_current_stream();
    // Decode: each MMVQ's first weight blocks load while its predecessor drains.
    // Verify: one row per CTA keeps the grid of a one-row decode.
    const auto launch = g_ernie_q8_pdl ? DS4_MMQ_LAUNCH_PDL : DS4_MMQ_LAUNCH_PLAIN;
    const auto rows = g_ernie_q8_rows ? DS4_MMQ_ROWS_ONE : DS4_MMQ_ROWS_PAIR;
    return n > 4 ? !ds4_mmq_q8_0_dense_bf16_many(w, out, m, count, x, n, k, stream)
                 : !ds4_mmq_q8_0_dense_vec_bf16_many(w, out, m, count, x, n, k, stream, launch, rows);
}
static bool ernie_q8(float *out, const void *w, const float *x, int m, int n, int k, bool round = true) {
    if (round) {
        return ernie_q8_many(&out, &w, &m, 1, x, n, k);
    }
    auto stream = ds4_current_stream();
    return !(n <= 4 ? ds4_mmq_q8_0_dense_vec(w, x, out, m, n, k, stream)
                    : ds4_mmq_q8_0_dense(w, x, out, m, n, k, stream));
}
// `packed`: x's BF16 copy when a block mix left one, else x is packed here.
static bool ernie_bf_linear(float *out, const void *w, const float *x, const ernie_bf *packed, ernie_work &s, int m,
                            int n, int k, bool round) {
    const float one = 1, zero = 0;
    auto stream = ds4_current_stream();
    // Decode and verify rows: one pass reads the F32 input in place instead of
    // a BF16 pack and a cuBLAS GEMV. Every caller's input is BF16-valued (the
    // mHC split rounds it), so the products match; only FP32 order differs.
    if (g_ernie_bf_gemv && n <= GLMVQ_DOT_TOKENS && glmvq_bf16_fits(w, x, out, k)) {
        return cuda_ok(glmvq_bf16_decode(w, x, out, m, k, round ? GLMVQ_DOT_BF16 : GLMVQ_DOT_F32, stream, n),
                       "ERNIE BF16 rows");
    }
    if (!packed) {
        ernie_pack<<<(n * k + 255) / 256, 256, 0, stream>>>((ernie_bf *)s.packed, x, n * k);
        packed = (const ernie_bf *)s.packed;
    }
    if (!cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, w, CUDA_R_16BF, k, packed,
                                CUDA_R_16BF, k, &zero, out, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT),
                   "ERNIE BF16 projection")) {
        return false;
    }
    if (round) {
        glmvq_round_rows<<<(n * m + 255) / 256, 256, 0, stream>>>(out, n * m);
    }
    return true;
}
template <typename H>
static void ernie_mix_split(ernie_work &s, const H *hidden, int rows, const void *matrix, const void *bias,
                           const void *pre, const void *post, const void *res, const void *norm) {
    auto stream = ds4_current_stream();
    // Prefill warps take eight rows each: the mapping slices stage 8x less often.
    const int per = g_ernie_hc_rows && rows > 256 ? 8 : 1, span = ERNIE_HC_WARPS * per;
    // The expert intermediate is free at both mixes of a block and at the head.
    const dim3 grid(ERNIE_HC_SPLITS, (rows + span - 1) / span);
    const auto *w = (const float *)matrix, *b = (const float *)bias;
    const auto *p = (const float *)pre, *q = (const float *)post, *r = (const float *)res;
    const auto *g = (const ernie_bf *)norm;
    if (!post) {
        ernie_hc_dots<4><<<grid, ERNIE_HC_WARPS * 32, 0, stream>>>(s.mid, hidden, w, rows, per);
        ernie_hc_split<4><<<rows, 256, 0, stream>>>(s.mixes, s.input, s.mid, hidden, b, p, q, r, g, rows);
        return;
    }
    auto *packed = (ernie_bf *)ernie_mixed_bf16(s);
    ernie_hc_dots<24><<<grid, ERNIE_HC_WARPS * 32, 0, stream>>>(s.mid, hidden, w, rows, per);
    if (g_ernie_hc_prefetch && rows <= ERNIE_DEC_ROWS) {
        ernie_hc_split<24, true><<<rows, 256, 0, stream>>>(s.mixes, s.input, s.mid, hidden, b, p, q, r, g, rows,
                                                           packed);
    } else {
        ernie_hc_split<24><<<rows, 256, 0, stream>>>(s.mixes, s.input, s.mid, hidden, b, p, q, r, g, rows, packed);
    }
}
static bool ernie_mix(ernie_work &s, const void *hidden, int rows, const void *matrix, const void *bias,
                      const void *pre, const void *post, const void *res, const void *norm) {
    const int cols = post ? 24 : 4;
    const float one = 1, zero = 0;
    auto stream = ds4_current_stream();
    if (g_ernie_hc_dots) {
        if (g_ernie_hidden_bf16) {
            ernie_mix_split(s, (const ernie_bf *)hidden, rows, matrix, bias, pre, post, res, norm);
        } else {
            ernie_mix_split(s, (const float *)hidden, rows, matrix, bias, pre, post, res, norm);
        }
        return cuda_ok(cudaGetLastError(), "ERNIE mHC mix");
    }
    // Without the split dots the streams stay F32.
    const auto *h = (const float *)hidden;
    if (!cublas_ok(cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, 16384, &one,
                               (const float *)matrix, cols, h, 16384, &zero, s.mixes, cols),
                   "ERNIE mHC projection")) {
        return false;
    }
    ernie_hc_mix<<<rows, 256, 0, stream>>>(s.mixes, h, (const float *)bias, (const float *)pre,
                                           (const float *)post, (const float *)res, !post);
    ernie_hc_pre<<<dim3(rows, 16), 256, 0, stream>>>(s.input, h, s.mixes, cols);
    ernie_norm<<<rows, 256, 0, stream>>>(s.input, (const ernie_bf *)norm, 4096, 4096);
    return true;
}
// ernie_hc_post in the streams' storage type; `shared` as in the kernel.
static void ernie_post(ernie_work &s, int n, const float *shared) {
    auto stream = ds4_current_stream();
    if (g_ernie_hidden_bf16) {
        ernie_hc_post<<<dim3(n, 16), 256, 0, stream>>>((ernie_bf *)s.hidden, s.branch, s.mixes, shared);
    } else {
        ernie_hc_post<<<dim3(n, 16), 256, 0, stream>>>(s.hidden, s.branch, s.mixes, shared);
    }
}
static void ernie_streams(ernie_work &s, const ds4_ernie55_graph *g, int rows) {
    auto stream = ds4_current_stream();
    const auto *embedding = (const ernie_bf *)g->embedding->ptr;
    if (g_ernie_hidden_bf16) {
        ernie_broadcast<<<dim3(rows, 16), 256, 0, stream>>>((ernie_bf *)s.hidden, embedding);
    } else {
        ernie_broadcast<<<dim3(rows, 16), 256, 0, stream>>>(s.hidden, embedding);
    }
}
static bool ernie_vha(float *out, const float *in, const float *weights, int d, int rows, bool round) {
    const float one = 1, zero = 0;
    if (!cublas_ok(cublasSgemmStridedBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, d, 64, 64, &one, in, d, d * 64,
                                             weights, 64, 0, &zero, out, d, d * 64, rows),
                   "ERNIE head mix")) {
        return false;
    }
    if (round) {
        glmvq_round_rows<<<(rows * d * 64 + 255) / 256, 256, 0, ds4_current_stream()>>>(out, rows * d * 64);
    }
    return true;
}
// The batched GEMM packs its BF16 input with the rounding glmvq_round applies.
static bool ernie_group_gemm_rows(const ernie_gpu_layer &l, int n, int cap) {
    return l.grouped_q8 && n > 8 && cap >= 64;
}
static bool ernie_group_output(ernie_work &s, const ernie_gpu_layer &l, int n, int cap, bool packed) {
    auto stream = ds4_current_stream();
    auto *w = (const uint8_t *)l.wo_a;
    if (ernie_group_gemm_rows(l, n, cap)) {
        const int groups = std::min(8, cap / 64);
        auto *input = (ernie_bf *)(packed ? s.mixed : s.attended);
        if (!packed) {
            ernie_pack<<<n * 128, 256, 0, stream>>>(input, s.mixed, n * 32768);
        }
        if (!cublas_ok(ernie_group_gemm(g_cublas, stream, s.grouped, input, w, (ernie_bf *)s.query, n, groups),
                       "ERNIE grouped output GEMM")) {
            return false;
        }
    } else if (l.grouped_q8 && n <= 8) {
        auto *xq = (int8_t *)s.query;
        float *scales = s.idx_q;
        quantize_q8_0_f32_kernel<<<dim3(128, n * 8), 32, 0, stream>>>(xq, scales, s.mixed, 4096, 128);
        if (g_ernie_group_rows && g_ernie_x_vectors) {
            ernie_group_q8_launch<ERNIE_X_VECTORS>(s.grouped, w, xq, scales, n, stream);
        } else if (g_ernie_group_rows) {
            ernie_group_q8_launch<ERNIE_X_WORDS>(s.grouped, w, xq, scales, n, stream);
        } else if (n == 1) {
            grouped_q8_0_a_preq_warp8_kernel<<<1024, 256, 0, stream>>>(
                s.grouped, w, xq, scales, 4096, 1024, 8, 1, 128, 1);
        } else {
            grouped_q8_0_a_preq_warp8_mc_launch(s.grouped, w, xq, scales, 4096, 1024, 8, n, 128, 1, stream);
        }
    } else {
        ernie_grouped<false><<<dim3(128, n, 8), 256, 0, stream>>>(s.grouped, s.mixed, w);
    }
    return cuda_ok(cudaGetLastError(), "ERNIE grouped output");
}

/* q_up (32,768 x 1,024 Q8_0) on MMQ ran at 38 TOPS and wrote 268 MB of F32
 * per 2,048 rows, which the head norm read and wrote again. Prefill chunks
 * decode it to BF16 in the idle expert intermediate and run one BF16 GEMM
 * storing BF16 rows in the attention output, free until the attention. */
enum { ERNIE_QUP_WEIGHTS = 32768 * 1024, ERNIE_QUP_ROWS = 1024 };
static bool ernie_qup_rows(const ds4_ernie55_graph *g, const ernie_gpu_layer &l, int n, bool draft) {
    return l.qup_bf16 && !draft && n >= ERNIE_QUP_ROWS &&
           size_t(g->row_cap) * ERNIE_MID_FLOATS * sizeof(float) >= ERNIE_QUP_WEIGHTS * sizeof(ernie_bf);
}
static bool ernie_qup_bf16(ernie_work &s, const ernie_gpu_layer &l, int n) {
    auto stream = ds4_current_stream();
    auto *weights = (ernie_bf *)s.mid, *product = (ernie_bf *)s.attended, *input = product + (size_t)n * 32768;
    const float one = 1, zero = 0;
    ernie_group_weights<<<ERNIE_QUP_WEIGHTS / 256, 256, 0, stream>>>(weights, (const uint8_t *)l.q_up,
                                                                    ERNIE_QUP_WEIGHTS);
    ernie_pack<<<(n * 1024 + 255) / 256, 256, 0, stream>>>(input, s.ql, n * 1024);
    return cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, 32768, n, 1024, &one, weights, CUDA_R_16BF,
                                  1024, input, CUDA_R_16BF, 1024, &zero, product, CUDA_R_16BF, 32768,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "ERNIE q_up BF16 GEMM");
}
// HCA gates an F32 grouped product after rounding. DSA gates the raw head mix.
template <bool HCA>
static bool ernie_gated_output(ernie_work &s, const ernie_gpu_layer &l, int n) {
    constexpr int width = HCA ? 8192 : 16384;
    float *x = HCA ? s.grouped : s.mixed;
    auto stream = ds4_current_stream();
    if (g_ernie_gate_q8 && n > ERNIE_DEC_ROWS) {
        // Attention has released mid. Even a short append leaves room for
        // the MMQ tail beyond the last complete D4 block.
        const size_t bytes = size_t(n) * ERNIE_MID_FLOATS * sizeof(float);
        ernie_gate_q8<HCA><<<dim3(n, width / 512), 128, 0, stream>>>((ernie_d4 *)s.mid, x, s.gate);
        return cuda_ok(cudaGetLastError(), "ERNIE gate Q8") &&
               !ds4_mmq_q8_0_bf16_preq(l.wo, s.mid, bytes, s.branch, 4096, n, width, stream);
    }
    ernie_apply_gate<HCA><<<n * width / 256, 256, 0, stream>>>(x, s.gate, n * width);
    return ernie_q8(s.branch, l.wo, x, 4096, n, width);
}

static bool ernie_hca(ds4_ernie55_graph *g, ernie_work &s, const ernie_gpu_layer &l, int layer, int pos, int n,
                      bool draft) {
    auto stream = ds4_current_stream();
    // Prefill rows: tiled attention, then the FP32 head mix writes the
    // grouped GEMM's BF16 operand (DS4_ERNIE55_HCA_VHA=0: TF32 BLAS mix).
    const bool flash = !draft && l.hca_flash && n >= 32;
    const bool fused = l.hca_vha && ernie_group_gemm_rows(l, n, g->row_cap);
    float *down[] = {s.ql, s.kv}, *up[] = {s.query, s.gate};
    const void *down_w[] = {l.q_down, l.kv}, *up_w[] = {l.q_up, l.gate};
    const int down_m[] = {1024, 512}, up_m[] = {32768, 8192};
    if (!ernie_q8_many(down, down_w, down_m, 2, s.input, n, 4096)) {
        return false;
    }
    // NORM_FUSE: both latent norms and the kv RoPE in one launch, the query's
    // head norm and RoPE in another (decode: three fewer launches per layer).
    if (g_ernie_norm_fuse) {
        ernie_qkv_norm<<<2 * n, 256, 0, stream>>>(s.ql, (const ernie_bf *)l.q_norm, s.kv,
                                                  (const ernie_bf *)l.kv_norm, n, pos, !draft);
    } else {
        ernie_norm<<<n, 256, 0, stream>>>(s.ql, (const ernie_bf *)l.q_norm, 1024, 1024);
        ernie_norm<<<n, 256, 0, stream>>>(s.kv, (const ernie_bf *)l.kv_norm, 512, 512);
    }
    // QUERY_BF16: the tiled attention reads the BF16-valued queries as BF16, half the bytes.
    const bool query_bf16 = flash && g_ernie_query_bf16 && ernie_qup_rows(g, l, n, draft);
    if (ernie_qup_rows(g, l, n, draft)) {
        if (!ernie_qup_bf16(s, l, n) || !ernie_q8(s.gate, l.gate, s.ql, 8192, n, 1024)) {
            return false;
        }
        if (query_bf16) {
            ernie_qnorm_rope<<<n * 64, 128, 0, stream>>>((ernie_bf *)s.query, (const ernie_bf *)s.attended, pos,
                                                         !draft);
        } else {
            ernie_qnorm_rope<<<n * 64, 128, 0, stream>>>(s.query, (const ernie_bf *)s.attended, pos, !draft);
        }
    } else {
        if (!ernie_q8_many(up, up_w, up_m, 2, s.ql, n, 1024)) {
            return false;
        }
        if (g_ernie_norm_fuse) {
            ernie_qnorm_rope<<<n * 64, 128, 0, stream>>>(s.query, (const float *)s.query, pos, !draft);
        } else {
            ernie_norm<<<n * 64, 128, 0, stream>>>(s.query, nullptr, 512, 512);
            ernie_rope<<<dim3(64, n), 32, 0, stream>>>(s.query, 512, 64, pos, !draft, false);
        }
    }
    if (!g_ernie_norm_fuse) {
        ernie_rope<<<dim3(1, n), 32, 0, stream>>>(s.kv, 512, 1, pos, !draft, false);
    }
    int ring = ernie_ring(g->ctx_cap, g->row_cap);
    if (draft) {
        ernie_attention<ERNIE_DRAFT><<<dim3(64, n), 256, 0, stream>>>(s.attended, s.query, nullptr, l.sink,
                                                                      ernie_cache(g, E_DRAFT_KV, layer),
                                                                      nullptr, nullptr, s.kv, pos, n, ring);
    } else {
        if (!ernie_bf_linear(s.cmp_k, l.cmp_kv, s.input, ernie_mixed_bf16(s), s, 512, n, 4096, false) ||
            !ernie_bf_linear(s.cmp_g, l.cmp_gate, s.input, ernie_mixed_bf16(s), s, 512, n, 4096, false)) {
            return false;
        }
        auto *raw = ernie_cache(g, E_RAW, layer);
        auto *partial = (float *)ernie_cache(g, E_PARTIAL, layer);
        auto *comp = (ernie_bf *)ernie_cache(g, E_COMP, layer);
        ernie_hca_write<<<dim3(n, 2), 256, 0, stream>>>((ernie_bf *)raw, partial, s.kv, s.cmp_k, s.cmp_g,
                                                        (const float *)l.ape, pos, ring);
        int complete = (pos + n) / 128 - pos / 128;
        if (complete) {
            ernie_compress<<<complete, 256, 0, stream>>>(comp, partial, (const ernie_bf *)l.cmp_norm, pos / 128,
                                                         ring);
        }
        uint32_t per = 0;
        const uint32_t splits = l.hca_split ? ernie_hca_splits(pos, n, g->row_cap, &per) : 0;
        if (flash) {
            const ernie_hca_rows rows{uint32_t(pos), uint32_t(ring), comp, (const float *)l.sink};
            const auto *q16 = (const ernie_bf *)s.query;
            if (fused && query_bf16 && l.hca_span && rows.pos0 >= ernie_hca_span::min_pos) {
                ernie_hca_prefill<<<n, GLMVQ_FA_THREADS, ERNIE_HCA_SMEM, stream>>>(
                    (ernie_bf *)s.attended, q16, (const ernie_bf *)raw, rows);
            } else if (fused && query_bf16) {
                ernie_hca_flash<<<n, GLMVQ_FA_THREADS, ERNIE_HCA_SMEM, stream>>>(
                    (ernie_bf *)s.attended, q16, (const ernie_bf *)raw, rows);
            } else if (query_bf16) {
                ernie_hca_flash<<<n, GLMVQ_FA_THREADS, ERNIE_HCA_SMEM, stream>>>(
                    s.attended, q16, (const ernie_bf *)raw, rows);
            } else if (fused) {
                ernie_hca_flash<<<n, GLMVQ_FA_THREADS, ERNIE_HCA_SMEM, stream>>>(
                    (ernie_bf *)s.attended, s.query, (const ernie_bf *)raw, rows);
            } else {
                ernie_hca_flash<<<n, GLMVQ_FA_THREADS, ERNIE_HCA_SMEM, stream>>>(
                    s.attended, s.query, (const ernie_bf *)raw, rows);
            }
        } else if (splits >= ERNIE_HCA_SPLIT_MIN) {
            // Long decode and verify rows: the prefill tile with each row's keys
            // split over the SMs; the expert intermediate holds the splits.
            float *partial = s.mid, *stats = partial + (size_t)n * splits * GLMVQ_FA_HEADS * GLMVQ_FA_LATENT;
            const ernie_hca_rows rows{uint32_t(pos), uint32_t(ring), comp, (const float *)l.sink};
            ernie_hca_flash<<<dim3(n, splits), GLMVQ_FA_THREADS, ERNIE_HCA_SMEM, stream>>>(
                s.attended, s.query, (const ernie_bf *)raw, rows, partial, stats, per);
            l31_fa_combine<<<dim3(n, GLMVQ_FA_HEADS), GLMVQ_FA_LATENT / 2, 0, stream>>>(
                s.attended, partial, stats, splits);
        } else {
            ernie_attention<ERNIE_HCA><<<dim3(64, n), 256, 0, stream>>>(s.attended, s.query, nullptr, l.sink,
                                                                        raw, comp, nullptr, nullptr, pos, n, ring);
        }
    }
    if (fused && flash) {
        ernie_hca_vha<<<dim3(4, n), 128, 0, stream>>>((ernie_bf *)s.mixed, (const ernie_bf *)s.attended, l.vha,
                                                      pos, !draft);
    } else if (fused) {
        ernie_hca_vha<<<dim3(4, n), 128, 0, stream>>>((ernie_bf *)s.mixed, s.attended, l.vha, pos, !draft);
    } else {
        ernie_rope<<<dim3(64, n), 32, 0, stream>>>(s.attended, 512, 64, pos, !draft, true);
        if (!ernie_vha(s.mixed, s.attended, l.vha, 512, n, !ernie_group_gemm_rows(l, n, g->row_cap))) {
            return false;
        }
    }
    if (!ernie_group_output(s, l, n, g->row_cap, fused)) {
        return false;
    }
    return ernie_gated_output<true>(s, l, n);
}
static bool ernie_dsa(ds4_ernie55_graph *g, ernie_work &s, const ernie_gpu_layer &l, int layer, int pos,
                      int n) {
    auto stream = ds4_current_stream();
    // The indexer scores only past the first 2,176 positions.
    const bool scored = pos + n > 2176;
    float *down[] = {s.ql, s.kv}, *up[] = {s.query, s.gate, s.idx_q};
    const void *down_w[] = {l.mla_q_a, l.mla_kv_a}, *up_w[] = {l.mla_q_b, l.gate, l.idx_q};
    const int down_m[] = {1024, 576}, up_m[] = {16384, 16384, 8192};
    if (!ernie_q8_many(down, down_w, down_m, 2, s.input, n, 4096)) {
        return false;
    }
    ernie_norm<<<n, 256, 0, stream>>>(s.ql, (const ernie_bf *)l.mla_q_norm, 1024, 1024);
    ernie_norm<<<n, 128, 0, stream>>>(s.kv, (const ernie_bf *)l.mla_kv_norm, 512, 576);
    if (!ernie_q8_many(up, up_w, up_m, scored ? 3 : 2, s.ql, n, 1024) ||
        !ernie_bf_linear(s.idx_k, l.idx_k, s.input, ernie_mixed_bf16(s), s, 128, n, 4096, true)) {
        return false;
    }
    ernie_rope<<<dim3(64, n), 32, 0, stream>>>(s.query, 256, 64, pos, false, false);
    ernie_rope<<<dim3(1, n), 32, 0, stream>>>(s.kv, 576, 1, pos, false, false);
    auto *keys = ernie_cache(g, E_INDEX, layer), *latent = ernie_cache(g, E_MLA, layer);
    ernie_mla_store<<<n, 128, 0, stream>>>(latent, s.kv, pos);
    ernie_index_prepare<true><<<dim3(1, n), 128, 0, stream>>>(s.idx_k, keys, (const ernie_bf *)l.idx_norm,
                                                              (const ernie_bf *)l.idx_norm_bias, pos);
    if (scored) {
        if (!ernie_bf_linear(s.idx_w, l.idx_weights, s.input, ernie_mixed_bf16(s), s, 64, n, 4096, true)) {
            return false;
        }
        // Rows score on FP8 tensor cores: the query codes and folded weights
        // sit in the packed operand, free until the MLA projection.
        const bool fp8 = l.index_fp8;
        auto *codes = (uint8_t *)s.packed;
        auto *wq = (float *)(codes + (size_t)g->row_cap * 8192);
        ernie_index_prepare<false><<<dim3(64, n), 128, 0, stream>>>(s.idx_q, fp8 ? codes : nullptr, nullptr,
                                                                    nullptr, pos, s.idx_w, wq);
        const int stride = l.score_stride ? pos + n - 128 : g->ctx_cap;
        const uint64_t dedicated = ernie_score_elems(g->ctx_cap, g->row_cap);
        const bool tiled = l.score_mid && fp8 && l.score_stride && n > ERNIE_DEC_ROWS && stride >= 32768;
        const int tile = tiled ? std::min(n, (int)ernie_gb10_score_tile(stride)) : n;
        // Long streamed tiles can exceed the dedicated buffer. The expert intermediate is idle here.
        const uint64_t mid = tiled && (uint64_t)tile * stride > dedicated
            ? ernie_mid_score_room(g->row_cap, dedicated) : 0;
        auto *scores = mid ? s.mid : (float *)g->scores->ptr;
        const int score_rows = std::min<uint64_t>(tile, (mid ? mid : dedicated) / stride);
        for (int t = std::max(0, 2176 - pos); t < n; t += score_rows) {
            int count = std::min(n - t, score_rows), candidates = pos + t + count - 128;
            const float *q = s.idx_q + t * 8192, *weights = s.idx_w + t * 64;
            if (fp8) {
                cudaError_t rc = ernie_score_launch<4>(scores, codes + (size_t)t * 8192, wq + t * 64, keys, count,
                                                       pos + t - 128, candidates, stride, g_cuda_sm_count, stream);
                if (!cuda_ok(rc, "ERNIE FP8 index scores")) { return false; }
            } else if (l.index_mma) {
                const uint32_t last = pos + t - 128;
                cudaError_t rc = count == 1
                    ? ax_score_launch<1, true>(scores, q, weights, keys, count, last, candidates, stride,
                                               g->ctx_cap, false, g_cuda_sm_count, stream)
                    : ax_score_launch<4, true>(scores, q, weights, keys, count, last, candidates, stride,
                                               g->ctx_cap, false, g_cuda_sm_count, stream);
                if (!cuda_ok(rc, "ERNIE index scores")) { return false; }
            } else {
                ernie_index_scores<<<dim3((candidates + 7) / 8, count), 256, 0, stream>>>(
                    scores, q, weights, keys, pos + t, candidates, stride);
            }
            // Decode and verify rows split over CTAs, their scratch in the
            // expert intermediate.
            const uint32_t parts = l.topk_wide ? ernie_topk_parts(n, candidates) : 1;
            if (parts > 1) {
                cudaError_t rc = axk2_topk_wide<2048>((uint32_t *)s.selected + t * 2048, scores, count, candidates,
                                                      stride, (uint32_t *)s.mid, parts, stream);
                if (!cuda_ok(rc, "ERNIE split top-k")) { return false; }
            } else {
                axk2_topk_kernel<2048><<<count, AXK2_TOPK_THREADS, 0, stream>>>(
                    (uint32_t *)s.selected + t * 2048, scores, candidates, stride);
            }
        }
    }
    // The expert intermediate is free throughout sparse attention.
    const bool project = l.mla_proj && n >= 32 &&
        size_t(g->row_cap) * 20480 * sizeof(float) >= ERNIE_MLA_WEIGHTS * sizeof(ernie_bf);
    auto *weights = (ernie_bf *)s.mid;
    auto *q8 = (const uint8_t *)l.mla_kv_b;
    if (project) {
        ernie_group_weights<<<ERNIE_MLA_WEIGHTS / 256, 256, 0, stream>>>(weights, q8, ERNIE_MLA_WEIGHTS);
        if (!cublas_ok(ernie_mla_gemm<false>(g_cublas, stream, s.mixed, s.query, (ernie_bf *)s.packed,
                                            weights, n), "ERNIE MLA key projection")) {
            return false;
        }
    } else {
        if (g_ernie_mla_rows) {
            ernie_absorb_rows<<<dim3(64, 4), 128, 0, stream>>>(s.mixed, s.query, q8, n);
        } else {
            ernie_absorb<<<dim3(64, n, 4), 128, 0, stream>>>(s.mixed, s.query, q8);
        }
    }
    if (l.mla_full && n >= 32 && pos >= int(ERNIE_FA_FULL)) {
        const ernie_fa_cache cache{latent, (const ernie_bf *)l.mla_sink};
        ax_fa_kernel<float, ax_fa_keys::ernie_full><<<n, GLMVQ_FA_THREADS, ERNIE_FA_SMEM, stream>>>(
            s.attended, nullptr, nullptr, s.query, s.mixed, cache, nullptr, nullptr, s.selected,
            pos, UINT32_MAX, .0625f);
    } else if (l.mla_flash && n >= 32) {
        const ernie_fa_cache cache{latent, (const ernie_bf *)l.mla_sink};
        ax_fa_kernel<float, ax_fa_keys::ernie><<<n, GLMVQ_FA_THREADS, ERNIE_FA_SMEM, stream>>>(
            s.attended, nullptr, nullptr, s.query, s.mixed, cache, nullptr, nullptr, s.selected,
            pos, UINT32_MAX, .0625f);
    } else if (l.mla_split) {
        // The expert intermediate holds each split's unnormalized O, max and sum.
        uint32_t per;
        const uint32_t splits = ernie_fa_splits(pos, n, g->row_cap, &per);
        float *partial = splits > 1 ? s.mid : nullptr;
        float *stats = partial ? partial + (size_t)n * splits * GLMVQ_FA_HEADS * GLMVQ_FA_LATENT : nullptr;
        const ernie_fa_cache cache{latent, (const ernie_bf *)l.mla_sink};
        ax_fa_kernel<float, ax_fa_keys::ernie><<<dim3(n, splits), GLMVQ_FA_THREADS, ERNIE_FA_SMEM, stream>>>(
            s.attended, partial, stats, s.query, s.mixed, cache, nullptr, nullptr,
            s.selected, pos, splits > 1 ? per : UINT32_MAX, .0625f);
        if (splits > 1) {
            l31_fa_combine<<<dim3(n, GLMVQ_FA_HEADS), GLMVQ_FA_LATENT / 2, 0, stream>>>(s.attended, partial,
                                                                                       stats, splits);
        }
    } else {
        ernie_attention<ERNIE_MLA><<<dim3(64, n), 256, 0, stream>>>(s.attended, s.mixed, s.query, l.mla_sink,
                                                                    latent, nullptr, (const uint32_t *)s.selected,
                                                                    nullptr, pos, n, 1);
    }
    if (project) {
        if (!cublas_ok(ernie_mla_gemm<true>(g_cublas, stream, s.query, s.attended, (ernie_bf *)s.mixed,
                                           weights, n), "ERNIE MLA value projection")) {
            return false;
        }
    } else {
        if (g_ernie_mla_rows) {
            ernie_value_rows<<<dim3(64, 256 / ERNIE_MLA_CHUNK), 256, 0, stream>>>(s.query, s.attended, q8, n);
        } else {
            ernie_grouped<true><<<dim3(32, n, 64), 256, 0, stream>>>(s.query, s.attended, q8);
        }
    }
    if (!ernie_vha(s.mixed, s.query, l.vha, 256, n, false)) {
        return false;
    }
    return ernie_gated_output<false>(s, l, n);
}
static bool ernie_moe_tensor(ernie_work &s, const ernie_gpu_layer &l, int n, cudaStream_t stream) {
    const int pairs = n * ERNIE_USED, capacity = ERNIE_EXPERTS + pairs / MW_BT;
    // Attention has released query/grouped/attended/idx_q before the FFN.
    auto *items = (mw_item *)s.query;
    auto *count = (uint32_t *)s.grouped, *tokens = count + 1, *inverse = tokens + pairs;
    auto *input = (uint8_t *)s.attended, *mid = input + n * 2048;
    float *scale = s.idx_q, *midscale = scale + n * 16;
    auto *gate = (ernie_bf *)s.mid, *up = gate + (size_t)pairs * 2048, *down = (ernie_bf *)s.down;
    const auto *book = (const uint8_t *)l.book, *book8 = (const uint8_t *)l.book8;
    mw_routed_items<ERNIE_EXPERTS, ERNIE_USED, 2048, 2048><<<1, ERNIE_EXPERTS, 0, stream>>>(items, capacity, count, tokens, inverse,
                                                     (const int *)s.ids, l.expert, pairs);
    mw_quant<<<n * 2, 256, 0, stream>>>(input, scale, s.latent, n * 16);
    const int blocks = g_cuda_sm_count;
    for (int proj = 0; proj < 2; proj++) {
        mw_kernel<GLMVQ_MMA_GATE, true, mw_device_count><<<blocks, MW_THREADS, mw_bytes<true>(), stream>>>(
            items + proj * capacity, {count}, book, book8, input, scale, tokens, proj ? up : gate, nullptr,
            2048, 2048);
    }
    mw_swiglu_quant<GLMVQ_CLAMP_SOFTCAP>
        <<<pairs * 2, 256, 0, stream>>>(mid, midscale, gate, up, 2048, pairs, 0.f);
    mw_kernel<GLMVQ_MMA_DOWN, true, mw_device_count><<<blocks, MW_THREADS, mw_bytes<true>(), stream>>>(
        items + 2 * capacity, {count}, book, book8, mid, midscale, tokens, nullptr, down, 2048, 2048);
    ernie_moe_gather<<<dim3(n, 8), 256, 0, stream>>>(s.latent, down, inverse, s.probs);
    return cuda_ok(cudaGetLastError(), "ERNIE routed tensor cores");
}

static bool ernie_ffn(ernie_work &s, const ernie_gpu_layer &l, int n, bool dense) {
    auto stream = ds4_current_stream();
    int ffn = dense ? 14336 : 2048, count = n * ffn;
    float *out[] = {s.shared_gate, s.shared_up, s.latent};
    const void *w[] = {dense ? l.dense_gate : l.sh_gate, dense ? l.dense_up : l.sh_up, l.fc1};
    const int m[] = {ffn, ffn, 2048};
    if (!ernie_q8_many(out, w, m, dense ? 2 : 3, s.input, n, 4096)) {
        return false;
    }
    glmvq_swiglu<float, GLMVQ_CLAMP_SOFTCAP>
        <<<(count + 255) / 256, 256, 0, stream>>>(s.shared_gate, s.shared_up, s.shared_gate, count, 0.f);
    if (dense) {
        return ernie_q8(s.branch, l.dense_down, s.shared_gate, 4096, n, ffn);
    }
    if (!ernie_q8(s.shared_up, l.sh_down, s.shared_gate, 4096, n, ffn) ||
        !ernie_bf_linear(s.router0, l.router0, s.input, ernie_mixed_bf16(s), s, 512, n, 4096, false) ||
        !ernie_bf_linear(s.router1, l.router1, s.input, ernie_mixed_bf16(s), s, 512, n, 4096, false)) {
        return false;
    }
    const auto route = g_ernie_router_warp ? ernie_router<true> : ernie_router<false>;
    route<<<n, ERNIE_EXPERTS, 0, stream>>>((int *)s.ids, s.probs, s.router0, s.router1, (const float *)l.bias,
                                          (const float *)l.scale);
    const bool tensor = l.tensor_experts && n >= 32;
    if (tensor) {
        if (!ernie_moe_tensor(s, l, n, stream)) {
            return false;
        }
    } else if (l.decode_experts && n <= ERNIE_DEC_ROWS) {
        const unsigned grid = ernie_decode_grid(n, g_cuda_sm_count);
        // Two or three rows (DSpark-2's proposal and verify) interleave experts,
        // so each task opens new DRAM pages: asking L2 for the next task's rows
        // hides that latency (+0.5%). One row streams each expert in order and
        // only pays for the requests; four rows measured -0.4%.
        const uint32_t ahead = g_ernie_expert_prefetch && n > 1 && n <= 3 ? 1 : 0;
        ernie_decode_gu<<<grid, ERNIE_DEC_WARPS * 32, ERNIE_DEC_GU_SMEM, stream>>>(
            l.expert, (const int *)s.ids, s.latent, s.mid, (const uint4 *)l.book, (const uint4 *)l.book8, n, ahead);
        ernie_decode_down<<<grid, ERNIE_DEC_WARPS * 32, ERNIE_DEC_DOWN_SMEM, stream>>>(
            l.expert, (const int *)s.ids, s.mid, s.down, (const uint4 *)l.book, (const uint4 *)l.book8, n, ahead);
    } else {
        dim3 grid(ernie_expert_tiles(n, l.verify_grid), n * ERNIE_USED);
        ernie_experts<false><<<grid, 256, 71680, stream>>>(l.expert, (const int *)s.ids, s.latent, s.mid,
                                                           (const uint4 *)l.book, (const uint4 *)l.book8);
        ernie_experts<true><<<grid, 256, 71680, stream>>>(l.expert, (const int *)s.ids, s.mid, s.down,
                                                          (const uint4 *)l.book, (const uint4 *)l.book8);
    }

    const auto *norm = (const ernie_bf *)l.lat_norm;
    if (g_ernie_latent_norm && n <= ERNIE_DEC_ROWS) {
        ernie_latent_norm<<<n, ERNIE_LAT_THREADS, 0, stream>>>(s.latent, norm, s.down, s.probs);
    } else {
        // The tensor path already reduced its pairs in the gather.
        if (!tensor) {
            ernie_reduce<<<dim3(n, 8), 256, 0, stream>>>(s.latent, s.down, s.probs);
        }
        ernie_norm<<<n, 256, 0, stream>>>(s.latent, norm, 2048, 2048);
    }
    if (!ernie_q8(s.branch, l.fc2, s.latent, 4096, n, 2048)) {
        return false;
    }
    if (!g_ernie_post_add) {
        ernie_add<<<16 * n, 256, 0, stream>>>(s.branch, s.shared_up, n * 4096);
    }
    return true;
}
static bool ernie_block(ds4_ernie55_graph *g, ernie_work &s, const ernie_gpu_layer &l, int il, int pos, int n) {
    if (!ernie_mix(s, s.hidden, n, l.att_mix, l.att_bias, l.att_pre, l.att_post, l.att_res, l.attn_norm)) {
        return false;
    }
    bool draft = il >= ERNIE_LAYERS;
    bool ok = il && il % 7 == 0 && !draft
                  ? ernie_dsa(g, s, l, il / 7 - 1, pos, n)
                  : ernie_hca(g, s, l, draft ? il - ERNIE_LAYERS : il - il / 7, pos, n, draft);
    if (!ok) {
        return false;
    }
    ernie_post(s, n, nullptr);
    if (!ernie_mix(s, s.hidden, n, l.ff_mix, l.ff_bias, l.ff_pre, l.ff_post, l.ff_res, l.ffn_norm) ||
        !ernie_ffn(s, l, n, !il)) {
        return false;
    }
    // MoE blocks (all but layer 0) still owe the shared expert's output.
    ernie_post(s, n, il && g_ernie_post_add ? s.shared_up : nullptr);
    return true;
}
extern "C" int ds4_gpu_ernie55_forward(ds4_ernie55_graph *g, const ernie_device_model *w, uint32_t pos,
                                       uint32_t rows, uint32_t head_rows) {
    if (!w || !rows || rows > g->row_cap || pos > g->ctx_cap - rows || head_rows > rows) {
        return 0;
    }
    ernie_work s = ernie_workspace(g);
    auto stream = ds4_current_stream();
    if (!cublas_ok(cublasSetStream(g_cublas, stream), "ERNIE stream")) {
        return 0;
    }
    ernie_streams(s, g, rows);
    for (int il = 0; il < ERNIE_LAYERS; il++) {
        if (!ernie_block(g, s, w->layer[il], il, pos, rows)) {
            return 0;
        }
        if (g->draft && il >= 39 && il <= 41) {
            if (g_ernie_hidden_bf16) {
                ernie_aux<<<dim3(rows, 16), 256, 0, stream>>>(s.aux, (const ernie_bf *)s.hidden, il - 39);
            } else {
                ernie_aux<<<dim3(rows, 16), 256, 0, stream>>>(s.aux, s.hidden, il - 39);
            }
        }
    }
    if (g->draft) {
        if (!ernie_q8(s.input, w->feature, s.aux, 4096, rows, 12288)) {
            return 0;
        }
        ernie_norm<<<rows, 256, 0, stream>>>(s.input, (const ernie_bf *)w->feature_norm, 4096, 4096);
        for (int i = 0; i < 3; i++) {
            const auto &l = w->layer[ERNIE_LAYERS + i];
            if (!ernie_q8(s.kv, l.kv, s.input, 512, rows, 4096)) {
                return 0;
            }
            ernie_norm<<<rows, 256, 0, stream>>>(s.kv, (const ernie_bf *)l.kv_norm, 512, 512);
            ernie_rope<<<dim3(1, rows), 32, 0, stream>>>(s.kv, 512, 1, pos, false, false);
            ernie_hca_write<<<dim3(rows, 2), 256, 0, stream>>>((ernie_bf *)ernie_cache(g, E_DRAFT_KV, i),
                                                               nullptr, s.kv, nullptr, nullptr, nullptr, pos,
                                                               ernie_ring(g->ctx_cap, g->row_cap));
        }
    }
    if (head_rows) {
        float *logits = (float *)g->logits->ptr;
        if (!ernie_mix(s, ernie_hidden(s, rows - head_rows), head_rows, w->head_mix, w->head_bias,
                       w->head_scale, nullptr, nullptr, w->final_norm) ||
            !ernie_q8(logits, w->lm, s.input, 201216, head_rows, 4096, false)) {
            return 0;
        }
        ernie_multimax<<<(head_rows * 201216 + 255) / 256, 256, 0, stream>>>(
            logits, (const ernie_bf *)w->mm_range, (const ernie_bf *)w->mm_ts, head_rows * 201216);
    }
    return cuda_ok(cudaGetLastError(), "ERNIE forward");
}

/* Each row predicts one more token after the supplied anchor. Markov W1 is a
 * column lookup and the previous choice stays on device through the block. */
__global__ void ernie_markov_embed(float *embedding, const ernie_bf *w1, const int *previous) {
    int d = threadIdx.x;
    embedding[d] = float(w1[(size_t)d * 201216 + *previous]);
}
__global__ void ernie_first(int *ids, int first) { *ids = first; }
extern "C" int ds4_gpu_ernie55_propose(ds4_ernie55_graph *g, const ernie_device_model *w, uint32_t pos,
                                       int first, int *tokens, uint32_t n) {
    constexpr int vocab = 201216;
    // Anchor-as-first DSpark has one query row per proposal, including the anchor.
    if (!g->draft || n < 2 || n > 8 || n > g->row_cap || pos > g->ctx_cap || n > g->ctx_cap - pos) {
        return 0;
    }
    const int block = (int)n - 1;
    ernie_work s = ernie_workspace(g);
    auto stream = ds4_current_stream();
    if (!cublas_ok(cublasSetStream(g_cublas, stream), "ERNIE draft stream")) {
        return 0;
    }
    ernie_streams(s, g, block);
    for (int i = 0; i < 3; i++) {
        if (!ernie_block(g, s, w->layer[ERNIE_LAYERS + i], ERNIE_LAYERS + i, pos, block)) {
            return 0;
        }
    }
    float *base = (float *)g->logits->ptr, *step = base + 7 * vocab;
    if (!ernie_mix(s, s.hidden, block, w->draft_head_mix, w->draft_head_bias, w->draft_head_scale, nullptr,
                   nullptr, w->draft_norm) ||
        !ernie_q8(base, w->lm, s.input, vocab, block, 4096, false)) {
        return 0;
    }
    auto *ids = (int *)s.selected;
    const auto *markov2 = (const uint8_t *)w->markov2;
    const bool staged = g_ernie_markov_rows && !((uintptr_t)markov2 % 16);
    const unsigned blocks = (vocab + ERNIE_MARKOV_WARPS - 1) / ERNIE_MARKOV_WARPS, threads = ERNIE_MARKOV_WARPS * 32;
    ernie_first<<<1, 1, 0, stream>>>(ids, first);
    for (unsigned i = 0; i < n - 1; i++) {
        ernie_markov_embed<<<1, 256, 0, stream>>>(s.ql, (const ernie_bf *)w->markov1, ids + i);
        if (staged) {
            ernie_markov_logits<ERNIE_ROW_STAGED><<<blocks, threads, 0, stream>>>(step, base + (size_t)i * vocab,
                                                                                 s.ql, markov2, vocab);
        } else {
            ernie_markov_logits<ERNIE_ROW_DIRECT><<<blocks, threads, 0, stream>>>(step, base + (size_t)i * vocab,
                                                                                 s.ql, markov2, vocab);
        }
        ernie_multimax<<<(vocab + 255) / 256, 256, 0, stream>>>(step, (const ernie_bf *)w->mm_range,
                                                                (const ernie_bf *)w->mm_ts, vocab);
        argmax_rows_kernel<<<1, 1024, 0, stream>>>(ids + i + 1, step, vocab, 1);
    }
    return cuda_ok(cudaMemcpyAsync(tokens, ids, n * sizeof(int), cudaMemcpyDeviceToHost, stream),
                   "ERNIE proposal read") &&
           cuda_ok(cudaStreamSynchronize(stream), "ERNIE proposal");
}
extern "C" int ds4_gpu_ernie55_targets(ds4_ernie55_graph *g, int *out, uint32_t n) {
    auto *ids = (int *)ernie_workspace(g).selected;
    auto stream = ds4_current_stream();
    argmax_rows_kernel<<<n, 1024, 0, stream>>>(ids, (const float *)g->logits->ptr, 201216, n);
    return cuda_ok(cudaMemcpyAsync(out, ids, n * sizeof(int), cudaMemcpyDeviceToHost, stream),
                   "ERNIE target read") &&
           cuda_ok(cudaStreamSynchronize(stream), "ERNIE verify");
}
