/* Included by ds4_cuda.cu. NemoChonk-Flash graph: one layer-major path for
 * every width, a decode token being a chunk of one row.
 *
 *   per sublayer   x = norm(read(streams))
 *     M  GDP       Q4_K q|k|v|gate -> conv, gates -> state walk -> Q4_K out
 *     *  DSA       Q4_K q, BF16 k|v and index key -> FP8 caches -> attend
 *     E  MoE       routed from the shortcut read before the mixer's write
 *     -  dense     Q4_K w1 -> act -> Q4_K w2
 *   write(streams, update)                                                */
#include "ds4_nemochonk.h"
#include "cuda/nemochonk_kernels.cuh"
#include "cuda/nemochonk_flash.cuh"
#include "native/mapped_rows.h"
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <linux/magic.h>
#include <mutex>
#include <string>
#include <sys/vfs.h>
#include <unistd.h>
#include <vector>

struct nemo_gpu_layer {
#define NEMO_POINTER(f, name, type, bytes) const uint8_t *f;
    NEMO_MIXER(NEMO_POINTER)
    NEMO_GDP_SPANS(NEMO_POINTER)
    NEMO_DSA_SPANS(NEMO_POINTER)
    NEMO_FFN(NEMO_POINTER)
    NEMO_DENSE(NEMO_POINTER)
    NEMO_SHORTCUT(NEMO_POINTER)
    NEMO_MOE(NEMO_POINTER)
    NEMO_RESIDUAL(NEMO_POINTER)
#undef NEMO_POINTER
    const nemo::expert *expert;
    nemo::mix read, gain, keep, ffn_read, ffn_gain, ffn_keep, shortcut;
    uint32_t dq_type, down_type; // Q4_K in the trunk, Q8_0 in the MTP block
};

struct nemo_gpu_weights {
    nemo_gpu_layer layer[NEMO_ALL];
    ds4_gpu_tensor *table;
    const uint8_t *output;
    const nemo::bf *norm, *me, *mh, *mn;
    const uint8_t *linear;
    nemo::mix readout;
    mutable std::once_flag q4p_once;
    mutable bool q4p_fit;
};

enum nemo_mix_kind { NEMO_MIX_READ, NEMO_MIX_GAIN, NEMO_MIX_KEEP };

static float nemo_bf(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&v, &u, sizeof(v));
    return v;
}

// read: sigmoid; gain: 2 sigmoid; keep: 1 - 0.1 sigmoid(-x). Each rounded to BF16.
static nemo::mix nemo_mix(const void *map, nemo_span span, nemo_mix_kind kind) {
    nemo::mix m{};
    if (!span.bytes) { return m; }
    const auto *logit = (const nemo::bf *)((const uint8_t *)map + span.offset);
    for (unsigned s = 0; s < nemo::STREAMS; s++) {
        const float x = float(logit[s]), sig = 1.f / (1.f + expf(-x));
        m.f[s] = nemo_bf(kind == NEMO_MIX_READ ? sig : kind == NEMO_MIX_GAIN ? 2.f * sig : 1.f - 0.1f * (1.f - sig));
    }
    return m;
}

extern "C" void ds4_gpu_nemochonk_unbind(nemo_gpu_weights *w) {
    if (!w) { return; }
    ds4_gpu_tensor_free(w->table);
    delete w;
}

extern "C" nemo_gpu_weights *ds4_gpu_nemochonk_bind(const void *map, uint64_t size, const nemo_weights *host) {
    if (!host || !host->valid) { return nullptr; }
    auto *w = new (std::nothrow) nemo_gpu_weights{};
    if (!w) { return nullptr; }
    bool ok = true;
    // Absent spans (another sublayer kind's) stay null.
    auto get = [&](nemo_span s) -> const uint8_t * {
        if (!s.bytes) { return nullptr; }
        const auto *p = s.offset <= size && s.bytes <= size - s.offset
                            ? (const uint8_t *)cuda_model_range_ptr(map, s.offset, s.bytes, "NemoChonk weight")
                            : nullptr;
        ok = ok && p;
        return p;
    };
    w->output = get(host->output);
    if (host->mtp) {
        w->linear = get(host->mtp_linear);
        w->me = (const nemo::bf *)get(host->mtp_norm_e);
        w->mh = (const nemo::bf *)get(host->mtp_norm_h);
        w->mn = (const nemo::bf *)get(host->mtp_norm);
    }
    w->norm = (const nemo::bf *)get(host->norm);
    w->readout = nemo_mix(map, host->readout, NEMO_MIX_READ);
    const unsigned layers = NEMO_SUBLAYERS + (host->mtp ? 1 : 0);
    w->table = ds4_gpu_tensor_alloc((uint64_t)layers * NEMO_EXPERTS * sizeof(nemo::expert));
    ok = ok && w->table;

    for (unsigned i = 0; i < layers && ok; i++) {
        const nemo_layer &l = host->layer[i];
        nemo_gpu_layer &g = w->layer[i];
#define NEMO_GET(f, name, type, bytes) g.f = get(l.f);
        NEMO_MIXER(NEMO_GET)
        NEMO_GDP_SPANS(NEMO_GET)
        NEMO_DSA_SPANS(NEMO_GET)
        NEMO_FFN(NEMO_GET)
        NEMO_DENSE(NEMO_GET)
        NEMO_SHORTCUT(NEMO_GET)
        NEMO_MOE(NEMO_GET)
        NEMO_RESIDUAL(NEMO_GET)
#undef NEMO_GET
        g.read = nemo_mix(map, l.ar, NEMO_MIX_READ);
        g.gain = nemo_mix(map, l.aw, NEMO_MIX_GAIN);
        g.keep = nemo_mix(map, l.ak, NEMO_MIX_KEEP);
        g.ffn_read = nemo_mix(map, l.fr, NEMO_MIX_READ);
        g.ffn_gain = nemo_mix(map, l.fw, NEMO_MIX_GAIN);
        g.ffn_keep = nemo_mix(map, l.fk, NEMO_MIX_KEEP);
        g.shortcut = nemo_mix(map, l.sr, NEMO_MIX_READ);
        g.dq_type = l.dq.type;
        g.down_type = l.down.type;
        if (!nemo_has_moe(i)) { continue; }

        std::vector<nemo::expert> table(NEMO_EXPERTS);
        for (unsigned e = 0; e < NEMO_EXPERTS; e++) {
            for (unsigned p = 0; p < 4; p++) { table[e].slot[p] = get(l.expert[e][p]); }
        }
        const uint64_t at = (uint64_t)i * NEMO_EXPERTS * sizeof(nemo::expert);
        g.expert = (const nemo::expert *)((const uint8_t *)w->table->ptr + at);
        ok = ok && ds4_gpu_tensor_write(w->table, at, table.data(), NEMO_EXPERTS * sizeof(nemo::expert));
    }
    if (!ok) {
        ds4_gpu_nemochonk_unbind(w);
        return nullptr;
    }
    return w;
}

// Chunk rows: each field holds `cap` rows.
struct nemo_view {
#define NEMO_FIELD(field, bytes) uint8_t *field;
    NEMO_ROW_BYTES(NEMO_FIELD)
#undef NEMO_FIELD
};

static nemo_view nemo_view_of(const nemo_gpu_graph *g) {
    nemo_view v{};
    auto *p = (uint8_t *)g->work->ptr;
#define NEMO_SLICE(field, bytes) v.field = p; p += ((uint64_t)g->cap * (bytes) + 63) / 64 * 64;
    NEMO_ROW_BYTES(NEMO_SLICE)
#undef NEMO_SLICE
    return v;
}

extern "C" void ds4_gpu_nemochonk_free(nemo_gpu_graph *g) {
    if (!g) { return; }
    if (g->fd != -1) { close(g->fd); }
    ds4_gpu_tensor_free(g->keys);
    ds4_gpu_tensor_free(g->pool);
    ds4_gpu_tensor_free(g->gdp);
    ds4_gpu_tensor_free(g->draft_keys);
    ds4_gpu_tensor_free(g->draft_kv);
    ds4_gpu_tensor_free(g->cuts);
    if (!g->borrowed) {
        for (ds4_gpu_tensor *t : {g->work, g->att, g->scores, g->items, g->embed, g->logits, g->cold}) {
            ds4_gpu_tensor_free(t);
        }
        delete[] g->host_embed;
        delete[] g->host_cold;
        delete[] g->host_selected;
    }
    delete g;
}

extern "C" void ds4_gpu_nemochonk_reset(nemo_gpu_graph *g) {
    if (!g) { return; }
    g->position = 0;
    g->media = false;
    g->trial_n = 0;
    (void)cudaMemset(g->gdp->ptr, 0, nemo_gdp_bytes());
}

extern "C" nemo_gpu_graph *ds4_gpu_nemochonk_create(uint32_t ctx, uint32_t cap, const char *dir,
                                                      const nemo_gpu_graph *owner, const nemo_weights *weights) {
    const bool mtp = weights && weights->mtp;
    if (owner && (owner->ctx != ctx || owner->cap != cap)) { return nullptr; }
    if (!ctx || ctx > NEMO_CTX || !cap || cap > ctx || cap > NEMO_MAX_CHUNK) { return nullptr; }
    auto *g = new (std::nothrow) nemo_gpu_graph{};
    if (!g) { return nullptr; }
    g->fd = -1;
    g->ctx = ctx;
    g->cap = cap;
    g->hot = nemo_hot_rows(ctx);
    const uint64_t cold = nemo_cold_bytes(ctx, cap);

    // K/V rows older than the ring live in an unlinked file on disk.
    if (cold) {
        const uint64_t bytes = (uint64_t)NEMO_DSA * ctx * NEMO_KV;
        std::string pattern = std::string(dir && *dir ? dir : "") + "/nemochonk-kv-XXXXXX";
        struct statfs fs;
        g->fd = dir && *dir ? mkstemp(pattern.data()) : -1;
        if (g->fd < 0 || unlink(pattern.c_str()) != 0 || fstatfs(g->fd, &fs) != 0 || fs.f_type == TMPFS_MAGIC ||
            fs.f_type == RAMFS_MAGIC || posix_fallocate(g->fd, 0, (off_t)bytes) != 0) {
            fprintf(stderr, "ds4: NemoChonk needs %llu bytes of disk-backed spill space in %s\n",
                    (unsigned long long)bytes, dir ? dir : "(no directory)");
            ds4_gpu_nemochonk_free(g);
            return nullptr;
        }
        (void)posix_fadvise(g->fd, 0, 0, POSIX_FADV_RANDOM);
    }
    g->keys = ds4_gpu_tensor_alloc((uint64_t)NEMO_DSA * ctx * NEMO_KEY);
    g->pool = ds4_gpu_tensor_alloc((uint64_t)NEMO_DSA * g->hot * NEMO_KV);
    g->gdp = ds4_gpu_tensor_alloc(mtp ? nemo_draft_state() : nemo_gdp_bytes());
    if (mtp) {
        g->draft_keys = ds4_gpu_tensor_alloc((uint64_t)ctx * NEMO_KEY);
        g->draft_kv = ds4_gpu_tensor_alloc((uint64_t)ctx * NEMO_DRAFT_KV);
        g->cuts = ds4_gpu_tensor_alloc((NEMO_VERIFY - 1) * nemo_draft_state());
    }
    // The scheduler completes a forward before switching banks.
    g->borrowed = owner != nullptr;
    if (owner) {
        g->work = owner->work;
        g->att = owner->att;
        g->scores = owner->scores;
        g->items = owner->items;
        g->embed = owner->embed;
        g->logits = owner->logits;
        g->cold = owner->cold;
        g->host_embed = owner->host_embed;
        g->host_cold = owner->host_cold;
        g->host_selected = owner->host_selected;
    } else {
        if (cold) {
            g->cold = ds4_gpu_tensor_alloc(cold);
            g->host_cold = new (std::nothrow) uint8_t[nemo_cold_tile(cap)];
            g->host_selected = new (std::nothrow) uint32_t[(size_t)NEMO_ATT_ROWS * NEMO_TOPK];
        }
        g->work = ds4_gpu_tensor_alloc(nemo_work_bytes(cap));
        g->att = ds4_gpu_tensor_alloc(nemo_att_bytes(cap));
        g->scores = ds4_gpu_tensor_alloc(nemo_score_bytes(ctx));
        g->items = ds4_gpu_tensor_alloc(nemo_item_bytes(cap));
        g->embed = ds4_gpu_tensor_alloc((uint64_t)cap * NEMO_H * sizeof(uint16_t));
        g->logits = ds4_gpu_tensor_alloc((mtp ? NEMO_VERIFY : 1) * NEMO_VOCAB * sizeof(float));
        g->host_embed = new (std::nothrow) uint16_t[(size_t)cap * NEMO_H];
    }
    const bool ok = (!mtp || (g->draft_keys && g->draft_kv && g->cuts)) && g->keys && g->pool && g->gdp && g->work && g->att && g->scores && g->items && g->embed &&
                    g->logits && g->host_embed && (!cold || (g->cold && g->host_cold && g->host_selected));
    if (!ok) {
        ds4_gpu_nemochonk_free(g);
        return nullptr;
    }
    ds4_gpu_nemochonk_reset(g);
    return g;
}

static bool nemo_file(int fd, bool store, uint8_t *bytes, size_t count, off_t offset) {
    while (count) {
        const ssize_t n = store ? pwrite(fd, bytes, count, offset) : pread(fd, bytes, count, offset);
        if (n < 0 && errno == EINTR) { continue; }
        if (n <= 0) { return false; }
        bytes += n;
        count -= n;
        offset += n;
    }
    return true;
}

static off_t nemo_file_at(const nemo_gpu_graph *g, unsigned layer, unsigned position) {
    return ((off_t)layer * g->ctx + position) * NEMO_KV;
}

/* A rewind from `old` to `keep` needs ring rows (keep - hot, keep); those in
 * [keep - hot, old - hot) were overwritten and come back from the file. */
static bool nemo_rewind_ring(nemo_gpu_graph *g, unsigned layer, uint32_t old, uint32_t keep) {
    uint32_t start = keep > g->hot ? keep - g->hot : 0, end = old > g->hot ? old - g->hot : 0;
    end = std::min(end, keep);
    while (start < end) {
        const uint32_t slot = start % g->hot, n = std::min({g->hot - slot, end - start, (uint32_t)NEMO_TOPK});
        const size_t bytes = (size_t)n * NEMO_KV;
        if (!nemo_file(g->fd, false, g->host_cold, bytes, nemo_file_at(g, layer, start)) ||
            !ds4_gpu_tensor_write(g->pool, ((uint64_t)layer * g->hot + slot) * NEMO_KV, g->host_cold, bytes)) {
            return false;
        }
        start += n;
    }
    return true;
}

extern "C" bool ds4_gpu_nemochonk_rewind(nemo_gpu_graph *g, uint32_t keep) {
    if (!g || keep > g->position || cudaStreamSynchronize(ds4_current_stream()) != cudaSuccess) { return false; }
    for (unsigned layer = 0; g->fd != -1 && layer < NEMO_DSA; layer++) {
        if (!nemo_rewind_ring(g, layer, g->position, keep)) { return false; }
    }
    g->position = keep;
    return true;
}

// One forward call's context.
struct nemo_run {
    nemo_gpu_graph *g;
    nemo_view v;
    cudaStream_t st;
    unsigned pos, n;
    bool q4p;
};

static unsigned nemo_blocks(uint64_t threads) { return (unsigned)((threads + 255) / 256); }


/* DS4_NEMOCHONK_EXACT=1: Q4_K rows decoded to BF16 against BF16 inputs through
 * cuBLAS, the reference's arithmetic. It separates a graph error from the
 * production kernels' 8-bit activations in a trace. */
static bool nemo_exact_lin(const nemo_run &r, const uint8_t *w, float *out, int m, const float *x, int k) {
    const uint64_t blocks_per_row = (uint64_t)k / V41_Q4K_BLK, xn = (uint64_t)r.n * k;
    const uint64_t tile = std::min<uint64_t>((uint64_t)m, std::max<uint64_t>(256, (V41_BF16_STAGE_ELEMS / k) & ~255ull));
    auto *wb = (nemo::bf *)v41_grow(&g_v41_q4k_wbf, tile * k * sizeof(nemo::bf), "NemoChonk exact weights");
    auto *xb = (nemo::bf *)v41_grow(&g_v41_q4k_xbf, xn * sizeof(nemo::bf), "NemoChonk exact rows");
    if (!wb || !xb) { return false; }
    v41_x_to_bf16_kernel<<<nemo_blocks(xn), 256, 0, r.st>>>(xb, x, xn);
    const float one = 1.f, zero = 0.f;

    for (uint64_t row = 0; row < (uint64_t)m; row += tile) {
        const uint64_t rows = std::min<uint64_t>(tile, m - row), blocks = rows * blocks_per_row;
        v41_q4k_to_bf16_kernel<<<(unsigned)((blocks + 7) / 8), dim3(32, 8), 0, r.st>>>(
            wb, w + row * blocks_per_row * V41_Q4K_BYTES, blocks);
        if (!cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, (int)rows, r.n, k, &one, wb, CUDA_R_16BF, k, xb,
                                    CUDA_R_16BF, k, &zero, out + row, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT), "NemoChonk exact projection")) {
            return false;
        }
    }
    return true;
}

// Wide Q4_K rows of width k take E4M3 activations: one scale per row.
// DS4_NEMOCHONK_RELU_FP8=0 keeps the squared-ReLU down inputs in FP16.
static bool nemo_q4f8(const nemo_run &r, int k) {
#ifdef DS4_CUDA_HAVE_MXF4
    static const bool fp8 = !getenv("DS4_NEMOCHONK_EXACT") && !ax_env_off("DS4_NEMOCHONK_Q4F8") &&
                            glmvq_q4f8_init() == cudaSuccess;
    static const bool relu = !ax_env_off("DS4_NEMOCHONK_RELU_FP8");
    return fp8 && r.q4p && r.n >= GLMVQ_Q4P_BN && (relu || (k != nemo::FFN && k != nemo::DENSE));
#else
    return false;
#endif
}

// nemo_lin's E4M3 path, writing F32 or BF16 rows; `ready` holds x's E4M3 rows when a stream read wrote them.
template <class OUT, class T = float>
static bool nemo_lin8(const nemo_run &r, const uint8_t *const *w, OUT *const *out, const int *m, int count,
                      const T *x, int k, const glmvq_q4f8_input *ready = nullptr) {
#ifdef DS4_CUDA_HAVE_MXF4
    const auto in = ready ? *ready : glmvq_q4f8_layout(r.v.q4p, r.n, k);
    if (!ready && glmvq_q4f8_prepare(in, x, r.n, k, r.st) != cudaSuccess) { return false; }
    for (int i = 0; i < count; i++) {
        if (glmvq_q4f8_gemm(w[i], in, out[i], m[i], k, r.n, r.st) != cudaSuccess) { return false; }
    }
    return true;
#else
    return false;
#endif
}

// nemo_lin's FP16 path. With T = act_row, both paths activate F32 rows as they prepare them.
template <class OUT, class T>
static bool nemo_lin16(const nemo_run &r, const uint8_t *const *w, OUT *const *out, const int *m, int count,
                       const T *x, int k) {
    const auto in = glmvq_q4p_layout(r.v.q4p, r.n, k);
    if (glmvq_q4p_prepare(in, x, r.n, k, r.st) != cudaSuccess) { return false; }
    for (int i = 0; i < count; i++) {
        if (glmvq_q4p_gemm<OUT>(w[i], in, out[i], m[i], k, r.n, r.st) != cudaSuccess) { return false; }
    }
    return true;
}

// nemo_lin1's wide Q4_K path, for any input and F32 or BF16 output rows.
template <class OUT, class T>
static bool nemo_wide(const nemo_run &r, const uint8_t *w, OUT *out, int m, const T *x, int k,
                      const glmvq_q4f8_input *ready = nullptr) {
    return nemo_q4f8(r, k) ? nemo_lin8(r, &w, &out, &m, 1, x, k, ready) : nemo_lin16(r, &w, &out, &m, 1, x, k);
}

// Wide Q4_K products write BF16 rows where the reader rounds them to BF16 first: a mixer's or dense
// FFN's update and the FFN rows act reads. DS4_NEMOCHONK_ROWS_BF16=0 keeps F32.
static bool nemo_rows16(const nemo_run &r, uint32_t quant) {
    static const bool on = !ax_env_off("DS4_NEMOCHONK_ROWS_BF16") && !ax_env_off("DS4_NEMOCHONK_STREAMS") &&
                           !getenv("DS4_NEMOCHONK_EXACT");
    return on && quant == NEMO_Q4_K && r.q4p && r.n >= GLMVQ_Q4P_BN;
}

// out[i] [n][m_i] = x [n][k] W_i^T for Q4_K or Q8_0 matrices sharing x.
static bool nemo_lin(const nemo_run &r, const uint8_t *const *w, float *const *out, const int *m, int count,
                     uint32_t quant, const float *x, int k, const glmvq_q4f8_input *ready = nullptr) {
    const int n = (int)r.n;
    static const bool exact = getenv("DS4_NEMOCHONK_EXACT") != nullptr;
    if (exact && quant == NEMO_Q4_K) {
        for (int i = 0; i < count; i++) {
            if (!nemo_exact_lin(r, w[i], out[i], m[i], x, k)) { return false; }
        }
        return true;
    }
    if (quant == NEMO_Q4_K && r.q4p && n >= (int)GLMVQ_Q4P_BN) {
        return nemo_q4f8(r, k) ? nemo_lin8(r, w, out, m, count, x, k, ready) : nemo_lin16(r, w, out, m, count, x, k);
    }
    const auto *weights = (const void *const *)w;
    if (n > 4) {
        return !(quant == NEMO_Q4_K ? ds4_mmq_q4_K_dense_raw_many(weights, out, m, count, x, n, k, r.st)
                                    : ds4_mmq_q8_0_dense_raw_many(weights, out, m, count, x, n, k, r.st));
    }
    return !(quant == NEMO_Q4_K ? ds4_mmq_q4_K_dense_vec_many(weights, out, m, count, x, n, k, r.st)
                                : ds4_mmq_q8_0_dense_vec_many(weights, out, m, count, x, n, k, r.st));
}

static bool nemo_lin1(const nemo_run &r, const uint8_t *w, float *out, int m, uint32_t quant, const float *x, int k,
                      const glmvq_q4f8_input *ready = nullptr) {
    return nemo_lin(r, &w, &out, &m, 1, quant, x, k, ready);
}

// Wide Q4_K FFN products activate their input rows as they prepare them.
static bool nemo_fold(const nemo_run &r, uint32_t quant) {
    static const bool fold = !ax_env_off("DS4_NEMOCHONK_FFN_ACT") && !getenv("DS4_NEMOCHONK_EXACT");
    return fold && quant == NEMO_Q4_K && r.q4p && r.n >= GLMVQ_Q4P_BN;
}

// mid = x W^T: BF16 rows where nemo_act_lin activates them in preparation.
static bool nemo_gate_lin(const nemo_run &r, const uint8_t *w, void *mid, int m, uint32_t quant, const float *x, int k,
                          const glmvq_q4f8_input *ready) {
    if (nemo_fold(r, quant) && nemo_rows16(r, quant)) { return nemo_wide(r, w, (nemo::bf *)mid, m, x, k, ready); }
    return nemo_lin1(r, w, (float *)mid, m, quant, x, k, ready);
}

// out = act(mid) W^T. Wide Q4_K products activate rows as they prepare them; MMQ takes a pass first.
template <class OUT>
static bool nemo_act_lin(const nemo_run &r, const uint8_t *w, OUT *out, int m, uint32_t quant, void *mid, int k) {
    if (nemo_fold(r, quant)) {
        if (nemo_rows16(r, quant)) { return nemo_wide(r, w, out, m, (const nemo::act_bf *)mid, k); }
        return nemo_wide(r, w, out, m, (const nemo::act_row *)mid, k);
    }
    nemo::act_rows<<<nemo_blocks((uint64_t)r.n * k), 256, 0, r.st>>>((float *)mid, (size_t)r.n * k);
    if constexpr (std::is_same_v<OUT, float>) { return nemo_lin1(r, w, out, m, quant, (const float *)mid, k); }
    return nemo_wide(r, w, out, m, (const float *)mid, k);
}

// out [n][m] (row stride ld) = xb [n][H] W^T for a BF16 matrix [m][H].
static bool nemo_bf_lin(const nemo_run &r, const uint8_t *w, float *out, int m, int ld, const nemo::bf *xb) {
    const float one = 1.f, zero = 0.f;
    return cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, r.n, NEMO_H, &one, w, CUDA_R_16BF, NEMO_H,
                                  xb, CUDA_R_16BF, NEMO_H, &zero, out, CUDA_R_32F, ld, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP), "NemoChonk BF16 projection") != 0;
}

// update = go(RMSNorm(o) * silu(gate)); wide E4M3 products take the rows as gdp_out8 writes them.
static bool nemo_gdp_out(const nemo_run &r, const nemo_gpu_layer &l, float *o, const void *gate, nemo::proj_type type) {
    using namespace nemo;
    static const bool direct = !ax_env_off("DS4_NEMOCHONK_GDP_OUT8");
    const bool b16 = nemo_rows16(r, NEMO_Q4_K);
    if (direct && nemo_q4f8(r, GDP_O)) {
        const glmvq_q4f8_input e8 = glmvq_q4f8_layout(r.v.q4p, r.n, GDP_O);
        gdp_out8<<<r.n, ROW_THREADS, 0, r.st>>>(e8, o, gate, type, (const bf *)l.gn);
        return b16 ? nemo_wide(r, l.go, (bf *)r.v.update, H, o, GDP_O, &e8)
                   : nemo_lin1(r, l.go, (float *)r.v.update, H, NEMO_Q4_K, o, GDP_O, &e8);
    }
    gdp_out<<<nemo_blocks((uint64_t)r.n * GDP_HEADS * 32), 256, 0, r.st>>>(o, gate, type, (const bf *)l.gn, r.n);
    return b16 ? nemo_wide(r, l.go, (bf *)r.v.update, H, o, GDP_O)
               : nemo_lin1(r, l.go, (float *)r.v.update, H, NEMO_Q4_K, o, GDP_O);
}

static bool nemo_gdp(const nemo_run &r, const nemo_gpu_layer &l, unsigned index, const glmvq_q4f8_input *ready) {
    using namespace nemo;
    const size_t cap = r.g->cap;
    const unsigned n = r.n;
    auto *x = (float *)r.v.x, *yq = (float *)r.v.big, *yk = yq + cap * GDP_Q, *yv = yk + cap * GDP_KD;
    auto *gate = yv + cap * GDP_VD, *prep = (float *)r.v.prep, *o = (float *)r.v.o, *gates = (float *)r.v.gates;
    const uint8_t *const w[] = {l.gq, l.gk, l.gv, l.gg};
    float *const out[] = {yq, yk, yv, gate};
    const int m[] = {GDP_Q, GDP_KD, GDP_VD, GDP_O};
    static const bool half = !ax_env_off("DS4_NEMOCHONK_GDP_BF16");
    const proj_type type = half && nemo_q4f8(r, H) ? PROJ_BF16 : PROJ_F32;
    if (!(type == PROJ_BF16 ? nemo_lin8(r, w, (bf *const *)out, m, 4, x, H, ready)
                            : nemo_lin(r, w, out, m, 4, NEMO_Q4_K, x, H, ready)) ||
        !nemo_bf_lin(r, l.gd, gates, GDP_HEADS, GDP_GATES, (const bf *)r.v.xb) ||
        !nemo_bf_lin(r, l.gb, gates + GDP_HEADS, GDP_HEADS * GDP_STEPS, GDP_GATES, (const bf *)r.v.xb)) {
        return false;
    }
    auto *state = (float *)r.g->gdp->ptr + (size_t)index * NEMO_GDP_FLOATS, *tail = state + GDP_HEADS * GDP_V * GDP_K;
    const gdp_in in{{yq, yk, yv}, {(const bf *)l.cq, (const bf *)l.ck, (const bf *)l.cv}, type};
    gdp_gates<<<nemo_blocks((uint64_t)n * GDP_GATES), 256, 0, r.st>>>(gates, (const bf *)l.ga, (const bf *)l.gt, n);
    float *cuts = r.g->trial_n ? (float *)r.g->cuts->ptr + (size_t)index * NEMO_GDP_FLOATS : nullptr;
    // A tile or more without verify cuts: convolution and recurrence in one kernel, before the tail moves.
    static const bool fuse = !ax_env_off("DS4_NEMOCHONK_GDP_FUSE") &&
        cudaFuncSetAttribute(gdp_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * sizeof(gdp_tile)) == cudaSuccess;
    if (fuse && n >= GDP_TILE && !cuts) {
        gdp_fused<<<GDP_HEADS, GDP_FUSED_THREADS, 2 * sizeof(gdp_tile), r.st>>>(state, o, in, tail, gates, n);
        gdp_tail<<<nemo_blocks(GDP_IN), 256, 0, r.st>>>(tail, in, n, nullptr);
        return nemo_gdp_out(r, l, o, gate, type);
    }
    gdp_prep<<<nemo_blocks((uint64_t)n * GDP_BLOCKS * 32), 256, 0, r.st>>>(prep, in, tail, n);
    gdp_tail<<<nemo_blocks(GDP_IN), 256, 0, r.st>>>(tail, in, n, cuts ? cuts + GDP_O * GDP_K : nullptr);
    static const bool pair = !ax_env_off("DS4_NEMOCHONK_GDP_PAIR");
    if (pair && n >= 128 && !cuts) {
        gdp_pair<<<dim3(GDP_HEADS, GDP_V / (2 * GDP_PAIR_WARPS)), GDP_PAIR_WARPS * 32, 0, r.st>>>(
            state, o, prep, gates, n);
    } else if (cuts) {
        gdp_step<true><<<dim3(GDP_HEADS, GDP_V / GDP_ROWS_PER_BLOCK), GDP_ROWS_PER_BLOCK * 32, 0, r.st>>>(
            state, o, prep, gates, n, cuts);
    } else {
        gdp_step<false><<<dim3(GDP_HEADS, GDP_V / GDP_ROWS_PER_BLOCK), GDP_ROWS_PER_BLOCK * 32, 0, r.st>>>(state, o, prep, gates, n);
    }
    return nemo_gdp_out(r, l, o, gate, type);
}

// Rows the chunk pushes out of the ring go to the file first.
static bool nemo_evict(const nemo_run &r, const uint8_t *pool, unsigned layer) {
    const nemo_gpu_graph *g = r.g;
    if (g->fd == -1 || r.pos + r.n <= g->hot) { return true; }
    const unsigned first = std::max(r.pos, g->hot) - g->hot, count = r.pos + r.n - g->hot - first;
    if (cudaStreamSynchronize(r.st) != cudaSuccess) { return false; }
    for (unsigned done = 0; done < count;) {
        const unsigned slot = (first + done) % g->hot, run = std::min(count - done, g->hot - slot);
        if (cudaMemcpy(g->host_cold, pool + (size_t)slot * NEMO_KV, (size_t)run * NEMO_KV, cudaMemcpyDeviceToHost) !=
                cudaSuccess ||
            !nemo_file(g->fd, true, g->host_cold, (size_t)run * NEMO_KV, nemo_file_at(g, layer, first + done))) {
            return false;
        }
        done += run;
    }
    return true;
}

// A tile's selected rows that left the ring, read back in selection order.
static bool nemo_cold_rows(const nemo_run &r, unsigned layer, const uint32_t *selected, unsigned a, unsigned count,
                           unsigned oldest) {
    const nemo_gpu_graph *g = r.g;
    const size_t slots = (size_t)count * NEMO_TOPK;
    if (cudaStreamSynchronize(r.st) != cudaSuccess ||
        cudaMemcpy(g->host_selected, selected, slots * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    for (size_t slot = 0; slot < slots; slot++) {
        const uint32_t row = g->host_selected[slot];
        if (r.pos + a + slot / NEMO_TOPK < NEMO_TOPK || row >= oldest) { continue; }
        // shortcut: one pread per row, batch reads if cold prefill dominates.
        if (!nemo_file(g->fd, false, g->host_cold + slot * NEMO_KV, NEMO_KV, nemo_file_at(g, layer, row))) {
            return false;
        }
    }
    return cudaMemcpy(g->cold->ptr, g->host_cold, slots * NEMO_KV, cudaMemcpyHostToDevice) == cudaSuccess;
}

/* A wide append's selections cover the whole spill (index scores have little
 * recency bias: 26% of a 131K-262K append's rows were spilled ones), so one
 * sequential read of the layer's spill replaces a file read per selected row. */
static bool nemo_stage_cold(const nemo_run &r, unsigned layer, unsigned oldest) {
    const nemo_gpu_graph *g = r.g;
    const unsigned step = (unsigned)(nemo_cold_tile(g->cap) / NEMO_KV);
    // Earlier kernels may still read the previous layer's rows.
    if (cudaStreamSynchronize(r.st) != cudaSuccess) { return false; }
    for (unsigned row = 0; row < oldest; row += step) {
        const size_t bytes = (size_t)std::min(step, oldest - row) * NEMO_KV;
        if (!nemo_file(g->fd, false, g->host_cold, bytes, nemo_file_at(g, layer, row)) ||
            cudaMemcpy((uint8_t *)g->cold->ptr + (size_t)row * NEMO_KV, g->host_cold, bytes, cudaMemcpyHostToDevice) !=
                cudaSuccess) { return false; }
    }
    return true;
}

/* A wide append's selections at a long context, without the score rows (see
 * score_fp8). `done` is false when some row's floor kept too few or too many
 * pairs: the caller then scores every tile in full. The pairs borrow the GDP
 * rows and the sampled scores the experts' intermediate, both idle here. */
static bool nemo_pick(const nemo_run &r, const uint8_t *keys, bool *done) {
    using namespace nemo;
    enum { HEAD = 64, PAIRS = NEMO_ROW_prep, SAMPLES = NEMO_ROW_mid8 };
    static_assert(PICK_CAP * sizeof(uint2) <= PAIRS && HEAD + NEMO_MAX_CHUNK * 8 <= NEMO_SCORE_BYTES);
    static const bool ready = cudaFuncSetAttribute(pick_select, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   pick_bytes()) == cudaSuccess;
    *done = false;
    if (!ready) { return true; }
    const size_t cap = r.g->cap;
    const unsigned n = r.n, nkeys = r.pos + n, columns = (nkeys + PICK_STEP - 1) / PICK_STEP;
    auto *failed = (uint32_t *)r.g->scores->ptr, *count = failed + HEAD / sizeof(uint32_t);
    auto *floor = (float *)(count + cap);
    auto *picked = (uint2 *)r.v.prep;
    auto *sample = (float *)r.v.mid8;
    const uint8_t *codes = r.v.icodes;
    const auto *wq = (const float *)r.v.iwq;
    const auto blocks = [](unsigned rows) { return (rows + SCORE_ROWS - 1) / SCORE_ROWS; };
    if (cudaMemsetAsync(failed, 0, HEAD + cap * sizeof(uint32_t), r.st) != cudaSuccess) { return false; }

    const unsigned fit = (unsigned)std::min<uint64_t>(n, cap * SAMPLES / ((uint64_t)columns * sizeof(float)));
    for (unsigned a = 0; a < n; a += fit) {
        const unsigned rows = std::min(fit, n - a);
        score_fp8<SCORE_SAMPLE><<<dim3(blocks(rows), 1), SCORE_WARPS * 32, 0, r.st>>>(
            {sample, columns, nullptr, nullptr, nullptr}, codes + (size_t)a * IDX_Q, wq + (size_t)a * IDX_HEADS, keys,
            rows, r.pos + a, nkeys);
        pick_floor<<<rows, 256, 0, r.st>>>(floor + a, sample, columns, columns);
    }
    score_fp8<SCORE_PICK><<<dim3(blocks(n), (nkeys + PICK_STRIPE - 1) / PICK_STRIPE), SCORE_WARPS * 32, 0, r.st>>>(
        {nullptr, 0, floor, count, picked}, codes, wq, keys, n, r.pos, nkeys);
    pick_select<<<n, PICK_THREADS, pick_bytes(), r.st>>>((uint32_t *)r.v.selected, failed, count, picked);
    uint32_t flag = 1;
    if (cudaStreamSynchronize(r.st) != cudaSuccess ||
        cudaMemcpy(&flag, failed, sizeof(flag), cudaMemcpyDeviceToHost) != cudaSuccess) { return false; }
    *done = !flag;
    return cudaGetLastError() == cudaSuccess;
}

/* Attention over tiles of queries. While a tile's last position is below
 * TOPK its queries share the causal prefix (one K and V, masked softmax);
 * later tiles gather each query's index selection. */
static bool nemo_attend(const nemo_run &r, unsigned layer, const uint8_t *keys, const uint8_t *pool, const nemo::bf *qb,
                        float *o) {
    using namespace nemo;
    nemo_gpu_graph *g = r.g;
    const unsigned tile = std::min<unsigned>(g->cap, NEMO_ATT_ROWS), oldest = r.pos + r.n > g->hot ? r.pos + r.n - g->hot : 0;
    auto *kt = (bf *)g->att->ptr, *vt = kt + (size_t)tile * TOPK * DSA_D;
    auto *s = (float *)(vt + (size_t)tile * TOPK * DSA_D);
    auto *p = (bf *)(s + (size_t)tile * DSA_HEADS * TOPK);
    auto *scores = (float *)g->scores->ptr;
    auto *selected = (uint32_t *)r.v.selected;
    const float one = 1.f, zero = 0.f;
    const unsigned shared = std::min<unsigned>(r.pos + r.n, TOPK);
    const bool draft = layer == NEMO_DSA;
    static const bool pick = !ax_env_off("DS4_NEMOCHONK_PICK");
    bool picked = false;
    if (pick && !draft && r.n >= NEMO_PICK_ROWS && r.pos >= NEMO_PICK_KEYS && !nemo_pick(r, keys, &picked)) {
        return false;
    }
    // Narrow calls keep the per-tile gather and its row reads.
    const bool staged = oldest && !draft && r.n >= NEMO_PICK_ROWS;
    if (staged && !nemo_stage_cold(r, layer, oldest)) { return false; }
    if (draft && r.pos < TOPK) {
        draft_gather<<<nemo_blocks(shared * DSA_D / 8), 256, 0, r.st>>>(kt, vt, (const bf *)pool, nullptr, shared);
    } else if (r.pos < TOPK) { kv_expand<<<nemo_blocks((uint64_t)shared * 4 * 32), 256, 0, r.st>>>(kt, vt, pool, shared); }

    for (unsigned a = 0; a < r.n; a += tile) {
        const unsigned count = std::min(tile, r.n - a), heads = count * DSA_HEADS, last = r.pos + a + count - 1;
        const bf *q = qb + (size_t)a * DSA_Q;
        float *out = o + (size_t)a * DSA_Q;
        if (last < TOPK) {
            const unsigned cols = last + 1;
            if (!cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, cols, heads, DSA_D, &one, kt, CUDA_R_16BF,
                                        DSA_D, q, CUDA_R_16BF, DSA_D, &zero, s, CUDA_R_32F, cols, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT_TENSOR_OP), "NemoChonk attention scores")) { return false; }
            softmax<<<heads, 256, 0, r.st>>>(p, s, cols, r.pos + a);
            if (!cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, DSA_D, heads, cols, &one, vt, CUDA_R_16BF,
                                        DSA_D, p, CUDA_R_16BF, cols, &zero, out, CUDA_R_32F, DSA_D, CUBLAS_COMPUTE_32F,
                                        CUBLAS_GEMM_DEFAULT_TENSOR_OP), "NemoChonk attention values")) { return false; }
            continue;
        }

        // Index scores and top-k, as many queries at a time as the score rows allow.
        const unsigned fit = std::max<uint64_t>(1, g->scores->bytes / ((uint64_t)(last + 1) * sizeof(float)));
        for (unsigned sa = a; sa < a + count && !picked; sa += fit) {
            const unsigned rows = std::min(fit, a + count - sa), nkeys = r.pos + sa + rows;
            const unsigned gx = (rows + SCORE_ROWS - 1) / SCORE_ROWS, tiles = (nkeys + SCORE_KEYS - 1) / SCORE_KEYS;
            const unsigned gy = std::max(1u, std::min(tiles, 4u * (unsigned)g_cuda_sm_count / gx));
            score_fp8<SCORE_STORE><<<dim3(gx, gy), SCORE_WARPS * 32, 0, r.st>>>(
                {scores, nkeys, nullptr, nullptr, nullptr}, r.v.icodes + (size_t)sa * IDX_Q,
                (const float *)r.v.iwq + (size_t)sa * IDX_HEADS, keys, rows, r.pos + sa, nkeys);
            axk2_topk_kernel<TOPK><<<rows, AXK2_TOPK_THREADS, 0, r.st>>>(selected + (size_t)sa * TOPK, scores, nkeys,
                                                                       nkeys);
        }
        const uint32_t *chosen = selected + (size_t)a * TOPK;
        // Before the first eviction, a selected logical row is its physical slot.
        static const bool fused = !ax_env_off("DS4_NEMOCHONK_FLASH");
        if (fused && !draft && (!oldest || staged) && r.pos + a >= TOPK && (count >= 32 || staged)) {
            constexpr unsigned splits = 4;
            static_assert(DSA_HEADS * splits * (DSA_D + 2) * sizeof(float) <= NEMO_ATT_ROW);
            auto *tmp = (float *)g->att->ptr;
            if (staged) {
                flash<true><<<dim3(splits, count), 128, 0, r.st>>>(tmp, pool, chosen, q, splits,
                                                                (const uint8_t *)g->cold->ptr, g->hot, oldest);
            } else {
                flash<false><<<dim3(splits, count), 128, 0, r.st>>>(tmp, pool, chosen, q, splits, nullptr, 0, 0);
            }
            flash_merge<<<heads, DSA_D, 0, r.st>>>(out, tmp, splits);
            continue;
        }
        if (draft) {
            draft_gather<<<nemo_blocks(TOPK * DSA_D / 8), 256, 0, r.st>>>(kt, vt, (const bf *)pool, chosen, TOPK);
        } else {
            if (oldest && !nemo_cold_rows(r, layer, chosen, a, count, oldest)) { return false; }
            kv_gather<<<nemo_blocks((uint64_t)count * TOPK * 4 * 32), 256, 0, r.st>>>(kt, vt, pool,
                g->cold ? (const uint8_t *)g->cold->ptr : nullptr, chosen, r.pos + a, g->hot, oldest, count);
        }
        if (!cublas_ok(cublasGemmStridedBatchedEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, TOPK, DSA_HEADS, DSA_D, &one, kt,
                CUDA_R_16BF, DSA_D, (long long)TOPK * DSA_D, q, CUDA_R_16BF, DSA_D, DSA_Q, &zero, s, CUDA_R_32F, TOPK,
                (long long)DSA_HEADS * TOPK, count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "NemoChonk sparse scores")) { return false; }
        softmax<<<heads, 256, 0, r.st>>>(p, s, TOPK, r.pos + a);
        if (!cublas_ok(cublasGemmStridedBatchedEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, DSA_D, DSA_HEADS, TOPK, &one, vt,
                CUDA_R_16BF, DSA_D, (long long)TOPK * DSA_D, p, CUDA_R_16BF, TOPK, (long long)DSA_HEADS * TOPK, &zero,
                out, CUDA_R_32F, DSA_D, DSA_Q, count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "NemoChonk sparse values")) { return false; }
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool nemo_dsa_cache(const nemo_run &r, const nemo_gpu_layer &l, unsigned index, float *kv) {
    using namespace nemo;
    auto *g = r.g;
    const bool draft = index == NEMO_DSA;
    auto *keys = draft ? (uint8_t *)g->draft_keys->ptr : (uint8_t *)g->keys->ptr + (size_t)index * g->ctx * KEY_ROW;
    auto *ik = kv + (size_t)g->cap * KV_CODES;
    const auto *xb = (const bf *)r.v.xb;
    if (!nemo_bf_lin(r, l.dk, kv, DSA_D, KV_CODES, xb) || !nemo_bf_lin(r, l.dv, kv + DSA_D, DSA_D, KV_CODES, xb) ||
        !nemo_bf_lin(r, l.ik, ik, IDX_D, IDX_D, xb)) { return false; }
    index_key<<<nemo_blocks((uint64_t)r.n * 32), 256, 0, r.st>>>(keys, ik, (const bf *)l.kw, (const bf *)l.kb, r.pos, r.n);
    if (draft) {
        auto *pool = (bf *)g->draft_kv->ptr + (size_t)r.pos * KV_CODES;
        bf_rows<<<nemo_blocks((uint64_t)r.n * KV_CODES), 256, 0, r.st>>>(pool, kv, (size_t)r.n * KV_CODES);
    } else {
        if (!nemo_evict(r, (uint8_t *)g->pool->ptr + (size_t)index * g->hot * KV_ROW, index)) { return false; }
        auto *pool = (uint8_t *)g->pool->ptr + (size_t)index * g->hot * KV_ROW;
        kv_pack<<<nemo_blocks((uint64_t)r.n * 4 * 32), 256, 0, r.st>>>(pool, kv, r.pos, g->hot, r.n);
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool nemo_dsa(const nemo_run &r, const nemo_gpu_layer &l, unsigned index,
                     const glmvq_q4f8_input *ready = nullptr) {
    using namespace nemo;
    nemo_gpu_graph *g = r.g;
    const size_t cap = g->cap;
    const unsigned n = r.n;
    auto *x = (float *)r.v.x, *q = (float *)r.v.big;
    auto *qb = (bf *)(q + cap * DSA_Q);
    auto *o = (float *)(qb + cap * DSA_Q), *kv = o + cap * DSA_Q, *ik = kv + cap * KV_CODES, *iq = ik + cap * IDX_D;
    auto *iw = iq + cap * IDX_Q, *qin = (float *)r.v.update;
    const auto *xb = (const bf *)r.v.xb;
    const bool draft = index == NEMO_DSA;
    auto *keys = draft ? (uint8_t *)g->draft_keys->ptr : (uint8_t *)g->keys->ptr + (size_t)index * g->ctx * KEY_ROW;
    auto *pool = draft ? (uint8_t *)g->draft_kv->ptr : (uint8_t *)g->pool->ptr + (size_t)index * g->hot * KV_ROW;

    // E4M3 products write the BF16 query rows themselves, rounded as bf_rows would.
    static const bool half = !ax_env_off("DS4_NEMOCHONK_DSA_BF16");
    const bool direct = half && l.dq_type == NEMO_Q4_K && nemo_q4f8(r, H);
    const int rows = DSA_Q;
    if (!(direct ? nemo_lin8(r, &l.dq, &qb, &rows, 1, x, H, ready) : nemo_lin1(r, l.dq, q, DSA_Q, l.dq_type, x, H, ready)) ||
        !nemo_dsa_cache(r, l, index, kv) || !nemo_bf_lin(r, l.iw, iw, IDX_HEADS, IDX_HEADS, xb)) { return false; }
    if (!direct) { bf_rows<<<nemo_blocks((uint64_t)n * DSA_Q), 256, 0, r.st>>>(qb, q, (size_t)n * DSA_Q); }
    layer_norm<<<n, 256, 0, r.st>>>(qin, x, (const bf *)l.qw, (const bf *)l.qb);
    if (!nemo_lin1(r, l.iq, iq, IDX_Q, NEMO_Q8_0, qin, H)) { return false; }
    index_query<<<nemo_blocks((uint64_t)n * IDX_HEADS * 32), 256, 0, r.st>>>(r.v.icodes, (float *)r.v.iwq, iq, iw, n);
    if (!nemo_attend(r, index, keys, pool, qb, o)) { return false; }
    return nemo_rows16(r, l.dq_type) ? nemo_wide(r, l.dout, (bf *)r.v.update, H, o, DSA_Q)
                                     : nemo_lin1(r, l.dout, (float *)r.v.update, H, l.dq_type, o, DSA_Q);
}

// Router ids and weights and the experts' E4M3 input, from `sc` (F32) and `scb` (BF16).
static bool nemo_route(const nemo_run &r, const nemo_gpu_layer &l, const float *sc, const nemo::bf *scb,
                       const glmvq_q4f8_input *ready = nullptr) {
    using namespace nemo;
    const unsigned n = r.n;
    auto *logit = (float *)r.v.logit, *latent = (float *)r.v.latent;
    if (!nemo_bf_lin(r, l.gate, logit, EXPERTS, EXPERTS, scb)) { return false; }
    route<<<n, EXPERTS, 0, r.st>>>((int *)r.v.ids, (float *)r.v.weights, logit, (const float *)l.bias);
    if (!nemo_lin1(r, l.down, latent, LATENT, l.down_type, sc, H, ready)) { return false; }
    const uint64_t blocks = (uint64_t)n * LATENT / GLMVQ_MMA8_K;
    mw_quant<<<nemo_blocks(blocks * 32), 256, 0, r.st>>>(r.v.latent8, (float *)(r.v.latent8 + (size_t)r.g->cap * LATENT),
                                                         latent, blocks);
    return cudaGetLastError() == cudaSuccess;
}

// Routed experts into r.v.latent, or into up's E4M3 rows `up8`.
template <bool RES>
static bool nemo_experts(const nemo_run &r, const nemo_gpu_layer &l, const glmvq_q4f8_input *up8) {
    using namespace nemo;
    static const bool ready =
        cudaFuncSetAttribute(mw_kernel<GLMVQ_MMA_GATE, RES, mw_device_count>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, mw_bytes<RES>()) == cudaSuccess &&
        cudaFuncSetAttribute(mw_kernel<GLMVQ_MMA_GATE, RES, mw_device_count, expert_act>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, mw_act_bytes<RES>()) == cudaSuccess &&
        cudaFuncSetAttribute(mw_kernel<GLMVQ_MMA_DOWN, RES, mw_device_count>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, mw_bytes<RES>()) == cudaSuccess;
    if (!ready) { return false; }
    const size_t cap = r.g->cap;
    const unsigned pairs = r.n * USED, capacity = EXPERTS + (unsigned)cap * USED / MW_BT + 1;
    auto *count = (uint32_t *)r.g->items->ptr;
    auto *items = (mw_item *)(count + 16);
    auto *tokens = (uint32_t *)r.v.tokens, *inverse = (uint32_t *)r.v.inverse;
    auto *gate = (bf *)r.v.big, *down = (bf *)r.v.down;
    auto *lscale = (float *)(r.v.latent8 + cap * LATENT), *mscale = (float *)(r.v.mid8 + cap * USED * FFN);
    const unsigned sms = g_cuda_sm_count;

    route_items<<<1, EXPERTS, 0, r.st>>>(items, capacity, count, tokens, inverse, (const int *)r.v.ids, l.expert, pairs);
    static const bool fused = !ax_env_off("DS4_NEMOCHONK_ACT");
    if (fused) {
        mw_kernel<GLMVQ_MMA_GATE, RES, mw_device_count, expert_act><<<sms, MW_THREADS, mw_act_bytes<RES>(), r.st>>>(
            items, {count}, l.book, l.resbook, r.v.latent8, lscale, tokens, nullptr, nullptr, FFN, LATENT, r.v.mid8,
            mscale);
    } else {
        mw_kernel<GLMVQ_MMA_GATE, RES, mw_device_count><<<sms, MW_THREADS, mw_bytes<RES>(), r.st>>>(
            items, {count}, l.book, l.resbook, r.v.latent8, lscale, tokens, gate, nullptr, FFN, LATENT);
        act_quant<<<nemo_blocks((uint64_t)pairs * (FFN / GLMVQ_MMA8_K) * 32), 256, 0, r.st>>>(r.v.mid8, mscale, gate,
                                                                                         pairs);
    }
    mw_kernel<GLMVQ_MMA_DOWN, RES, mw_device_count><<<sms, MW_THREADS, mw_bytes<RES>(), r.st>>>(
        items + capacity, {count}, l.book, l.resbook, r.v.mid8, mscale, tokens, nullptr, down, LATENT, FFN);
    routed_norm<<<r.n, 256, 0, r.st>>>(up8 ? nullptr : (float *)r.v.latent, up8 ? *up8 : glmvq_q4f8_input{}, down,
                                       inverse, (const float *)r.v.weights, (const bf *)l.rn);
    return cudaGetLastError() == cudaSuccess;
}

// update + x = shared(x) + up(norm(routed)); x arrives as the MoE's normed input.
static bool nemo_moe(const nemo_run &r, const nemo_gpu_layer &l, const glmvq_q4f8_input *ready = nullptr) {
    using namespace nemo;
    auto *x = (float *)r.v.x, *update = (float *)r.v.update;
    // With the reads' E4M3 rows the routed norm writes up's too, once s2 is done with q4p.
    const glmvq_q4f8_input up8 = glmvq_q4f8_layout(r.v.q4p, r.n, LATENT), *upr = ready ? &up8 : nullptr;
    void *mid = r.v.big;
    if (!nemo_gate_lin(r, l.s1, mid, FFN, l.down_type, x, H, ready)) { return false; }
    if (!nemo_act_lin(r, l.s2, update, H, l.down_type, mid, FFN) ||
        !(l.resbook ? nemo_experts<true>(r, l, upr) : nemo_experts<false>(r, l, upr)) ||
        !nemo_lin1(r, l.up, x, H, l.down_type, (const float *)r.v.latent, LATENT, upr)) { return false; }
    return cudaGetLastError() == cudaSuccess;
}

static bool nemo_dense(const nemo_run &r, const nemo_gpu_layer &l, const glmvq_q4f8_input *ready) {
    using namespace nemo;
    void *mid = r.v.big;
    if (!nemo_gate_lin(r, l.w1, mid, DENSE, NEMO_Q4_K, (const float *)r.v.x, H, ready)) { return false; }
    if (nemo_rows16(r, NEMO_Q4_K)) { return nemo_act_lin(r, l.w2, (bf *)r.v.update, H, NEMO_Q4_K, mid, DENSE); }
    return nemo_act_lin(r, l.w2, (float *)r.v.update, H, NEMO_Q4_K, mid, DENSE);
}

// glmvq_q4p folds each block's scales into FP16; MMQ stays when any trunk matrix leaves that range.
static bool nemo_q4p_scan(const nemo_gpu_weights *w, cudaStream_t st) {
    if (!g_cuda_sm121) { return false; }
    auto *bad = ds4_gpu_tensor_alloc(sizeof(uint32_t));
    if (!bad || glmvq_q4p_init() != cudaSuccess || cudaMemsetAsync(bad->ptr, 0, sizeof(uint32_t), st) != cudaSuccess) {
        ds4_gpu_tensor_free(bad);
        return false;
    }
    auto check = [&](const uint8_t *weight, uint64_t weights) {
        if (!weight) { return; }
        const uint64_t blocks = weights / GLMVQ_Q4_BLOCK;
        glmvq_q4p_check<<<nemo_blocks(blocks), 256, 0, st>>>(weight, blocks, (uint32_t *)bad->ptr);
    };
    using namespace nemo;
    for (unsigned i = 0; i < NEMO_SUBLAYERS; i++) {
        const auto &l = w->layer[i];
        const std::pair<const uint8_t *, uint64_t> matrices[] = {
            {l.gq, (uint64_t)GDP_Q * H}, {l.gk, (uint64_t)GDP_KD * H}, {l.gv, (uint64_t)GDP_VD * H},
            {l.gg, (uint64_t)GDP_O * H}, {l.go, (uint64_t)GDP_O * H}, {l.dq, (uint64_t)DSA_Q * H},
            {l.dout, (uint64_t)DSA_Q * H}, {l.w1, (uint64_t)DENSE * H}, {l.w2, (uint64_t)DENSE * H},
            {l.down, (uint64_t)LATENT * H}, {l.up, (uint64_t)LATENT * H}, {l.s1, (uint64_t)FFN * H},
            {l.s2, (uint64_t)FFN * H}};
        for (const auto &[weight, weights] : matrices) { check(weight, weights); }
    }
    uint32_t flag = 1;
    const bool ok = cudaStreamSynchronize(st) == cudaSuccess && ds4_gpu_tensor_read(bad, 0, &flag, sizeof(flag));
    ds4_gpu_tensor_free(bad);
    if (ok && flag) { fprintf(stderr, "ds4: NemoChonk Q4_K prefill keeps MMQ (scale range)\n"); }
    return ok && !flag;
}

#include "cuda/nemochonk_mtp.cuh"

extern "C" bool ds4_gpu_nemochonk_rows(nemo_gpu_graph *g, const nemo_gpu_weights *w, const int *ids, uint32_t n,
                                       const uint16_t *embedding, float *logits) {
    using namespace nemo;
    if (!g || !w || !ids || !embedding || !n || n > g->cap || n > g->ctx - g->position) { return false; }
    const size_t row_bytes = H * sizeof(uint16_t);
    if (n >= 128) { ds4_prefetch_rows(embedding, row_bytes, NEMO_VOCAB, ids, n); }
    for (unsigned i = 0; i < n; i++) {
        if ((unsigned)ids[i] >= NEMO_VOCAB) { return false; }
        const uint16_t *src = embedding + (size_t)ids[i] * H;
        if (g->pixels && ids[i] == NEMO_IMG) {
            if (!g->remaining) { return false; }
            src = g->pixels;
            g->pixels += H;
            g->remaining--;
        }
        memcpy(g->host_embed + (size_t)i * H, src, row_bytes);
    }
    const auto st = ds4_current_stream();
    static const bool q4p = !ax_env_off("DS4_NEMOCHONK_Q4P");
    if (q4p) { std::call_once(w->q4p_once, [&] { w->q4p_fit = nemo_q4p_scan(w, st); }); }
    const nemo_run r{g, nemo_view_of(g), st, g->position, n, q4p && w->q4p_fit};
    auto *streams = (bf *)r.v.st, *xb = (bf *)r.v.xb;
    auto *x = (float *)r.v.x, *update = (float *)r.v.update;
    if (!cublas_ok(cublasSetStream(g_cublas, st), "NemoChonk stream") ||
        cudaMemcpyAsync(g->embed->ptr, g->host_embed, n * row_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    embed<<<n, 256, 0, st>>>(streams, (const bf *)g->embed->ptr);

    // Every write is followed by a read: it waits for that read and shares its pass (write_read).
    static const bool fuse = !ax_env_off("DS4_NEMOCHONK_STREAMS");
    struct {
        const mix *keep, *gain;
        const float *add;
        proj_type rows;  // the update rows' type (nemo_rows16)
    } wait{};
    const auto write = [&](const mix &keep, const mix &gain, const float *add, proj_type rows = PROJ_F32) {
        if (fuse) {
            wait = {&keep, &gain, add, rows};
            return;
        }
        if (add) { add_rows<<<nemo_blocks((uint64_t)n * H), 256, 0, st>>>(update, add, (size_t)n * H); }
        write_streams<<<n, 256, 0, st>>>(streams, update, keep, gain);
    };
    const auto read = [&](const stream_read &a, const stream_read *b = nullptr) {
        if (!wait.keep) {
            read_norm<<<n, ROW_THREADS, 0, st>>>(streams, a);
            if (b) { read_norm<<<n, ROW_THREADS, 0, st>>>(streams, *b); }
            return;
        }
        const auto pass = [&](const auto *u) {
            if (b) {
                write_read<2><<<n, ROW_THREADS, 0, st>>>(streams, u, wait.add, *wait.keep, *wait.gain, {{a, *b}});
            } else {
                write_read<1><<<n, ROW_THREADS, 0, st>>>(streams, u, wait.add, *wait.keep, *wait.gain, {{a}});
            }
        };
        if (wait.rows == PROJ_BF16) {
            pass((const bf *)update);
        } else {
            pass((const float *)update);
        }
        wait = {};
    };

    /* Wide reads also write the E4M3 rows (glmvq_q4f8 input) of the trunk's
     * Q4_K products of H columns: x's (mixer, FFN) and the shortcut's, in two
     * q4p regions. F32 rows stay where a later pass reads them: DSA's index
     * norm takes x. */
    static const bool fp8_reads = !ax_env_off("DS4_NEMOCHONK_NORM_FP8");
    const bool e8 = fp8_reads && nemo_q4f8(r, H);
    const glmvq_q4f8_input none{}, ex = e8 ? glmvq_q4f8_layout(r.v.q4p, n, H) : none,
        es = e8 ? glmvq_q4f8_layout((uint8_t *)r.v.q4p + (glmvq_q4f8_bytes(n, H) + 255) / 256 * 256, n, H) : none;
    const glmvq_q4f8_input *rx = e8 ? &ex : nullptr, *rs = e8 ? &es : nullptr;
    float *const fx = e8 ? nullptr : x;
    const auto update_rows = [&](uint32_t quant) { return nemo_rows16(r, quant) ? PROJ_BF16 : PROJ_F32; };

    unsigned gdp = 0, dsa = 0;
    for (unsigned i = 0; i < NEMO_SUBLAYERS; i++) {
        const char kind = nemo_kind(i);
        const auto &l = w->layer[i];
        if (kind == 'E') { continue; }
        if (kind == '-') {
            read({fx, nullptr, l.ffn_read, (const bf *)l.fn, ex});
            if (!nemo_dense(r, l, rx)) { return false; }
            write(l.ffn_keep, l.ffn_gain, nullptr, update_rows(NEMO_Q4_K));
            continue;
        }
        const bool moe = nemo_has_moe(i);
        // The shortcut reads the streams before the mixer writes them.
        const stream_read mixer{kind == 'M' ? fx : x, xb, l.read, (const bf *)l.an, ex};
        const stream_read shortcut{e8 ? nullptr : update, (bf *)r.v.big, l.shortcut, (const bf *)l.sn, es};
        read(mixer, moe ? &shortcut : nullptr);
        if (moe && !nemo_route(r, l, update, (const bf *)r.v.big, rs)) { return false; }
        if (!(kind == 'M' ? nemo_gdp(r, l, gdp++, rx) : nemo_dsa(r, l, dsa++, rx))) { return false; }
        write(l.keep, l.gain, nullptr, update_rows(kind == 'M' ? NEMO_Q4_K : l.dq_type));
        if (!moe) { continue; }
        read({fx, nullptr, l.ffn_read, (const bf *)l.fn, ex});
        if (!nemo_moe(r, l, rx)) { return false; }
        write(l.ffn_keep, l.ffn_gain, x);
    }
    read({x, nullptr, w->readout, w->norm, none});
    if (logits || g->trial_n) {
        nemo_run last = r;
        last.n = g->trial_n ? n : 1;
        auto *out = (float *)g->logits->ptr;
        if (!nemo_lin1(last, w->output, out, NEMO_VOCAB, NEMO_Q4_K, x + (size_t)(n - last.n) * H, H)) { return false; }
        if (logits && cudaMemcpyAsync(logits, out, NEMO_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return false;
        }
    }
    if (g->draft_kv && !nemo_mtp_append(r, w, x)) { return false; }
    if (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess) { return false; }
    g->position += n;
    return true;
}
#include "cuda/nemochonk_vision.cuh"
