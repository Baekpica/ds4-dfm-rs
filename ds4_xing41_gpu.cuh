/* Included by ds4_cuda.cu. Scalar-width CUDA target bring-up, using the
 * pinned PyTorch checkpoint's FP32 forward as the arithmetic reference. */
#include "cuda/xing41_kernels.cuh"
#include "cuda/mmq/ds4_mmq.h"
#include "ds4_xing41_io.h"
#include "cuda/axk2_topk.cuh"
#include <cerrno>
#include <cmath>
#include <fcntl.h>
#include <mutex>
#include <sys/vfs.h>
#include <linux/magic.h>
#include <unistd.h>
struct xing_gpu_layer {
#define XING_POINTER(f, name, type, bytes) const uint8_t *f;
    XING_BASE(XING_POINTER)
    XING_DENSE(XING_POINTER)
    XING_MOE(XING_POINTER)
    XING_MTP(XING_POINTER)
#undef XING_POINTER
        const xing41::expert *expert;
    float latent_unit;
    uint32_t quant; // GGUF type of this block's projection matrices
};
struct xing_gpu_weights {
    xing_gpu_layer layer[XING_ALL_LAYERS];
    ds4_gpu_tensor *table;
    const uint8_t *lm;
    const xing41::bf *norm;
    uint32_t lm_quant;
    mutable std::once_flag q4p_once;
    mutable bool q4p_fit;
};
extern "C" void ds4_gpu_xing41_unbind(xing_gpu_weights *w) {
    if (w) {
        ds4_gpu_tensor_free(w->table);
        delete w;
    }
}
extern "C" xing_gpu_weights *ds4_gpu_xing41_bind(const void *map, uint64_t size, const xing_weights *host) {
    if (!host || !host->valid)
        return nullptr;
    auto *w = new (std::nothrow) xing_gpu_weights{};
    if (!w)
        return nullptr;
    bool ok = true;
    auto get = [&](xing_span s) -> const uint8_t * {
        const auto *p = s.bytes && s.offset <= size && s.bytes <= size - s.offset
                            ? (const uint8_t *)cuda_model_range_ptr(map, s.offset, s.bytes, "Xing weight")
                            : nullptr;
        if (!p)
            ok = false;
        return p;
    };
    w->lm = get(host->lm);
    w->lm_quant = host->lm.type;
    w->norm = (const xing41::bf *)get(host->final_norm);
    unsigned layers = XING_LAYERS + (host->mtp ? 1 : 0);
    w->table = ds4_gpu_tensor_alloc((layers - 3) * 256 * sizeof(xing41::expert));
    if (!w->table)
        ok = false;
    for (unsigned i = 0; i < layers && ok; ++i) {
        const xing_layer &l = host->layer[i];
        xing_gpu_layer &g = w->layer[i];
#define XING_GET(f, name, type, bytes) g.f = get(l.f);
        if (i == XING_LAYERS) {
            XING_MTP(XING_GET)
        }
        XING_BASE(XING_GET)
        // The Rust inventory pins one type per part: the body's policy or the MTP part's Q8_0.
        g.quant = l.qa.type;
        // RMS-normalized 512-vectors are bounded by sqrt(512) before the learned gain.
        // A fixed power of two makes temporary E4M3 rows independent of subsequent keys.
        if (ok) {
            const auto *gain = (const xing41::bf *)((const uint8_t *)map + l.kn.offset);
            float peak = 0.f;
            for (unsigned d = 0; d < 512; d++) { peak = fmaxf(peak, fabsf(float(gain[d]))); }
            g.latent_unit = exp2f(ceilf(log2f(fmaxf(1e-4f, sqrtf(512.f) * peak) / 448.f)));
        }
        if (i < 3) {
            XING_DENSE(XING_GET)
        } else {
            XING_MOE(XING_GET)
            xing41::expert table[XING_EXPERTS]{};
            for (unsigned e = 0; e < XING_EXPERTS; ++e)
                for (unsigned p = 0; p < 3; ++p) {
                    table[e].slot[p] = get(l.expert[e][p]);
                    table[e].slot[p + 3] = get(l.expert[e][p + 3]);
                }
            g.expert = (const xing41::expert *)w->table->ptr + (i - 3) * 256;
            if (!ds4_gpu_tensor_write(w->table, (i - 3) * sizeof(table), table, sizeof(table)))
                ok = false;
        }
#undef XING_GET
    }
    if (!ok) {
        ds4_gpu_xing41_unbind(w);
        return nullptr;
    }
    return w;
}

struct xing_work {
    float h[4096], x[4096], branch[4096], qa[1536], q[128 * 192], kv[576], iq[64 * 128], ik[128], iw[64];
    float qlat[128 * 512], att[128 * 512], values[128 * 128], attention_scores[128 * 2048];
    float gate[18432], up[18432], parts[8 * 4096], logits[131072], router[256], weight[8];
    uint32_t ids[8], selected[2048];
    xing41::byte query[64 * 132], embedding[8192], rows[2048 * 656];
};
struct xing_mtp_work {
    float last_hidden[XING_H];
    float joined[2 * XING_H];
};
struct xing_batch {
#define XING_PTR(field, cols) float *field;
    XING_BATCH_FLOATS(XING_PTR)
#undef XING_PTR
};
static xing_batch xing_batch_view(xing_gpu_graph *g) {
    xing_batch b{};
    float *p = (float *)g->batch->ptr;
#define XING_SLICE(field, cols) b.field = p; p += (size_t)g->cap * (cols);
    XING_BATCH_FLOATS(XING_SLICE)
#undef XING_SLICE
    return b;
}

static_assert(sizeof(xing_work) + sizeof(xing_gpu_graph) < 8 * 1048576, "update xing_memory scratch");
extern "C" void ds4_gpu_xing41_free(xing_gpu_graph *g) {
    if (!g)
        return;
    if (g->fd != -1)
        close(g->fd);
    if (g->trace)
        fprintf(stderr, "ds4: Xing active cache ctx=%u hot=%u evictions=%llu cold_runs=%llu logical_cold_bytes=%llu\n",
                g->ctx, g->hot, (unsigned long long)g->evicted_rows, (unsigned long long)g->cold_reads,
                (unsigned long long)g->cold_bytes);
    ds4_gpu_tensor_free(g->keys);
    ds4_gpu_tensor_free(g->pool);
    if (!g->borrowed_work) {
        ds4_gpu_tensor_free(g->work);
        ds4_gpu_tensor_free(g->batch);
        ds4_gpu_tensor_free(g->scores);
        delete[] g->host_embed;
    }
    ds4_gpu_tensor_free(g->mtp_work);
    delete[] g->mtp_logits;
    delete g->trial;
    delete g;
}
extern "C" xing_gpu_graph *ds4_gpu_xing41_create(uint32_t ctx, uint32_t cap, const char *dir, bool mtp,
                                                    xing_gpu_graph *owner) {
    if (!ctx || ctx > XING_CTX || !cap || cap > ctx || cap > XING_MAX_CHUNK)
        return nullptr;
    auto *g = new (std::nothrow) xing_gpu_graph{};
    if (!g)
        return nullptr;
    g->fd = -1;
    const unsigned layers = XING_LAYERS + (mtp ? 1 : 0);
    g->ctx = ctx;
    g->cap = cap;
    const char *q8 = getenv("DS4_XING41_PREFILL_Q8");
    g->batch_q8 = !q8 || strcmp(q8, "0");
    const char *moe = getenv("DS4_XING41_EXPERT_MMA");
    g->batch_moe = !moe || strcmp(moe, "0");
    const char *mla = getenv("DS4_XING41_MLA");
    g->batch_mla = !mla || strcmp(mla, "0");
    const char *split = getenv("DS4_XING41_DECODE_MLA");
    g->decode_mla = g_cuda_sm121 && (!split || strcmp(split, "0"));
    if (owner) {
        if (owner->ctx != ctx || owner->cap != cap || mtp) { delete g; return nullptr; }
        g->borrowed_work = true;
        g->work = owner->work;
        g->scores = owner->scores;
        g->batch = owner->batch;
        g->host_embed = owner->host_embed;
    } else if (cap > 1) {
        g->batch = ds4_gpu_tensor_alloc(xing_batch_bytes(cap));
        g->host_embed = new (std::nothrow) uint16_t[(size_t)cap * XING_H];
        if (!g->batch || !g->host_embed) { ds4_gpu_xing41_free(g); return nullptr; }
    }
    g->hot = std::min<unsigned>(ctx, XING_HOT);
    const char *trace = getenv("DS4_XING41_TRACE_CACHE");
    g->trace = trace && !strcmp(trace, "1");
    if (ctx > g->hot) {
        if (!dir || !*dir) {
            ds4_gpu_xing41_free(g);
            return nullptr;
        }
        std::string pattern = std::string(dir) + "/xing-mla-XXXXXX";
        g->fd = mkstemp(pattern.data());
        if (g->fd < 0) {
            ds4_gpu_xing41_free(g);
            return nullptr;
        }
        struct statfs fs;
        if (unlink(pattern.c_str()) != 0 || fstatfs(g->fd, &fs) != 0 || fs.f_type == TMPFS_MAGIC ||
            fs.f_type == RAMFS_MAGIC || posix_fallocate(g->fd, 0, (off_t)layers * ctx * XING_LATENT) != 0) {
            fprintf(stderr, "ds4: Xing requires disk-backed spill space for %llu bytes in %s\n",
                    (unsigned long long)layers * ctx * XING_LATENT, dir);
            ds4_gpu_xing41_free(g);
            return nullptr;
        }
        (void)posix_fadvise(g->fd, 0, 0, POSIX_FADV_RANDOM);
    }
    if (mtp) {
        g->mtp_work = ds4_gpu_tensor_alloc(sizeof(xing_mtp_work));
        g->mtp_logits = new (std::nothrow) float[XING_VOCAB];
        g->trial = new (std::nothrow) xing_trial{};
        if (!g->mtp_work || !g->mtp_logits || !g->trial) {
            ds4_gpu_xing41_free(g);
            return nullptr;
        }
    }
    g->keys = ds4_gpu_tensor_alloc((uint64_t)layers * ctx * XING_KEY);
    g->pool = ds4_gpu_tensor_alloc((uint64_t)layers * g->hot * XING_LATENT);
    if (!owner) {
        g->scores = ds4_gpu_tensor_alloc((uint64_t)ctx * sizeof(float));
        g->work = ds4_gpu_tensor_alloc(sizeof(xing_work));
    }
    if (!g->keys || !g->pool || !g->scores || !g->work) {
        ds4_gpu_xing41_free(g);
        return nullptr;
    }
    return g;
}

struct xing_attn_row {
    float *q, *kv, *iq, *ik, *iw, *values;
};
enum class xing_cache_form { gathered, indexed };
static bool xing_cache(xing_gpu_graph *g, unsigned il, unsigned pos, xing_work *s, const xing_attn_row &row,
                       cudaStream_t stream, xing_cache_form form = xing_cache_form::gathered) {
    using namespace xing41;
    auto *keys = (byte *)g->keys->ptr + size_t(il) * g->ctx * XING_KEY;
    auto *pool = (byte *)g->pool->ptr + size_t(il) * g->hot * XING_LATENT;
    byte *slot = pool + (pos % g->hot) * XING_LATENT;
    auto *scores = (float *)g->scores->ptr;
    unsigned n = std::min<unsigned>(pos + 1, XING_TOPK);
    // Write only the row about to leave the hot ring, before replacing it.
    if (pos >= g->hot) {
        unsigned victim = pos - g->hot;
        off_t off = ((off_t)il * g->ctx + victim) * XING_LATENT;
        if (cudaMemcpyAsync(g->packed, slot, XING_LATENT, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess || !xing_io(g->fd, XING_FILE_WRITE, g->packed, XING_LATENT, off))
            return false;
        ++g->evicted_rows;
    }
    latent_pack<<<4, 128, 0, stream>>>(slot, row.kv);
    index_pack<<<1, 128, 0, stream>>>(keys + size_t(pos) * XING_KEY, row.ik);
    if (pos + 1 <= XING_TOPK) {
        if (form == xing_cache_form::gathered) { consecutive<<<(n + 255) / 256, 256, 0, stream>>>(s->selected, n); }
    } else if (form == xing_cache_form::indexed) {
        index_pack<true><<<64, 128, 0, stream>>>(s->query, row.iq, row.iw);
        if (ernie_score_launch<1>(scores, s->query, row.iw, keys, 1, pos, pos + 1, pos + 1, g_cuda_sm_count, stream) !=
            cudaSuccess) { return false; }
        if (pos + 1 >= 32768) {
            // The serialized selector finishes before the flash kernel borrows its scratch.
            auto *scratch = (uint32_t *)s->attention_scores;
            if (axk2_topk_wide<XING_TOPK>(s->selected, scores, 1, pos + 1, pos + 1, scratch, 32, stream) != cudaSuccess) {
                return false;
            }
        } else {
            axk2_topk_kernel<XING_TOPK><<<1, AXK2_TOPK_THREADS, 0, stream>>>(s->selected, scores, pos + 1, pos + 1);
        }
    } else {
        index_pack<<<64, 128, 0, stream>>>(s->query, row.iq);
        index_scores<<<(pos + 8) / 8, 256, 0, stream>>>(scores, s->query, keys, row.iw, pos + 1);
        axk2_topk_kernel<XING_TOPK><<<1, AXK2_TOPK_THREADS, 0, stream>>>(s->selected, scores, pos + 1, pos + 1);
    }
    if (form == xing_cache_form::indexed) { return cudaGetLastError() == cudaSuccess; }
    const unsigned oldest = pos + 1 > g->hot ? pos + 1 - g->hot : 0;
    if (oldest) {
        if (cudaMemcpyAsync(g->selected, s->selected, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) !=
                cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess)
            return false;
        bool misses = false;
        // Top-k emits two index-ordered classes. Combine only consecutive misses.
        for (unsigned j = 0; j < n;) {
            unsigned t = g->selected[j];
            if (t > pos)
                return false;
            if (t >= oldest) {
                ++j;
                continue;
            }
            unsigned end = j + 1;
            while (end < n && g->selected[end] == t + end - j && g->selected[end] < oldest)
                ++end;
            if (!xing_io(g->fd, XING_FILE_READ, g->packed + j * XING_LATENT, (end - j) * XING_LATENT,
                         ((off_t)il * g->ctx + t) * XING_LATENT))
                return false;
            ++g->cold_reads;
            g->cold_bytes += (end - j) * XING_LATENT;
            j = end;
            misses = true;
        }
        if (misses &&
            cudaMemcpyAsync(s->rows, g->packed, n * XING_LATENT, cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return false;
    }
    gather<<<n, 128, 0, stream>>>(s->rows, pool, s->selected, g->hot, oldest);
    return cudaGetLastError() == cudaSuccess;
}
static bool xing_attend_row(xing_gpu_graph *g, const xing_gpu_layer &w, unsigned il, unsigned pos,
                            xing_work *s, const xing_attn_row &row, cudaStream_t stream,
                            xing_cache_form form = xing_cache_form::gathered) {
    using namespace xing41;
    if (!xing_cache(g, il, pos, s, row, stream, form))
        return false;
    unsigned n = std::min<unsigned>(pos + 1, XING_TOPK);
    static const bool sliced = [] { const char *v = getenv("DS4_XING41_DECODE_ABSORB"); return !v || strcmp(v, "0"); }();
    const bool q4k = sliced && w.quant == XING_Q4_K;
    if (q4k) {
        absorb_q4k<<<128, 256, 0, stream>>>(s->qlat, row.q, w.kb);
    } else {
        absorb<<<dim3(4, 128), 128, 0, stream>>>(s->qlat, row.q, w.kb, w.quant);
    }
    if (form == xing_cache_form::indexed) {
        const unsigned tiles = (n + GLMVQ_FA_KEYS - 1) / GLMVQ_FA_KEYS;
        const unsigned per = std::max(1u, (tiles + 15) / 16), splits = (tiles + per - 1) / per;
        auto *part = splits > 1 ? xing_batch_view(g).up : nullptr;
        auto *stats = part ? part + (size_t)splits * 128 * 512 : nullptr;
        auto *pool = (const byte *)g->pool->ptr + (size_t)il * g->hot * XING_LATENT;
        ax_fa_kernel<float, ax_fa_keys::xing><<<dim3(1, splits, 2), GLMVQ_FA_THREADS, ERNIE_FA_SMEM, stream>>>(
            s->att, part, stats, row.q, s->qlat, {pool, nullptr}, nullptr, nullptr, s->selected, pos, per, mla_scale);
        if (part) { l31_fa_combine<<<dim3(1, 128), 256, 0, stream>>>(s->att, part, stats, splits); }
    } else {
        mla_scores<<<dim3((n + 7) / 8, 128), 256, 0, stream>>>(s->attention_scores, s->rows, s->qlat, row.q, n);
        softmax<<<128, 256, 0, stream>>>(s->attention_scores, n);
        attend<<<dim3(4, 128), 128, 0, stream>>>(s->att, s->rows, s->attention_scores, n);
    }
    if (q4k) {
        value_q4k<<<dim3(16, 128), 256, 0, stream>>>(row.values, s->att, w.kb);
    } else {
        value_proj<<<dim3(16, 128), 256, 0, stream>>>(row.values, s->att, w.kb, w.quant);
    }
    return cudaGetLastError() == cudaSuccess;
}

__global__ void xing_decode_items(glmvq_decode_item *items, const xing41::expert *table, const uint32_t *ids) {
    const unsigned e = threadIdx.x;
    const xing41::expert expert = table[ids[e]];
    auto matrix = [&](unsigned m) {
        unsigned rows = m == 2 ? XING_H : 2048, cols = m == 2 ? 2048 : XING_H;
        const uint8_t *p = expert.slot[m] + 128, *low = p + rows * sizeof(__half);
        return glmvq_matrix{low, low + (size_t)rows * cols * 3 / 16, nullptr, (const __half *)p,
                            rows, cols, GLMVQ_E4M3, expert.slot[m + 3] + 128, nullptr};
    };
    items[e] = {matrix(0), matrix(1), matrix(2), e};
}

static bool xing_persist_ready() {
    constexpr unsigned book = glmvq_decode_books<13, true>();
    static const bool ready =
        cudaFuncSetAttribute(glmvq_decode_gu<13, 8, GLMVQ_DEC_NORMAL, GLMVQ_GAIN_DOT, 2048, GLMVQ_CLAMP_SILU, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, book + XING_H * 2) == cudaSuccess &&
        cudaFuncSetAttribute(glmvq_decode_down<13, 8, GLMVQ_GAIN_DOT, 2048, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, book + XING_USED * 2048 * 2) == cudaSuccess;
    return ready;
}
static void xing_persist(const xing_gpu_layer &w, xing_work *s, const float *x, unsigned sms, cudaStream_t st) {
    constexpr unsigned book = glmvq_decode_books<13, true>();
    static_assert(offsetof(xing_work, attention_scores) % alignof(glmvq_decode_item) == 0);
    auto *items = (glmvq_decode_item *)s->attention_scores;
    auto *mid = (xing41::bf *)s->gate;
    xing_decode_items<<<1, XING_USED, 0, st>>>(items, w.expert, s->ids);
    glmvq_decode_gu<13, 8, GLMVQ_DEC_NORMAL, GLMVQ_GAIN_DOT, 2048, GLMVQ_CLAMP_SILU, true>
        <<<sms, 256, book + XING_H * 2, st>>>(items, (const uint4 *)w.book, x, mid, INFINITY, nullptr, nullptr,
                                               (const uint4 *)w.resbook);
    glmvq_decode_down<13, 8, GLMVQ_GAIN_DOT, 2048, true><<<sms, 256, book + XING_USED * 2048 * 2, st>>>(
        items, (const uint4 *)w.book, mid, s->parts, (const uint4 *)w.resbook);
}

static void xing_expert_row(const xing_gpu_layer &w, xing_work *s, const float *input, float *h, const float *shared,
                            const float *router, cudaStream_t stream) {
    using namespace xing41;
    route<<<1, 256, 0, stream>>>(s->ids, s->weight, router, (const float *)w.bias);
    static const bool enabled = [] { const char *v = getenv("DS4_XING41_DECODE_EXPERT"); return !v || strcmp(v, "0"); }();
    if (enabled && g_cuda_sm121 && xing_persist_ready()) {
        xing_persist(w, s, input, g_cuda_sm_count, stream);
    } else {
        vq_dot<0><<<dim3(256, 8), 256, 0, stream>>>(s->gate, input, w.expert, s->ids, w.book, w.resbook);
        vq_dot<1><<<dim3(256, 8), 256, 0, stream>>>(s->up, input, w.expert, s->ids, w.book, w.resbook);
        swiglu<<<64, 256, 0, stream>>>(s->gate, s->up, 8 * 2048);
        vq_dot<2><<<dim3(512, 8), 256, 0, stream>>>(s->parts, s->gate, w.expert, s->ids, w.book, w.resbook);
    }
    combine<<<16, 256, 0, stream>>>(h, shared, s->parts, s->weight);
}

// Matrices reading one decode row share its Q8_1 copy.
static bool xing_linear_many(float *const *out, const uint8_t *const *w, const int *m, int count, uint32_t quant,
                             const float *x, unsigned k, cudaStream_t st) {
    static const bool enabled = [] { const char *v = getenv("DS4_XING41_DECODE_Q8"); return !v || strcmp(v, "0"); }();
    if (enabled && g_cuda_sm121) {
        const auto *weights = (const void *const *)w;
        return (quant == XING_Q4_K ? ds4_mmq_q4_K_dense_vec_many(weights, out, m, count, x, 1, k, st)
                                   : ds4_mmq_q8_0_dense_vec_many(weights, out, m, count, x, 1, k, st)) == 0;
    }
    for (int i = 0; i < count; i++) {
        xing41::matvec<<<(m[i] + 7) / 8, 256, 0, st>>>(out[i], w[i], x, m[i], k, quant);
    }
    return cudaGetLastError() == cudaSuccess;
}
static bool xing_linear(float *out, const uint8_t *w, uint32_t quant, const float *x, unsigned m, unsigned k,
                        cudaStream_t st) {
    const int rows = m;
    return xing_linear_many(&out, &w, &rows, 1, quant, x, k, st);
}

static bool xing_split_ready() {
    static const bool ready = cudaFuncSetAttribute(ax_fa_kernel<float, ax_fa_keys::xing>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_FA_SMEM) == cudaSuccess;
    return ready;
}
static bool xing_block(xing_gpu_graph *g, const xing_gpu_layer &w, unsigned il, unsigned pos, xing_work *s,
                       cudaStream_t stream) {
    using namespace xing41;
    rms<<<1, 256, 0, stream>>>(s->x, s->h, (const bf *)w.an, 4096, 1e-5f);
    float *const down_out[] = {s->qa, s->kv};
    const uint8_t *const down_w[] = {w.qa, w.ka};
    const int down_m[] = {1536, 576};
    if (!xing_linear_many(down_out, down_w, down_m, 2, w.quant, s->x, 4096, stream)) { return false; }
    rms<<<1, 256, 0, stream>>>(s->qa, s->qa, (const bf *)w.qn, 1536, 1e-6f);
    rms<<<1, 256, 0, stream>>>(s->kv, s->kv, (const bf *)w.kn, 512, 1e-6f);
    // Index queries share the normalized q_a row once any key is dropped.
    const bool indexed = pos + 1 > XING_TOPK;
    float *const up_out[] = {s->q, s->iq};
    const uint8_t *const up_w[] = {w.qb, w.iq};
    const int up_m[] = {24576, 8192};
    if (!xing_linear_many(up_out, up_w, up_m, indexed ? 2 : 1, w.quant, s->qa, 1536, stream)) { return false; }
    rope<<<128, 32, 0, stream>>>(s->q + 128, 192, pos, false);
    rope<<<1, 32, 0, stream>>>(s->kv + 512, 64, pos, false);
    matvec16<<<16, 256, 0, stream>>>(s->ik, (const bf *)w.ik, s->x, 128, 4096);
    index_norm<<<1, 128, 0, stream>>>(s->ik, (const float *)w.in, (const float *)w.ib);
    rope<<<1, 32, 0, stream>>>(s->ik, 128, pos, true);
    if (indexed) {
        rope<<<64, 32, 0, stream>>>(s->iq, 128, pos, true);
        matvec16<<<8, 256, 0, stream>>>(s->iw, (const bf *)w.iw, s->x, 64, 4096);
    }
    xing_attn_row row{s->q, s->kv, s->iq, s->ik, s->iw, s->values};
    const auto form = g->decode_mla && g->batch && pos < g->hot && xing_split_ready()
        ? xing_cache_form::indexed : xing_cache_form::gathered;
    if (!xing_attend_row(g, w, il, pos, s, row, stream, form)) { return false; }
    if (!xing_linear(s->branch, w.o, w.quant, s->values, 4096, 16384, stream)) { return false; }
    add<<<16, 256, 0, stream>>>(s->h, s->branch, 4096);
    rms<<<1, 256, 0, stream>>>(s->x, s->h, (const bf *)w.fn, 4096, 1e-5f);
    unsigned width = il < 3 ? 18432 : 2048;
    float *const ffn_out[] = {s->gate, s->up};
    const uint8_t *const ffn_w[] = {il < 3 ? w.gate : w.shared_gate, il < 3 ? w.up : w.shared_up};
    const int ffn_m[] = {(int)width, (int)width};
    if (!xing_linear_many(ffn_out, ffn_w, ffn_m, 2, w.quant, s->x, 4096, stream)) { return false; }
    swiglu<<<width / 256, 256, 0, stream>>>(s->gate, s->up, width);
    if (!xing_linear(s->branch, il < 3 ? w.down : w.shared_down, w.quant, s->gate, 4096, width, stream)) { return false; }
    if (il < 3)
        add<<<16, 256, 0, stream>>>(s->h, s->branch, 4096);
    else {
        matvec16<<<32, 256, 0, stream>>>(s->router, (const float *)w.router, s->x, 256, 4096);
        xing_expert_row(w, s, s->x, s->h, s->branch, s->router, stream);
    }
    return cudaGetLastError() == cudaSuccess;
}
static bool xing_output(xing_work *s, const xing_gpu_weights *w, const float *hidden, float *out, cudaStream_t stream) {
    if (!xing_linear(s->logits, w->lm, w->lm_quant, hidden, XING_VOCAB, XING_H, stream)) { return false; }
    return cudaMemcpyAsync(out, s->logits, XING_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess;
}

static bool xing_mtp_input(xing_work *s, xing_mtp_work *m, const xing_gpu_layer &l, cudaStream_t stream) {
    using namespace xing41;
    rms<<<1, 256, 0, stream>>>(m->joined, s->h, (const float *)l.enorm, XING_H, 1e-5f);
    rms<<<1, 256, 0, stream>>>(m->joined + XING_H, m->last_hidden, (const float *)l.hnorm, XING_H, 1e-5f);
    return xing_linear(s->h, l.eh, l.quant, m->joined, XING_H, 2 * XING_H, stream);
}

// At main token t (t>0), the predictor consumes [enorm(embed[t]),hnorm(final_hidden[t-1])].
// Its own KV cache appends at t-1; both aligned output distributions predict token t+1.
static bool xing_mtp_pair(xing_gpu_graph *g, const xing_gpu_weights *w, xing_work *s, unsigned t, bool read_logits,
                          cudaStream_t stream) {
    using namespace xing41;
    auto *m = (xing_mtp_work *)g->mtp_work->ptr;
    const auto &l = w->layer[XING_LAYERS];
    if (!xing_mtp_input(s, m, l, stream)) { return false; }
    if (!xing_block(g, l, XING_LAYERS, t - 1, s, stream))
        return false;
    if (!read_logits)
        return true;
    rms<<<1, 256, 0, stream>>>(s->x, s->h, (const float *)l.mtp_norm, XING_H, 1e-5f);
    return xing_output(s, w, s->x, g->mtp_logits, stream);
}

extern "C" bool ds4_gpu_xing41_mtp_logits(const xing_gpu_graph *g, unsigned frontier, float *out) {
    if (!g || !out || !g->mtp_logits || frontier < 2 || g->mtp_frontier != frontier)
        return false;
    memcpy(out, g->mtp_logits, XING_VOCAB * sizeof(float));
    return true;
}

extern "C" bool ds4_gpu_xing41_token(xing_gpu_graph *g, const xing_gpu_weights *w, unsigned pos, const void *emb,
                                     float *logits) {
    if (!g || !w || !emb || pos != g->position || pos >= g->ctx)
        return false;
    using namespace xing41;
    auto stream = ds4_current_stream();
    auto *s = (xing_work *)g->work->ptr;
    g->mtp_frontier = 0;
    if (cudaMemcpyAsync(s->embedding, emb, 8192, cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    embed<<<16, 256, 0, stream>>>(s->h, (const bf *)s->embedding);
    if (g->mtp_work && pos && !g->resume_mtp) {
        if (!xing_mtp_pair(g, w, s, pos, logits != nullptr, stream))
            return false;
        embed<<<16, 256, 0, stream>>>(s->h, (const bf *)s->embedding);
    }
    for (unsigned il = 0; il < XING_LAYERS; ++il)
        if (!xing_block(g, w->layer[il], il, pos, s, stream))
            return false;
    if (pos >= g->hot && ((pos - g->hot + 1) % 256) == 0) {
        if (fdatasync(g->fd) != 0)
            return false;
        (void)posix_fadvise(g->fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (logits || g->mtp_work) {
        float *hidden = g->mtp_work ? ((xing_mtp_work *)g->mtp_work->ptr)->last_hidden : s->x;
        rms<<<1, 256, 0, stream>>>(hidden, s->h, w->norm, XING_H, 1e-5f);
        if (logits && !xing_output(s, w, hidden, logits, stream))
            return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return false;
    if (g->mtp_work && logits && pos && !g->resume_mtp) {
        for (unsigned j = 0; j < XING_VOCAB; ++j)
            if (!std::isfinite(g->mtp_logits[j]))
                return false;
        g->mtp_frontier = pos + 1;
    }
    g->position = pos + 1;
    g->resume_mtp = false;
    return true;
}
