/* Included by ds4_cuda.cu. Scalar-width CUDA target bring-up, using the
 * pinned PyTorch checkpoint's FP32 forward as the arithmetic reference. */
#include "cuda/xing41_kernels.cuh"
#include "cuda/axk2_topk.cuh"
#include <cerrno>
#include <fcntl.h>
#include <sys/vfs.h>
#include <linux/magic.h>
#include <unistd.h>
struct xing_gpu_layer {
#define XING_POINTER(f, name, type, bytes) const uint8_t *f;
    XING_BASE(XING_POINTER)
    XING_DENSE(XING_POINTER) XING_MOE(XING_POINTER)
#undef XING_POINTER
        const xing41::expert *expert;
};
struct xing_gpu_weights {
    xing_gpu_layer layer[XING_LAYERS];
    ds4_gpu_tensor *table;
    const uint8_t *lm;
    const xing41::bf *norm;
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
    w->norm = (const xing41::bf *)get(host->final_norm);
    w->table = ds4_gpu_tensor_alloc((XING_LAYERS - 3) * 256 * sizeof(xing41::expert));
    if (!w->table)
        ok = false;
    for (unsigned i = 0; i < XING_LAYERS && ok; ++i) {
        const xing_layer &l = host->layer[i];
        xing_gpu_layer &g = w->layer[i];
#define XING_GET(f, name, type, bytes) g.f = get(l.f);
        XING_BASE(XING_GET)
        if (i < 3) {
            XING_DENSE(XING_GET)
        } else {
            XING_MOE(XING_GET)
            xing41::expert table[XING_EXPERTS]{};
            for (unsigned e = 0; e < XING_EXPERTS; ++e)
                for (unsigned p = 0; p < 3; ++p) {
                    table[e].base[p] = get(l.expert[e][p]);
                    table[e].res[p] = get(l.expert[e][p + 3]);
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
struct xing_gpu_graph {
    ds4_gpu_tensor *keys, *pool, *work, *scores;
    unsigned ctx, hot;
    uint64_t cold_reads = 0, cold_bytes = 0, evicted_rows = 0;
    bool trace = false;
    int fd = -1;
    uint32_t selected[XING_TOPK]{};
    uint8_t packed[XING_TOPK * XING_LATENT]{};
};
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
    ds4_gpu_tensor_free(g->work);
    ds4_gpu_tensor_free(g->scores);
    delete g;
}
extern "C" xing_gpu_graph *ds4_gpu_xing41_create(uint32_t ctx, const char *dir) {
    if (!ctx || ctx > XING_CTX)
        return nullptr;
    auto *g = new (std::nothrow) xing_gpu_graph{};
    if (!g)
        return nullptr;
    g->ctx = ctx;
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
            fs.f_type == RAMFS_MAGIC || posix_fallocate(g->fd, 0, (off_t)XING_LAYERS * ctx * XING_LATENT) != 0) {
            fprintf(stderr, "ds4: Xing requires disk-backed spill space for %llu bytes in %s\n",
                    (unsigned long long)XING_LAYERS * ctx * XING_LATENT, dir);
            ds4_gpu_xing41_free(g);
            return nullptr;
        }
        (void)posix_fadvise(g->fd, 0, 0, POSIX_FADV_RANDOM);
    }
    g->keys = ds4_gpu_tensor_alloc((uint64_t)XING_LAYERS * ctx * XING_KEY);
    g->pool = ds4_gpu_tensor_alloc((uint64_t)XING_LAYERS * g->hot * XING_LATENT);
    g->scores = ds4_gpu_tensor_alloc((uint64_t)ctx * sizeof(float));
    g->work = ds4_gpu_tensor_alloc(sizeof(xing_work));
    if (!g->keys || !g->pool || !g->scores || !g->work) {
        ds4_gpu_xing41_free(g);
        return nullptr;
    }
    return g;
}

static bool xing_io(int fd, bool write, uint8_t *dst, size_t bytes, off_t offset) {
    while (bytes) {
        ssize_t n = write ? pwrite(fd, dst, bytes, offset) : pread(fd, dst, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        dst += n;
        bytes -= n;
        offset += n;
    }
    return true;
}
static bool xing_cache(xing_gpu_graph *g, unsigned il, unsigned pos, xing_work *s, cudaStream_t stream) {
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
            cudaStreamSynchronize(stream) != cudaSuccess || !xing_io(g->fd, true, g->packed, XING_LATENT, off))
            return false;
        ++g->evicted_rows;
    }
    latent_pack<<<4, 128, 0, stream>>>(slot, s->kv);
    index_pack<<<1, 128, 0, stream>>>(keys + size_t(pos) * XING_KEY, s->ik);
    if (pos + 1 <= XING_TOPK)
        consecutive<<<(n + 255) / 256, 256, 0, stream>>>(s->selected, n);
    else {
        index_pack<<<64, 128, 0, stream>>>(s->query, s->iq);
        index_scores<<<(pos + 8) / 8, 256, 0, stream>>>(scores, s->query, keys, s->iw, pos + 1);
        axk2_topk_kernel<2048><<<1, AXK2_TOPK_THREADS, 0, stream>>>(s->selected, scores, pos + 1, pos + 1);
    }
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
            if (!xing_io(g->fd, false, g->packed + j * XING_LATENT, (end - j) * XING_LATENT,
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
static bool xing_block(xing_gpu_graph *g, const xing_gpu_layer &w, unsigned il, unsigned pos, xing_work *s,
                       cudaStream_t stream) {
    using namespace xing41;
    auto linear = [&](float *out, const byte *wt, const float *x, unsigned m, unsigned k) {
        matvec<<<(m + 7) / 8, 256, 0, stream>>>(out, wt, x, m, k);
    };
    rms<<<1, 256, 0, stream>>>(s->x, s->h, (const bf *)w.an, 4096, 1e-5f);
    linear(s->qa, w.qa, s->x, 1536, 4096);
    rms<<<1, 256, 0, stream>>>(s->qa, s->qa, (const bf *)w.qn, 1536, 1e-6f);
    linear(s->kv, w.ka, s->x, 576, 4096);
    rms<<<1, 256, 0, stream>>>(s->kv, s->kv, (const bf *)w.kn, 512, 1e-6f);
    linear(s->q, w.qb, s->qa, 24576, 1536);
    rope<<<128, 32, 0, stream>>>(s->q + 128, 192, pos, false);
    rope<<<1, 32, 0, stream>>>(s->kv + 512, 64, pos, false);
    matvec<<<16, 256, 0, stream>>>(s->ik, (const bf *)w.ik, s->x, 128, 4096);
    index_norm<<<1, 128, 0, stream>>>(s->ik, (const float *)w.in, (const float *)w.ib);
    rope<<<1, 32, 0, stream>>>(s->ik, 128, pos, true);
    if (pos + 1 > XING_TOPK) {
        linear(s->iq, w.iq, s->qa, 8192, 1536);
        rope<<<64, 32, 0, stream>>>(s->iq, 128, pos, true);
        matvec<<<8, 256, 0, stream>>>(s->iw, (const bf *)w.iw, s->x, 64, 4096);
    }
    if (!xing_cache(g, il, pos, s, stream))
        return false;
    unsigned n = std::min<unsigned>(pos + 1, XING_TOPK);
    absorb<<<dim3(4, 128), 128, 0, stream>>>(s->qlat, s->q, w.kb);
    mla_scores<<<dim3((n + 7) / 8, 128), 256, 0, stream>>>(s->attention_scores, s->rows, s->qlat, s->q, n);
    softmax<<<128, 256, 0, stream>>>(s->attention_scores, n);
    attend<<<dim3(4, 128), 128, 0, stream>>>(s->att, s->rows, s->attention_scores, n);
    value_proj<<<dim3(16, 128), 256, 0, stream>>>(s->values, s->att, w.kb);
    linear(s->branch, w.o, s->values, 4096, 16384);
    add<<<16, 256, 0, stream>>>(s->h, s->branch, 4096);
    rms<<<1, 256, 0, stream>>>(s->x, s->h, (const bf *)w.fn, 4096, 1e-5f);
    unsigned width = il < 3 ? 18432 : 2048;
    linear(s->gate, il < 3 ? w.gate : w.shared_gate, s->x, width, 4096);
    linear(s->up, il < 3 ? w.up : w.shared_up, s->x, width, 4096);
    swiglu<<<width / 256, 256, 0, stream>>>(s->gate, s->up, width);
    linear(s->branch, il < 3 ? w.down : w.shared_down, s->gate, 4096, width);
    if (il < 3)
        add<<<16, 256, 0, stream>>>(s->h, s->branch, 4096);
    else {
        matvec<<<32, 256, 0, stream>>>(s->router, (const float *)w.router, s->x, 256, 4096);
        route<<<1, 256, 0, stream>>>(s->ids, s->weight, s->router, (const float *)w.bias);
        vq_dot<0><<<dim3(256, 8), 256, 0, stream>>>(s->gate, s->x, w.expert, s->ids, w.book, w.resbook);
        vq_dot<1><<<dim3(256, 8), 256, 0, stream>>>(s->up, s->x, w.expert, s->ids, w.book, w.resbook);
        swiglu<<<64, 256, 0, stream>>>(s->gate, s->up, 8 * 2048);
        vq_dot<2><<<dim3(512, 8), 256, 0, stream>>>(s->parts, s->gate, w.expert, s->ids, w.book, w.resbook);
        combine<<<16, 256, 0, stream>>>(s->h, s->branch, s->parts, s->weight);
    }
    return cudaGetLastError() == cudaSuccess;
}
extern "C" bool ds4_gpu_xing41_token(xing_gpu_graph *g, const xing_gpu_weights *w, unsigned pos, const void *emb,
                                     float *logits) {
    if (!g || !w || !emb || pos >= g->ctx)
        return false;
    using namespace xing41;
    auto stream = ds4_current_stream();
    auto *s = (xing_work *)g->work->ptr;
    if (cudaMemcpyAsync(s->embedding, emb, 8192, cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    embed<<<16, 256, 0, stream>>>(s->h, (const bf *)s->embedding);
    for (unsigned il = 0; il < XING_LAYERS; ++il)
        if (!xing_block(g, w->layer[il], il, pos, s, stream))
            return false;
    // Bound dirty writes across all layers and release accumulated random-read
    // pages. This cache is disposable; the writeback is for resident pressure.
    if (pos >= g->hot && ((pos - g->hot + 1) % 256) == 0) {
        if (fdatasync(g->fd) != 0)
            return false;
        (void)posix_fadvise(g->fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (logits) {
        rms<<<1, 256, 0, stream>>>(s->x, s->h, w->norm, 4096, 1e-5f);
        matvec<<<131072 / 8, 256, 0, stream>>>(s->logits, w->lm, s->x, 131072, 4096);
        if (cudaMemcpyAsync(logits, s->logits, XING_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, stream) !=
            cudaSuccess)
            return false;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}
