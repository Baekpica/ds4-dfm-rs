/* Included by ds4_cuda.cu. GLM-5.4 VQ on CUDA (see ds4_glm54.h).
 *
 * A call runs up to `cap` tokens through the 106 evaluations, layer by layer.
 * Attention takes them `att` rows at a time; the experts of a layer then
 * serve the whole call, so an expert streamed from SSD is read once for all
 * its tokens. Decode is the same path at one row, with SIMT kernels.
 *
 * Latent rows and index keys are flat arrays mapped page by page as the
 * context grows; the expert pool gives up what they take. */
#include "cuda/glm54_kernels.cuh"
#include "cuda/mmq/ds4_mmq.h"
#include "cuda/axk2_topk.cuh"
#include "cuda/index_floor.cuh"
#include "cuda/glm_vq_decode.cuh"
#include "cuda/glm_vq_q4p.cuh"
#include "cuda/flash_tiles.cuh"
#ifdef DS4_CUDA_HAVE_MXF4
#include "cuda/glm_vq_q4f8.cuh"
#endif
#include "ds4_glm54_pool.cuh"
#include <algorithm>
#include <memory>
#include <numeric>

struct glm54_gpu_layer {
#define GLM54_POINTER(f, name, type, bytes) const uint8_t *f;
    GLM54_BASE(GLM54_POINTER)
    GLM54_INDEX(GLM54_POINTER)
    GLM54_DENSE(GLM54_POINTER)
    GLM54_MTP(GLM54_POINTER)
#undef GLM54_POINTER
    const uint8_t *router, *bias, *book;
    const float *key_norm;   // F32 LayerNorm weight, then bias
    uint32_t body, side;     // types of the Q4_K and Q8_0 matrices: the predictor stores all as Q8_0
};

struct glm54_gpu_weights {
    glm54_gpu_layer layer[GLM54_ALL_LAYERS];
    const uint8_t *lm, *norm, *loop_gate[GLM54_CYCLES], *loop_bias[GLM54_CYCLES];
    ds4_gpu_tensor *books, *norms, *plane;
    int embed_fd;            // rows are read as tokens need them
    uint64_t embed;          // offset of row 0
    std::unique_ptr<glm54::expert_pool> pool;
    uint64_t budget, rows;   // the pool and every graph's mapped rows share `budget` bytes
    bool mtp;
};

enum { GLM54_BOOK = 8192 * 8 };   // every codebook in the 13-bit kernels' size

// Scratch floats per attention row. Neighbours double as one buffer where noted in glm54_views.
#define GLM54_ATT_FLOATS(X)                                                                                            \
    X(x, GLM54_H) X(branch, GLM54_H) X(qa, GLM54_QA) X(kv, GLM54_KV) X(q, GLM54_Q) X(iq, GLM54_IDX_Q)                  \
    X(ik, GLM54_IDX_D) X(iw, GLM54_IDX_HEADS) X(codes, GLM54_IDX_Q / 4) X(qabs, GLM54_HEADS * GLM54_LATENT_D / 2)      \
    X(att, GLM54_HEADS * GLM54_LATENT_D / 2) X(values, GLM54_V) X(phases, GLM54_ROPE) X(router, GLM54_EXPERTS)         \
    X(prep, (GLM54_V + GLM54_V / 16 + 256) / 4 * 2)
// Bytes per token of a call.
#define GLM54_CALL_BYTES(X)                                                                                            \
    X(h, GLM54_H * 4) X(entry, GLM54_H * 2) X(act, GLM54_H) X(scales, 4)                      \
    X(ids, GLM54_USED * 4) X(weights, GLM54_USED * 4)                                                                  \
    X(selected, GLM54_LOOP_CHAINS * GLM54_TOPK * 4)

enum { GLM54_FEW = 6 };   // rows that attend and route one by one, each on every SM
enum { GLM54_FLOOR_ROWS = 64 };   // rows that pick their keys without score rows
enum { GLM54_DIRECT = 3 };   // rows that each read kv_b as stored: past them one BF16 copy costs less
enum { GLM54_PAIRS = 32768, GLM54_ALIGN = 256, GLM54_MIN_WIDE = 128 };
enum { GLM54_COPIES = 64, GLM54_ITEM = flash_tiles::PAIRS };   // records a batch keeps in device memory, pairs an item
// Fewest rows the scratch holds: kernels work in whole tiles, and one score row of a full context must fit.
enum { GLM54_SCRATCH_ROWS = 256 };
static_assert((uint64_t)GLM54_SCRATCH_ROWS * GLM54_HEADS * GLM54_LATENT_D / 2 >= GLM54_CTX);
enum { GLM54_MAP_ROWS = 4096, GLM54_ATT_ROWS = 2048 };   // rows mapped, and rows attending, at a time
static_assert(GLM54_WINDOW_ROWS % GLM54_MARK_ROWS == 0 && GLM54_ATT_ROWS + GLM54_WINDOW <= GLM54_MARK_ROWS);

struct glm54_views {
#define GLM54_FIELD(f, n) float *f;
    GLM54_ATT_FLOATS(GLM54_FIELD)
#undef GLM54_FIELD
#define GLM54_FIELD(f, n) uint8_t *f;
    GLM54_CALL_BYTES(GLM54_FIELD)
#undef GLM54_FIELD
    glm54::bf *kv_b;                      // dequantized kv_b of the current layer
    glm54::bf *gate, *up, *down;          // dense FFN rows; [PAIRS][6144]
    uint8_t *mid;                         // [PAIRS][2048], down's input
    float *mid_scale, *part_scale, *logits;
    glm54::token_run *runs;
    glm54::pair_ref *refs;
    uint32_t *tokens;
    mw_item *items;
    uint8_t *copies;
};

struct glm54_scratch {
    ds4_gpu_tensor *memory = nullptr;
    uint8_t *pinned = nullptr;            // routes, work lists and embeddings in flight
    uint64_t pinned_bytes = 0;
    glm54_views v{};
    unsigned cap = 0, att = 0;
};

static uint64_t glm54_round(uint64_t n) { return (n + GLM54_ALIGN - 1) / GLM54_ALIGN * GLM54_ALIGN; }

// Lay the scratch out from `base` (null: only measure).
static uint64_t glm54_lay(glm54_views *v, uint8_t *base, unsigned cap, unsigned att) {
    uint64_t at = 0;
    auto take = [&](auto *&field, uint64_t bytes) {
        field = (std::remove_reference_t<decltype(field)>)(base + at);
        at += glm54_round(bytes);
    };
#define GLM54_FIELD(f, n) take(v->f, (uint64_t)att * (n) * sizeof(float));
    GLM54_ATT_FLOATS(GLM54_FIELD)
#undef GLM54_FIELD
#define GLM54_FIELD(f, n) take(v->f, (uint64_t)cap * (n));
    GLM54_CALL_BYTES(GLM54_FIELD)
#undef GLM54_FIELD
    const uint64_t pairs = GLM54_PAIRS;
    take(v->kv_b, (uint64_t)GLM54_HEADS * GLM54_KV_B * GLM54_LATENT_D * 2);
    take(v->gate, (uint64_t)att * GLM54_FFN * 4);
    take(v->up, (uint64_t)att * GLM54_FFN * 4);
    take(v->down, pairs * GLM54_H * 2);
    take(v->mid, pairs * GLM54_EXPERT_FFN);
    take(v->mid_scale, pairs * 4);
    take(v->part_scale, pairs * flash_tiles::shape<flash_tiles::HIDDEN, glm54::experts>::UNITS * 4);
    take(v->logits, (uint64_t)GLM54_VERIFY * GLM54_VOCAB * 4);
    take(v->runs, pairs * sizeof(glm54::token_run));
    take(v->refs, pairs * sizeof(glm54::pair_ref));
    take(v->tokens, (pairs + 1) * 4);
    take(v->items, 3 * (GLM54_EXPERTS + pairs / GLM54_ITEM) * sizeof(mw_item));
    take(v->copies, (uint64_t)GLM54_COPIES * glm54_expert_bytes(13));
    return at;
}

extern "C" uint64_t ds4_gpu_glm54_scratch_bytes(uint32_t cap) {
    glm54_views v;
    cap = std::max<uint32_t>(cap, GLM54_SCRATCH_ROWS);
    return glm54_lay(&v, nullptr, cap, std::min<uint32_t>(cap, GLM54_ATT_ROWS));
}

extern "C" void ds4_gpu_glm54_unbind(glm54_gpu_weights *w) {
    if (!w) { return; }
    ds4_gpu_tensor_free(w->books);
    ds4_gpu_tensor_free(w->norms);
    ds4_gpu_tensor_free(w->plane);
    delete w;
}

extern "C" glm54_gpu_weights *ds4_gpu_glm54_bind(const void *map, uint64_t size, const glm54_weights *host,
                                                 const glm54_part *parts, unsigned count) {
    if (!host || !host->valid) { return nullptr; }
    auto *w = new (std::nothrow) glm54_gpu_weights{};
    if (!w) { return nullptr; }
    bool ok = true;
    auto get = [&](const glm54_span &s) -> const uint8_t * {
        const void *p = s.bytes && s.offset <= size && s.bytes <= size - s.offset
                            ? cuda_model_range_ptr(map, s.offset, s.bytes, "GLM-5.4 weight") : nullptr;
        ok = ok && p;
        return (const uint8_t *)p;
    };
    const unsigned layers = host->mtp ? GLM54_ALL_LAYERS : GLM54_LAYERS;
    w->mtp = host->mtp;
    w->lm = get(host->lm);
    w->norm = get(host->norm);
    for (unsigned c = 0; c < GLM54_CYCLES; c++) {
        w->loop_gate[c] = get(host->loop_gate[c]);
        w->loop_bias[c] = get(host->loop_bias[c]);
    }
    w->embed_fd = -1;
    for (unsigned p = 0; p < count; p++) {
        if (host->embed.offset < parts[p].base || host->embed.offset >= parts[p].base + parts[p].bytes) { continue; }
        w->embed_fd = parts[p].fd;
        w->embed = host->embed.offset - parts[p].base;
    }
    ok = ok && w->embed_fd >= 0;
    // The 13-bit kernels also serve 12-bit layers: a zero plane and a padded codebook.
    const uint64_t plane = (uint64_t)GLM54_H * GLM54_EXPERT_FFN / 64;
    w->books = ds4_gpu_tensor_alloc((uint64_t)layers * GLM54_BOOK);
    w->norms = ds4_gpu_tensor_alloc((uint64_t)layers * 2 * GLM54_IDX_D * sizeof(float));
    w->plane = ds4_gpu_tensor_alloc(plane);
    if (!w->books || !w->norms || !w->plane || cudaMemset(w->books->ptr, 0, (size_t)layers * GLM54_BOOK) != cudaSuccess ||
        cudaMemset(w->plane->ptr, 0, plane) != cudaSuccess) { ok = false; }
    for (unsigned il = 0; ok && il < layers; il++) {
        const glm54_layer &l = host->layer[il];
        glm54_gpu_layer &g = w->layer[il];
#define GLM54_GET(f, name, type, bytes) g.f = get(l.f);
        GLM54_BASE(GLM54_GET)
        GLM54_DENSE(GLM54_GET)
        g.body = l.qa.type;
        g.side = GLM54_Q8_0;
        if (glm54_full_indexer(il)) {
            GLM54_INDEX(GLM54_GET)
            float norm[2 * GLM54_IDX_D];
            for (unsigned i = 0; i < GLM54_IDX_D; i++) {
                norm[i] = float(((const glm54::bf *)((const uint8_t *)map + l.in.offset))[i]);
                norm[GLM54_IDX_D + i] = float(((const glm54::bf *)((const uint8_t *)map + l.ib.offset))[i]);
            }
            g.key_norm = (const float *)w->norms->ptr + il * 2 * GLM54_IDX_D;
            ok = ok && ds4_gpu_tensor_write(w->norms, (uint64_t)il * sizeof(norm), norm, sizeof(norm));
        }
        if (il == GLM54_DRAFT) { GLM54_MTP(GLM54_GET) }
#undef GLM54_GET
        if (il >= GLM54_FIRST_MOE) {
            g.router = get(l.router);
            g.bias = get(l.bias);
            g.book = (const uint8_t *)w->books->ptr + (uint64_t)il * GLM54_BOOK;
            ok = ok && ds4_gpu_tensor_write(w->books, (uint64_t)il * GLM54_BOOK, (const uint8_t *)map + l.book.offset,
                                            l.book.bytes);
        }
    }
    if (ok) {
        w->pool = std::make_unique<glm54::expert_pool>();
        ok = w->pool->open(host, parts, count);
    }
    if (!ok) {
        ds4_gpu_glm54_unbind(w);
        return nullptr;
    }
    return w;
}

/* The pool takes what the graphs' rows leave of `budget`. `usage` ranks the
 * experts (76 x 256 counts, layers 3 to 78) before any request has. */
extern "C" bool ds4_gpu_glm54_provision(glm54_gpu_weights *w, uint64_t budget, const uint64_t *usage) {
    if (!w || budget < w->rows + GLM54_POOL_MIN) { return false; }
    w->budget = budget;
    const uint64_t target = budget - w->rows;
    if (w->pool->bytes() > target) { return w->pool->shrink(target); }
    if (!w->pool->grow(target)) { return false; }
    // Later rows then need the pool's blocks too: the host has only fragments left.
    if (w->pool->full()) { w->budget = w->pool->bytes() + w->rows; }
    std::vector<int> order;
    for (int k = 0; k < GLM54_MOE_LAYERS * GLM54_EXPERTS; k++) {
        if (k < (GLM54_LAYERS - GLM54_FIRST_MOE) * GLM54_EXPERTS || w->mtp) { order.push_back(k); }
    }
    if (usage) { std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return usage[a] > usage[b]; }); }
    for (int &k : order) { k += GLM54_FIRST_MOE * GLM54_EXPERTS; }
    w->pool->seed(order);
    // A prompt that came first would share the SSD with 90 GiB of these.
    return w->pool->settle();
}
// What the pool and the mapped rows hold now.
extern "C" uint64_t ds4_gpu_glm54_held(const glm54_gpu_weights *w) { return w && w->pool ? w->pool->bytes() + w->rows : 0; }

static uint64_t glm54_pinned_bytes(unsigned cap) {
    const uint64_t pairs = GLM54_PAIRS;
    const uint64_t lists = pairs * (sizeof(glm54::token_run) + sizeof(glm54::pair_ref) + 4) +
                           3 * (GLM54_EXPERTS + pairs / GLM54_ITEM) * sizeof(mw_item) + 4 * GLM54_ALIGN;
    return glm54_round((uint64_t)cap * GLM54_H * 2) + glm54_round((uint64_t)(cap + GLM54_CARRY) * 12) +
           glm54_round((uint64_t)cap * GLM54_USED * 8) +
           (uint64_t)GLM54_VERIFY * GLM54_VOCAB * 4 + 1048576 + 8 * lists;
}

// Rows mapped by the graph, in whole pages.
static uint64_t glm54_resident(const glm54_gpu_graph *g) {
    return ds4_gpu_tensor_resident(g->latents, 0, (uint64_t)g->layers * g->ctx * GLM54_LATENT) +
           ds4_gpu_tensor_resident(g->keys, 0, (uint64_t)GLM54_INDEXERS * g->ctx * GLM54_KEY) +
           ds4_gpu_tensor_resident(g->marks, 0, g->ctx / GLM54_MARK_ROWS * glm54_mark_bytes());
}

/* Map rows [0, rows); the pool frees what they take. Idle stream only. */
extern "C" bool ds4_gpu_glm54_map(glm54_gpu_graph *g, uint32_t rows) {
    if (rows <= g->mapped) { return true; }
    rows = std::min(g->ctx, (rows + GLM54_MAP_ROWS - 1) / GLM54_MAP_ROWS * GLM54_MAP_ROWS);
    glm54_gpu_weights *w = g->w;
    constexpr uint64_t page = 2u << 20;
    // Kernels of the last call may still read what the pool is about to free.
    if (cudaStreamSynchronize(ds4_current_stream()) != cudaSuccess) { return false; }
    const uint64_t fresh = rows - g->mapped, before = glm54_resident(g);
    const uint64_t most = g->layers * ((fresh * GLM54_LATENT + page) / page + 1) * page +
                          GLM54_INDEXERS * ((fresh * GLM54_KEY + page) / page + 1) * page +
                          fresh / GLM54_MARK_ROWS * glm54_mark_bytes() + 2 * page;
    if (w->budget) {
        const uint64_t used = w->rows + most;
        if (used + GLM54_POOL_MIN > w->budget || !w->pool->shrink(w->budget - used)) { return false; }
    }
    bool ok = true;
    for (unsigned il = 0; ok && il < g->layers; il++) {
        ok = ds4_gpu_tensor_ensure(g->latents, (uint64_t)il * g->ctx * GLM54_LATENT, (uint64_t)rows * GLM54_LATENT);
    }
    for (unsigned i = 0; ok && i < GLM54_INDEXERS; i++) {
        ok = ds4_gpu_tensor_ensure(g->keys, (uint64_t)i * g->ctx * GLM54_KEY, (uint64_t)rows * GLM54_KEY);
    }
    ok = ok && ds4_gpu_tensor_ensure(g->marks, 0, rows / GLM54_MARK_ROWS * glm54_mark_bytes());
    w->rows += glm54_resident(g) - before;
    if (ok) { g->mapped = rows; }
    return ok;
}

// Give back the rows past `rows`; the pool grows into them over later calls.
static void glm54_unmap(glm54_gpu_graph *g, unsigned rows) {
    rows = std::min(g->ctx, (rows + GLM54_MAP_ROWS - 1) / GLM54_MAP_ROWS * GLM54_MAP_ROWS);
    if (rows >= g->mapped) { return; }
    const uint64_t before = glm54_resident(g);
    const uint64_t tail = g->ctx - rows;
    for (unsigned il = 0; il < g->layers; il++) {
        ds4_gpu_tensor_trim(g->latents, ((uint64_t)il * g->ctx + rows) * GLM54_LATENT, tail * GLM54_LATENT);
    }
    for (unsigned i = 0; i < GLM54_INDEXERS; i++) {
        ds4_gpu_tensor_trim(g->keys, ((uint64_t)i * g->ctx + rows) * GLM54_KEY, tail * GLM54_KEY);
    }
    ds4_gpu_tensor_trim(g->marks, rows / GLM54_MARK_ROWS * glm54_mark_bytes(), tail / GLM54_MARK_ROWS * glm54_mark_bytes());
    g->mapped = rows;
    g->w->rows -= before - glm54_resident(g);
}

// Give back the rows past a new frontier, unless they are few enough to be stepped over again soon.
static void glm54_trim(glm54_gpu_graph *g, unsigned rows) {
    if (g->mapped <= rows + 2 * GLM54_MAP_ROWS) { return; }
    if (cudaStreamSynchronize(ds4_current_stream()) == cudaSuccess) { glm54_unmap(g, rows); }
}

extern "C" void ds4_gpu_glm54_reset(glm54_gpu_graph *g) {
    if (!g) { return; }
    glm54_trim(g, 0);
    g->position = g->low = g->high = g->drafted = g->held = g->trial_n = 0;
    g->seen_n = 0;
    g->delta = 0;
    g->image = {};
}

extern "C" void ds4_gpu_glm54_free(glm54_gpu_graph *g) {
    if (!g) { return; }
    if (g->latents && g->keys && g->marks) { glm54_unmap(g, 0); }
    ds4_gpu_tensor_free(g->latents);
    ds4_gpu_tensor_free(g->keys);
    ds4_gpu_tensor_free(g->window);
    ds4_gpu_tensor_free(g->marks);
    ds4_gpu_tensor_free(g->carry);
    if (g->owner && g->s) {
        ds4_gpu_tensor_free(g->s->memory);
        if (g->s->pinned) { cudaFreeHost(g->s->pinned); }
        delete g->s;
    }
    delete g;
}

extern "C" glm54_gpu_graph *ds4_gpu_glm54_create(glm54_gpu_weights *w, uint32_t ctx, uint32_t cap, bool mtp,
                                                 glm54_gpu_graph *owner) {
    if (!w || !ctx || ctx > GLM54_CTX || !cap || cap > ctx || (mtp && !w->mtp)) { return nullptr; }
    cap = std::max<uint32_t>(cap, GLM54_SCRATCH_ROWS);
    auto *g = new (std::nothrow) glm54_gpu_graph{};
    if (!g) { return nullptr; }
    g->w = w;
    g->ctx = ctx;
    g->owner = !owner;
    g->mtp = mtp;
    g->layers = mtp ? GLM54_ALL_LAYERS : GLM54_LAYERS;
    if (owner) {
        g->s = owner->s;
    } else {
        g->s = new (std::nothrow) glm54_scratch{};
        if (!g->s) { delete g; return nullptr; }
        g->s->cap = cap;
        g->s->att = std::min<unsigned>(cap, GLM54_ATT_ROWS);
        g->s->memory = ds4_gpu_tensor_alloc(ds4_gpu_glm54_scratch_bytes(cap));
        g->s->pinned_bytes = glm54_pinned_bytes(cap);
        if (!g->s->memory ||
            cudaHostAlloc((void **)&g->s->pinned, g->s->pinned_bytes, cudaHostAllocMapped) != cudaSuccess) {
            ds4_gpu_glm54_free(g);
            return nullptr;
        }
        glm54_lay(&g->s->v, (uint8_t *)g->s->memory->ptr, cap, g->s->att);
    }
    g->latents = ds4_gpu_tensor_reserve((uint64_t)g->layers * ctx * GLM54_LATENT);
    g->keys = ds4_gpu_tensor_reserve((uint64_t)GLM54_INDEXERS * ctx * GLM54_KEY);
    g->marks = ds4_gpu_tensor_reserve(ctx / GLM54_MARK_ROWS * glm54_mark_bytes());
    g->window = ds4_gpu_tensor_alloc((uint64_t)GLM54_LOOP_LAYERS * GLM54_WINDOW_ROWS * GLM54_LATENT);
    g->carry = ds4_gpu_tensor_alloc((uint64_t)GLM54_CARRY * GLM54_H * 2);
    if (!g->latents || !g->keys || !g->marks || !g->window || !g->carry) {
        ds4_gpu_glm54_free(g);
        return nullptr;
    }
    return g;
}

// The last position at or below `want` this graph can resume from.
extern "C" uint32_t ds4_gpu_glm54_keep(const glm54_gpu_graph *g, uint32_t want) {
    if (!g || want >= g->position) { return g ? g->position : 0; }
    // The predictor needs the state of the row before: run that row again.
    if (g->mtp && want && want <= g->drafted) { want--; }
    const unsigned from = want > GLM54_WINDOW - 1 ? want - (GLM54_WINDOW - 1) : 0;
    const unsigned oldest = std::max(g->low, g->high > GLM54_WINDOW_ROWS ? g->high - GLM54_WINDOW_ROWS : 0);
    return from >= oldest ? want : want / GLM54_MARK_ROWS * GLM54_MARK_ROWS;
}

// Step back to a position ds4_gpu_glm54_keep returned.
extern "C" bool ds4_gpu_glm54_rewind(glm54_gpu_graph *g, uint32_t pos) {
    if (!g || pos > g->position) { return false; }
    if (pos == g->position) { return true; }
    const unsigned from = pos > GLM54_WINDOW - 1 ? pos - (GLM54_WINDOW - 1) : 0;
    const unsigned oldest = std::max(g->low, g->high > GLM54_WINDOW_ROWS ? g->high - GLM54_WINDOW_ROWS : 0);
    if (!pos) {
        ds4_gpu_glm54_reset(g);
        return true;
    }
    if (from < oldest) {
        if (pos % GLM54_MARK_ROWS || pos > g->mapped) { return false; }
        const auto *mark = (const uint8_t *)g->marks->ptr + (pos / GLM54_MARK_ROWS - 1) * glm54_mark_bytes();
        for (unsigned il = 0; il < GLM54_LOOP_LAYERS; il++) {
            auto *ring = (uint8_t *)g->window->ptr + (uint64_t)il * GLM54_WINDOW_ROWS * GLM54_LATENT;
            if (cudaMemcpyAsync(ring + (uint64_t)((pos - GLM54_WINDOW) % GLM54_WINDOW_ROWS) * GLM54_LATENT,
                                mark + (uint64_t)il * GLM54_WINDOW * GLM54_LATENT, GLM54_WINDOW * GLM54_LATENT,
                                cudaMemcpyDeviceToDevice, ds4_current_stream()) != cudaSuccess) { return false; }
        }
        g->low = pos - GLM54_WINDOW;
        g->high = pos;
    }
    g->position = pos;
    if (pos <= g->drafted) {
        g->drafted = pos;
        g->held = 0;
    } else {
        g->held = pos - g->drafted;
    }
    glm54_trim(g, pos);
    return true;
}

// One call in progress.
struct glm54_run {
    glm54_gpu_graph *g;
    const glm54_gpu_weights *w;
    const glm54_views *v;
    cudaStream_t st;
    unsigned pos, n;
    bool stream;
    bool chosen;                          // keys were selected by the caller
    const int *axes;                      // [][3] rope positions from row axes_at, or NULL past the images
    unsigned axes_at;
    int next = -1;                        // layer to look ahead to, or -1
};

// Rows from which Q4_K projections run on the FP8 tile, which also reads and writes BF16.
static bool glm54_wide(uint32_t type, int n) {
#ifdef DS4_CUDA_HAVE_MXF4
    static const bool fp8 = !ax_env_off("DS4_GLM54_Q4F8") && glmvq_q4f8_init() == cudaSuccess;
    return fp8 && type == GLM54_Q4_K && n >= GLM54_MIN_WIDE;
#else
    return false;
#endif
}
template <typename OUT, typename IN>
static bool glm54_tile(const glm54_run &r, const uint8_t *const *w, OUT *const *out, const int *m, int count, const IN *x, int n, int k) {
#ifdef DS4_CUDA_HAVE_MXF4
    const auto in = glmvq_q4f8_layout(r.v->prep, n, k);
    if (glmvq_q4f8_prepare(in, x, n, k, r.st) != cudaSuccess) { return false; }
    for (int i = 0; i < count; i++) {
        if (glmvq_q4f8_gemm(w[i], in, out[i], m[i], k, n, r.st) != cudaSuccess) { return false; }
    }
    return true;
#else
    return false;
#endif
}

static bool glm54_linear(const glm54_run &r, const uint8_t *const *w, float *const *out, const int *m, int count,
                         uint32_t type, const float *x, int n, int k) {
    if (glm54_wide(type, n)) { return glm54_tile(r, w, out, m, count, x, n, k); }
    const auto *weights = (const void *const *)w;
    if (n > 4) {
        return !(type == GLM54_Q4_K ? ds4_mmq_q4_K_dense_raw_many(weights, out, m, count, x, n, k, r.st)
                                    : ds4_mmq_q8_0_dense_raw_many(weights, out, m, count, x, n, k, r.st));
    }
    return !(type == GLM54_Q4_K ? ds4_mmq_q4_K_dense_vec_many(weights, out, m, count, x, n, k, r.st)
                                : ds4_mmq_q8_0_dense_vec_many(weights, out, m, count, x, n, k, r.st));
}
static bool glm54_linear(const glm54_run &r, const uint8_t *w, float *out, int m, uint32_t type, const float *x, int n,
                         int k) {
    return glm54_linear(r, &w, &out, &m, 1, type, x, n, k);
}

// out [n][m] = x [n][6144] W^T for BF16 matrices.
static bool glm54_dot16(const uint8_t *w, float *out, int m, const glm54::bf *x, int n) {
    const float one = 1.f, zero = 0.f;
    return cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, GLM54_H, &one, w, CUDA_R_16BF, GLM54_H, x,
                                  CUDA_R_16BF, GLM54_H, &zero, out, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP), "GLM-5.4 BF16 projection") != 0;
}
static bool glm54_dot16(const glm54_run &r, const uint8_t *w, float *out, int m, const float *x, int n) {
    if (n < GLM54_MIN_WIDE) {
        xing41::matvec16<<<dim3((m + 7) / 8, n), 256, 0, r.st>>>(out, (const glm54::bf *)w, x, m, GLM54_H);
        return cudaGetLastError() == cudaSuccess;
    }
    auto *xb = (glm54::bf *)r.v->prep;
    const size_t values = (size_t)n * GLM54_H;
    glm54::narrow<<<(unsigned)((values + 255) / 256), 256, 0, r.st>>>(xb, x, values);
    return glm54_dot16(w, out, m, xb, n);
}

static bool glm54_ready() {
    static const bool ready = [] {
        using namespace glm54;
        constexpr auto SMEM = cudaFuncAttributeMaxDynamicSharedMemorySize;
        return cudaFuncSetAttribute(xing_fa8::kernel<false, false, trunk_shape, bf>, SMEM, xing_fa8::SMEM) == cudaSuccess &&
               cudaFuncSetAttribute(xing_fa8::kernel<false, false, loop_shape, bf>, SMEM, xing_fa8::SMEM) == cudaSuccess &&
               cudaFuncSetAttribute(ernie_score_fp8<4, false, GLM54_IDX_HEADS>, SMEM,
                                    ernie_score_smem<4, GLM54_IDX_HEADS>()) == cudaSuccess &&
               cudaFuncSetAttribute(ernie_score_fp8<1, false, GLM54_IDX_HEADS>, SMEM,
                                    ernie_score_smem<1, GLM54_IDX_HEADS>()) == cudaSuccess;
    }();
    return ready;
}

// Select the keys of rows [row, row + n): causal prefix below TOPK, else the index's top TOPK.
static bool glm54_select(const glm54_run &r, const glm54_gpu_layer &l, const uint8_t *keys, uint32_t *selected,
                         unsigned pos, unsigned n) {
    const glm54_views &v = *r.v;
    xing41::rope<<<dim3(GLM54_IDX_HEADS, n), 32, 0, r.st>>>(v.iq, GLM54_IDX_D, pos, false, GLM54_IDX_Q,
                                                            (const float2 *)v.phases);
    if (!glm54_dot16(r, l.iw, v.iw, GLM54_IDX_HEADS, v.x, n)) { return false; }
    // The packing's fixed 1/sqrt(64 x 128) is a common positive factor here.
    xing41::index_pack<true><<<dim3(GLM54_IDX_HEADS, n), GLM54_IDX_D, 0, r.st>>>((uint8_t *)v.codes, v.iq, v.iw);
    const unsigned stride = pos + n;
    // Score rows borrow the attention buffers, idle until the keys are chosen.
    auto *scores = v.qabs;
    const uint64_t room = (uint64_t)((uint8_t *)v.phases - (uint8_t *)v.qabs) / sizeof(float);
    unsigned first = pos < GLM54_TOPK ? GLM54_TOPK - pos : 0;
#ifdef DS4_CUDA_HAVE_MXF4
    // From 32K keys on, wide rows find their keys without score rows.
    static const bool floors = !ax_env_off("DS4_GLM54_FLOOR");
    const unsigned most = (unsigned)std::min<uint64_t>(n, (room * sizeof(float) - 256) / index_floor::row_bytes(stride));
    while (floors && pos >= index_floor::KEYS_MIN && n >= GLM54_FLOOR_ROWS && first < n) {
        const unsigned rows = std::min(most, n - first);
        const index_floor::call call{(const uint8_t *)v.codes + (size_t)first * GLM54_IDX_Q, v.iw + (size_t)first * GLM54_IDX_HEADS,
                                     keys, rows, pos + first, pos + first + rows};
        const auto got = index_floor::run<GLM54_IDX_HEADS>(selected + (size_t)first * GLM54_TOPK, scores, call, g_cuda_sm_count, r.st);
        if (got == index_floor::result::FAILED) { return false; }
        if (got == index_floor::result::MISSED) { break; }
        first += rows;
    }
#endif
    const unsigned tile = (unsigned)std::min<uint64_t>(n, room / stride);
    for (unsigned t = first; t < n; t += tile) {
        const unsigned rows = std::min(tile, n - t), extent = pos + t + rows;
        const auto *codes = (const uint8_t *)v.codes + (size_t)t * GLM54_IDX_Q;
        const float *weights = v.iw + (size_t)t * GLM54_IDX_HEADS;
        const auto launch = rows >= 4 ? ernie_score_launch<4, GLM54_IDX_HEADS> : ernie_score_launch<1, GLM54_IDX_HEADS>;
        if (launch(scores, codes, weights, keys, rows, pos + t, extent, stride, g_cuda_sm_count, r.st) != cudaSuccess) {
            return false;
        }
        uint32_t *out = selected + (size_t)t * GLM54_TOPK;
        if (rows == 1 && extent >= 32768) {
            if (axk2_topk_wide<GLM54_TOPK>(out, scores, 1, extent, stride, (uint32_t *)v.gate, 32, r.st) != cudaSuccess) {
                return false;
            }
            continue;
        }
        axk2_topk_kernel<GLM54_TOPK><<<rows, AXK2_TOPK_THREADS, 0, r.st>>>(out, scores, extent, stride);
    }
    return cudaGetLastError() == cudaSuccess;
}

// branch = attention for rows [row, row + n) of the call. `cycle` counts a loop layer's evaluations.
static bool glm54_attention(const glm54_run &r, unsigned il, unsigned cycle, unsigned row, unsigned n,
                            uint32_t *selected) {
    using namespace glm54;
    const glm54_views &v = *r.v;
    const glm54_gpu_layer &l = r.w->layer[il];
    const unsigned pos = r.pos + row;
    float *h = (float *)v.h + (size_t)row * GLM54_H;
    const auto *phases = (const float2 *)v.phases;
    const float eps = 1e-5f;
    const bool full = glm54_full_indexer(il) && !cycle, scored = full && !r.chosen && pos + n > GLM54_TOPK;
    selected += (size_t)row * GLM54_TOPK;

    xing41::rms<<<n, 256, 0, r.st>>>(v.x, h, (const bf *)l.an, GLM54_H, eps, GLM54_H, GLM54_H);
    if (!glm54_linear(r, l.qa, v.qa, GLM54_QA, l.body, v.x, n, GLM54_H)) { return false; }
    const uint8_t *side_w[] = {l.ka, l.ik};
    float *side_out[] = {v.kv, v.ik};
    const int side_m[] = {GLM54_KV, GLM54_IDX_D};
    if (!glm54_linear(r, side_w, side_out, side_m, full ? 2 : 1, l.side, v.x, n, GLM54_H)) { return false; }
    xing41::rms<<<n, 256, 0, r.st>>>(v.qa, v.qa, (const bf *)l.qn, GLM54_QA, eps, GLM54_QA, GLM54_QA);
    xing41::rms<<<n, 256, 0, r.st>>>(v.kv, v.kv, (const bf *)l.kn, GLM54_LATENT_D, eps, GLM54_KV, GLM54_KV);
    // Many rows keep their queries and values in BF16.
    const bool wide = glm54_wide(l.body, n);
    auto *queries = (bf *)(wide ? v.q : v.values);
    const int q_m = GLM54_Q, o_m = GLM54_H;
    if (!(wide ? glm54_tile(r, &l.qb, &queries, &q_m, 1, v.qa, n, GLM54_QA)
               : glm54_linear(r, l.qb, v.q, GLM54_Q, l.body, v.qa, n, GLM54_QA))) { return false; }
    xing41::rope<<<dim3(1, n), 32, 0, r.st>>>(v.kv + GLM54_LATENT_D, GLM54_ROPE, pos, false, GLM54_KV, phases);

    auto *latents = (uint8_t *)r.g->latents->ptr + (uint64_t)il * r.g->ctx * GLM54_LATENT;
    uint8_t *window = nullptr;
    if (cycle) {
        window = (uint8_t *)r.g->window->ptr + (uint64_t)(il - GLM54_LOOP_FIRST) * GLM54_WINDOW_ROWS * GLM54_LATENT;
        for (unsigned t = 0; t < n;) {
            const unsigned slot = (pos + t) % GLM54_WINDOW_ROWS, rows = std::min(n - t, GLM54_WINDOW_ROWS - slot);
            xing41::latent_pack<<<dim3(4, rows), 128, 0, r.st>>>(window + (size_t)slot * GLM54_LATENT, v.kv + (size_t)t * GLM54_KV);
            t += rows;
        }
        const unsigned mark = (pos + n) / GLM54_MARK_ROWS;
        if (mark * GLM54_MARK_ROWS > pos) {
            auto *dst = (uint8_t *)r.g->marks->ptr + (mark - 1) * glm54_mark_bytes() +
                        (uint64_t)(il - GLM54_LOOP_FIRST) * GLM54_WINDOW * GLM54_LATENT;
            const unsigned slot = (mark * GLM54_MARK_ROWS - GLM54_WINDOW) % GLM54_WINDOW_ROWS;
            if (cudaMemcpyAsync(dst, window + (size_t)slot * GLM54_LATENT, GLM54_WINDOW * GLM54_LATENT,
                                cudaMemcpyDeviceToDevice, r.st) != cudaSuccess) { return false; }
        }
    } else {
        xing41::latent_pack<<<dim3(4, n), 128, 0, r.st>>>(latents + (uint64_t)pos * GLM54_LATENT, v.kv);
    }
    if (full) {
        auto *keys = (uint8_t *)r.g->keys->ptr + (uint64_t)glm54_key_slot(il) * r.g->ctx * GLM54_KEY;
        xing41::index_norm<<<n, GLM54_IDX_D, 0, r.st>>>(v.ik, l.key_norm, l.key_norm + GLM54_IDX_D);
        xing41::rope<<<dim3(1, n), 32, 0, r.st>>>(v.ik, GLM54_IDX_D, pos, false, GLM54_IDX_D, phases);
        xing41::index_pack<<<dim3(1, n), GLM54_IDX_D, 0, r.st>>>(keys + (uint64_t)pos * GLM54_KEY, v.ik);
        if (scored && (!glm54_linear(r, l.iq, v.iq, GLM54_IDX_Q, l.side, v.qa, n, GLM54_QA) ||
                       !glm54_select(r, l, keys, selected, pos, n))) { return false; }
    }

    const float one = 1.f, zero = 0.f;
    constexpr long long head = (long long)GLM54_KV_B * GLM54_LATENT_D;
    auto *qabs = (bf *)v.qabs, *att = (bf *)v.att;
    // Everyone but `attend_row` reads the queries in BF16; `values` holds them until the output.
    static const bool spread = !ax_env_off("DS4_GLM54_SPREAD");
    if (!wide && (n > GLM54_DIRECT || !spread)) {
        const size_t values = (size_t)n * GLM54_Q;
        narrow<<<(unsigned)((values + 255) / 256), 256, 0, r.st>>>(queries, v.q, values);
    }
    if (n <= GLM54_DIRECT) {
        for (size_t i = 0; i < n; i++) {
            absorb<<<GLM54_HEADS, 256, 0, r.st>>>(qabs + i * GLM54_HEADS * GLM54_LATENT_D, v.q + i * GLM54_Q, l.kb);
        }
    } else {
        xing41::bf16_weights<<<GLM54_HEADS * GLM54_KV_B * GLM54_LATENT_D / 256, 256, 0, r.st>>>(v.kv_b, l.kb, GLM54_Q8_0);
        if (!cublas_ok(cublasGemmStridedBatchedEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, GLM54_LATENT_D, n, GLM54_NOPE, &one,
                v.kv_b, CUDA_R_16BF, GLM54_LATENT_D, head, queries, CUDA_R_16BF, GLM54_Q, GLM54_QK, &zero, qabs, CUDA_R_16BF,
                GLM54_HEADS * GLM54_LATENT_D, GLM54_LATENT_D, GLM54_HEADS, CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP), "GLM-5.4 key projection")) { return false; }
    }
    if (n <= GLM54_FEW && spread) {
        for (unsigned i = 0; i < n; i++) {
            const unsigned seen = pos + i + 1, shared = std::min<unsigned>(seen, GLM54_TOPK);
            const mla_rows rows{latents, selected + (size_t)i * GLM54_TOPK, window, pos + i, shared,
                                shared + (cycle ? std::min<unsigned>(seen, GLM54_WINDOW) : 0)};
            const size_t head = (size_t)i * GLM54_HEADS;
            if (attend_row(g_cublas, rows, v.q + head * GLM54_QK, qabs + head * GLM54_LATENT_D, phases + (size_t)i * (GLM54_ROPE / 2),
                           v.prep, att + head * GLM54_LATENT_D, g_cuda_sm_count, r.st) != CUBLAS_STATUS_SUCCESS) { return false; }
        }
    } else if (cycle) {
        xing_fa8::kernel<false, false, loop_shape, bf><<<n, GLMVQ_FA_THREADS, xing_fa8::SMEM, r.st>>>(
            att, queries, qabs, latents, selected, pos, MLA_SCALE, phases, 1.f, nullptr, 0, 0, 0, window, GLM54_WINDOW_ROWS);
    } else {
        xing_fa8::kernel<false, false, trunk_shape, bf><<<n, GLMVQ_FA_THREADS, xing_fa8::SMEM, r.st>>>(
            att, queries, qabs, latents, selected, pos, MLA_SCALE, phases, 1.f);
    }
    if (n <= GLM54_DIRECT) {
        for (size_t i = 0; i < n; i++) {
            value<<<dim3(GLM54_VALUE / 8, GLM54_HEADS), 256, 0, r.st>>>(v.values + i * GLM54_V, att + i * GLM54_HEADS * GLM54_LATENT_D, l.kb);
        }
    } else if (!cublas_ok(cublasGemmStridedBatchedEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, GLM54_VALUE, n, GLM54_LATENT_D,
                   &one, v.kv_b + (size_t)GLM54_NOPE * GLM54_LATENT_D, CUDA_R_16BF, GLM54_LATENT_D, head, att, CUDA_R_16BF,
                   GLM54_HEADS * GLM54_LATENT_D, GLM54_LATENT_D, &zero, v.values, wide ? CUDA_R_16BF : CUDA_R_32F, GLM54_V, GLM54_VALUE,
                   GLM54_HEADS, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "GLM-5.4 value projection")) {
        return false;
    }
    if (!(wide ? glm54_tile(r, &l.o, &v.branch, &o_m, 1, (const bf *)v.values, n, GLM54_V)
               : glm54_linear(r, l.o, v.branch, GLM54_H, l.body, v.values, n, GLM54_V))) { return false; }
    return cuda_ok(cudaGetLastError(), "GLM-5.4 attention");
}

// branch = the dense FFN or the shared expert of x, BF16 in a wide call.
static bool glm54_dense(const glm54_run &r, const glm54_gpu_layer &l, unsigned width, unsigned n) {
    const glm54_views &v = *r.v;
    auto *gate = (float *)v.gate, *up = (float *)v.up;
    const uint8_t *w[] = {l.gate, l.up};
    float *out[] = {gate, up};
    const int m[] = {(int)width, (int)width};
    if (!(glm54_wide(l.body, n) ? glm54_tile(r, w, out, m, 2, (const glm54::bf *)v.x, n, GLM54_H)
                                : glm54_linear(r, w, out, m, 2, l.body, v.x, n, GLM54_H))) { return false; }
    xing41::swiglu<<<n * width / 256, 256, 0, r.st>>>(gate, up, n * width);
    return glm54_linear(r, l.down, v.branch, GLM54_H, l.body, gate, n, width);
}

// Pinned regions of a call.
struct glm54_pinned {
    uint16_t *embed;
    int *axes;
    uint32_t *ids;
    float *weights, *logits;
    glmvq_decode_item *items;
    uint8_t *lists;
    uint64_t list_bytes;
};
static glm54_pinned glm54_pinned_view(const glm54_scratch *s) {
    glm54_pinned p;
    uint8_t *at = s->pinned;
    p.embed = (uint16_t *)at;
    at += glm54_round((uint64_t)s->cap * GLM54_H * 2);
    p.axes = (int *)at;
    at += glm54_round((uint64_t)(s->cap + GLM54_CARRY) * 12);
    p.ids = (uint32_t *)at;
    p.weights = (float *)(p.ids + (uint64_t)s->cap * GLM54_USED);
    at += glm54_round((uint64_t)s->cap * GLM54_USED * 8);
    p.logits = (float *)at;
    at += (uint64_t)GLM54_VERIFY * GLM54_VOCAB * 4;
    p.lists = at;
    p.list_bytes = s->pinned + s->pinned_bytes - at;
    return p;
}

static cudaEvent_t glm54_event(unsigned slot) {
    static cudaEvent_t events[256];
    static std::once_flag once;
    std::call_once(once, [] {
        for (auto &e : events) { (void)cudaEventCreateWithFlags(&e, cudaEventDisableTiming); }
    });
    return events[slot % 256];
}
static bool glm54_wait(cudaEvent_t e) { return cudaEventSynchronize(e) == cudaSuccess; }

static glmvq_matrix glm54_matrix(const uint8_t *p, unsigned bits, unsigned rows, unsigned cols) {
    const uint8_t *gain = p + GLM54_GVQ_HEAD, *low = gain + rows * sizeof(__half);
    return {low, bits == 13 ? low + (size_t)rows * cols * 3 / 16 : nullptr, nullptr, (const __half *)gain,
            rows, cols, GLMVQ_E4M3, nullptr, nullptr};
}
// Gate, up and down inside a record.
static const uint8_t *glm54_part_of(const uint8_t *record, unsigned bits, unsigned m) {
    return record + m * glm54_record_part(bits, GLM54_EXPERT_FFN);
}

/* Most of a layer's routes show in the hidden rows one layer early. The next
 * router reads them now, its ids leave with this layer's, and the absent
 * experts are on their way while this layer runs. */
enum { GLM54_MISSES = 4 };   // of the last call, from which a token's look-ahead pays for its kernels
static bool glm54_foresee(const glm54_run &r) {
    if (r.next < 0) { return true; }
    const glm54_views &v = *r.v;
    const glm54_gpu_layer &l = r.w->layer[r.next];
    const size_t rows = r.n;
    // glm54_dot16 rounds its input at the start of `prep`.
    auto *x = v.prep + rows * GLM54_H / 2, *scores = x + rows * GLM54_H, *weights = scores + rows * GLM54_EXPERTS;
    xing41::rms<<<rows, 256, 0, r.st>>>(x, (const float *)v.h, (const glm54::bf *)l.fn, GLM54_H, 1e-5f, GLM54_H, GLM54_H);
    if (!glm54_dot16(r, l.router, scores, GLM54_EXPERTS, x, r.n)) { return false; }
    xing41::route<<<rows, GLM54_EXPERTS, 0, r.st>>>((uint32_t *)v.ids + rows * GLM54_USED, weights, scores, (const float *)l.bias);
    return true;
}
// The routes of the call's rows, then the foreseen ones, to the host.
static bool glm54_fetch_ids(const glm54_run &r, uint32_t *ids) {
    const size_t rows = r.next < 0 ? r.n : 2 * r.n;
    return cudaMemcpyAsync(ids, r.v->ids, rows * GLM54_USED * 4, cudaMemcpyDeviceToHost, r.st) == cudaSuccess;
}
static void glm54_expect(const glm54_run &r, const uint32_t *ids) {
    for (unsigned i = r.n * GLM54_USED; r.next >= 0 && i < 2 * r.n * GLM54_USED; i++) {
        if (ids[i] < GLM54_EXPERTS) { r.w->pool->expect(glm54::expert_pool::key_of(r.next, ids[i])); }
    }
}

/* The experts of a few rows, a row at a time. The shared expert runs while the
 * host resolves the routes. Reading the records bounds both paths, and for 3
 * rows the tiles below take twice the time. */
static bool glm54_experts_few(const glm54_run &r, unsigned il, unsigned eval) {
    const glm54_views &v = *r.v;
    const glm54_gpu_layer &l = r.w->layer[il];
    const glm54_pinned p = glm54_pinned_view(r.g->s);
    glm54::expert_pool &pool = *r.w->pool;
    cudaEvent_t routed = glm54_event(eval);
    if (!glm54_fetch_ids(r, p.ids) ||
        cudaEventRecord(routed, r.st) != cudaSuccess || !glm54_dense(r, l, GLM54_EXPERT_FFN, r.n) || !glm54_wait(routed)) {
        return false;
    }
    pool.serial++;
    glm54::pool_slot *slot[GLM54_FEW * GLM54_USED];
    const unsigned pairs = r.n * GLM54_USED;
    for (unsigned i = 0; i < pairs; i++) {
        if (p.ids[i] >= GLM54_EXPERTS) { return false; }
        const int key = glm54::expert_pool::key_of(il, p.ids[i]);
        slot[i] = pool.get(key, pool.serial, glm54::urgency::now);
        if (!slot[i]) { return false; }
        pool.touch(key);
    }
    glm54_expect(r, p.ids);
    const auto run = glm54_bits(il) == 13 ? glm54::one_row::run<13> : glm54::one_row::run<12>;
    for (unsigned row = 0; row < r.n; row++) {
        const size_t at = (size_t)row * GLM54_H;
        glm54::one_row::job job{{}, (const uint8_t *)l.book, v.x + at, v.gate, v.branch + at,
                                (const float *)v.weights + row * GLM54_USED, (float *)v.h + at};
        for (unsigned k = 0; k < GLM54_USED; k++) {
            auto *s = slot[row * GLM54_USED + k];
            if (!pool.wait(s)) { return false; }
            job.record[k] = s->ptr;
        }
        if (!cuda_ok(run(job, g_cuda_sm_count, r.st), "GLM-5.4 experts")) { return false; }
    }
    return true;
}

/* A batch of experts over the whole call: host-built work lists, then gate,
 * up, SwiGLU, down and the weighted scatter into h. The GPU's L2 does not
 * hold pinned host memory (4 MiB re-read at 231 GB/s, 1,600 from device
 * memory), so a record that several items read is copied over first.
 *
 *   pairs of the batch, grouped by expert -> items of at most 128 pairs
 *   pairs of the batch, grouped by token  -> runs */
struct glm54_batch {
    std::vector<std::pair<unsigned, const uint8_t *>> experts;   // id, record
    unsigned pairs = 0, copies = 0;
};

struct glm54_routes {
    std::vector<uint32_t> first, order;   // pairs by expert: order[first[e] .. first[e + 1]] = token * 8 + k
};

static bool glm54_run_batch(const glm54_run &r, unsigned il, const glm54_routes &routes, glm54_batch &b, unsigned *lists) {
    using namespace glm54;
    if (!b.pairs) { return true; }
    const glm54_views &v = *r.v;
    const glm54_gpu_layer &l = r.w->layer[il];
    const glm54_pinned p = glm54_pinned_view(r.g->s);
    const unsigned bits = glm54_bits(il), capacity = GLM54_EXPERTS + GLM54_PAIRS / GLM54_ITEM;
    // Eight sets of lists turn over; an event guards each.
    const unsigned set = (*lists)++ % 8;
    const uint64_t stride = p.list_bytes / 8 / GLM54_ALIGN * GLM54_ALIGN;
    cudaEvent_t done = glm54_event(128 + set);
    if (!glm54_wait(done)) { return false; }
    auto *items = (mw_item *)(p.lists + set * stride);
    auto *runs = (token_run *)(items + 3 * capacity);
    auto *refs = (pair_ref *)(runs + b.pairs);
    auto *tokens = (uint32_t *)(refs + b.pairs);
    const auto *zero = (const uint8_t *)r.w->plane->ptr;
    static thread_local std::vector<uint32_t> count;
    count.assign(r.n + 1, 0);
    unsigned pair = 0, nitems = 0, copies = 0;
    for (auto &[e, record] : b.experts) {
        const unsigned begin = routes.first[e], total = routes.first[e + 1] - begin;
        if (total > GLM54_ITEM) {
            uint8_t *copy = v.copies + (size_t)copies++ * glm54_expert_bytes(13);
            copy_record<<<8 * g_cuda_sm_count, 256, 0, r.st>>>((uint4 *)copy, (const uint4 *)record, glm54_expert_bytes(bits) / 16);
            record = copy;
        }
        for (unsigned a = 0; a < total; a += GLM54_ITEM) {
            for (unsigned m = 0; m < 3; m++) {
                const glmvq_matrix x = glm54_matrix(glm54_part_of(record, bits, m), bits, m == 2 ? GLM54_H : GLM54_EXPERT_FFN,
                                                    m == 2 ? GLM54_EXPERT_FFN : GLM54_H);
                items[m * capacity + nitems] = {pair + a, std::min<uint32_t>(GLM54_ITEM, total - a), x.gain, (const uint8_t *)x.main,
                                                bits == 13 ? (const uint8_t *)x.plane : zero, nullptr, 0};
            }
            nitems++;
        }
        for (unsigned i = 0; i < total; i++) {
            const uint32_t t = routes.order[begin + i] / GLM54_USED;
            tokens[pair + i] = t;
            count[t + 1]++;
        }
        pair += total;
    }
    unsigned nruns = 0;
    for (unsigned t = 0; t < r.n; t++) {
        const uint32_t c = count[t + 1];
        count[t + 1] += count[t];
        if (c) { runs[nruns++] = {t, count[t], c}; }
    }
    pair = 0;
    for (const auto &x : b.experts) {
        for (unsigned i = routes.first[x.first]; i < routes.first[x.first + 1]; i++) {
            const uint32_t o = routes.order[i];
            refs[count[o / GLM54_USED]++] = {pair++, p.weights[o]};
        }
    }
    auto send = [&](void *dst, const void *src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, r.st) == cudaSuccess;
    };
    for (unsigned m = 0; m < 3; m++) {
        if (!send(v.items + m * capacity, items + m * capacity, nitems * sizeof(mw_item))) { return false; }
    }
    // The kernels read their item count after the tokens.
    tokens[b.pairs] = nitems;
    if (!send(v.runs, runs, nruns * sizeof(token_run)) || !send(v.refs, refs, b.pairs * sizeof(pair_ref)) ||
        !send(v.tokens, tokens, (b.pairs + 1) * 4)) { return false; }
    if (run_experts({v.items, capacity, v.tokens + b.pairs, (const uint32_t *)l.book, (const uint8_t *)v.act, (const float *)v.scales,
                     v.tokens, v.mid, v.mid_scale, v.part_scale, v.down}, g_cuda_sm_count, r.st) != cudaSuccess) { return false; }
    scatter<<<dim3(GLM54_H / 256, nruns), 256, 0, r.st>>>((float *)v.h, v.down, v.runs, v.refs);
    b.experts.clear();
    b.pairs = b.copies = 0;
    return cudaEventRecord(done, r.st) == cudaSuccess && cuda_ok(cudaGetLastError(), "GLM-5.4 routed experts");
}

/* The routed experts of every row of the call, in id order whatever is
 * resident: the same prompt then gives the same logits on every run. */
static bool glm54_experts_rows(const glm54_run &r, unsigned il, unsigned eval, unsigned *lists) {
    using namespace glm54;
    const glm54_views &v = *r.v;
    const glm54_pinned p = glm54_pinned_view(r.g->s);
    expert_pool &pool = *r.w->pool;
    const unsigned pairs = r.n * GLM54_USED;
    cudaEvent_t routed = glm54_event(eval);
    if (!glm54_fetch_ids(r, p.ids) ||
        cudaMemcpyAsync(p.weights, v.weights, (size_t)pairs * 4, cudaMemcpyDeviceToHost, r.st) != cudaSuccess ||
        cudaEventRecord(routed, r.st) != cudaSuccess || !glm54_wait(routed)) { return false; }
    pool.serial++;

    static thread_local glm54_routes routes;
    routes.first.assign(GLM54_EXPERTS + 1, 0);
    routes.order.resize(pairs);
    for (unsigned i = 0; i < pairs; i++) {
        if (p.ids[i] >= GLM54_EXPERTS) { return false; }
        routes.first[p.ids[i] + 1]++;
    }
    std::partial_sum(routes.first.begin(), routes.first.end(), routes.first.begin());
    std::vector<uint32_t> at(routes.first.begin(), routes.first.end() - 1);
    for (unsigned i = 0; i < pairs; i++) { routes.order[at[p.ids[i]]++] = i; }

    glm54_batch b;
    std::vector<pool_slot *> due;   // records of the batch that may still be landing
    auto launch = [&] {
        for (auto *s : due) {
            if (!pool.wait(s)) { return false; }
        }
        due.clear();
        return glm54_run_batch(r, il, routes, b, lists);
    };
    auto put = [&](unsigned e, const uint8_t *record) {
        const unsigned count = routes.first[e + 1] - routes.first[e];
        // An expert hotter than a batch cannot occur below PAIRS rows.
        if ((b.pairs + count > GLM54_PAIRS || b.copies == GLM54_COPIES) && !launch()) { return false; }
        b.experts.push_back({e, record});
        b.pairs += count;
        b.copies += count > GLM54_ITEM;
        return true;
    };
    // Only the last rows say what decode will route to.
    for (unsigned i = r.n > GLM54_WINDOW ? pairs - GLM54_WINDOW * GLM54_USED : 0; i < pairs; i++) {
        pool.touch(expert_pool::key_of(il, p.ids[i]));
    }

    if (!r.stream) {
        // A class holds more slots than a layer has experts. Ask for all, then wait for each.
        pool_slot *slot[GLM54_EXPERTS] = {};
        for (unsigned e = 0; e < GLM54_EXPERTS; e++) {
            if (routes.first[e + 1] == routes.first[e]) { continue; }
            slot[e] = pool.get(expert_pool::key_of(il, e), pool.serial, urgency::now);
            if (!slot[e]) { return false; }
        }
        glm54_expect(r, p.ids);
        for (unsigned e = 0; e < GLM54_EXPERTS; e++) {
            if (!slot[e]) { continue; }
            if (!put(e, slot[e]->ptr)) { return false; }
            due.push_back(slot[e]);
        }
        return launch();
    }

    std::vector<pool_slot *> held;   // staging slots the open batch reads
    static unsigned retire_events = 0;
    auto flush = [&] {
        if (!launch()) { return false; }
        if (held.empty()) { return true; }
        cudaEvent_t done = glm54_event(160 + retire_events++ % 96);
        if (cudaEventRecord(done, r.st) != cudaSuccess) { return false; }
        for (auto *s : held) { pool.stream_retire(s, done); }
        held.clear();
        return true;
    };
    enum { GROUP = 32 };
    for (unsigned e = 0; e < GLM54_EXPERTS; e++) {
        const unsigned count = routes.first[e + 1] - routes.first[e];
        const int key = expert_pool::key_of(il, e);
        const bool resident = pool.resident(key);
        if (resident && !count) { continue; }
        // Staging slots come back only from launched batches.
        if (b.pairs + count > GLM54_PAIRS || b.copies == GLM54_COPIES || held.size() >= GROUP) {
            if (!flush()) { return false; }
        }
        pool_slot *s = resident ? pool.get(key, pool.serial, urgency::now) : pool.stream_next(il);
        if (!s || s->key != key) { return false; }
        // A landing record is worth waiting for while the GPU has work.
        while (b.pairs && s->pending.load() > 0) {
            if (cudaStreamQuery(r.st) != cudaErrorNotReady) {
                if (!flush()) { return false; }
                break;
            }
            std::this_thread::yield();
        }
        if (!pool.wait(s)) { return false; }
        if (!count) {
            pool.stream_retire(s, nullptr);
            continue;
        }
        if (!put(e, s->ptr)) { return false; }
        if (!resident) { held.push_back(s); }
    }
    return flush();
}

static bool glm54_eval(const glm54_run &r, unsigned il, unsigned cycle, unsigned eval, uint32_t *selected, unsigned *lists) {
    using namespace glm54;
    const glm54_views &v = *r.v;
    const glm54_gpu_layer &l = r.w->layer[il];
    const unsigned step = r.g->s->att;
    for (unsigned row = 0; row < r.n; row += step) {
        const unsigned n = std::min(step, r.n - row);
        float *h = (float *)v.h + (size_t)row * GLM54_H;
        phases<<<n, 32, 0, r.st>>>((float2 *)v.phases, r.pos + row + r.g->delta,
                                  r.axes ? r.axes + (size_t)(r.pos + row - r.axes_at) * 3 : nullptr);
        if (!glm54_attention(r, il, cycle, row, n, selected)) { return false; }
        const size_t values = (size_t)n * GLM54_H;
        const unsigned blocks = (unsigned)((values + 255) / 256);
        const bool wide = glm54_wide(l.body, n);
        auto *codes = v.act + (size_t)row * GLM54_H;
        auto *scales = (float *)v.scales + row;
        if (wide) {
            enter<<<n, 256, 0, r.st>>>(h, v.branch, (const bf *)l.fn, (bf *)v.x, codes, scales);
        } else {
            add<<<blocks, 256, 0, r.st>>>(h, v.branch, values);
            xing41::rms<<<n, 256, 0, r.st>>>(v.x, h, (const bf *)l.fn, GLM54_H, 1e-5f, GLM54_H, GLM54_H);
        }
        if (il >= GLM54_FIRST_MOE) {
            if (!(wide ? glm54_dot16(l.router, v.router, GLM54_EXPERTS, (const bf *)v.x, n)
                       : glm54_dot16(r, l.router, v.router, GLM54_EXPERTS, v.x, n))) { return false; }
            const size_t first = (size_t)row * GLM54_USED;
            xing41::route<<<n, GLM54_EXPERTS, 0, r.st>>>((uint32_t *)v.ids + first, (float *)v.weights + first, v.router,
                                                         (const float *)l.bias);
            if (!glm54_foresee(r)) { return false; }
            if (r.n <= GLM54_FEW) { return glm54_experts_few(r, il, eval); }
            if (!wide) { flash_tiles::encode<experts><<<n, flash_tiles::ENCODERS, 0, r.st>>>(codes, scales, v.x); }
        }
        if (!glm54_dense(r, l, il < GLM54_FIRST_MOE ? GLM54_FFN : GLM54_EXPERT_FFN, n)) { return false; }
        add<<<blocks, 256, 0, r.st>>>(h, v.branch, values);
    }
    return il < GLM54_FIRST_MOE || glm54_experts_rows(r, il, eval, lists);
}

struct glm54_step { uint8_t layer, cycle; };
enum { GLM54_EVALS = GLM54_LAYERS + GLM54_LOOP_LAYERS };
static std::vector<glm54_step> glm54_schedule() {
    std::vector<glm54_step> s;
    for (unsigned il = 0; il < GLM54_LOOP_FIRST; il++) { s.push_back({(uint8_t)il, 0}); }
    for (unsigned c = 0; c < GLM54_CYCLES; c++) {
        for (unsigned il = GLM54_LOOP_FIRST; il < GLM54_LOOP_END; il++) { s.push_back({(uint8_t)il, (uint8_t)c}); }
    }
    for (unsigned il = GLM54_LOOP_END; il < GLM54_LAYERS; il++) { s.push_back({(uint8_t)il, 0}); }
    return s;
}

// Rows from which absent experts stream past the pool instead of entering it.
enum { GLM54_STREAM_ROWS = 512 };

// Make `dst` the first `pos` rows of `src`, a position ds4_gpu_glm54_keep returned. Both are bank graphs.
extern "C" bool ds4_gpu_glm54_fork(glm54_gpu_graph *dst, const glm54_gpu_graph *src, uint32_t pos) {
    if (!dst || !src || dst == src || !pos || pos > src->position || dst->ctx != src->ctx || dst->mtp || src->mtp) {
        return false;
    }
    ds4_gpu_glm54_reset(dst);
    if (!ds4_gpu_glm54_map(dst, pos)) { return false; }
    const auto st = ds4_current_stream();
    auto copy = [&](ds4_gpu_tensor *to, const ds4_gpu_tensor *from, uint64_t off, uint64_t bytes) {
        return !bytes || cudaMemcpyAsync((uint8_t *)to->ptr + off, (const uint8_t *)from->ptr + off, bytes,
                                         cudaMemcpyDeviceToDevice, st) == cudaSuccess;
    };
    bool ok = copy(dst->marks, src->marks, 0, pos / GLM54_MARK_ROWS * glm54_mark_bytes()) &&
              copy(dst->window, src->window, 0, (uint64_t)GLM54_LOOP_LAYERS * GLM54_WINDOW_ROWS * GLM54_LATENT);
    for (unsigned il = 0; ok && il < src->layers; il++) {
        ok = copy(dst->latents, src->latents, (uint64_t)il * src->ctx * GLM54_LATENT, (uint64_t)pos * GLM54_LATENT);
    }
    for (unsigned i = 0; ok && i + 1 < GLM54_INDEXERS; i++) {
        ok = copy(dst->keys, src->keys, (uint64_t)i * src->ctx * GLM54_KEY, (uint64_t)pos * GLM54_KEY);
    }
    dst->low = src->low;
    dst->high = src->high;
    dst->position = src->position;
    ok = ok && ds4_gpu_glm54_rewind(dst, pos) && cudaStreamSynchronize(st) == cudaSuccess;
    if (!ok) { ds4_gpu_glm54_reset(dst); }
    return ok;
}

// BF16 embedding rows of `ids`, tokens from row `at` on, at `dst` by way of the pinned `host` rows.
static bool glm54_embed(const glm54_run &r, glm54::bf *dst, uint16_t *host, const int *ids, unsigned n, unsigned at) {
    for (unsigned i = 0; i < n; i++) {
        if ((unsigned)ids[i] >= GLM54_VOCAB) { return false; }
    }
    constexpr uint64_t row = GLM54_H * 2;
    if (!r.w->pool->rows((uint8_t *)host, r.w->embed_fd, r.w->embed, row, ids, n)) { return false; }
    const glm54_media &m = r.g->image;
    for (unsigned i = 0; i < n && at + i < m.rows; i++) {
        const int k = m.feature[at + i];
        if (k >= 0) { memcpy(host + (size_t)i * GLM54_H, m.features + (size_t)k * GLM54_H, row); }
    }
    return cudaMemcpyAsync(dst, host, n * row, cudaMemcpyHostToDevice, r.st) == cudaSuccess;
}

/* The predictor block over rows [pos, pos + n): `states` [n] are the trunk's
 * normalized states (or the block's own, for a second draft) and `next` the
 * tokens after them. Leaves the block's output in v.h. */
enum class selection { own, last };
static bool glm54_predict(glm54_run r, const glm54::bf *states, const int *next, unsigned pos, unsigned n, selection from,
                          unsigned *lists) {
    using namespace glm54;
    const glm54_views &v = *r.v;
    const glm54_gpu_layer &l = r.w->layer[GLM54_DRAFT];
    const glm54_pinned p = glm54_pinned_view(r.g->s);
    r.pos = pos;
    r.n = n;
    r.stream = false;
    r.chosen = from == selection::last;
    // The last copy out of the pinned rows ended before the caller's last wait.
    // Only the first of the seven selections is in use here.
    auto *embed = (bf *)(v.selected + (size_t)r.g->s->cap * GLM54_TOPK * 4);
    if (!glm54_embed(r, embed, p.embed, next, n, pos + 1)) { return false; }
    const unsigned step = r.g->s->att;
    for (unsigned row = 0; row < n; row += step) {
        const unsigned rows = std::min(step, n - row);
        const size_t values = (size_t)rows * GLM54_H;
        const unsigned blocks = (unsigned)((values + 255) / 256);
        auto *pair = (float *)v.gate;
        widen<<<blocks, 256, 0, r.st>>>(v.x, embed + (size_t)row * GLM54_H, values);
        widen<<<blocks, 256, 0, r.st>>>(v.branch, states + (size_t)row * GLM54_H, values);
        xing41::rms<<<rows, 256, 0, r.st>>>(pair, v.x, (const bf *)l.enorm, GLM54_H, 1e-5f, GLM54_H, 2 * GLM54_H);
        xing41::rms<<<rows, 256, 0, r.st>>>(pair + GLM54_H, v.branch, (const bf *)l.hnorm, GLM54_H, 1e-5f, GLM54_H, 2 * GLM54_H);
        if (!glm54_linear(r, l.eh, (float *)v.h + (size_t)row * GLM54_H, GLM54_H, GLM54_Q8_0, pair, rows, 2 * GLM54_H)) {
            return false;
        }
    }
    return glm54_eval(r, GLM54_DRAFT, 0, GLM54_EVALS, (uint32_t *)v.selected, lists);
}

// Write the predictor's rows whose next token is known, and carry the rest.
static bool glm54_fill(const glm54_run &r, const int *ids, unsigned *lists) {
    using namespace glm54;
    glm54_gpu_graph *g = r.g;
    auto *carry = (bf *)g->carry->ptr;
    const auto *states = (const bf *)r.v->entry;
    if (g->held + r.n > GLM54_CARRY) {
        if (g->held) {
            int next[GLM54_CARRY];
            for (unsigned i = 0; i < g->held; i++) { next[i] = i + 1 < g->held ? g->carry_ids[i + 1] : ids[0]; }
            if (!glm54_predict(r, carry, next, g->drafted, g->held, selection::own, lists)) { return false; }
        }
        if (r.n > 1 && !glm54_predict(r, states, ids + 1, r.pos, r.n - 1, selection::own, lists)) { return false; }
        states += (size_t)(r.n - 1) * GLM54_H;
        g->drafted = r.pos + r.n - 1;
        g->held = 0;
    }
    const unsigned keep = r.pos + r.n - g->drafted - g->held;
    if (cudaMemcpyAsync(carry + (size_t)g->held * GLM54_H, states, (size_t)keep * GLM54_H * 2, cudaMemcpyDeviceToDevice,
                        r.st) != cudaSuccess) { return false; }
    for (unsigned i = 0; i < keep; i++) { g->carry_ids[g->held + i] = ids[r.n - keep + i]; }
    g->held += keep;
    return true;
}

static bool glm54_begin(glm54_gpu_graph *g) {
    return glm54_ready() && cublas_ok(cublasSetStream(g_cublas, ds4_current_stream()), "GLM-5.4 stream");
}

// Run `n` tokens at the frontier. logits: the last `want` rows, host.
extern "C" bool ds4_gpu_glm54_rows(glm54_gpu_graph *g, const int *ids, uint32_t n, float *logits, uint32_t want) {
    using namespace glm54;
    if (!g || !ids || !n || n > g->s->cap || n > g->ctx - g->position || want > n || want > GLM54_VERIFY ||
        !glm54_begin(g) || !ds4_gpu_glm54_map(g, g->position + n)) { return false; }
    const auto st = ds4_current_stream();
    glm54_gpu_weights *w = g->w;
    // Rows another prompt gave back: take them one segment a call.
    if (w->budget >= w->rows + w->pool->bytes() + POOL_SEGMENT) { (void)w->pool->grow(w->pool->bytes() + POOL_SEGMENT); }
    const glm54_views &v = g->s->v;
    const glm54_pinned p = glm54_pinned_view(g->s);
    glm54_run r{g, w, &v, st, g->position, n, n >= GLM54_STREAM_ROWS, false, nullptr, 0};
    if (g->position < g->image.rows) {
        // The predictor steps back over the rows it still holds.
        r.axes_at = g->position > GLM54_CARRY ? g->position - GLM54_CARRY : 0;
        r.axes = p.axes;
        for (unsigned row = r.axes_at; row < g->position + n; row++) {
            for (unsigned a = 0; a < 3; a++) {
                p.axes[(row - r.axes_at) * 3 + a] = row < g->image.rows ? g->image.axes[row * 3 + a] : (int)row + g->delta;
            }
        }
    }
    const size_t values = (size_t)n * GLM54_H;
    const unsigned blocks = (unsigned)((values + 255) / 256);
    if (!glm54_embed(r, (bf *)v.entry, p.embed, ids, n, g->position)) { return false; }
    widen<<<blocks, 256, 0, st>>>((float *)v.h, (const bf *)v.entry, values);

    static const std::vector<glm54_step> schedule = glm54_schedule();
    w->pool->tick(1);
    if (r.stream) {
        std::vector<int> layers;
        for (const auto &s : schedule) {
            if (s.layer >= GLM54_FIRST_MOE) { layers.push_back(s.layer); }
        }
        w->pool->serial++;
        if (!w->pool->stream_begin(layers)) { return false; }
    }
    unsigned lists = 0, eval = 0;
    bool ok = true;
    static const bool ahead = !ax_env_off("DS4_GLM54_AHEAD");
    const bool foresee = ahead && !r.stream && 2 * n <= g->s->cap && (n > GLM54_FEW || g->misses >= GLM54_MISSES);
    const uint64_t missed = w->pool->stats.misses;
    const size_t chain = (size_t)g->s->cap * GLM54_TOPK;
    for (const auto &s : schedule) {
        const bool loop = s.layer >= GLM54_LOOP_FIRST && s.layer < GLM54_LOOP_END;
        if (loop && s.layer == GLM54_LOOP_FIRST) { narrow<<<blocks, 256, 0, st>>>((bf *)v.entry, (const float *)v.h, values); }
        // Cycle 1 reads the selections cycle 0 made: one buffer per chain of the loop.
        uint32_t *selected = (uint32_t *)v.selected + (loop ? (s.layer - GLM54_LOOP_FIRST) / 4 * chain : 0);
        const int next = eval + 1 < schedule.size() ? schedule[eval + 1].layer : -1;
        r.next = foresee && next >= GLM54_FIRST_MOE ? next : -1;
        ok = glm54_eval(r, s.layer, s.cycle, eval++, selected, &lists);
        if (!ok) { break; }
        if (loop && s.layer + 1 == GLM54_LOOP_END) {
            damp<<<n, 256, 0, st>>>((float *)v.h, (const bf *)v.entry, (const bf *)w->loop_gate[s.cycle], (const bf *)w->loop_bias[s.cycle]);
        }
    }
    r.next = -1;
    g->misses = w->pool->stats.misses - missed;
    if (ok && want) {
        const float *last = (const float *)v.h + (size_t)(n - want) * GLM54_H;
        xing41::rms<<<want, 256, 0, st>>>(v.x, last, (const bf *)w->norm, GLM54_H, 1e-5f, GLM54_H, GLM54_H);
        ok = glm54_linear(r, w->lm, v.logits, GLM54_VOCAB, GLM54_Q4_K, v.x, want, GLM54_H) &&
             cudaMemcpyAsync(p.logits, v.logits, (size_t)want * GLM54_VOCAB * 4, cudaMemcpyDeviceToHost, st) == cudaSuccess;
    }
    if (ok && g->mtp) {
        // The predictor reads normalized states.
        xing41::rms<<<n, 256, 0, st>>>((float *)v.h, (const float *)v.h, (const bf *)w->norm, GLM54_H, 1e-5f, GLM54_H, GLM54_H);
        narrow<<<blocks, 256, 0, st>>>((bf *)v.entry, (const float *)v.h, values);
        ok = glm54_fill(r, ids, &lists);
    }
    ok = cudaStreamSynchronize(st) == cudaSuccess && ok;
    w->pool->serial++;
    if (r.stream) { w->pool->stream_end(); }
    if (!ok) { return false; }
    if (want && logits) { memcpy(logits, p.logits, (size_t)want * GLM54_VOCAB * 4); }
    g->position += n;
    g->high = std::max(g->high, g->position);
    return true;
}

/* A verified row costs over half a token's time, its misses included: a draft
 * goes on while the predictor expects it and those before it to be accepted
 * more often than that. On three held-out chats 0.5 to 0.65 gave 1-15% over
 * plain decode, every draft 0 to 16% less. */
static constexpr float GLM54_SURE = 0.65f;

/* Up to DRAFTS tokens after `first`, the token at the frontier. Returns how
 * many it is sure of.
 *
 *   step 1   rows drafted .. position - 1 with the trunk's states
 *   step 2   row position with step 1's state, at step 1's selection */
extern "C" int ds4_gpu_glm54_draft(glm54_gpu_graph *g, int first, int *out, int count) {
    using namespace glm54;
    if (!g || !g->mtp || !g->held || !out || count < 1 || count > GLM54_DRAFTS || g->position >= g->ctx ||
        !glm54_begin(g) || !ds4_gpu_glm54_map(g, g->position + 1)) { return -1; }
    const auto st = ds4_current_stream();
    const glm54_views &v = g->s->v;
    const glm54_pinned p = glm54_pinned_view(g->s);
    const glm54_gpu_layer &l = g->w->layer[GLM54_DRAFT];
    glm54_run r{g, g->w, &v, st, 0, 0, false, false, nullptr, 0};
    unsigned lists = 0, rows = g->held, pos = g->drafted;
    int next[GLM54_CARRY], kept = 0;
    float sure = 1.f;   // that every draft so far is accepted
    for (unsigned i = 0; i < rows; i++) { next[i] = i + 1 < rows ? g->carry_ids[i + 1] : first; }
    const auto *states = (const bf *)g->carry->ptr;
    for (int d = 0; d < count; d++) {
        if (!glm54_predict(r, states, next, pos, rows, d ? selection::last : selection::own, &lists)) { return -1; }
        float *h = (float *)v.h + (size_t)(rows - 1) * GLM54_H;
        xing41::rms<<<1, 256, 0, st>>>(v.x, h, (const bf *)l.mtp_norm, GLM54_H, 1e-5f, GLM54_H, GLM54_H);
        narrow<<<GLM54_H / 256, 256, 0, st>>>((bf *)v.entry, v.x, (size_t)GLM54_H);
        if (!glm54_linear(r, g->w->lm, v.logits, GLM54_VOCAB, GLM54_Q4_K, v.x, 1, GLM54_H) ||
            cudaMemcpyAsync(p.logits, v.logits, (size_t)GLM54_VOCAB * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) { return -1; }
        const float *top = std::max_element(p.logits, p.logits + GLM54_VOCAB);
        float sum = 0.f;
        for (unsigned i = 0; i < GLM54_VOCAB; i++) { sum += expf(p.logits[i] - *top); }
        sure /= sum;
        if (sure >= GLM54_SURE) { out[kept++] = (int)(top - p.logits); }
        if (!d) {
            // Step 2 keeps step 1's selection and sees its own row.
            const unsigned self = pos + rows;
            auto *selected = (uint32_t *)v.selected;
            if (self >= GLM54_TOPK) {
                if (self > GLM54_TOPK) {
                    if (rows > 1 && cudaMemcpyAsync(selected, selected + (size_t)(rows - 1) * GLM54_TOPK, GLM54_TOPK * 4,
                                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess) { return -1; }
                    set_id<<<1, 1, 0, st>>>(selected + GLM54_TOPK - 1, self);
                } else {
                    count_ids<<<GLM54_TOPK / 256, 256, 0, st>>>(selected, 1);
                }
            }
            g->drafted = g->position;
            g->held = 0;
        }
        if (kept <= d) { break; }
        states = (const bf *)v.entry;
        next[0] = out[d];
        pos += rows;
        rows = 1;
    }
    g->w->pool->serial++;
    return kept;
}

extern "C" bool ds4_gpu_glm54_vision(glm54_gpu_weights *w, const ds4_glm53_vision_weights *tower, const void *map, int fd,
                                     uint64_t bytes, const glm54_picture *pictures, uint32_t count, uint16_t *out) {
    if (!w || !w->pool || !tower || !pictures || !count || !out || !glm54_ready() ||
        cudaStreamSynchronize(ds4_current_stream()) != cudaSuccess) { return false; }
    // The tower and the encoder's rows sit in segments the pool lends.
    static_assert(glm54::POOL_SEGMENT == STAGED_PIECE);
    glm54::expert_pool &pool = *w->pool;
    bool ok = true;
    uint64_t most = 0;
    for (uint32_t i = 0; i < count; i++) { most = std::max(most, (uint64_t)pictures[i].grid_h * pictures[i].grid_w); }
    std::vector<float> rows(most / 4 * GLM54_H);
    for (uint64_t at = 0; ok && at < bytes; at += STAGED_STRIDE) {
        uint8_t *piece = pool.lend();
        ok = piece && pool.file(piece, fd, at, std::min<uint64_t>(STAGED_PIECE, bytes - at));
        g_staged.push_back((const char *)piece);
    }
    glm53_vision_loan loan{[&] { return pool.lend(); }, STAGED_PIECE, {}, {}};
    g_glm53_vision_loan = &loan;
    g_staged_map = map;
    for (uint32_t i = 0; ok && i < count; i++) {
        const glm54_picture &p = pictures[i];
        std::fill(loan.used.begin(), loan.used.end(), 0);
        ok = ds4_gpu_glm53_vision_encode(rows.data(), p.patches, p.grid_h, p.grid_w, map, bytes, tower) != 0;
        const size_t values = (size_t)p.grid_h * p.grid_w / 4 * GLM54_H;
        for (size_t k = 0; ok && k < values; k++) {
            const __nv_bfloat16 v = __float2bfloat16(rows[k]);
            memcpy(out++, &v, sizeof(v));
        }
    }
    g_staged_map = nullptr;
    g_staged.clear();
    g_glm53_vision_loan = nullptr;
    ok = cudaStreamSynchronize(ds4_current_stream()) == cudaSuccess && ok;
    pool.collect();
    return ok;
}
