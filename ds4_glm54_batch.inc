/* Banks: one graph each over graph 0's scratch and the shared expert pool.
 * The scheduler runs one bank at a time. */
typedef struct {
    uint32_t max_seq, prefill_cap;
    glm54_gpu_graph **graph;
    float *bank_logits;
    uint8_t *bank_logits_valid;
} glm54_batch_runtime;

static void glm54_batch_free(glm54_batch_runtime *rt) {
    if (!rt) { return; }
#ifndef __APPLE__
    for (unsigned i = rt->max_seq; i; i--) { ds4_gpu_glm54_free(rt->graph[i - 1]); }
#endif
    free(rt->graph);
    free(rt->bank_logits);
    free(rt->bank_logits_valid);
    free(rt);
}

/* Hand the expert pool what the graphs leave above a floor for the host:
 * request buffers, disk K/V staging and the page cache the readers bypass.
 * Called after every graph allocation, once per engine and again per graph.
 * DS4_GLM54_POOL_GIB caps the pool. */
enum { GLM54_FREE_FLOOR_MIB = 8192 };
static bool glm54_provision(ds4_engine *e, uint64_t headroom) {
#ifdef __APPLE__
    (void)e; (void)headroom;
    return false;
#else
    glm54_gpu_weights *w = e->weights.glm54->device;
    uint64_t free_b = 0, total = 0;
    if (ds4_gpu_mem_info(&free_b, &total)) { return false; }
    const uint64_t floor = (uint64_t)GLM54_FREE_FLOOR_MIB << 20;
    const uint64_t outstanding = ds4_gpu_substrate_outstanding() + (headroom > floor ? headroom : floor);
    const uint64_t room = free_b + ds4_gpu_glm54_held(w);
    uint64_t budget = room > outstanding ? room - outstanding : 0;
    const char *cap = getenv("DS4_GLM54_POOL_GIB");
    const double gib = cap ? atof(cap) : 0;
    if (gib > 0 && budget > gib * 1073741824.0) { budget = (uint64_t)(gib * 1073741824.0); }
    if (!ds4_gpu_glm54_provision(w, budget, e->weights.glm54->usage)) { return false; }
    fprintf(stderr, "ds4: GLM-5.4 expert pool %.1f of %.1f GiB\n", (double)ds4_gpu_glm54_held(w) / 1073741824.0,
            (double)e->weights.glm54->expert_bytes / 1073741824.0);
    return true;
#endif
}

static glm54_batch_runtime *glm54_batch_create(ds4_engine *e, uint32_t ctx, uint32_t banks, uint32_t cap,
                                               uint64_t headroom) {
#ifdef __APPLE__
    (void)e; (void)ctx; (void)banks; (void)cap; (void)headroom;
    return NULL;
#else
    if (!banks || banks > DS4_MULTISEQ_MAX_SEQ) { return NULL; }
    glm54_batch_runtime *rt = xcalloc(1, sizeof(*rt));
    rt->max_seq = banks;
    rt->prefill_cap = cap;
    rt->graph = xcalloc(banks, sizeof(*rt->graph));
    for (uint32_t i = 0; i < banks; i++) {
        rt->graph[i] = ds4_gpu_glm54_create(e->weights.glm54->device, ctx, cap, false, rt->graph[0]);
        if (!rt->graph[i]) { glm54_batch_free(rt); return NULL; }
    }
    if (!glm54_provision(e, headroom)) { glm54_batch_free(rt); return NULL; }
    rt->bank_logits = xcalloc((size_t)banks * GLM54_VOCAB, sizeof(float));
    rt->bank_logits_valid = xcalloc(banks, sizeof(*rt->bank_logits_valid));
    return rt;
#endif
}

static void glm54_bank_reset(glm54_batch_runtime *rt, uint32_t bank) {
    ds4_gpu_glm54_reset(rt->graph[bank]);
    rt->bank_logits_valid[bank] = 0;
}

typedef enum { GLM54_FORK_PREFIX, GLM54_FORK_EXACT } glm54_fork_mode;
static bool glm54_bank_transfer(glm54_batch_runtime *rt, uint32_t src, uint32_t dst, uint32_t pos, glm54_fork_mode mode) {
    if (src >= rt->max_seq || dst >= rt->max_seq || !pos) { return false; }
    glm54_gpu_graph *from = rt->graph[src], *to = rt->graph[dst];
    const bool exact = mode == GLM54_FORK_EXACT;
    if (pos > from->position || (exact && (pos != from->position || !rt->bank_logits_valid[src])) ||
        ds4_gpu_glm54_keep(from, pos) != pos) { return false; }
    if (src == dst && exact) { return true; }

    rt->bank_logits_valid[dst] = 0;
    if (src != dst && !ds4_gpu_glm54_fork(to, from, pos)) { return false; }
    if (src == dst && !ds4_gpu_glm54_rewind(to, pos)) { return false; }
    if (exact) {
        memcpy(rt->bank_logits + (size_t)dst * GLM54_VOCAB, rt->bank_logits + (size_t)src * GLM54_VOCAB,
               GLM54_VOCAB * sizeof(float));
    }
    rt->bank_logits_valid[dst] = exact;
    return true;
}

typedef enum { GLM54_MORE, GLM54_FINAL } glm54_phase;
static bool glm54_bank_forward(glm54_batch_runtime *rt, uint32_t bank, const int *ids, uint32_t n, uint32_t pos,
                               glm54_phase phase) {
    if (bank >= rt->max_seq || !ids || !n || n > rt->prefill_cap) { return false; }
    glm54_gpu_graph *g = rt->graph[bank];
    rt->bank_logits_valid[bank] = 0;
    if (pos != g->position) { return false; }
    float *out = phase == GLM54_MORE ? NULL : rt->bank_logits + (size_t)bank * GLM54_VOCAB;
    if (!ds4_gpu_glm54_rows(g, ids, n, out, out != NULL) || (out && !glm54_finite_row(out))) {
        glm54_bank_reset(rt, bank);
        return false;
    }
    rt->bank_logits_valid[bank] = out != NULL;
    return true;
}
