/* Bank graphs borrow the serial workspace. Each owns all six cache regions. */
static void ernie_graph_free(ds4_ernie55_graph *g) {
    for (unsigned k = 0; k < E_CACHE_COUNT; k++) {
        ds4_gpu_tensor_free(g->cache[k]);
    }
    if (!g->borrowed) {
        ds4_gpu_tensor_free(g->scratch);
        ds4_gpu_tensor_free(g->embedding);
        ds4_gpu_tensor_free(g->logits);
        ds4_gpu_tensor_free(g->scores);
        free(g->host_embed);
    }
    memset(g, 0, sizeof(*g));
}

static bool ernie_graph_alloc(ds4_ernie55_graph *g, uint32_t ctx, uint32_t cap, bool draft,
                              const ds4_ernie55_graph *shared) {
    if (!ctx || ctx > ERNIE_CTX || !cap || cap > ERNIE_MAX_ROWS || cap > ctx) {
        return false;
    }
    g->ctx_cap = ctx;
    g->row_cap = cap;
    g->draft = draft;
    g->borrowed = shared != NULL;
    if (shared) {
        if (!shared->ready || shared->ctx_cap != ctx || shared->row_cap != cap || shared->draft != draft) {
            goto fail;
        }
        g->scratch = shared->scratch;
        g->embedding = shared->embedding;
        g->logits = shared->logits;
        g->scores = shared->scores;
        g->host_embed = shared->host_embed;
    } else {
        g->scratch = ds4_gpu_tensor_alloc((uint64_t)cap * ERNIE_ROW_FLOATS * sizeof(float));
        g->embedding = ds4_gpu_tensor_alloc((uint64_t)cap * 8192);
        g->logits = ds4_gpu_tensor_alloc((draft ? 8ull : 1ull) * 201216 * sizeof(float));
        g->scores = ds4_gpu_tensor_alloc(ernie_score_elems(ctx, cap) * sizeof(float));
        g->host_embed = malloc((size_t)cap * 8192);
        if (!g->scratch || !g->embedding || !g->logits || !g->scores || !g->host_embed) {
            goto fail;
        }
    }
    for (unsigned k = 0; k < E_CACHE_COUNT; k++) {
        uint64_t bytes = (uint64_t)ernie_cache_layers((ernie_cache_kind)k, draft) *
                         ernie_cache_rows((ernie_cache_kind)k, ctx, cap) *
                         ernie_cache_stride((ernie_cache_kind)k);
        if (bytes && !(g->cache[k] = ds4_gpu_tensor_alloc(bytes))) {
            goto fail;
        }
    }
    g->ready = true;
    return true;
fail:
    ernie_graph_free(g);
    return false;
}

static void ernie_graph_reset(ds4_ernie55_graph *g) {
    if (g->failed && !ds4_gpu_synchronize()) {
        return;
    }
    g->position = g->high = g->restored = 0;
    g->trial_n = 0;
    g->failed = false;
}

/* Ask the kernel to read `rows` tokens' embedding rows ahead (Beam's
 * prefetch: a cold 2,048-row gather faulted one page at a time). */
static void ernie_embed_prefetch(const ds4_model *m, const ds4_weights *w, const int *tokens, uint32_t rows) {
    if (w->ernie->embed) {
        return;
    }
    static int enabled = -1;
    if (enabled < 0) {
        const char *env = getenv("DS4_ERNIE55_EMBED_PREFETCH");
        enabled = !env || strcmp(env, "0");
    }
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    const uint8_t *table = m->map + w->token_embd->abs_offset;
    for (uint32_t r = 0; enabled && r < rows; r++) {
        if ((uint32_t)tokens[r] >= DS4_N_VOCAB) {
            continue;
        }
        const uintptr_t at = (uintptr_t)(table + (uint64_t)tokens[r] * 8192);
        const uintptr_t first = at / page * page, last = (at + 8192 + page - 1) / page * page;
        (void)madvise((void *)first, last - first, MADV_WILLNEED);
    }
}

static bool ernie_embed(ds4_ernie55_graph *g, const ds4_model *m, const ds4_weights *w, const int *tokens,
                        uint32_t rows) {
    if (!rows || rows > g->row_cap) {
        return false;
    }
    if (rows > 1u) {
        ernie_embed_prefetch(m, w, tokens, rows);
    }
    const uint8_t *table = w->ernie->embed ? w->ernie->embed : m->map + w->token_embd->abs_offset;
    for (uint32_t r = 0; r < rows; r++) {
        if ((uint32_t)tokens[r] >= DS4_N_VOCAB) {
            return false;
        }
        memcpy(g->host_embed + (size_t)r * 4096, table + (uint64_t)tokens[r] * 8192, 8192);
    }
    return ds4_gpu_tensor_write(g->embedding, 0, g->host_embed, (uint64_t)rows * 8192);
}

static bool ernie_forward(ds4_ernie55_graph *g, const ds4_model *m, const ds4_weights *w, const int *tokens,
                          uint32_t rows, uint32_t heads) {
#ifdef __APPLE__
    (void)g;
    (void)m;
    (void)w;
    (void)tokens;
    (void)rows;
    (void)heads;
    return false;
#else
    if (g->failed || !g->ready || rows > g->ctx_cap - g->position || heads > rows ||
        heads > (g->draft ? 8u : 1u) || !ernie_embed(g, m, w, tokens, rows) ||
        !ds4_gpu_ernie55_forward(g, w->ernie->device, g->position, rows, heads)) {
        return false;
    }
    g->position += rows;
    if (g->high < g->position) {
        g->high = g->position;
    }
    return true;
#endif
}
