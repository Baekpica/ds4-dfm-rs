/* The Rust host has already checked every name, layout and the complete part
 * digest. Walk the expert directory once: the 45 blocks have 138k payloads. */
static void ernie_bind(ds4_weights *w, const ds4_model *m) {
    ds4_ernie55_weights *model = w->ernie = xcalloc(1, sizeof(*model));
    w->token_embd = required_tensor(m, "model.embed_tokens.weight");
    w->output = required_tensor(m, "lm_head.weight");
    w->output_norm = required_tensor(m, "model.norm.weight");
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        const char *name = t->name.ptr; // Rust host tensor directory owns NUL-terminated names.
        const ernie_span span = {t->abs_offset, t->bytes};
#define ERNIE_HEAD(field, key)                                                                                 \
    if (!strcmp(name, key)) {                                                                                  \
        model->field = span;                                                                                   \
        continue;                                                                                              \
    }
        ERNIE55_HEAD_WEIGHTS(ERNIE_HEAD)
#undef ERNIE_HEAD
        if (t == w->token_embd) {
            continue;
        }
        unsigned il = 0;
        int consumed = 0;
        if (sscanf(name, "model.layers.%u.%n", &il, &consumed) == 1 && consumed > 0 && il < ERNIE_LAYERS) {
            // Backbone.
        } else if (sscanf(name, "model.mtp.%u.%n", &il, &consumed) == 1 && consumed > 0 && il < 3) {
            il += ERNIE_LAYERS;
            model->draft = true;
        } else {
            ds4_die("unbound ERNIE weight");
        }
        const char *key = name + consumed;
        ernie_layer_spans *l = &model->layer[il];
        unsigned expert = 0, projection = 0;
        consumed = 0;
        if (sscanf(key, "block_sparse_moe.experts.%u.w%u.weight%n", &expert, &projection, &consumed) == 2 &&
            consumed > 0 && expert < ERNIE_EXPERTS && projection >= 1 && projection <= 3) {
            unsigned slot = projection == 1 ? 0 : projection == 3 ? 1 : 2;
            if (!strcmp(key + consumed, "_residual")) {
                slot += 3;
            } else if (key[consumed]) {
                ds4_die("invalid ERNIE expert projection");
            }
            l->experts[expert][slot] = span;
            continue;
        }
#define ERNIE_LOCAL(field, suffix)                                                                             \
    if (!strcmp(key, suffix)) {                                                                                \
        l->field = span;                                                                                       \
        continue;                                                                                              \
    }
        ERNIE55_LAYER_WEIGHTS(ERNIE_LOCAL)
#undef ERNIE_LOCAL
        ds4_die("unknown ERNIE block weight");
    }
}

/* One 1.65 GB copy keeps every embedding row resident: rows read from the
 * SSD part faulted in on first use (DSpark-2: ~1.7 ms in 9 of 32 cycles).
 * Called after the CUDA weight binding. */
static void ernie_embed_resident(ds4_weights *w, const ds4_model *m) {
    const char *resident = getenv("DS4_ERNIE55_EMBED_RESIDENT");
    if (resident && !strcmp(resident, "0")) {
        return;
    }
    const uint8_t *table = m->map + w->token_embd->abs_offset;
    (void)madvise((void *)((uintptr_t)table & ~(uintptr_t)4095), w->token_embd->bytes + 4096, MADV_SEQUENTIAL);
    if ((w->ernie->embed = malloc(w->token_embd->bytes))) {
        memcpy(w->ernie->embed, table, w->token_embd->bytes);
    }
}

static uint32_t ernie_prefill_cap(uint32_t ctx) {
    uint32_t cap = ERNIE_PREFILL;
    const char *s = getenv("DS4_ERNIE55_PREFILL_CHUNK");
    if (s && *s) {
        char *end;
        unsigned long n = strtoul(s, &end, 10);
        if (!*end && n && n <= ERNIE_MAX_ROWS) {
            cap = (uint32_t)n;
        }
    }
    return cap < ctx ? cap : ctx;
}

static ds4_context_memory ernie_memory(uint32_t ctx, uint32_t cap, bool draft) {
    ds4_context_memory m = {0};
    if (!ctx || ctx > ERNIE_CTX || !cap || cap > ERNIE_MAX_ROWS) {
        return m;
    }
    m.raw_cap = ctx;
    m.prefill_cap = cap;
    for (unsigned k = 0; k < E_CACHE_COUNT; k++) {
        m.raw_bytes += (uint64_t)ernie_cache_layers((ernie_cache_kind)k, draft) *
                       ernie_cache_rows((ernie_cache_kind)k, ctx, cap) *
                       ernie_cache_stride((ernie_cache_kind)k);
    }
    m.scratch_bytes = (uint64_t)cap * (ERNIE_ROW_FLOATS * 4ull + 2 * 8192) + ernie_score_elems(ctx, cap) * 4 +
                      (draft ? 8ull : 1ull) * 201216 * sizeof(float);
    m.total_bytes = m.raw_bytes + m.scratch_bytes;
    return m;
}
