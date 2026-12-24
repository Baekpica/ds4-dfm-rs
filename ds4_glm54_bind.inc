/* The Rust loader checked the manifest, the parts and the tensor inventory.
 * This turns its directory into the spans the CUDA side reads. */
static uint32_t glm54_draft_type(uint32_t il, uint32_t type) {
    return il == GLM54_DRAFT && type == GLM54_Q4_K ? (uint32_t)GLM54_Q8_0 : type;
}
// Bytes listed for Q4_K hold 144 per 256 weights; Q8_0 takes 272.
static uint64_t glm54_draft_bytes(uint32_t il, uint32_t type, uint64_t bytes) {
    return il == GLM54_DRAFT && type == GLM54_Q4_K ? bytes / 144 * 272 : bytes;
}

static bool glm54_bind_span(glm54_span *dst, uint32_t type, uint64_t offset, uint64_t bytes, uint32_t want,
                            uint64_t size) {
    if (dst->bytes || type != want || bytes != size) { return false; }
    *dst = (glm54_span){offset, bytes, type};
    return true;
}

static bool glm54_bind_expert(glm54_layer *l, uint32_t il, const char *key, uint32_t type, uint64_t offset,
                              uint64_t bytes) {
    enum { GVQ1 = 0x47565138, GVQ_BOOK = 0x47564342 };
    static const char *const names[] = {"gate_proj.weight", "up_proj.weight", "down_proj.weight"};
    const uint32_t bits = glm54_bits(il);
    if (!strcmp(key, "vq_codebook")) { return glm54_bind_span(&l->book, type, offset, bytes, GVQ_BOOK, 8ull << bits); }
    unsigned e = 0;
    int at = 0;
    if (sscanf(key, "experts.%u.%n", &e, &at) != 1 || !at || e >= GLM54_EXPERTS || type != GVQ1) { return false; }
    for (unsigned p = 0; p < 3; p++) {
        if (strcmp(key + at, names[p])) { continue; }
        if (bytes != glm54_matrix_bytes(bits, p == 2 ? GLM54_H : GLM54_EXPERT_FFN)) { return false; }
        // One read covers the record: its parts must follow each other.
        const uint64_t first = offset - p * glm54_record_part(bits, GLM54_EXPERT_FFN);
        if (l->expert[e] && l->expert[e] != first) { return false; }
        l->expert[e] = first;
        return true;
    }
    return false;
}

static bool glm54_bind_tensor(glm54_weights *w, const char *name, uint32_t type, uint64_t offset, uint64_t bytes) {
#define GLM54_ROOT(f, key, want, size)                                                                                 \
    if (!strcmp(name, key)) { return glm54_bind_span(&w->f, type, offset, bytes, want, size); }
    GLM54_ROOT(embed, "embed_tokens.weight", GLM54_BF16, (uint64_t)GLM54_VOCAB * GLM54_H * 2)
    GLM54_ROOT(norm, "norm.weight", GLM54_BF16, GLM54_H * 2)
    GLM54_ROOT(lm, "lm_head.weight", GLM54_Q4_K, (uint64_t)GLM54_VOCAB * GLM54_H / 256 * 144)
    GLM54_ROOT(loop_gate[0], "loop_region_gate_1_0.weight", GLM54_BF16, GLM54_H * 2)
    GLM54_ROOT(loop_gate[1], "loop_region_gate_1_1.weight", GLM54_BF16, GLM54_H * 2)
    GLM54_ROOT(loop_bias[0], "loop_region_gate_1_0.bias", GLM54_BF16, 2)
    GLM54_ROOT(loop_bias[1], "loop_region_gate_1_1.bias", GLM54_BF16, 2)
#undef GLM54_ROOT
    unsigned il = 0;
    int at = 0;
    if (sscanf(name, "layers.%u.%n", &il, &at) != 1 || !at || il >= GLM54_ALL_LAYERS) { return false; }
    const char *key = name + at;
    glm54_layer *l = &w->layer[il];
#define GLM54_BIND(f, tensor, want, size)                                                                              \
    if (!strcmp(key, tensor)) {                                                                                        \
        return glm54_bind_span(&l->f, type, offset, bytes, glm54_draft_type(il, want),                                 \
                               glm54_draft_bytes(il, want, size));                                                     \
    }
    GLM54_BASE(GLM54_BIND)
    if (glm54_full_indexer(il)) { GLM54_INDEX(GLM54_BIND) }
    if (il == GLM54_DRAFT) {
        w->mtp = true;
        GLM54_MTP(GLM54_BIND)
    }
    if (il < GLM54_FIRST_MOE) {
        GLM54_DENSE(GLM54_BIND)
        return false;
    }
    GLM54_MOE(GLM54_BIND)
#undef GLM54_BIND
    return !strncmp(key, "mlp.", 4) && glm54_bind_expert(l, il, key + 4, type, offset, bytes);
}

static bool glm54_layer_bound(const glm54_layer *l, uint32_t il) {
    bool ok = true;
#define GLM54_BOUND(f, tensor, want, size) ok = ok && l->f.bytes;
    GLM54_BASE(GLM54_BOUND)
    GLM54_DENSE(GLM54_BOUND)
    if (glm54_full_indexer(il)) { GLM54_INDEX(GLM54_BOUND) }
    if (il == GLM54_DRAFT) { GLM54_MTP(GLM54_BOUND) }
#undef GLM54_BOUND
    if (il < GLM54_FIRST_MOE) { return ok; }
    ok = ok && l->router.bytes && l->bias.bytes && l->book.bytes;
    for (unsigned e = 0; e < GLM54_EXPERTS; e++) { ok = ok && l->expert[e]; }
    return ok;
}

static void glm54_bind(ds4_weights *w, const ds4_model *m) {
    glm54_weights *model = w->glm54 = xcalloc(1, sizeof(*model));
    w->token_embd = model_find_tensor(m, "embed_tokens.weight");
    w->output = model_find_tensor(m, "lm_head.weight");
    w->output_norm = model_find_tensor(m, "norm.weight");
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        if (!glm54_bind_tensor(model, t->name.ptr, t->type, t->abs_offset, t->bytes)) { return; }
    }
    bool ok = model->embed.bytes && model->norm.bytes && model->lm.bytes;
    for (unsigned c = 0; c < GLM54_CYCLES; c++) { ok = ok && model->loop_gate[c].bytes && model->loop_bias[c].bytes; }
    for (unsigned il = 0; il < (model->mtp ? GLM54_ALL_LAYERS : GLM54_LAYERS); il++) {
        ok = ok && glm54_layer_bound(&model->layer[il], il);
    }
    model->valid = ok;
}

// Read from the parts on demand: the routed experts and the embedding rows.
static bool glm54_ssd_tensor(const ds4_weights *w, const ds4_tensor *t) {
    enum { GVQ1 = 0x47565138 };
    return t->type == GVQ1 || t == w->token_embd;
}

#if !defined(__APPLE__) && !defined(DS4_NO_GPU)
// Each part keeps its descriptor; the merged map places them page after page.
static bool glm54_gpu_bind(ds4_weights *w, const ds4_model *m, const uint64_t *usage) {
    glm54_weights *model = w->glm54;
    const uint32_t count = m->split_count;
    if (count < 2 || !m->split_fds) { return false; }
    glm54_part *parts = xcalloc(count, sizeof(*parts));
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
    uint64_t base = 0;
    bool ok = true;
    for (uint32_t k = 0; ok && k < count; k++) {
        struct stat st;
        parts[k].fd = k ? m->split_fds[k - 1] : m->fd;
        ok = !fstat(parts[k].fd, &st);
        parts[k].base = base;
        parts[k].bytes = ok ? (uint64_t)st.st_size : 0;
        base += align_up(parts[k].bytes, page);
    }
    if (ok && usage) {
        model->usage = xmalloc(GLM54_MOE_LAYERS * GLM54_EXPERTS * sizeof(*usage));
        memcpy(model->usage, usage, GLM54_MOE_LAYERS * GLM54_EXPERTS * sizeof(*usage));
    }
    for (uint32_t il = GLM54_FIRST_MOE; il < (model->mtp ? GLM54_ALL_LAYERS : GLM54_LAYERS); il++) {
        model->expert_bytes += GLM54_EXPERTS * glm54_expert_bytes(glm54_bits(il));
    }
    if (ok) { model->device = ds4_gpu_glm54_bind(m->map, m->size, model, parts, count); }
    free(parts);
    return model->device != NULL;
}
#endif

enum { GLM54_DEFAULT_CHUNK = 16384, GLM54_MAX_CHUNK = 32768 };

static uint32_t glm54_prefill_cap(uint32_t ctx) {
    const char *value = getenv("DS4_GLM54_PREFILL_CHUNK");
    char *end = NULL;
    const unsigned long parsed = value ? strtoul(value, &end, 10) : 0;
    const uint32_t cap =
        value && *value && !*end && parsed && parsed <= GLM54_MAX_CHUNK ? (uint32_t)parsed : GLM54_DEFAULT_CHUNK;
    return ctx < cap ? ctx : cap;
}

// Rows of a full context. They are mapped as it fills; the expert pool lives in the rest.
static uint64_t glm54_row_bytes(uint32_t ctx, bool mtp) {
    const uint64_t layers = mtp ? GLM54_ALL_LAYERS : GLM54_LAYERS;
    return ctx * (layers * GLM54_LATENT + (uint64_t)GLM54_INDEXERS * GLM54_KEY) + ctx / GLM54_MARK_ROWS * glm54_mark_bytes();
}
// What each graph allocates at once.
static uint64_t glm54_graph_bytes(void) {
    return (uint64_t)GLM54_LOOP_LAYERS * GLM54_WINDOW_ROWS * GLM54_LATENT + (uint64_t)GLM54_CARRY * GLM54_H * 2 +
           GLM54_VOCAB * sizeof(float);
}

static ds4_context_memory glm54_memory_rows(uint32_t ctx, uint32_t cap, bool mtp) {
    ds4_context_memory m = {0};
    if (!ctx || ctx > GLM54_CTX) { return m; }
    m.raw_cap = ctx;
    m.prefill_cap = cap;
    m.raw_bytes = glm54_row_bytes(ctx, mtp);
#if !defined(__APPLE__) && !defined(DS4_NO_GPU)
    m.scratch_bytes = ds4_gpu_glm54_scratch_bytes(cap) + glm54_graph_bytes() + GLM54_POOL_MIN;
#endif
    m.total_bytes = m.raw_bytes + m.scratch_bytes;
    return m;
}
static ds4_context_memory glm54_memory(uint32_t ctx, bool mtp) {
    return glm54_memory_rows(ctx, glm54_prefill_cap(ctx), mtp);
}
