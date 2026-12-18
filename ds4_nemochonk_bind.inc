/* The Rust loader checks the release, its parts and the tensor inventory.
 * This bridge translates the already-owned directory once. */
static bool nemo_bind_slot(nemo_span *dst, const ds4_tensor *t, uint32_t type, uint64_t bytes, bool drafter) {
    // The drafter part stores the trunk's Q4_K matrices as Q8_0: 34 bytes per 32 weights for 144 per 256.
    if (drafter && type == NEMO_Q4_K) {
        type = NEMO_Q8_0;
        bytes = bytes / 144 * 272;
    }
    if (dst->bytes || t->bytes != bytes || t->type != type) { return false; }
    *dst = (nemo_span){t->abs_offset, bytes, type};
    return true;
}

static bool nemo_bind_expert(nemo_layer *l, const ds4_tensor *t, const char *key) {
    static const char *const matrices[] = {"w1.weight", "w2.weight", "w1.weight_residual", "w2.weight_residual"};
    // GVQ1: header, F16 row gains, 12-bit indices and their 13th-bit plane. GVR8: header and 8-bit indices.
    static const uint64_t bytes[] = {128 + 2 * 7168 + 7168 * 1536 * 3 / 16 + 7168 * 1536 / 64,
                                     128 + 2 * 1536 + 7168 * 1536 * 3 / 16 + 7168 * 1536 / 64,
                                     128 + 7168 * 1536 / 8, 128 + 7168 * 1536 / 8};
    unsigned e;
    int n = 0;
    if (sscanf(key, "experts.%u.%n", &e, &n) != 1 || n == 0 || e >= NEMO_EXPERTS) { return false; }
    for (unsigned p = 0; p < 4; p++) {
        if (strcmp(key + n, matrices[p])) { continue; }
        return nemo_bind_slot(&l->expert[e][p], t, p < 2 ? NEMO_GVQ1 : NEMO_GVR8, bytes[p], false);
    }
    return false;
}

// Every span sublayer `i` reads is bound.
static bool nemo_layer_bound(const nemo_layer *l, unsigned i) {
    bool ok = true;
    const bool drafter = i == NEMO_SUBLAYERS;
    const char kind = nemo_kind(i);
#define NEMO_HAS(f, name, type, size) ok = ok && l->f.bytes;
    if (kind == '-') {
        NEMO_FFN(NEMO_HAS)
        NEMO_DENSE(NEMO_HAS)
        return ok;
    }
    if (kind == 'M') { NEMO_GDP_SPANS(NEMO_HAS) }
    if (kind == '*') { NEMO_DSA_SPANS(NEMO_HAS) }
    if (drafter) {
        ok = ok && l->an.bytes && l->fn.bytes;
    } else {
        NEMO_MIXER(NEMO_HAS)
        if (!nemo_has_moe(i)) { return ok; }
        NEMO_FFN(NEMO_HAS)
        NEMO_SHORTCUT(NEMO_HAS)
    }
    NEMO_MOE(NEMO_HAS)
#undef NEMO_HAS
    for (unsigned e = 0; e < NEMO_EXPERTS; e++) {
        ok = ok && l->expert[e][0].bytes && l->expert[e][1].bytes;
        ok = ok && !l->resbook.bytes == !l->expert[e][2].bytes && !l->resbook.bytes == !l->expert[e][3].bytes;
    }
    return ok;
}

static void nemo_bind(ds4_weights *w, const ds4_model *m) {
    nemo_weights *model = w->nemo = xcalloc(1, sizeof(*model));
    w->token_embd = model_find_tensor(m, "tok_embeddings.weight");
    w->output = model_find_tensor(m, "output.weight");
    w->output_norm = model_find_tensor(m, "norm.weight");
    if (!w->token_embd || w->token_embd->type != DS4_TENSOR_BF16 ||
        w->token_embd->bytes != (uint64_t)NEMO_VOCAB * NEMO_H * 2 || !w->output || !w->output_norm) { return; }
    static const struct { const char *name; size_t at; uint32_t type; uint64_t bytes; } top[] = {
        {"output.weight", offsetof(nemo_weights, output), NEMO_Q4_K, (uint64_t)NEMO_VOCAB * NEMO_H / 256 * 144},
        {"norm.weight", offsetof(nemo_weights, norm), DS4_TENSOR_BF16, NEMO_H * 2},
        {"wide_residual_readout.read_logit", offsetof(nemo_weights, readout), DS4_TENSOR_BF16, 6},
        {"mtp_linear.weight", offsetof(nemo_weights, mtp_linear), NEMO_Q8_0, (uint64_t)NEMO_H * 2 * NEMO_H / 32 * 34},
        {"mtp_norm.weight", offsetof(nemo_weights, mtp_norm), DS4_TENSOR_BF16, NEMO_H * 2},
        {"mtp_norm_e.weight", offsetof(nemo_weights, mtp_norm_e), DS4_TENSOR_BF16, NEMO_H * 2},
        {"mtp_norm_h.weight", offsetof(nemo_weights, mtp_norm_h), DS4_TENSOR_BF16, NEMO_H * 2},
    };

    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        const char *name = t->name.ptr;
        unsigned il = NEMO_SUBLAYERS;
        int n = 0;
        if (!strncmp(name, "mtp_layers.0.", 13)) {
            n = 13;
        } else if (sscanf(name, "layers.%u.%n", &il, &n) != 1 || n == 0 || il >= NEMO_SUBLAYERS) {
            // The embedding and vision tensors are read by their own owners.
            for (size_t j = 0; j < sizeof(top) / sizeof(*top); j++) {
                if (strcmp(name, top[j].name)) { continue; }
                if (!nemo_bind_slot((nemo_span *)((char *)model + top[j].at), t, top[j].type, top[j].bytes, false)) {
                    return;
                }
            }
            continue;
        }
        const char *k = name + n;
        const bool drafter = il == NEMO_SUBLAYERS;
        nemo_layer *l = &model->layer[il];
        const char kind = nemo_kind(il);
#define NEMO_FIELD(f, key, typ, bytes)                                                                                 \
    if (!strcmp(k, key)) {                                                                                             \
        if (!nemo_bind_slot(&l->f, t, typ, bytes, drafter)) { return; }                                                \
        continue;                                                                                                      \
    }
        NEMO_MIXER(NEMO_FIELD)
        if (kind == 'M') { NEMO_GDP_SPANS(NEMO_FIELD) }
        if (kind == '*') { NEMO_DSA_SPANS(NEMO_FIELD) }
        NEMO_FFN(NEMO_FIELD)
        if (kind == '-') { NEMO_DENSE(NEMO_FIELD) }
        NEMO_SHORTCUT(NEMO_FIELD)
        NEMO_MOE(NEMO_FIELD)
        NEMO_RESIDUAL(NEMO_FIELD)
#undef NEMO_FIELD
        if (!nemo_bind_expert(l, t, k)) { return; }
    }

    bool trunk = model->output.bytes && model->norm.bytes && model->readout.bytes;
    for (unsigned i = 0; trunk && i < NEMO_SUBLAYERS; i++) {
        trunk = nemo_kind(i) == 'E' || nemo_layer_bound(&model->layer[i], i);
    }
    model->mtp = model->mtp_linear.bytes && model->mtp_norm.bytes && model->mtp_norm_e.bytes &&
                 model->mtp_norm_h.bytes && nemo_layer_bound(&model->layer[NEMO_SUBLAYERS], NEMO_SUBLAYERS);
    // A missing span also fails device binding. No malformed directory reaches a kernel.
    model->valid = trunk && (!model->mtp_linear.bytes || model->mtp);
}

static uint32_t nemo_prefill_cap(uint32_t ctx) {
    const char *value = getenv("DS4_NEMOCHONK_PREFILL_CHUNK");
    char *end = NULL;
    const unsigned long parsed = value ? strtoul(value, &end, 10) : 0;
    const uint32_t cap =
        value && *value && !*end && parsed && parsed <= NEMO_MAX_CHUNK ? (uint32_t)parsed : NEMO_DEFAULT_CHUNK;
    return ctx < cap ? ctx : cap;
}

static ds4_context_memory nemo_memory_rows(uint32_t ctx, uint32_t cap) {
    ds4_context_memory m = {0};
    if (!ctx || ctx > NEMO_CTX) { return m; }
    m.raw_cap = ctx;
    m.prefill_cap = cap;
    m.raw_bytes = nemo_cache_bytes(ctx);
    m.scratch_bytes = nemo_scratch_bytes(ctx, cap);
    m.total_bytes = m.raw_bytes + m.scratch_bytes;
    return m;
}

static ds4_context_memory nemo_memory(uint32_t ctx) {
    return nemo_memory_rows(ctx, nemo_prefill_cap(ctx));
}
