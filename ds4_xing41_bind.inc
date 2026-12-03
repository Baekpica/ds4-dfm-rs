/* The Rust loader checks the manifest, physical parts and the canonical tensor
 * inventory. This bridge translates its already-owned directory once. */
static bool xing_bind_slot(xing_span *dst, const ds4_tensor *t, uint32_t type, uint64_t bytes) {
    // The Q4_K body stores each Q8_0 recipe matrix as 144 bytes per 256 weights.
    if (type == XING_Q8_0 && t->type == XING_Q4_K) {
        type = XING_Q4_K;
        bytes = bytes / 34 * 32 / 256 * 144;
    }
    if (dst->bytes || t->bytes != bytes || t->type != type)
        return false;
    *dst = (xing_span){t->abs_offset, bytes, type};
    return true;
}

static bool xing_mtp_requested(void) {
    const char *value = getenv("DS4_XING41_VERIFY_MTP");
    return (value && !strcmp(value, "1")) || !getenv("DS4_MTP_SPEC_DISABLE");
}

static void xing_bind(ds4_weights *w, const ds4_model *m) {
    xing_weights *model = w->xing = xcalloc(1, sizeof(*model));
    w->token_embd = model_find_tensor(m, "model.embed_tokens.weight");
    w->output = model_find_tensor(m, "lm_head.weight");
    w->output_norm = model_find_tensor(m, "model.norm.weight");
    if (!w->token_embd || w->token_embd->type != DS4_TENSOR_BF16 || w->token_embd->bytes != (uint64_t)8192 * XING_VOCAB)
        return;
    if (!w->output || !xing_bind_slot(&model->lm, w->output, DS4_TENSOR_Q8_0, (uint64_t)4096 * XING_VOCAB / 32 * 34) ||
        !w->output_norm || !xing_bind_slot(&model->final_norm, w->output_norm, DS4_TENSOR_BF16, 8192))
        return;
    for (uint64_t i = 0; i < m->n_tensors; ++i) {
        const ds4_tensor *t = &m->tensors[i];
        if (t == w->token_embd || t == w->output || t == w->output_norm)
            continue;
        const char *name = t->name.ptr;
        unsigned il, e;
        int n = 0;
        if (sscanf(name, "model.layers.%u.%n", &il, &n) != 1 || n == 0 || il >= XING_ALL_LAYERS)
            return;
        const char *k = name + n;
        xing_layer *l = &model->layer[il];
#define XING_FIELD(f, key, typ, bytes)                                                                                 \
    if (!strcmp(k, key)) {                                                                                             \
        if (!xing_bind_slot(&l->f, t, typ, bytes))                                                                     \
            return;                                                                                                    \
        continue;                                                                                                      \
    }
        if (il == XING_LAYERS) {
            model->mtp = true;
            XING_MTP(XING_FIELD)
        }
        XING_BASE(XING_FIELD)
        if (il < 3) {
            XING_DENSE(XING_FIELD)
        } else {
            XING_MOE(XING_FIELD)
        }
#undef XING_FIELD
        n = 0;
        if (il < 3 || sscanf(k, "mlp.experts.%u.%n", &e, &n) != 1 || n == 0 || e >= XING_EXPERTS)
            return;
        static const char *const projections[] = {"gate_proj.weight",        "up_proj.weight",
                                                  "down_proj.weight",        "gate_proj.weight_residual",
                                                  "up_proj.weight_residual", "down_proj.weight_residual"};
        unsigned p = 0;
        while (p < 6 && strcmp(k + n, projections[p]))
            ++p;
        if (p == 6)
            return;
        const uint64_t rows = p % 3 == 2 ? 4096 : 2048;
        const uint64_t bytes = p >= 3 ? 128 + UINT64_C(1048576) : 128 + rows * 2 + UINT64_C(1703936);
        if (!xing_bind_slot(&l->expert[e][p], t, p >= 3 ? 0x47565238u : 0x47565138u, bytes))
            return;
    }
    // A missing span also fails device binding. No malformed directory reaches a kernel.
    model->valid = model->mtp == xing_mtp_requested();
}

static uint32_t xing_prefill_cap(uint32_t ctx) {
    const char *value = getenv("DS4_XING41_PREFILL_CHUNK");
    char *end = NULL;
    unsigned long parsed = value ? strtoul(value, &end, 10) : 0;
    uint32_t cap = value && *value && !*end && parsed && parsed <= XING_MAX_CHUNK ? (uint32_t)parsed : XING_DEFAULT_CHUNK;
    return ctx < cap ? ctx : cap;
}

static ds4_context_memory xing_memory_rows(uint32_t ctx, uint32_t cap, bool mtp) {
    ds4_context_memory m = {0};
    if (!ctx || ctx > XING_CTX)
        return m;
    const uint32_t hot = ctx < XING_HOT ? ctx : XING_HOT;
    m.raw_cap = ctx;
    m.prefill_cap = cap;
    m.raw_bytes = (uint64_t)(XING_LAYERS + (mtp ? 1 : 0)) * ((uint64_t)ctx * XING_KEY + (uint64_t)hot * XING_LATENT);
    m.scratch_bytes = 8 * UINT64_C(1048576) + (uint64_t)ctx * sizeof(float);
    if (m.prefill_cap > 1) {
        m.scratch_bytes += xing_batch_bytes(cap) + (uint64_t)cap * XING_H * sizeof(uint16_t);
    }
    if (mtp)
        m.scratch_bytes += (3 * XING_H + XING_VOCAB) * sizeof(float) + sizeof(xing_trial);
    m.total_bytes = m.raw_bytes + m.scratch_bytes;
    return m;
}

static ds4_context_memory xing_memory(uint32_t ctx, bool mtp) {
    return xing_memory_rows(ctx, xing_prefill_cap(ctx), mtp);
}
