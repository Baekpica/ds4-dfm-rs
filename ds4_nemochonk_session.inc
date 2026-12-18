/* GDP layers carry a recurrent state that cannot step back: a prompt that
 * diverges from the live history resumes at a serial checkpoint inside the
 * common prefix. DSA rows are positional and rewind to any row. */
static uint32_t nemo_sync_keep(ds4_session *s, const ds4_tokens *p) {
    const nemo_gpu_graph *g = s->nemo;
    if (!p || p->len <= 0 || !g || g->media || !s->checkpoint_valid || g->position != (uint32_t)s->checkpoint.len) { return 0; }
    const uint32_t keep = (uint32_t)ds4_session_common_prefix(s, p);
    if (keep == g->position) { return keep; }
    int slot = serial_ckpt_find(s, keep);
    // Only prompt ends have logits. A chunk boundary needs another forward.
    if (slot >= 0 && keep == (uint32_t)p->len && s->rewind.pos[slot] == keep && !s->rewind.aux[slot][0]) {
        slot = serial_ckpt_find(s, keep - 1);
    }
    return slot < 0 ? 0u : s->rewind.pos[slot];
}

static int nemo_rows(ds4_session *s, const int *tokens, uint32_t rows, bool read_logits, char *err, size_t errlen) {
#if defined(__APPLE__)
    payload_set_err(err, errlen, "NemoChonk requires CUDA");
    return 1;
#else
    const ds4_weights *w = &s->engine->weights;
    const uint16_t *embed = (const uint16_t *)(s->engine->model.map + w->token_embd->abs_offset);
    if (ds4_gpu_nemochonk_rows(s->nemo, w->nemo->device, tokens, rows, embed, read_logits ? s->logits : NULL) &&
        (!read_logits || nemo_finite_row(s->logits))) {
        return 0;
    }
    ds4_session_invalidate(s);
    payload_set_err(err, errlen, "NemoChonk CUDA forward, SSD row transfer or logits readback failed");
    return 1;
#endif
}

static int nemo_session_sync(ds4_session *s, const ds4_tokens *p, char *err, size_t errlen) {
    if (!p || p->len <= 0 || p->len > s->ctx_size) {
        payload_set_err(err, errlen, "NemoChonk requires a nonempty prompt within the context");
        return 1;
    }
    for (int i = 0; i < p->len; i++) {
        if ((unsigned)p->v[i] >= NEMO_VOCAB) {
            payload_set_err(err, errlen, "NemoChonk prompt contains an invalid token");
            return 1;
        }
    }
    if (ds4_session_ensure_graph(s, err, errlen)) { return 1; }
    nemo_gpu_graph *g = s->nemo;
    // A single-chunk prompt has no earlier checkpoint for an identical resend.
    const uint64_t row = NEMO_VOCAB * sizeof(float);
    const serial_part state[] = {
        {g->gdp, g->draft_kv ? nemo_draft_state() : nemo_gdp_bytes()},
        {g->logits, row},
    };
    const uint32_t parts = sizeof(state) / sizeof(*state);
    uint32_t start = nemo_sync_keep(s, p);
    const int slot = start && start < (uint32_t)s->checkpoint.len ? serial_ckpt_find(s, start) : -1;
    if (start && start >= (uint32_t)s->checkpoint.len) {
        if (start == (uint32_t)p->len) { return 0; }
    } else if (slot >= 0 && ds4_gpu_nemochonk_rewind(g, start) && serial_ckpt_restore(s, slot, state, parts) &&
               (start < (uint32_t)p->len || ds4_gpu_tensor_read(g->logits, 0, s->logits, row))) {
        session_rewound(s, start);
        if (start == (uint32_t)p->len) { return 0; }
    } else {
        start = 0;
        ds4_session_invalidate(s);
    }

    const uint32_t resume = start, end = (uint32_t)p->len;
    while (start < end) {
        const uint32_t rows = end - start < g->cap ? end - start : g->cap;
        const bool last = start + rows == end;
        // Keep the start of the final chunk for a diverging suffix.
        if (last && start > resume) { (void)serial_ckpt_capture(s, state, parts, start); }
        if (nemo_rows(s, p->v + start, rows, last, err, errlen)) { return 1; }
        start += rows;
        if (s->progress) { s->progress(s->progress_ud, "prefill_chunk", (int)start, p->len); }
    }
    // Intermediate captures leave the logits marker clear.
    const int saved = serial_ckpt_capture(s, state, parts, end);
    if (saved >= 0) { s->rewind.aux[saved][0] = 1; }
    ds4_tokens_copy(&s->checkpoint, p);
    s->checkpoint_valid = true;
    return 0;
}

static int nemo_session_eval(ds4_session *s, int token, char *err, size_t errlen) {
    if (!s->checkpoint_valid || !s->nemo || s->nemo->position != (unsigned)s->checkpoint.len ||
        (unsigned)token >= NEMO_VOCAB || s->checkpoint.len >= s->ctx_size) {
        payload_set_err(err, errlen, "NemoChonk decode requires a valid token and a live checkpoint");
        return 1;
    }
    if (nemo_rows(s, &token, 1, true, err, errlen)) { return 1; }
    token_vec_push(&s->checkpoint, token);
    return 0;
}

#if !defined(__APPLE__)
// The part hash pins the layouts. Check the byte extent again before staging.
static const uint16_t *nemo_vit_tensor(const ds4_model *m, const char *name, size_t size) {
    const ds4_tensor *t = model_find_tensor(m, name);
    if (!t || t->type != DS4_TENSOR_BF16 || t->bytes != size * sizeof(uint16_t) ||
        t->abs_offset > m->size || t->bytes > m->size - t->abs_offset) { return NULL; }
    return (const uint16_t *)(m->map + t->abs_offset);
}

static bool nemo_vit_bind(nemo_vision *w, const ds4_model *m) {
    enum { D = 2048, F = 6144 };
    w->patch = nemo_vit_tensor(m, "vision_encoder.patch_conv.weight", D * NEMO_PATCH);
    w->pre = nemo_vit_tensor(m, "vision_encoder.ln_pre.weight", D);
    w->post = nemo_vit_tensor(m, "pre_mm_projector_norm.weight", D);
    w->merge = nemo_vit_tensor(m, "patch_merger.merging_layer.weight", 4 * D * D);
    w->in = nemo_vit_tensor(m, "vision_language_adapter.w_in.weight", D * NEMO_H);
    w->out = nemo_vit_tensor(m, "vision_language_adapter.w_out.weight", NEMO_H * NEMO_H);
    for (unsigned i = 0; i < NEMO_VIT_LAYERS; i++) {
        char key[128];
#define VIT(field, suffix, size) do { \
    snprintf(key, sizeof(key), "vision_encoder.transformer.layers.%u." suffix ".weight", i); \
    if (!(w->layer[i].field = nemo_vit_tensor(m, key, size))) { return false; } \
} while (0)
        VIT(an, "attention_norm", D);
        VIT(q, "attention.wq", D * D);
        VIT(k, "attention.wk", D * D);
        VIT(v, "attention.wv", D * D);
        VIT(o, "attention.wo", D * D);
        VIT(fn, "ffn_norm", D);
        VIT(w1, "feed_forward.w1", D * F);
        VIT(w2, "feed_forward.w2", F * D);
        VIT(w3, "feed_forward.w3", D * F);
#undef VIT
    }
    return w->patch && w->pre && w->post && w->merge && w->in && w->out;
}

static int nemo_image_sync(ds4_session *s, const ds4_tokens *p, const ds4_ling3vl_image_input *images,
                           uint32_t count, char *err, size_t len) {
    nemo_vision w;
    if (!ds4_session_is_nemo(s) || !s->engine->vision_model.map || !p || !p->v || p->len <= 0 ||
        p->len > s->ctx_size || !images || !count || count > 4 || !nemo_vit_bind(&w, &s->engine->vision_model)) {
        payload_set_err(err, len, "invalid NemoChonk image input or encoder");
        return 1;
    }
    uint32_t total = 0, pos = 0;
    for (unsigned i = 0; i < count; i++) {
        const ds4_ling3vl_image_input *im = images + i;
        const uint32_t h = im->grid_h, b = im->grid_w;
        if (!im->patches || !h || !b || h > NEMO_GRID || b > NEMO_GRID || ((h | b) & 1)) { goto bad; }
        while (pos < (unsigned)p->len && p->v[pos] != NEMO_IMG) { pos++; }
        if (pos != im->token_offset || (h / 2) * (b / 2 + 1) > (unsigned)p->len - pos) { goto bad; }
        for (unsigned y = 0; y < h / 2; y++) {
            for (unsigned x = 0; x < b / 2; x++) { if (p->v[pos++] != NEMO_IMG) { goto bad; } }
            if (p->v[pos++] != (y + 1 == h / 2 ? NEMO_END : NEMO_BREAK)) { goto bad; }
        }
        for (unsigned j = 0; j < h * b * NEMO_PATCH; j++) { if (!isfinite(im->patches[j])) { goto bad; } }
        total += h * b / 4;
    }
    for (; pos < (unsigned)p->len; pos++) { if (p->v[pos] == NEMO_IMG) { goto bad; } }
    uint16_t *out = malloc((size_t)total * NEMO_H * sizeof(*out));
    if (!out) { goto bad; }
    uint32_t at = 0;
    for (unsigned i = 0; i < count; i++) {
        const ds4_ling3vl_image_input *im = images + i;
        if (!ds4_gpu_nemo_vision(&w, im->patches, im->grid_h, im->grid_w, out + (size_t)at * NEMO_H)) {
            free(out);
            payload_set_err(err, len, "NemoChonk Pixtral encode failed");
            return 1;
        }
        at += im->grid_h * im->grid_w / 4;
    }
    if (ds4_session_ensure_graph(s, err, len)) { free(out); return 1; }
    // Equal token grids can carry different pixels. Always start the image prompt cold.
    ds4_session_invalidate(s);
    s->nemo->pixels = out;
    s->nemo->remaining = total;
    const int rc = nemo_session_sync(s, p, err, len);
    s->nemo->pixels = NULL;
    free(out);
    if (rc) { return rc; }
    if (s->nemo->remaining) { ds4_session_invalidate(s); goto bad; }
    s->nemo->media = true;
    return 0;
bad:
    payload_set_err(err, len, "invalid NemoChonk patch grid or [IMG] span");
    return 1;
}
#endif

int ds4_session_nemo_trial(ds4_session *s, int first, int max_tokens, int *tokens, int *target, int cap,
                           char *err, size_t len) {
#ifdef __APPLE__
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap; (void)err; (void)len;
    return 0;
#else
    if (!ds4_session_is_nemo(s) || !tokens || !target || cap < 1) { return -1; }
    nemo_gpu_graph *g = s->nemo;
    if (!g || !g->draft_kv || max_tokens < 2 || !g->position) { return 0; }
    if (!s->checkpoint_valid || g->trial_n || g->position != (unsigned)s->checkpoint.len ||
        (unsigned)first >= NEMO_VOCAB) {
        payload_set_err(err, len, "NemoChonk MTP needs a committed prefix");
        return -1;
    }
    unsigned n = (unsigned)s->engine->mtp_draft_tokens + 1;
    if (n > (unsigned)max_tokens) { n = (unsigned)max_tokens; }
    if (n > (unsigned)cap) { n = (unsigned)cap; }
    if (n > g->cap) { n = g->cap; }
    if (n > g->ctx - g->position) { n = g->ctx - g->position; }
    if (n < 2) { return 0; }
    tokens[0] = first;
    const ds4_weights *w = &s->engine->weights;
    const uint16_t *embed = (const uint16_t *)(s->engine->model.map + w->token_embd->abs_offset);
    bool ok = ds4_gpu_nemo_draft(g, w->nemo->device, embed, tokens, n) &&
              ds4_gpu_nemochonk_rows(g, w->nemo->device, tokens, n, embed, NULL);
    if (ok && spec_sampling(&s->spec)) {
        const float *rows = spec_host_rows(g->logits, NEMO_VOCAB, n);
        ok = rows != NULL;
        if (ok) { spec_sample_rows(&s->spec, rows, NEMO_VOCAB, NEMO_VOCAB, tokens, n, target); }
    } else if (ok) {
        ok = ds4_gpu_argmax_rows_tensor(g->items, g->logits, NEMO_VOCAB, n) &&
             ds4_gpu_tensor_read(g->items, 0, target, n * sizeof(int));
    }
    if (!ok) {
        ds4_session_invalidate(s);
        payload_set_err(err, len, "NemoChonk MTP proposal or verification failed");
        return -1;
    }
    ds4_metric_add(&ds4_metrics_get()->spec_drafts, n - 1);
    return (int)n;
#endif
}

int ds4_session_nemo_commit(ds4_session *s, int keep, char *err, size_t len) {
    nemo_gpu_graph *g = ds4_session_is_nemo(s) ? s->nemo : NULL;
    if (!g || keep < 1 || (unsigned)keep > g->trial_n || !s->checkpoint_valid ||
        g->position != (unsigned)s->checkpoint.len + g->trial_n) {
        payload_set_err(err, len, "NemoChonk MTP prefix has no matching trial");
        return 1;
    }
    const uint64_t row = NEMO_VOCAB * sizeof(float);
    const uint32_t pos = (uint32_t)s->checkpoint.len + (unsigned)keep;
    const uint64_t bytes = nemo_draft_state();
    if ((pos < g->position && (!ds4_gpu_nemochonk_rewind(g, pos) ||
         !ds4_gpu_tensor_copy(g->gdp, 0, g->cuts, (keep - 1) * bytes, bytes))) ||
        !ds4_gpu_tensor_read(g->logits, (keep - 1) * row, s->logits, row) || !nemo_finite_row(s->logits)) {
        ds4_session_invalidate(s);
        payload_set_err(err, len, "NemoChonk MTP committed frontier restore failed");
        return 1;
    }
    for (int i = 0; i < keep; i++) { token_vec_push(&s->checkpoint, g->trial[i]); }
    g->trial_n = 0;
    s->mtp_draft_valid = false;
    ds4_metric_add(&ds4_metrics_get()->spec_hits, keep - 1);
    return 0;
}
