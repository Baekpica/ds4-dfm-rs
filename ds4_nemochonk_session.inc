/* GDP layers carry a recurrent state that cannot step back: a prompt that
 * diverges from the live history resumes at a serial checkpoint inside the
 * common prefix. DSA rows are positional and rewind to any row. */
static serial_part nemo_state(const nemo_gpu_graph *g) {
    return (serial_part){g->gdp, (uint64_t)NEMO_GDP * NEMO_GDP_FLOATS * sizeof(float)};
}

static uint32_t nemo_sync_keep(ds4_session *s, const ds4_tokens *p) {
    const nemo_gpu_graph *g = s->nemo;
    if (!g || !s->checkpoint_valid || g->position != (uint32_t)s->checkpoint.len) { return 0; }
    const uint32_t keep = session_keep_prefix(s, p);
    if (keep == g->position) { return keep; }
    const int slot = serial_ckpt_find(s, keep);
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
    const serial_part state = nemo_state(g);
    uint32_t start = nemo_sync_keep(s, p);
    const int slot = start && start < (uint32_t)s->checkpoint.len ? serial_ckpt_find(s, start) : -1;
    if (start && start >= (uint32_t)s->checkpoint.len) {
        if (start == (uint32_t)p->len) { return 0; }
    } else if (slot >= 0 && ds4_gpu_nemochonk_rewind(g, start) && serial_ckpt_restore(s, slot, &state, 1)) {
        session_rewound(s, start);
    } else {
        start = 0;
        ds4_session_invalidate(s);
    }

    const uint32_t resume = start, end = (uint32_t)p->len;
    while (start < end) {
        const uint32_t rows = end - start < g->cap ? end - start : g->cap;
        const bool last = start + rows == end;
        // Where the final chunk starts: a resent turn resumes here.
        if (last && start > resume) { (void)serial_ckpt_capture(s, &state, 1, start); }
        if (nemo_rows(s, p->v + start, rows, last, err, errlen)) { return 1; }
        start += rows;
        if (s->progress) { s->progress(s->progress_ud, "prefill_chunk", (int)start, p->len); }
    }
    // The prompt's end: a re-rendered continuation resumes here.
    (void)serial_ckpt_capture(s, &state, 1, end);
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
