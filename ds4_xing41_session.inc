/* A complete-prefix extension can keep its hot ring. Divergent or truncated
 * prefixes replay from token zero. Every visible cache row then belongs to
 * the new history, including rows previously written to the SSD. */
static int xing_sync_keep(ds4_session *s, const ds4_tokens *p) {
    return s->xing && s->checkpoint_valid && s->checkpoint.len <= p->len &&
                   session_keep_prefix(s, p) == (uint32_t)s->checkpoint.len
               ? s->checkpoint.len
               : 0;
}
static int xing_run(ds4_session *s, int token, int pos, bool read_logits, char *err, size_t errlen) {
#if defined(__APPLE__)
    payload_set_err(err, errlen, "Xing requires CUDA");
    return 1;
#else
    const ds4_weights *w = &s->engine->weights;
    const uint8_t *emb = s->engine->model.map + w->token_embd->abs_offset + (size_t)token * 8192;
    bool ok = ds4_gpu_xing41_token(s->xing, w->xing->device, (uint32_t)pos, emb, read_logits ? s->logits : NULL);
    for (unsigned j = 0; ok && read_logits && j < XING_VOCAB; ++j)
        ok = isfinite(s->logits[j]);
    if (ok)
        return 0;
    ds4_session_invalidate(s);
    payload_set_err(err, errlen, "Xing CUDA forward, SSD row transfer or logits readback failed");
    return 1;
#endif
}
static int xing_session_sync(ds4_session *s, const ds4_tokens *p, char *err, size_t errlen) {
    if (!p || p->len <= 0 || p->len > s->ctx_size) {
        payload_set_err(err, errlen, "Xing requires a nonempty prompt within the context");
        return 1;
    }
    for (int i = 0; i < p->len; ++i) {
        if ((unsigned)p->v[i] >= XING_VOCAB) {
            payload_set_err(err, errlen, "Xing prompt contains an invalid token");
            return 1;
        }
    }
    if (ds4_session_ensure_graph(s, err, errlen))
        return 1;
    int keep = xing_sync_keep(s, p);
    if (keep == p->len)
        return 0;
    if (!keep)
        ds4_session_invalidate(s);
    for (int i = keep; i < p->len; ++i) {
        if (xing_run(s, p->v[i], i, i + 1 == p->len, err, errlen))
            return 1;
        if (s->progress)
            s->progress(s->progress_ud, "prefill_chunk", i + 1, p->len);
    }
    ds4_tokens_copy(&s->checkpoint, p);
    s->checkpoint_valid = true;
    return 0;
}
static int xing_session_eval(ds4_session *s, int token, char *err, size_t errlen) {
    if (!s->checkpoint_valid || !s->xing || (unsigned)token >= XING_VOCAB || s->checkpoint.len >= s->ctx_size) {
        payload_set_err(err, errlen, "Xing decode requires a valid token and a live checkpoint");
        return 1;
    }
    if (xing_run(s, token, s->checkpoint.len, true, err, errlen))
        return 1;
    token_vec_push(&s->checkpoint, token);
    return 0;
}
