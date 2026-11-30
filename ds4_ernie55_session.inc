static uint32_t ernie_sync_keep(ds4_session *s, const ds4_tokens *prompt) {
    const ds4_ernie55_graph *g = &s->ernie;
    if (!g->ready || g->failed || !s->checkpoint_valid || g->position != (uint32_t)s->checkpoint.len) {
        return 0;
    }
    const uint32_t keep = session_keep_prefix(s, prompt);
    return ring_holds(ernie_ring(g->ctx_cap, g->row_cap), 127, g->high, g->restored, keep) ? keep : 0;
}

static int ernie_failed(ds4_session *s, char *err, size_t errlen) {
    s->checkpoint_valid = s->mtp_draft_valid = false;
    s->ernie.failed = true;
    s->checkpoint.len = 0;
    s->generation++;
    payload_set_err(err, errlen, "ERNIE forward or logits readback failed");
    return 1;
}

static bool ernie_logits(ds4_session *s) {
    if (!ds4_gpu_tensor_read(s->ernie.logits, 0, s->logits, DS4_N_VOCAB * sizeof(float))) {
        return false;
    }
    for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
        if (!isfinite(s->logits[i])) {
            return false;
        }
    }
    return true;
}

static int ernie_session_sync(ds4_session *s, const ds4_tokens *p, char *err, size_t errlen) {
    if (p->len <= 0 || p->len > s->ctx_size) {
        payload_set_err(err, errlen, "ERNIE prompt exceeds the context or is empty");
        return 1;
    }
    for (int i = 0; i < p->len; i++) {
        if ((uint32_t)p->v[i] >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "ERNIE prompt has an invalid token");
            return 1;
        }
    }
    if (ds4_session_ensure_graph(s, err, errlen)) {
        return 1;
    }
    ds4_ernie55_graph *g = &s->ernie;
    const uint32_t end = (uint32_t)p->len, keep = ernie_sync_keep(s, p);
    if (keep == end) {
        return 0;
    }
    if (!keep) {
        ds4_session_invalidate(s);
    } else if (keep < g->position) {
        g->position = keep;
        session_rewound(s, keep);
    }
    while (g->position < end) {
        const uint32_t left = end - g->position;
        const uint32_t n = left < g->row_cap ? left : g->row_cap;
        // The next chunk's embedding rows load while this one computes.
        if (n < left) {
            const uint32_t next = left - n < g->row_cap ? left - n : g->row_cap;
            ernie_embed_prefetch(&s->engine->model, &s->engine->weights, p->v + g->position + n, next);
        }
        if (!ernie_forward(g, &s->engine->model, &s->engine->weights, p->v + g->position, n, n == left)) {
            return ernie_failed(s, err, errlen);
        }
        if (s->progress) {
            s->progress(s->progress_ud, "prefill_chunk", (int)g->position, p->len);
        }
    }
    if (!ernie_logits(s)) {
        return ernie_failed(s, err, errlen);
    }
    ds4_tokens_copy(&s->checkpoint, p);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = false;
    return 0;
}

static int ernie_session_eval(ds4_session *s, int tok, char *err, size_t errlen) {
    if ((uint32_t)tok >= DS4_N_VOCAB || !s->checkpoint_valid ||
        s->ernie.position != (uint32_t)s->checkpoint.len || s->ernie.position >= s->ernie.ctx_cap) {
        payload_set_err(err, errlen, "ERNIE decode requires a valid token and checkpoint");
        return 1;
    }
    if (!ernie_forward(&s->ernie, &s->engine->model, &s->engine->weights, &tok, 1, 1) || !ernie_logits(s)) {
        return ernie_failed(s, err, errlen);
    }
    token_vec_push(&s->checkpoint, tok);
    s->mtp_draft_valid = false;
    return 0;
}

int ds4_session_ernie_trial(ds4_session *s, int first, int max_tokens, int *tokens, int *target, int cap,
                            char *err, size_t errlen) {
#ifdef __APPLE__
    (void)s;
    (void)first;
    (void)max_tokens;
    (void)tokens;
    (void)target;
    (void)cap;
    (void)err;
    (void)errlen;
    return 0;
#else
    if (!ds4_session_is_ernie(s) || !tokens || !target || cap < 1) {
        return -1;
    }
    ds4_ernie55_graph *g = &s->ernie;
    if (!g->draft || max_tokens < 2 || !g->position || g->position >= g->ctx_cap) {
        return 0;
    }
    if (g->failed || !g->ready || g->trial_n || !s->checkpoint_valid ||
        g->position != (uint32_t)s->checkpoint.len || (uint32_t)first >= DS4_N_VOCAB) {
        payload_set_err(err, errlen, "ERNIE DSpark requires a committed checkpoint");
        return -1;
    }
    int n = s->engine->mtp_draft_tokens + 1;
    if (n > 8) {
        n = 8;
    }
    if (n > cap) {
        n = cap;
    }
    if (n > max_tokens) {
        n = max_tokens;
    }
    if ((uint32_t)n > g->ctx_cap - g->position) {
        n = (int)(g->ctx_cap - g->position);
    }
    if ((uint32_t)n > g->row_cap) {
        n = (int)g->row_cap;
    }
    if (n < 2) {
        return 0;
    }
    const int block[7] = {first, 1024, 1024, 1024, 1024, 1024, 1024};
    ds4_weights *w = &s->engine->weights;
    bool ok = ernie_embed(g, &s->engine->model, w, block, (uint32_t)n - 1) &&
              ds4_gpu_ernie55_propose(g, w->ernie->device, g->position, first, tokens, (uint32_t)n) &&
              ernie_forward(g, &s->engine->model, w, tokens, (uint32_t)n, (uint32_t)n);
    if (ok && spec_sampling(&s->spec)) {
        const float *rows = spec_host_rows(g->logits, DS4_N_VOCAB, (uint32_t)n);
        ok = rows != NULL;
        if (ok) {
            spec_sample_rows(&s->spec, rows, DS4_N_VOCAB, DS4_N_VOCAB, tokens, n, target);
        }
    } else if (ok) {
        ok = ds4_gpu_ernie55_targets(g, target, n);
    }
    if (!ok) {
        ernie_failed(s, err, errlen);
        return -1;
    }
    memcpy(g->trial, tokens, n * sizeof(*tokens));
    g->trial_n = n;
    ds4_metric_add(&ds4_metrics_get()->spec_drafts, n - 1);
    return n;
#endif
}
int ds4_session_ernie_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    if (!ds4_session_is_ernie(s) || keep < 1 || keep > s->ernie.trial_n || !s->checkpoint_valid ||
        s->ernie.position != (uint32_t)(s->checkpoint.len + s->ernie.trial_n)) {
        payload_set_err(err, errlen, "ERNIE DSpark prefix has no matching trial");
        return 1;
    }
    ds4_ernie55_graph *g = &s->ernie;
    uint64_t row = (uint64_t)DS4_N_VOCAB * sizeof(float);
    if (!ds4_gpu_tensor_read(g->logits, (uint64_t)(keep - 1) * row, s->logits, row)) {
        return ernie_failed(s, err, errlen);
    }
    for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
        if (!isfinite(s->logits[i])) {
            return ernie_failed(s, err, errlen);
        }
    }
    for (int i = 0; i < keep; i++) {
        token_vec_push(&s->checkpoint, g->trial[i]);
    }
    g->position = (uint32_t)s->checkpoint.len;
    if (getenv("DS4_MTP_SPEC_LOG")) {
        fprintf(stderr, "ds4: ERNIE DSpark trial=%d keep=%d pos=%u\n", g->trial_n, keep, g->position);
    }
    g->trial_n = 0;
    s->mtp_draft_valid = false;
    ds4_metric_add(&ds4_metrics_get()->spec_hits, keep - 1);
    return 0;
}
