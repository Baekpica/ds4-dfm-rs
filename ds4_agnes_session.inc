/* DFlash 2 drafting in a session of Agnes-3.1-Pro.
 *
 *   trial   [anchor, mask x 7] -> drafter -> target's head, selector -> as many
 *           proposals as the target will likely keep -> one pass over them that
 *           leaves the recurrent state alone
 *   commit  the kept rows advance the state; rows by position just end earlier
 *
 * The drafter's own past is a ring that every pass of the target feeds. */

enum { AGNES_DRAFT_MASK = 248077 };

/* A proposal is worth its row of the target's pass while this much of the
 * chance is left that it and all before it are kept. */
static const float AGNES_DRAFT_LEAST = 0.25f;

/* The chance that the target keeps proposal i after those before it, by how
 * far the selector's choice was ahead: a logistic fit to 5,926 trials, half
 * greedy and half sampled at the model's own temperature. */
static float agnes_draft_chance(float ahead, uint32_t i) {
    const float most = 12.0f;
    return 1.0f / (1.0f + expf(1.19f - 0.41f * log1pf(ahead) -
                               0.45f * fminf(ahead, most) + 0.07f * (float)i));
}

static float agnes_bf16(uint16_t v) {
    const uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* The selector's choice behind token `before`: of a row's sixteen best, the
 * one whose logit plus (before * row) . after is largest. */
static int agnes_draft_pick(const struct ds4_agnes_draft_model *m, const int32_t *ids,
                            const float *logits, const float *row, int before,
                            float *ahead) {
    enum { RANK = DS4_AGNES_DRAFT_RANK };
    const uint16_t *pair = m->before + (size_t)before * RANK;
    float left[RANK], best = -INFINITY, second = -INFINITY;
    int choice = ids[0];
    for (uint32_t r = 0; r < RANK; r++) { left[r] = agnes_bf16(pair[r]) * row[r]; }
    for (uint32_t k = 0; k < DS4_AGNES_DRAFT_TOP; k++) {
        const uint16_t *right = m->after + (size_t)ids[k] * RANK;
        float score = logits[k];
        for (uint32_t r = 0; r < RANK; r++) { score += left[r] * agnes_bf16(right[r]); }
        if (score > best) {
            second = best;
            best = score;
            choice = ids[k];
        } else if (score > second) {
            second = score;
        }
    }
    *ahead = best - second;
    return choice;
}

/* Proposals for the places behind tokens[0], the session's pending token: *n,
 * the rows that fit, becomes those worth a pass. */
static bool agnes_propose(ds4_qwen_gpu_graph *g, const ds4_model *model,
                          const ds4_weights *weights, int *tokens, uint32_t *n) {
    enum { ROWS = DS4_AGNES_DRAFT_ROWS, PLACES = ROWS - 1, TOP = DS4_AGNES_DRAFT_TOP };
    ds4_agnes_drafts *d = &g->drafts;
    const ds4_agnes_product head = agnes_product(d->logits, weights->output);
    const int pair[2] = {tokens[0], AGNES_DRAFT_MASK};
    int32_t ids[PLACES][TOP];
    float logits[PLACES][TOP], rows[ROWS][DS4_AGNES_DRAFT_RANK], left = 1.0f;

    if (!agnes_gather(&g->agnes, d->embedding, model, weights, pair, 2u) ||
        !ds4_gpu_agnes_draft(g->agnes.codes, d->selector, d->room, d->ring, d->embedding,
                             agnes_drafter(d), d->from, g->length) ||
        !ds4_gpu_agnes_project(&head, 1u, DS4_AGNES_F32, model->map, g->agnes.codes, ROWS) ||
        !ds4_gpu_agnes_candidates(d->ids, d->values, d->logits, DS4_N_VOCAB, 1u, PLACES) ||
        !ds4_gpu_tensor_read(d->ids, 0, ids, sizeof(ids)) ||
        !ds4_gpu_tensor_read(d->values, 0, logits, sizeof(logits)) ||
        !ds4_gpu_tensor_read(d->selector, 0, rows, sizeof(rows))) {
        return false;
    }
    agnes_drafts_wrote(d, g->length + ROWS);
    for (uint32_t i = 0; i + 1u < *n; i++) {
        float ahead;
        tokens[i + 1u] = agnes_draft_pick(d->model, ids[i], logits[i], rows[i + 1u],
                                          tokens[i], &ahead);
        left *= agnes_draft_chance(ahead, i);
        if (!(left >= AGNES_DRAFT_LEAST)) { *n = i + 1u; }
    }
    return true;
}

static int agnes_trial_failed(ds4_session *s, char *err, size_t errlen) {
    ds4_session_invalidate(s);
    payload_set_err(err, errlen, "Agnes draft or verification failed");
    return -1;
}

int ds4_session_agnes_trial(ds4_session *s, int first, int max_tokens, int *tokens,
                            int *target, int cap, char *err, size_t errlen) {
    if (!s || !ds4_session_is_qwen4exp(s) || !qwen4exp_agnes() || !tokens || !target ||
        cap < 1) {
        payload_set_err(err, errlen, "invalid Agnes trial output");
        return -1;
    }
    ds4_qwen_gpu_graph *g = &s->qwen_graph;
    ds4_agnes_drafts *d = &g->drafts;
    const ds4_engine *e = s->engine;
    if (max_tokens < 2 || !d->model || getenv("DS4_MTP_SPEC_DISABLE")) { return 0; }
    if (!s->qwen_graph_ready || !s->checkpoint_valid || d->trial_rows ||
        g->length != (uint32_t)s->checkpoint.len || first < 0 || (uint32_t)first >= DS4_N_VOCAB) {
        payload_set_err(err, errlen, "Agnes trial needs a committed checkpoint");
        return -1;
    }
    uint32_t n = (uint32_t)e->mtp_draft_tokens + 1u;
    if (n > (uint32_t)max_tokens) { n = (uint32_t)max_tokens; }
    if (n > (uint32_t)cap) { n = (uint32_t)cap; }
    if (n > g->context_cap - g->length) { n = g->context_cap - g->length; }
    if (n > g->capacity) { n = g->capacity; }
    // A restored session has no ring yet: ordinary steps start one.
    if (n < 2u || d->from >= g->length || d->end < g->length) { return 0; }

    tokens[0] = first;
    if (!agnes_propose(g, &e->model, &e->weights, tokens, &n) ||
        !agnes_try(g, &e->model, &e->weights, e->qwen_ple_store, e->qwen_ple_cuda, tokens, n)) {
        return agnes_trial_failed(s, err, errlen);
    }
    if (spec_sampling(&s->spec)) {
        const float *rows = spec_host_rows(d->logits, DS4_N_VOCAB, n);
        if (!rows) { return agnes_trial_failed(s, err, errlen); }
        spec_sample_rows(&s->spec, rows, DS4_N_VOCAB, DS4_N_VOCAB, tokens, n, target);
    } else if (!ds4_gpu_argmax_rows_tensor(d->ids, d->logits, DS4_N_VOCAB, n) ||
               !ds4_gpu_tensor_read(d->ids, 0, target, n * sizeof(int32_t))) {
        return agnes_trial_failed(s, err, errlen);
    }
    memcpy(d->trial, tokens, n * sizeof(*tokens));
    d->trial_rows = n;
    ds4_metric_add(&ds4_metrics_get()->spec_drafts, n - 1u);
    return (int)n;
}

int ds4_session_agnes_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    ds4_qwen_gpu_graph *g = s && ds4_session_is_qwen4exp(s) ? &s->qwen_graph : NULL;
    if (!g || keep < 1 || (uint32_t)keep > g->drafts.trial_rows) {
        payload_set_err(err, errlen, "invalid Agnes trial commit");
        return 1;
    }
    const ds4_engine *e = s->engine;
    ds4_agnes_drafts *d = &g->drafts;
    const uint64_t row = (uint64_t)DS4_N_VOCAB * sizeof(float);
    const uint32_t n = d->trial_rows;
    d->trial_rows = 0u;
    if (!agnes_settle(g, &e->model, &e->weights, e->qwen_ple_store, n, (uint32_t)keep) ||
        !ds4_gpu_tensor_read(d->logits, (uint64_t)(keep - 1) * row, s->logits, row)) {
        (void)agnes_trial_failed(s, err, errlen);
        return 1;
    }
    for (int i = 0; i < keep; i++) { token_vec_push(&s->checkpoint, d->trial[i]); }
    ds4_metric_add(&ds4_metrics_get()->spec_hits, (uint64_t)keep - 1u);
    return 0;
}
