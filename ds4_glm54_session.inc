/* Rows are positional: a prompt that leaves the live history resumes at the
 * common prefix, or at the last window mark below it (ds4_glm54.h). */
static uint32_t glm54_sync_keep(ds4_session *s, const ds4_tokens *p) {
    const glm54_gpu_graph *g = s->glm54;
    if (!p || p->len <= 0 || !g || g->media || !s->checkpoint_valid || g->position != (uint32_t)s->checkpoint.len) { return 0; }
    return ds4_gpu_glm54_keep(g, session_keep_prefix(s, p));
}

static int glm54_rows(ds4_session *s, const int *tokens, uint32_t rows, bool read_logits, char *err, size_t errlen) {
    if (ds4_gpu_glm54_rows(s->glm54, tokens, rows, read_logits ? s->logits : NULL, read_logits) &&
        (!read_logits || glm54_finite_row(s->logits))) {
        return 0;
    }
    ds4_session_invalidate(s);
    payload_set_err(err, errlen, "GLM-5.4 CUDA forward, expert read or context mapping failed");
    return 1;
}

static int glm54_prefill(ds4_session *s, const ds4_tokens *p, uint32_t start, char *err, size_t errlen) {
    const uint32_t end = (uint32_t)p->len;
    while (start < end) {
        const uint32_t rows = end - start < s->prefill_cap ? end - start : s->prefill_cap;
        if (glm54_rows(s, p->v + start, rows, start + rows == end, err, errlen)) { return 1; }
        start += rows;
        if (s->progress) { s->progress(s->progress_ud, "prefill_chunk", (int)start, p->len); }
    }
    ds4_tokens_copy(&s->checkpoint, p);
    s->checkpoint_valid = true;
    return 0;
}

static int glm54_session_sync(ds4_session *s, const ds4_tokens *p, char *err, size_t errlen) {
    if (!p || p->len <= 0 || p->len > s->ctx_size) {
        payload_set_err(err, errlen, "GLM-5.4 requires a nonempty prompt within the context");
        return 1;
    }
    for (int i = 0; i < p->len; i++) {
        if ((unsigned)p->v[i] >= GLM54_VOCAB || p->v[i] == GLM54_IMAGE) {
            payload_set_err(err, errlen, "GLM-5.4 prompt contains an invalid token or an image without pixels");
            return 1;
        }
    }
    if (ds4_session_ensure_graph(s, err, errlen)) { return 1; }
    glm54_gpu_graph *g = s->glm54;
    uint32_t start = glm54_sync_keep(s, p);
    const uint32_t end = (uint32_t)p->len;
    if (start == end && start == g->position) { return 0; }
    if (start && start < g->position) {
        if (ds4_gpu_glm54_rewind(g, start)) { session_rewound(s, start); } else { start = 0; }
    }
    if (!start) { ds4_session_invalidate(s); }
    return glm54_prefill(s, p, start, err, errlen);
}

static int glm54_session_eval(ds4_session *s, int token, char *err, size_t errlen) {
    if (!s->checkpoint_valid || !s->glm54 || s->glm54->position != (unsigned)s->checkpoint.len ||
        (unsigned)token >= GLM54_VOCAB || s->checkpoint.len >= s->ctx_size) {
        payload_set_err(err, errlen, "GLM-5.4 decode requires a valid token and a live checkpoint");
        return 1;
    }
    if (glm54_rows(s, &token, 1, true, err, errlen)) { return 1; }
    token_vec_push(&s->checkpoint, token);
    return 0;
}

int ds4_session_glm54_trial(ds4_session *s, int first, int max_tokens, int *tokens, int *target, int cap,
                            char *err, size_t len) {
    if (!ds4_session_is_glm54(s) || !tokens || !target || cap < 1) { return -1; }
    glm54_gpu_graph *g = s->glm54;
    if (!g || !g->mtp || !g->held || max_tokens < 2) { return 0; }
    if (!s->checkpoint_valid || g->trial_n || g->position != (unsigned)s->checkpoint.len || (unsigned)first >= GLM54_VOCAB) {
        payload_set_err(err, len, "GLM-5.4 MTP needs a committed prefix");
        return -1;
    }
    int n = s->engine->mtp_draft_tokens + 1;
    const int limits[] = {GLM54_VERIFY, max_tokens, cap, (int)(g->ctx - g->position)};
    for (unsigned i = 0; i < sizeof(limits) / sizeof(*limits); i++) { n = n < limits[i] ? n : limits[i]; }
    if (n < 2) { return 0; }
    if (!s->glm54_trial) { s->glm54_trial = xmalloc((size_t)GLM54_VERIFY * GLM54_VOCAB * sizeof(float)); }
    tokens[0] = first;
    n = ds4_gpu_glm54_draft(g, first, tokens + 1, n - 1) + 1;
    // Without a draft worth a row the caller takes an ordinary step.
    if (n == 1) { return 0; }
    bool ok = n > 1 && ds4_gpu_glm54_rows(g, tokens, (uint32_t)n, s->glm54_trial, (uint32_t)n);
    for (int i = 0; ok && i < n; i++) { ok = glm54_finite_row(s->glm54_trial + (size_t)i * GLM54_VOCAB); }
    if (!ok) {
        ds4_session_invalidate(s);
        payload_set_err(err, len, "GLM-5.4 MTP proposal or verification failed");
        return -1;
    }
    if (spec_sampling(&s->spec)) {
        spec_sample_rows(&s->spec, s->glm54_trial, GLM54_VOCAB, GLM54_VOCAB, tokens, n, target);
    } else {
        for (int i = 0; i < n; i++) { target[i] = sample_argmax(s->glm54_trial + (size_t)i * GLM54_VOCAB, GLM54_VOCAB); }
    }
    g->trial_n = (uint32_t)n;
    for (int i = 0; i < n; i++) { g->trial[i] = tokens[i]; }
    ds4_metric_add(&ds4_metrics_get()->spec_drafts, (uint64_t)n - 1);
    return n;
}

int ds4_session_glm54_commit(ds4_session *s, int keep, char *err, size_t len) {
    glm54_gpu_graph *g = ds4_session_is_glm54(s) ? s->glm54 : NULL;
    if (!g || keep < 1 || (unsigned)keep > g->trial_n || !s->checkpoint_valid ||
        g->position != (unsigned)s->checkpoint.len + g->trial_n) {
        payload_set_err(err, len, "GLM-5.4 MTP prefix has no matching trial");
        return 1;
    }
    if (!ds4_gpu_glm54_rewind(g, (uint32_t)(s->checkpoint.len + keep))) {
        ds4_session_invalidate(s);
        payload_set_err(err, len, "GLM-5.4 MTP rollback failed");
        return 1;
    }
    memcpy(s->logits, s->glm54_trial + (size_t)(keep - 1) * GLM54_VOCAB, GLM54_VOCAB * sizeof(float));
    for (int i = 0; i < keep; i++) { token_vec_push(&s->checkpoint, g->trial[i]); }
    g->trial_n = 0;
    s->mtp_draft_valid = false;
    ds4_metric_add(&ds4_metrics_get()->spec_hits, (uint64_t)keep - 1);
    return 0;
}

/* Image prompts. Text rows sit at their count on all three rope axes; an
 * image of h x w tokens spans h and w positions from its first and the text
 * after it goes on past the larger. */
static int glm54_image_sync(ds4_session *s, const ds4_tokens *p, const ds4_ling3vl_image_input *images, uint32_t count,
                            char *err, size_t len) {
    enum { MAX_IMAGES = 4, MAX_TOKENS = 8000, PATCH = 1176 };
    ds4_engine *e = s ? s->engine : NULL;
    if (!ds4_session_is_glm54(s) || !e->vision_model.map || !e->vision_weights.out_width || !p || p->len <= 0 ||
        p->len > s->ctx_size || !images || !count || count > MAX_IMAGES) {
        payload_set_err(err, len, "invalid GLM-5.4 image input or encoder");
        return 1;
    }
    int *feature = xmalloc((size_t)p->len * sizeof(int)), *axes = xmalloc((size_t)p->len * 3 * sizeof(int));
    uint16_t *rows = NULL;
    glm54_picture pictures[MAX_IMAGES];
    uint32_t total = 0;
    int at = 0, pos = 0, rc = 1;
    const char *why = "invalid GLM-5.4 patch grid or image span";
    for (uint32_t i = 0; i <= count; i++) {
        const int first = i < count ? (int)images[i].token_offset : p->len;
        if (first < at || first > p->len) { goto done; }
        for (; at < first; at++, pos++) {
            if (p->v[at] == GLM54_IMAGE) { goto done; }
            feature[at] = -1;
            axes[at * 3] = axes[at * 3 + 1] = axes[at * 3 + 2] = pos;
        }
        if (i == count) { break; }

        const uint32_t h = images[i].grid_h / 2, w = images[i].grid_w / 2;
        if (!images[i].patches || !h || !w || ((images[i].grid_h | images[i].grid_w) & 1) || (uint64_t)h * w > MAX_TOKENS ||
            h * w >= (uint32_t)(p->len - at) || at < 1 || p->v[at - 1] != GLM54_IMAGE_START || p->v[at + h * w] != GLM54_IMAGE_END) {
            goto done;
        }
        for (size_t k = 0; k < (size_t)h * w * 4 * PATCH; k++) {
            if (!isfinite(images[i].patches[k])) { goto done; }
        }
        for (uint32_t k = 0; k < h * w; k++, at++) {
            if (p->v[at] != GLM54_IMAGE) { goto done; }
            feature[at] = (int)total++;
            axes[at * 3] = pos;
            axes[at * 3 + 1] = pos + (int)(k / w);
            axes[at * 3 + 2] = pos + (int)(k % w);
        }
        pos += (int)(h > w ? h : w);
        pictures[i] = (glm54_picture){images[i].patches, images[i].grid_h, images[i].grid_w};
    }
    if (ds4_session_ensure_graph(s, err, len)) { why = NULL; goto done; }
    rows = malloc((size_t)total * GLM54_H * sizeof(*rows));
    if (!rows || !ds4_gpu_glm54_vision(e->weights.glm54->device, &e->vision_weights, e->vision_model.map, e->vision_model.fd,
                                       e->vision_model.size, pictures, count, rows)) {
        why = "GLM-5.4 image encoding failed";
        goto done;
    }
    // Equal token grids can carry other pixels: an image prompt starts cold.
    ds4_session_invalidate(s);
    s->glm54->image = (glm54_media){rows, feature, axes, (uint32_t)p->len};
    s->glm54->delta = pos - p->len;
    s->glm54->media = true;
    rc = glm54_prefill(s, p, 0, err, len);
    s->glm54->image = (glm54_media){0};
    why = NULL;
done:
    if (why) { payload_set_err(err, len, why); }
    free(rows);
    free(feature);
    free(axes);
    return rc;
}
