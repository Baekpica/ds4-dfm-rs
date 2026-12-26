/* Serial session: one graph owns every KDA tile, MLA latent row and the
 * carried hidden row. A prompt resumes at its common prefix from a copy of
 * the KDA tiles and hidden row taken at or below it (a KDA tile cannot
 * rewind); latent rows keep every position. */
static int ling31_session_fail(ds4_session *s, char *err, size_t errlen) {
    s->ling31_graph.failed = true;
    s->checkpoint_valid = false;
    s->checkpoint.len = 0;
    s->mtp_draft_valid = false;
    s->generation++;
    payload_set_err(err, errlen, "Ling-3.1 forward or logits readback failed");
    return 1;
}

static bool ling31_read_logits(ds4_session *s) {
    if (!l31_step_read(s->ling31_graph.logits, 0, s->logits, (uint64_t)DS4_N_VOCAB * sizeof(float))) {
        return false;
    }
    for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
        if (!isfinite(s->logits[i])) { return false; }
    }
    return true;
}

/* Rows of a common token prefix that show the same pixels: placeholder
 * tokens alone do not identify media. */
static uint32_t ling32_media_keep(const ds4_l32_media *live, const ds4_l32_media *next, uint32_t keep) {
    const uint32_t count = next ? next->count : 0u;
    for (uint32_t i = 0; i < live->count || i < count; i++) {
        const ds4_ling3vl_image_span *a = i < live->count ? &live->spans[i] : NULL, *b = i < count ? &next->spans[i] : NULL;
        const uint32_t first = !a ? b->position : !b || a->position < b->position ? a->position : b->position;
        if (first >= keep) { return keep; }
        if (!a || !b || a->position != b->position || a->grid_h != b->grid_h || a->grid_w != b->grid_w ||
            live->ids[i] != next->ids[i]) { return first; }
    }
    return keep;
}

/* Rows the live state keeps for `prompt` (and its `media`, NULL for text); 0
 * rebuilds. The MTP layer's rows restart one behind the resume row, as a
 * bank restore's. */
static uint32_t ling31_sync_keep(ds4_session *s, const ds4_tokens *prompt, const ds4_l32_media *media) {
    const ds4_ling31_graph *g = &s->ling31_graph;
    if (!s->checkpoint_valid || g->failed || g->mtp_n || g->position != (uint32_t)s->checkpoint.len) { return 0; }
    const uint32_t keep = ling32_media_keep(&g->media, media, session_keep_prefix(s, prompt));
    if (keep == g->position) { return keep; }
    const int slot = serial_ckpt_find(s, keep);
    return slot < 0 ? 0u : s->rewind.pos[slot];
}

/* The spans that reach past row `start` through the tower, into one feature
 * plane. The tower works in the graph's row buffers, idle until the prefill. */
static bool ling32_media_encode(ds4_session *s, const ds4_ling32_span *spans, uint32_t start) {
    ds4_engine *e = s->engine;
    ds4_ling31_graph *g = &s->ling31_graph;
    ds4_l32_media *media = &g->media;
    uint32_t most = 0u, rows = 0u;
    for (uint32_t i = 0; i < media->count; i++) {
        ds4_ling3vl_image_span *span = &media->spans[i];
        if (span->position + span->rows <= start) { continue; }
        const uint32_t patches = span->grid_h * span->grid_w;
        most = patches > most ? patches : most;
        span->feature = rows;
        rows += span->rows;
    }
    if (!rows) { return true; }
    if (g->vision_prefetch) {
        ds4_gpu_l32_prefetch(e->vision_model.map, e->vision_model.size);
        g->vision_prefetch = false;
    }
    media->features = ds4_gpu_tensor_alloc((uint64_t)rows * L31_EMBD * sizeof(uint16_t));
    ds4_ling3vl_vision *v = &s->ling3vl_vision;
    bool ok = media->features && ling3vl_vision_pair(v, most, L31_EMBD, g->row_slab);
    for (uint32_t i = 0; ok && i < media->count; i++) {
        const ds4_ling3vl_image_span *span = &media->spans[i];
        ok = span->position + span->rows <= start ||
            ling32_vision_encode(v, &e->vision_model, &e->ling3vl_vision_weights, &spans[i], media->features, span->feature);
    }
    ling3vl_vision_free(v);
    return ok;
}

/* `media` holds the prompt's checked spans and `spans` their frames; NULL for
 * text. `kept`, where given, takes the rows that were not prefilled again. */
static int ling31_session_sync(ds4_session *s, const ds4_tokens *prompt, const ds4_l32_media *media,
        const ds4_ling32_span *spans, uint32_t *kept, char *err, size_t errlen) {
    for (int i = 0; i < prompt->len; i++) {
        if (prompt->v[i] < 0 || (uint32_t)prompt->v[i] >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "Ling-3.1 prompt has an invalid token");
            return 1;
        }
    }
    if (ds4_session_ensure_graph(s, err, errlen)) { return 1; }
    if (!s->ling31_graph_ready) { payload_set_err(err, errlen, "Ling-3.1 graph is not initialized"); return 1; }
    ds4_ling31_graph *g = &s->ling31_graph;
    if (g->mtp_n) { payload_set_err(err, errlen, "Ling-3.1 MTP trial needs commit or invalidation"); return 1; }
    // Checkpoints copy the state pool, which a DSpark trial may have left for its twin.
    if (!ling31_state_home(g)) { return ling31_session_fail(s, err, errlen); }
    uint32_t start = ling31_sync_keep(s, prompt, media);
    const int slot = start && start < (uint32_t)s->checkpoint.len ? serial_ckpt_find(s, start) : -1;
    if (start && start >= (uint32_t)s->checkpoint.len) {
        if (start == (uint32_t)prompt->len) {
            if (kept) { *kept = start; }
            return 0;
        }
    } else if (slot >= 0 && serial_ckpt_restore(s, slot, &(serial_part){g->state_pool, g->state_bytes}, 1) &&
            l33_kv_rewind(&g->kv, start)) {
        ling31_frontier(g, start);
        session_rewound(s, start);
    } else {
        start = 0;
        ds4_session_invalidate(s);
        if (g->failed) { payload_set_err(err, errlen, "Ling-3.1 graph reset failed"); return 1; }
    }
    // Every later position (decode, MTP, verify) counts the spans before it.
    g->media = media ? *media : (ds4_l32_media){0};
    if (media && !ling32_media_encode(s, spans, start)) {
        (void)ling31_session_fail(s, err, errlen);
        payload_set_err(err, errlen, "Ling vision encode failed");
        return 1;
    }
    const uint32_t resume = start, end = (uint32_t)prompt->len;
    if (kept) { *kept = resume; }
    while (start < end) {
        const uint32_t n = end - start < g->row_cap ? end - start : g->row_cap;
        // Only the final chunk's last row needs the vocabulary head.
        const ling31_head_mode head = start + n == end ? LING31_HEAD_LAST : LING31_HEAD_SKIP;
        // Where the final chunk starts: a resent turn resumes here.
        if (head == LING31_HEAD_LAST && start > resume) {
            (void)serial_ckpt_capture(s, &(serial_part){g->state_pool, g->state_bytes}, 1, start);
        }
        if (!ling31_forward(g, &s->engine->model, &s->engine->weights, prompt->v + start, n, start, head)) {
            return ling31_session_fail(s, err, errlen);
        }
        start += n;
        if (s->progress) { s->progress(s->progress_ud, "prefill_chunk", (int)start, prompt->len); }
    }
    if (!ling31_read_logits(s)) { return ling31_session_fail(s, err, errlen); }
    // Every placeholder is consumed: decode keeps only the span geometry.
    ds4_gpu_tensor_free(g->media.features);
    g->media.features = NULL;
    // The prompt's end: a re-rendered continuation resumes here.
    (void)serial_ckpt_capture(s, &(serial_part){g->state_pool, g->state_bytes}, 1, end);
    ds4_tokens_copy(&s->checkpoint, prompt);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = false;
    return 0;
}

/* Ling-3.2 placeholders: Ling-3.0-VL's image token per image row, 156909
 * per video row. */
enum { LING32_IMAGE_PAD = LING3VL_IMAGE_TOKEN, LING32_VIDEO_PAD = 156909 };

static bool ling32_is_pad(int token) {
    return token == LING32_IMAGE_PAD || token == LING32_VIDEO_PAD;
}

/* Re-check the spans the host claims: ascending, each exactly its merged
 * grid of one placeholder kind, and no placeholder outside them, or the
 * projected rows would land on text. */
static bool ling32_media_check(const ds4_tokens *prompt, const ds4_ling32_span *spans,
        uint32_t count, ds4_l32_media *out) {
    if (!prompt || !prompt->v || prompt->len <= 0 || !spans || !count || count > L32_MEDIA_SPANS) {
        return false;
    }
    ds4_l32_media media = {0};
    const uint32_t len = (uint32_t)prompt->len;
    uint32_t previous = 0u, rows = 0u;
    for (uint32_t i = 0; i < count; i++) {
        const ds4_ling32_span *span = &spans[i];
        const uint32_t gh = span->grid_h, gw = span->grid_w, start = span->token_offset;
        if (!span->first || !span->norm || !gh || !gw || (gh & 1u) || (gw & 1u) ||
            (uint64_t)gh * gw > L3V_VIT_PATCH_LIMIT) { return false; }
        const uint32_t n = gh * gw / 4u;
        if (start < previous || start >= len || n > len - start) { return false; }
        const int pad = prompt->v[start];
        if (!ling32_is_pad(pad)) { return false; }
        for (uint32_t pos = previous; pos < start + n; pos++) {
            const int token = prompt->v[pos];
            if (pos >= start ? token != pad : ling32_is_pad(token)) { return false; }
        }
        media.spans[i] = (ds4_ling3vl_image_span){.position = start, .rows = n, .grid_h = gh, .grid_w = gw};
        media.ids[i] = span->id;
        rows += n;
        previous = start + n;
    }
    for (uint32_t pos = previous; pos < len; pos++) {
        if (ling32_is_pad(prompt->v[pos])) { return false; }
    }
    if (rows > ling_media_rows()) { return false; }
    media.count = count;
    *out = media;
    return true;
}

static int ling32_session_sync(ds4_session *s, const ds4_tokens *prompt,
        const ds4_ling32_span *spans, uint32_t count, uint32_t *kept, char *err, size_t errlen) {
    ds4_l32_media media;
    if (!s || !ds4_session_is_ling31(s) || !ling31_since_32() ||
        !s->engine->vision_ready || !s->engine->vision_map_ready || !prompt ||
        prompt->len > s->ctx_size || !ling32_media_check(prompt, spans, count, &media)) {
        payload_set_err(err, errlen, "Ling-3.2 media spans do not match the prompt or no vision part");
        return 1;
    }
    if (ds4_session_ensure_graph(s, err, errlen)) { return 1; }
    if (!s->ling31_graph_ready || s->ling31_graph.mtp_n) {
        payload_set_err(err, errlen, "Ling-3.2 graph is not ready for media");
        return 1;
    }
    return ling31_session_sync(s, prompt, &media, spans, kept, err, errlen);
}

static int ling31_session_eval(ds4_session *s, int token, char *err, size_t errlen) {
    ds4_ling31_graph *g = &s->ling31_graph;
    if (token < 0 || (uint32_t)token >= DS4_N_VOCAB || !s->ling31_graph_ready || !s->checkpoint_valid ||
        g->failed || g->mtp_n || g->position >= g->ctx_cap || g->position != (uint32_t)s->checkpoint.len) {
        payload_set_err(err, errlen, "Ling-3.1 decode needs a valid token and checkpoint");
        return 1;
    }
    if (!ling31_forward(g, &s->engine->model, &s->engine->weights, &token, 1u, g->position, LING31_HEAD_LAST) ||
        !ling31_read_logits(s)) { return ling31_session_fail(s, err, errlen); }
    token_vec_push(&s->checkpoint, token);
    s->mtp_draft_valid = false;
    return 0;
}

#ifndef __APPLE__
// Drafting starts from a committed frontier: 1 ready, 0 no drafts, -1 broken.
static int ling31_trial_ready(ds4_session *s, int first, char *err, size_t errlen) {
    if (!ds4_session_is_ling31(s) || first < 0 || (uint32_t)first >= DS4_N_VOCAB) {
        payload_set_err(err, errlen, "invalid Ling-3.1 MTP trial");
        return -1;
    }
    const ds4_ling31_graph *g = &s->ling31_graph;
    if (!s->ling31_graph_ready || !g->mtp_drafts) { return 0; }
    if (!s->checkpoint_valid || g->failed || g->mtp_n || !g->position ||
        g->position != (uint32_t)s->checkpoint.len || (!g->dspark.gpu && g->mtp_len != g->position - 1u)) {
        payload_set_err(err, errlen, "Ling-3.1 MTP needs a committed checkpoint");
        return -1;
    }
    return 1;
}

/* DSpark's proposals after `first` for the next trial: the probability of each
 * once those before it held. The host picks how many the trial verifies. */
int ds4_session_ling33_propose(ds4_session *s, int first, float *confidence, int capacity, char *err, size_t errlen) {
    const int ready = ling31_trial_ready(s, first, err, errlen);
    ds4_ling31_graph *g = &s->ling31_graph;
    if (ready < 1 || !g->dspark.gpu || g->position + 1u >= g->ctx_cap) { return ready < 0 ? -1 : 0; }
    if (!confidence || capacity < 1) {
        payload_set_err(err, errlen, "invalid Ling-3.3 proposal buffer");
        return -1;
    }
    if (!l33_propose(g, &s->engine->model, &s->engine->weights, first, g->position)) {
        ling31_session_fail(s, err, errlen);
        return -1;
    }
    uint32_t n = g->mtp_drafts;
    if (n > (uint32_t)capacity) { n = (uint32_t)capacity; }
    memcpy(confidence, g->dspark.confidence, (size_t)n * sizeof(*confidence));
    return (int)n;
}

/* MTP trial: recursive drafts from the last hidden row, then one batched
 * verify of first + drafts. The caller commits the matching prefix. */
int ds4_session_ling31_trial(ds4_session *s, int first, int max_tokens,
        int *tokens, int *target, int capacity, char *err, size_t errlen) {
    if (!tokens || !target || capacity < 1) {
        payload_set_err(err, errlen, "invalid Ling-3.1 MTP trial");
        return -1;
    }
    const int ready = max_tokens < 2 ? 0 : ling31_trial_ready(s, first, err, errlen);
    if (ready < 1) { return ready; }
    ds4_ling31_graph *g = &s->ling31_graph;
    uint32_t n = (uint32_t)max_tokens;
    if (n > (uint32_t)capacity) { n = (uint32_t)capacity; }
    if (n > g->mtp_drafts + 1u) { n = g->mtp_drafts + 1u; }
    if (n > g->ctx_cap - g->position) { n = g->ctx_cap - g->position; }
    if (n < 2u) { return 0; }
    const ds4_model *m = &s->engine->model;
    const ds4_weights *w = &s->engine->weights;
    const uint32_t start = g->position;
    g->mtp_trial[0] = first;
    if (g->dspark.gpu) {
        if (!l33_propose(g, m, w, first, start)) {
            ling31_session_fail(s, err, errlen);
            return -1;
        }
        for (uint32_t i = 1; i < n; i++) { g->mtp_trial[i] = g->dspark.proposed[i - 1u]; }
    }
    for (uint32_t i = 0; !g->dspark.gpu && i + 1u < n; i++) {
        const ds4_gpu_tensor *hidden = i ? g->mtp_hidden : g->last_hidden;
        if (!l31_mtp_step(g, m, w, hidden, g->mtp_trial[i], start - 1u + i, &g->mtp_trial[i + 1u])) {
            ling31_session_fail(s, err, errlen);
            return -1;
        }
    }
    if (!(g->dspark.gpu ? l33_verify(g, m, w, n, start, target) : l31_mtp_verify(g, m, w, n, start, target))) {
        ling31_session_fail(s, err, errlen);
        return -1;
    }
    if (spec_sampling(&s->spec)) {
        const float *rows = spec_host_rows(g->dspark.gpu ? g->dspark.logits : g->mtp_logits, DS4_N_VOCAB, n);
        if (!rows) {
            ling31_session_fail(s, err, errlen);
            return -1;
        }
        spec_sample_rows(&s->spec, rows, DS4_N_VOCAB, DS4_N_VOCAB, g->mtp_trial, n, target);
    }
    g->position = start + n;
    g->mtp_len = start + n - 1u;
    g->mtp_start = start;
    g->mtp_n = n;
    memcpy(tokens, g->mtp_trial, (size_t)n * sizeof(*tokens));
    ds4_metric_add(&ds4_metrics_get()->spec_drafts, n - 1u);
    return (int)n;
}

int ds4_session_ling31_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    ds4_ling31_graph *g = &s->ling31_graph;
    if (!ds4_session_is_ling31(s) || !s->checkpoint_valid || !g->mtp_n || keep < 1 ||
        (uint32_t)keep > g->mtp_n || (uint32_t)s->checkpoint.len != g->mtp_start) {
        payload_set_err(err, errlen, "invalid Ling-3.1 MTP accepted prefix");
        return 1;
    }
    if (!(g->dspark.gpu ? l33_land(g, (uint32_t)keep, s->logits) : l31_mtp_land(g, (uint32_t)keep, s->logits))) {
        return ling31_session_fail(s, err, errlen);
    }
    for (int i = 0; i < keep; i++) { token_vec_push(&s->checkpoint, g->mtp_trial[i]); }
    if (keep > 1) { ds4_metric_add(&ds4_metrics_get()->spec_hits, (uint64_t)keep - 1u); }
    s->mtp_draft_valid = false;
    if (getenv("DS4_MTP_SPEC_LOG")) {
        fprintf(stderr, "ds4: Ling-3.1 MTP keep=%d pos=%u\n", keep, g->position);
    }
    return 0;
}
#else
int ds4_session_ling33_propose(ds4_session *s, int first, float *confidence, int capacity, char *err, size_t errlen) {
    (void)s; (void)first; (void)confidence; (void)capacity;
    payload_set_err(err, errlen, "Ling-3.3 DSpark requires CUDA");
    return -1;
}
int ds4_session_ling31_trial(ds4_session *s, int first, int max_tokens,
        int *tokens, int *target, int capacity, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)capacity;
    payload_set_err(err, errlen, "Ling-3.1 MTP requires CUDA");
    return -1;
}
int ds4_session_ling31_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep;
    payload_set_err(err, errlen, "Ling-3.1 MTP requires CUDA");
    return 1;
}
#endif
