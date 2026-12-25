/* A GLM-5.4 snapshot: tokens, logits, each layer's latent rows, each
 * indexer's keys, the loop window and its marks. With the predictor its rows
 * and the states it has yet to read follow. */
enum { GLM54_PAYLOAD = 0x31343547 }; /* G541 */

static uint64_t glm54_payload_body(const glm54_gpu_graph *g, uint32_t n) {
    const uint64_t window = n < GLM54_WINDOW ? n : GLM54_WINDOW;
    const uint64_t indexers = g->mtp ? GLM54_INDEXERS : GLM54_INDEXERS - 1;
    return (uint64_t)n * (sizeof(uint32_t) + (uint64_t)g->layers * GLM54_LATENT + indexers * GLM54_KEY) +
           window * GLM54_LOOP_LAYERS * GLM54_LATENT + n / GLM54_MARK_ROWS * glm54_mark_bytes() +
           (g->mtp ? (uint64_t)GLM54_CARRY * GLM54_H * 2 : 0) + GLM54_VOCAB * sizeof(float);
}

static uint64_t glm54_payload_bytes(const glm54_gpu_graph *g, uint32_t n) {
    if (!g || g->seen_n || g->trial_n || !n || n > g->ctx || g->position != n) { return 0; }
    return DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t) + glm54_payload_body(g, n);
}

static int glm54_state_transfer(kv_state_io *io, glm54_gpu_graph *g, uint32_t n) {
    for (uint32_t il = 0; il < g->layers; il++) {
        const uint64_t off = (uint64_t)il * g->ctx * GLM54_LATENT;
        if (kv_state_span(io, g->latents, off, g->latents, off, (uint64_t)n * GLM54_LATENT)) { return 1; }
    }
    for (uint32_t i = 0; i < GLM54_INDEXERS - (g->mtp ? 0u : 1u); i++) {
        const uint64_t off = (uint64_t)i * g->ctx * GLM54_KEY;
        if (kv_state_span(io, g->keys, off, g->keys, off, (uint64_t)n * GLM54_KEY)) { return 1; }
    }
    const uint32_t first = n < GLM54_WINDOW ? 0 : n - GLM54_WINDOW;
    for (uint32_t il = 0; il < GLM54_LOOP_LAYERS; il++) {
        for (uint32_t row = first; row < n;) {
            const uint32_t slot = row % GLM54_WINDOW_ROWS;
            const uint32_t rows = GLM54_WINDOW_ROWS - slot < n - row ? GLM54_WINDOW_ROWS - slot : n - row;
            const uint64_t off = ((uint64_t)il * GLM54_WINDOW_ROWS + slot) * GLM54_LATENT;
            if (kv_state_span(io, g->window, off, g->window, off, (uint64_t)rows * GLM54_LATENT)) { return 1; }
            row += rows;
        }
    }
    const uint64_t marks = n / GLM54_MARK_ROWS * glm54_mark_bytes();
    if (marks && kv_state_span(io, g->marks, 0, g->marks, 0, marks)) { return 1; }
    return g->mtp ? kv_state_span(io, g->carry, 0, g->carry, 0, (uint64_t)GLM54_CARRY * GLM54_H * 2) : 0;
}

static bool glm54_finite_row(const float *v) {
    for (unsigned i = 0; i < GLM54_VOCAB; i++) {
        if (!isfinite(v[i])) { return false; }
    }
    return true;
}

static int glm54_payload_save(glm54_gpu_graph *g, const int *tokens, uint32_t n, const float *logits, FILE *fp,
                              char *err, size_t len) {
    if (!fp || !tokens || !logits || !glm54_payload_bytes(g, n) || !glm54_finite_row(logits)) {
        payload_set_err(err, len, "invalid GLM-5.4 snapshot frontier");
        return 1;
    }
    const uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION, g->ctx,
        g->held, g->layers, GLM54_PAYLOAD, GLM54_WINDOW, n, GLM54_KEY, GLM54_LATENT, GLM54_MARK_ROWS, GLM54_VOCAB, n};
    for (unsigned i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) {
        if (payload_write_u32(fp, h[i], err, len)) { return 1; }
    }
    for (uint32_t i = 0; i < n; i++) {
        if (payload_write_u32(fp, (uint32_t)tokens[i], err, len)) { return 1; }
    }
    if (payload_write_bytes(fp, logits, GLM54_VOCAB * sizeof(float), err, len)) { return 1; }
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    if (!buf || !ds4_gpu_synchronize()) {
        free(buf);
        payload_set_err(err, len, "GLM-5.4 snapshot preparation failed");
        return 1;
    }
    kv_state_io io = {KV_STATE_SAVE, fp, NULL, buf, err, len};
    const int rc = glm54_state_transfer(&io, g, n);
    free(buf);
    return rc;
}

static int glm54_payload_restore(glm54_gpu_graph *g, FILE *fp, uint64_t *left, const uint32_t *h, int **tokens_out,
                                 float *logits, char *err, size_t len) {
    *tokens_out = NULL;
    ds4_gpu_glm54_reset(g);
    const uint32_t n = h[7], held = h[3];
    if (!n || n > g->ctx || h[0] != DS4_SESSION_PAYLOAD_MAGIC || h[1] != DS4_SESSION_PAYLOAD_VERSION || h[2] < n ||
        h[2] > GLM54_CTX || held > GLM54_CARRY || held > n || (held != 0) != g->mtp || h[4] != g->layers ||
        h[5] != GLM54_PAYLOAD || h[6] != GLM54_WINDOW || h[8] != GLM54_KEY || h[9] != GLM54_LATENT ||
        h[10] != GLM54_MARK_ROWS || h[11] != GLM54_VOCAB || h[12] != n || *left != glm54_payload_body(g, n)) {
        payload_set_err(err, len, "incompatible GLM-5.4 snapshot header or length");
        return 1;
    }
    int *tokens = malloc((size_t)n * sizeof(*tokens));
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    int rc = 1;
    if (!tokens || !buf || !ds4_gpu_synchronize() || !ds4_gpu_glm54_map(g, n)) {
        payload_set_err(err, len, "GLM-5.4 restore preparation failed");
        goto done;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t token;
        if (payload_read_u32(fp, &token, left, err, len)) { goto done; }
        if (token >= GLM54_VOCAB) {
            payload_set_err(err, len, "invalid GLM-5.4 snapshot token");
            goto done;
        }
        tokens[i] = (int)token;
    }
    if (payload_read_bytes(fp, logits, GLM54_VOCAB * sizeof(float), left, err, len)) { goto done; }
    kv_state_io io = {KV_STATE_RESTORE, fp, left, buf, err, len};
    if (glm54_state_transfer(&io, g, n)) { goto done; }
    if (*left || !glm54_finite_row(logits) || !ds4_gpu_synchronize()) {
        payload_set_err(err, len, "invalid GLM-5.4 restored frontier");
        goto done;
    }
    g->position = g->high = n;
    g->low = n < GLM54_WINDOW ? 0 : n - GLM54_WINDOW;
    g->held = held;
    g->drafted = n - held;
    for (uint32_t i = 0; i < held; i++) { g->carry_ids[i] = tokens[n - held + i]; }
    *tokens_out = tokens;
    tokens = NULL;
    rc = 0;
done:
    free(tokens);
    free(buf);
    return rc;
}
