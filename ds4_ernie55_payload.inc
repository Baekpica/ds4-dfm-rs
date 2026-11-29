/* Store each layer in logical token order so a snapshot can cross chunk sizes. */
enum { ERNIE_PAYLOAD = 0x31355245 }; /* ER51 */

static void ernie_live_rows(ernie_cache_kind k, uint32_t n, uint32_t *start, uint32_t *count) {
    *start = 0;
    *count = n;
    if (k == E_COMP) {
        *count = n / 128;
    }
    if (k == E_RAW || k == E_DRAFT_KV || k == E_PARTIAL) {
        *count = k == E_PARTIAL ? n % 128 : n < 127 ? n : 127;
        *start = n - *count;
    }
}
static uint64_t ernie_payload_body(const ds4_ernie55_graph *g, uint32_t n) {
    uint64_t bytes = (uint64_t)n * 4 + (uint64_t)DS4_N_VOCAB * 4;
    for (ernie_cache_kind k = E_RAW; k < E_CACHE_COUNT; k++) {
        uint32_t start, count;
        ernie_live_rows(k, n, &start, &count);
        bytes += ernie_cache_stride(k) * count * ernie_cache_layers(k, g->draft);
    }
    return bytes;
}
static uint64_t ernie_payload_bytes(const ds4_ernie55_graph *g, uint32_t n) {
    if (!g->ready || g->failed || g->trial_n || !n || n != g->position || n > g->ctx_cap) {
        return 0;
    }
    return DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t) + ernie_payload_body(g, n);
}

/* Bank graphs share a context and row capacity. Save/restore translate ring
 * indices through logical offsets in the file, independently on either side. */
static int ernie_state_transfer(kv_state_io *io, ds4_ernie55_graph *src, ds4_ernie55_graph *dst, uint32_t n) {
    for (ernie_cache_kind k = E_RAW; k < E_CACHE_COUNT; k++) {
        uint32_t start, count;
        ernie_live_rows(k, n, &start, &count);
        if (!count) {
            continue;
        }
        const uint32_t cap = ernie_cache_rows(k, src->ctx_cap, src->row_cap);
        const uint64_t stride = ernie_cache_stride(k);
        for (uint32_t layer = 0; layer < ernie_cache_layers(k, src->draft); layer++) {
            const uint32_t first = start % cap;
            const uint32_t front = count < cap - first ? count : cap - first;
            uint64_t base = (uint64_t)layer * cap * stride, off = base + first * stride;
            if (kv_state_span(io, src->cache[k], off, dst->cache[k], off, front * stride) ||
                kv_state_span(io, src->cache[k], base, dst->cache[k], base, (count - front) * stride)) {
                return 1;
            }
        }
    }
    return 0;
}
static int ernie_payload_save(ds4_ernie55_graph *g, const int *tokens, uint32_t n, const float *logits,
                              FILE *fp, char *err, size_t len) {
    if (!fp || !tokens || !logits || !ernie_payload_bytes(g, n)) {
        payload_set_err(err, len, "invalid ERNIE snapshot state");
        return 1;
    }
    for (unsigned i = 0; i < n; i++) {
        if ((unsigned)tokens[i] >= DS4_N_VOCAB) {
            payload_set_err(err, len, "invalid ERNIE snapshot token");
            return 1;
        }
    }
    for (unsigned i = 0; i < DS4_N_VOCAB; i++) {
        if (!isfinite(logits[i])) {
            payload_set_err(err, len, "invalid ERNIE snapshot logits");
            return 1;
        }
    }
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    if (!buf || !ds4_gpu_synchronize()) {
        free(buf);
        payload_set_err(err, len, "ERNIE snapshot preparation failed");
        return 1;
    }
    const uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {DS4_SESSION_PAYLOAD_MAGIC,
                                                        DS4_SESSION_PAYLOAD_VERSION,
                                                        g->ctx_cap,
                                                        g->row_cap,
                                                        ERNIE_LAYERS,
                                                        ERNIE_PAYLOAD,
                                                        g->draft,
                                                        n,
                                                        0,
                                                        4,
                                                        128,
                                                        DS4_N_VOCAB,
                                                        n};
    int rc = 0;
    for (unsigned i = 0; !rc && i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) {
        rc = payload_write_u32(fp, h[i], err, len);
    }
    for (unsigned i = 0; !rc && i < n; i++) {
        rc = payload_write_u32(fp, (uint32_t)tokens[i], err, len);
    }
    if (!rc) {
        rc = payload_write_logits(fp, logits, buf, err, len);
    }
    kv_state_io io = {KV_STATE_SAVE, fp, NULL, buf, err, len};
    if (!rc) {
        rc = ernie_state_transfer(&io, g, g, n);
    }
    free(buf);
    return rc;
}
static int ernie_payload_restore(ds4_ernie55_graph *g, FILE *fp, uint64_t *left, const uint32_t *h,
                                 int **tokens_out, float *logits, char *err, size_t len) {
    *tokens_out = NULL;
    g->failed = true;
    g->position = 0;
    g->trial_n = 0;
    const uint32_t n = h[7];
    if (!g->ready || !n || n > g->ctx_cap || h[0] != DS4_SESSION_PAYLOAD_MAGIC ||
        h[1] != DS4_SESSION_PAYLOAD_VERSION || h[2] < n || h[2] > ERNIE_CTX || !h[3] || h[3] > h[2] ||
        h[3] > ERNIE_MAX_ROWS || h[4] != ERNIE_LAYERS || h[5] != ERNIE_PAYLOAD || h[6] != (uint32_t)g->draft ||
        h[8] || h[9] != 4 || h[10] != 128 || h[11] != DS4_N_VOCAB || h[12] != n ||
        *left != ernie_payload_body(g, n)) {
        payload_set_err(err, len, "incompatible ERNIE snapshot header or length");
        return 1;
    }
    int *tokens = malloc((size_t)n * sizeof(*tokens));
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    if (!buf || !tokens || !ds4_gpu_synchronize()) {
        free(buf);
        free(tokens);
        payload_set_err(err, len, "ERNIE restore preparation failed");
        return 1;
    }
    int rc = 0;
    for (unsigned i = 0; !rc && i < n; i++) {
        uint32_t t = 0;
        rc = payload_read_u32(fp, &t, left, err, len);
        if (!rc && t >= DS4_N_VOCAB) {
            payload_set_err(err, len, "invalid ERNIE snapshot token");
            rc = 1;
        }
        tokens[i] = (int)t;
    }
    if (!rc) {
        rc = payload_read_bytes(fp, logits, DS4_N_VOCAB * sizeof(float), left, err, len);
    }
    for (unsigned i = 0; !rc && i < DS4_N_VOCAB; i++) {
        if (!isfinite(logits[i])) {
            payload_set_err(err, len, "invalid ERNIE snapshot logits");
            rc = 1;
        }
    }
    kv_state_io io = {KV_STATE_RESTORE, fp, left, buf, err, len};
    if (!rc) {
        rc = ernie_state_transfer(&io, g, g, n);
    }
    if (!rc && (*left || !ds4_gpu_tensor_write(g->logits, 0, logits, DS4_N_VOCAB * sizeof(float)) ||
                !ds4_gpu_synchronize())) {
        payload_set_err(err, len, "ERNIE restore finalization failed");
        rc = 1;
    }
    free(buf);
    if (rc) {
        free(tokens);
        return 1;
    }
    *tokens_out = tokens;
    g->position = g->high = g->restored = n;
    g->failed = false;
    return 0;
}
