/* A NemoChonk snapshot: tokens, logits, each DSA layer's index keys and K/V
 * rows (file rows, then the ring's), and the GDP states at the frontier. */
enum { NEMO_PAYLOAD = 0x31434D4E }; /* NMC1 */

static uint64_t nemo_payload_body(const nemo_gpu_graph *g, uint32_t n) {
    const uint64_t draft = g->draft_kv ? (uint64_t)(n - 1) * (NEMO_KEY + NEMO_DRAFT_KV) + NEMO_H * sizeof(float) : 0;
    return draft + (uint64_t)NEMO_DSA * n * (NEMO_KEY + NEMO_KV) + nemo_gdp_bytes() +
           NEMO_VOCAB * sizeof(float) + (uint64_t)n * sizeof(uint32_t);
}

static uint64_t nemo_payload_bytes(const nemo_gpu_graph *g, uint32_t n) {
    if (!g || g->media || g->trial_n || !n || n > g->ctx || g->position != n) { return 0; }
    return DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t) + nemo_payload_body(g, n);
}

static bool nemo_file_io(int fd, bool store, uint8_t *bytes, size_t count, off_t offset) {
    while (count) {
        const ssize_t n = store ? pwrite(fd, bytes, count, offset) : pread(fd, bytes, count, offset);
        if (n < 0 && errno == EINTR) { continue; }
        if (n <= 0) { return false; }
        bytes += n;
        count -= (size_t)n;
        offset += n;
    }
    return true;
}

static int nemo_cold_span(kv_state_io *io, int fd, off_t off, uint64_t bytes) {
    while (bytes) {
        const size_t size = bytes < DS4_SESSION_IO_CHUNK ? (size_t)bytes : DS4_SESSION_IO_CHUNK;
        if (io->op == KV_STATE_RESTORE && payload_read_bytes(io->fp, io->buf, size, io->left, io->err, io->len)) {
            return 1;
        }
        if (!nemo_file_io(fd, io->op == KV_STATE_RESTORE, io->buf, size, off)) {
            payload_set_err(io->err, io->len, "NemoChonk snapshot SSD transfer failed");
            return 1;
        }
        if (io->op == KV_STATE_SAVE && payload_write_bytes(io->fp, io->buf, size, io->err, io->len)) { return 1; }
        off += (off_t)size;
        bytes -= size;
    }
    return 0;
}

static int nemo_state_transfer(kv_state_io *io, nemo_gpu_graph *g, uint32_t n) {
    const uint32_t cold = n > g->hot ? n - g->hot : 0;
    for (unsigned il = 0; il < NEMO_DSA; il++) {
        const uint64_t key_off = (uint64_t)il * g->ctx * NEMO_KEY;
        const off_t file = (off_t)il * g->ctx * NEMO_KV;
        if (kv_state_span(io, g->keys, key_off, g->keys, key_off, (uint64_t)n * NEMO_KEY) ||
            (cold && nemo_cold_span(io, g->fd, file, (uint64_t)cold * NEMO_KV))) {
            return 1;
        }
        for (uint32_t pos = cold; pos < n;) {
            const uint32_t slot = pos % g->hot, count = g->hot - slot < n - pos ? g->hot - slot : n - pos;
            const uint64_t off = ((uint64_t)il * g->hot + slot) * NEMO_KV;
            if (kv_state_span(io, g->pool, off, g->pool, off, (uint64_t)count * NEMO_KV)) { return 1; }
            pos += count;
        }
    }
    // Only n-1 step-one rows are live. The n-th hidden row pairs with the next token.
    if (g->draft_kv && n > 1) {
        const uint64_t rows = n - 1;
        if (kv_state_span(io, g->draft_keys, 0, g->draft_keys, 0, rows * NEMO_KEY) ||
            kv_state_span(io, g->draft_kv, 0, g->draft_kv, 0, rows * NEMO_DRAFT_KV)) { return 1; }
    }
    return kv_state_span(io, g->gdp, 0, g->gdp, 0, g->draft_kv ? nemo_draft_state() : nemo_gdp_bytes());
}

static bool nemo_finite_row(const float *v) {
    for (unsigned i = 0; i < NEMO_VOCAB; i++) {
        if (!isfinite(v[i])) { return false; }
    }
    return true;
}

static int nemo_payload_save(nemo_gpu_graph *g, const int *tokens, uint32_t n, const float *logits, FILE *fp,
                             char *err, size_t len) {
    if (!fp || !tokens || !logits || !nemo_payload_bytes(g, n) || !nemo_finite_row(logits)) {
        payload_set_err(err, len, "invalid NemoChonk snapshot frontier");
        return 1;
    }
    const uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION,
        g->ctx, g->hot, NEMO_SUBLAYERS, NEMO_PAYLOAD, NEMO_GDP + (g->draft_kv != NULL), n, NEMO_KEY, NEMO_KV, NEMO_H, NEMO_VOCAB, n};
    for (unsigned i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) {
        if (payload_write_u32(fp, h[i], err, len)) { return 1; }
    }
    for (uint32_t i = 0; i < n; i++) {
        if (payload_write_u32(fp, (uint32_t)tokens[i], err, len)) { return 1; }
    }
    if (payload_write_bytes(fp, logits, NEMO_VOCAB * sizeof(float), err, len)) { return 1; }
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    if (!buf || !ds4_gpu_synchronize()) {
        free(buf);
        payload_set_err(err, len, "NemoChonk snapshot preparation failed");
        return 1;
    }
    kv_state_io io = {KV_STATE_SAVE, fp, NULL, buf, err, len};
    const int rc = nemo_state_transfer(&io, g, n);
    free(buf);
    return rc;
}

static int nemo_payload_restore(nemo_gpu_graph *g, FILE *fp, uint64_t *left, const uint32_t *h, int **tokens_out,
                                float *logits, char *err, size_t len) {
    *tokens_out = NULL;
    ds4_gpu_nemochonk_reset(g);
    const uint32_t n = h[7];
    if (!n || n > g->ctx || h[0] != DS4_SESSION_PAYLOAD_MAGIC || h[1] != DS4_SESSION_PAYLOAD_VERSION || h[2] < n ||
        h[2] > NEMO_CTX || h[3] != (h[2] < NEMO_HOT ? h[2] : NEMO_HOT) ||
        h[4] != NEMO_SUBLAYERS || h[5] != NEMO_PAYLOAD || h[6] != NEMO_GDP + (g->draft_kv != NULL) || h[8] != NEMO_KEY ||
        h[9] != NEMO_KV || h[10] != NEMO_H || h[11] != NEMO_VOCAB || h[12] != n || *left != nemo_payload_body(g, n)) {
        payload_set_err(err, len, "incompatible NemoChonk snapshot header or length");
        return 1;
    }
    int *tokens = malloc((size_t)n * sizeof(*tokens));
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    int rc = 1;
    if (!tokens || !buf || !ds4_gpu_synchronize()) {
        payload_set_err(err, len, "NemoChonk restore preparation failed");
        goto done;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t token;
        if (payload_read_u32(fp, &token, left, err, len)) { goto done; }
        if (token >= NEMO_VOCAB) {
            payload_set_err(err, len, "invalid NemoChonk snapshot token");
            goto done;
        }
        tokens[i] = (int)token;
    }
    if (payload_read_bytes(fp, logits, NEMO_VOCAB * sizeof(float), left, err, len)) { goto done; }
    kv_state_io io = {KV_STATE_RESTORE, fp, left, buf, err, len};
    if (nemo_state_transfer(&io, g, n)) { goto done; }
    if (*left || !nemo_finite_row(logits) || !ds4_gpu_synchronize()) {
        payload_set_err(err, len, "invalid NemoChonk restored frontier");
        goto done;
    }
    g->position = n;
    *tokens_out = tokens;
    tokens = NULL;
    rc = 0;
done:
    free(tokens);
    free(buf);
    return rc;
}
