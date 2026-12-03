#include "ds4_xing41_io.h"

/* Only committed positions are durable. The predictor consumes adjacent target
 * tokens, so its cache has one fewer row and its next step needs the last hidden. */
enum { XING_PAYLOAD = 0x31344758 }; /* XG41 */

static uint64_t xing_payload_body(const xing_gpu_graph *g, uint32_t n) {
    uint64_t rows = (uint64_t)XING_LAYERS * n;
    uint64_t floats = XING_VOCAB;
    if (g->mtp_work) {
        rows += n - 1;
        floats += XING_H + (n > 1 ? XING_VOCAB : 0);
    }
    return rows * (XING_KEY + XING_LATENT) + floats * sizeof(float) + (uint64_t)n * sizeof(uint32_t);
}

static uint64_t xing_payload_bytes(const xing_gpu_graph *g, uint32_t n) {
    if (!g || !n || n > g->ctx || g->position != n || (g->mtp_work && n > 1 && g->mtp_frontier != n)) {
        return 0;
    }
    return DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t) + xing_payload_body(g, n);
}

static int xing_cold_span(kv_state_io *io, int fd, off_t off, uint64_t bytes) {
    while (bytes) {
        size_t size = bytes < DS4_SESSION_IO_CHUNK ? (size_t)bytes : DS4_SESSION_IO_CHUNK;
        if (io->op == KV_STATE_RESTORE &&
            payload_read_bytes(io->fp, io->buf, size, io->left, io->err, io->len)) {
            return 1;
        }
        if (!xing_io(fd, io->op == KV_STATE_RESTORE ? XING_FILE_WRITE : XING_FILE_READ, io->buf, size, off)) {
            payload_set_err(io->err, io->len, "Xing snapshot SSD transfer failed");
            return 1;
        }
        if (io->op == KV_STATE_SAVE && payload_write_bytes(io->fp, io->buf, size, io->err, io->len)) {
            return 1;
        }
        off += size;
        bytes -= size;
    }
    return 0;
}

static int xing_state_transfer(kv_state_io *io, xing_gpu_graph *g, uint32_t n) {
    for (unsigned il = 0; il < XING_LAYERS + (g->mtp_work != NULL); il++) {
        const uint32_t rows = n - (il == XING_LAYERS);
        const uint32_t cold = rows > g->hot ? rows - g->hot : 0;
        const uint64_t key_off = (uint64_t)il * g->ctx * XING_KEY;
        const off_t start = g->fd >= 0 ? ftello(io->fp) : -1;
        if (kv_state_span(io, g->keys, key_off, g->keys, key_off, (uint64_t)rows * XING_KEY) ||
            xing_cold_span(io, g->fd, (off_t)il * g->ctx * XING_LATENT, (uint64_t)cold * XING_LATENT)) {
            return 1;
        }
#ifdef __linux__
        if (cold) {
            if (io->op == KV_STATE_RESTORE && fdatasync(g->fd) != 0) {
                payload_set_err(io->err, io->len, "failed to persist restored Xing latent rows");
                return 1;
            }
            (void)posix_fadvise(g->fd, (off_t)il * g->ctx * XING_LATENT,
                                (off_t)cold * XING_LATENT, POSIX_FADV_DONTNEED);
        }
#endif
        for (uint32_t pos = cold; pos < rows;) {
            uint32_t slot = pos % g->hot;
            uint32_t count = g->hot - slot < rows - pos ? g->hot - slot : rows - pos;
            uint64_t off = ((uint64_t)il * g->hot + slot) * XING_LATENT;
            if (kv_state_span(io, g->pool, off, g->pool, off, (uint64_t)count * XING_LATENT)) {
                return 1;
            }
            pos += count;
        }
        if (start >= 0 && snapshot_io_trim(io->fp, (uint64_t)start,
                io->op == KV_STATE_SAVE ? SNAPSHOT_IO_WRITE : SNAPSHOT_IO_READ, io->err, io->len)) {
            return 1;
        }
    }
    if (g->mtp_work && kv_state_span(io, g->mtp_work, 0, g->mtp_work, 0, XING_H * sizeof(float))) {
        return 1;
    }
    if (g->mtp_work && n > 1) {
        size_t bytes = XING_VOCAB * sizeof(float);
        return io->op == KV_STATE_SAVE ? payload_write_bytes(io->fp, g->mtp_logits, bytes, io->err, io->len)
            : payload_read_bytes(io->fp, g->mtp_logits, bytes, io->left, io->err, io->len);
    }
    return 0;
}

static bool xing_finite_row(const float *v) {
    for (unsigned i = 0; i < XING_VOCAB; i++) {
        if (!isfinite(v[i])) { return false; }
    }
    return true;
}

static int xing_payload_save(xing_gpu_graph *g, const int *tokens, uint32_t n, const float *logits,
                             FILE *fp, char *err, size_t len) {
    if (!fp || !tokens || !logits || !xing_payload_bytes(g, n) || !xing_finite_row(logits) ||
        (g->mtp_work && n > 1 && !xing_finite_row(g->mtp_logits))) {
        payload_set_err(err, len, "invalid Xing snapshot frontier");
        return 1;
    }
    uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION,
        g->ctx, g->hot, XING_LAYERS, XING_PAYLOAD, g->mtp_work != NULL, n, XING_KEY, XING_LATENT, XING_H, XING_VOCAB, n};
    for (unsigned i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) {
        if (payload_write_u32(fp, h[i], err, len)) { return 1; }
    }
    for (uint32_t i = 0; i < n; i++) {
        if ((uint32_t)tokens[i] >= XING_VOCAB) {
            payload_set_err(err, len, "invalid Xing snapshot token");
            return 1;
        }
        if (payload_write_u32(fp, (uint32_t)tokens[i], err, len)) { return 1; }
    }
    if (payload_write_bytes(fp, logits, XING_VOCAB * sizeof(float), err, len)) { return 1; }
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    if (!buf || !ds4_gpu_synchronize()) {
        free(buf);
        payload_set_err(err, len, "Xing snapshot preparation failed");
        return 1;
    }
    kv_state_io io = {KV_STATE_SAVE, fp, NULL, buf, err, len};
    int rc = xing_state_transfer(&io, g, n);
    free(buf);
    return rc;
}

static int xing_payload_restore(xing_gpu_graph *g, FILE *fp, uint64_t *left, const uint32_t *h,
                                int **tokens_out, float *logits, char *err, size_t len) {
    *tokens_out = NULL;
    g->position = g->mtp_frontier = 0;
    g->resume_mtp = false;
    uint32_t n = h[7];
    if (!n || n > g->ctx || h[0] != DS4_SESSION_PAYLOAD_MAGIC || h[1] != DS4_SESSION_PAYLOAD_VERSION ||
        h[2] < n || h[2] > XING_CTX || !h[3] || h[3] > h[2] || h[3] > XING_HOT || h[4] != XING_LAYERS ||
        h[5] != XING_PAYLOAD || h[6] != (uint32_t)(g->mtp_work != NULL) || h[8] != XING_KEY ||
        h[9] != XING_LATENT || h[10] != XING_H || h[11] != XING_VOCAB || h[12] != n || *left != xing_payload_body(g, n)) {
        payload_set_err(err, len, "incompatible Xing snapshot header or length");
        return 1;
    }
    int *tokens = malloc((size_t)n * sizeof(*tokens));
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    int rc = 1;
    if (!tokens || !buf || !ds4_gpu_synchronize()) {
        payload_set_err(err, len, "Xing restore preparation failed");
        goto done;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t token;
        if (payload_read_u32(fp, &token, left, err, len)) { goto done; }
        if (token >= XING_VOCAB) {
            payload_set_err(err, len, "invalid Xing snapshot token");
            goto done;
        }
        tokens[i] = (int)token;
    }
    if (payload_read_bytes(fp, logits, XING_VOCAB * sizeof(float), left, err, len)) { goto done; }
    kv_state_io io = {KV_STATE_RESTORE, fp, left, buf, err, len};
    if (xing_state_transfer(&io, g, n)) { goto done; }
    if (*left || !xing_finite_row(logits) || (g->mtp_work && n > 1 && !xing_finite_row(g->mtp_logits)) ||
        !ds4_gpu_synchronize()) {
        payload_set_err(err, len, "invalid Xing restored frontier");
        goto done;
    }
    g->position = n;
    g->mtp_frontier = g->mtp_work && n > 1 ? n : 0;
    *tokens_out = tokens;
    tokens = NULL;
    rc = 0;
done:
    free(tokens);
    free(buf);
    return rc;
}
