/* Snapshot: tokens, logits, the state pool (every KDA tile and convolution
 * tail plus the carried hidden row), then each MLA block's latent and rope
 * key rows [0, n) and, with MTP, the draft layer's rows [0, n-1). Rejected
 * speculative rows never enter it. FP8 latent rows ("LG3F") are their E4M3
 * bytes then their exponents; BF16 ones ("LG31") restore only into BF16.
 *
 * Ling-3.3 ("LG33") saves FP8 rows, each followed by its layer's index keys,
 * and last, from a drafting session, the drafter's context rings. Word 8
 * tells whether they follow, word 12 the first context row they hold. */
enum { L31_PAYLOAD_MAGIC = 0x3133474c, L31_PAYLOAD_FP8 = 0x4633474c, L33_PAYLOAD = 0x3333474c };
typedef enum { L31_PAYLOAD_ROWS, L31_PAYLOAD_ROWS_AND_DRAFT } ling31_payload_kind;

static uint32_t ling31_payload_tag(const ds4_ling31_graph *g) {
    if (ling31_is_33()) { return L33_PAYLOAD; }
    return g->latent_mode == DS4_L31_LATENT_FP8 ? L31_PAYLOAD_FP8 : L31_PAYLOAD_MAGIC;
}

// One token's latent and rope bytes in one MLA layer.
static uint64_t ling31_payload_row(const ds4_ling31_graph *g) {
    const uint64_t latent = g->latent_mode == DS4_L31_LATENT_FP8 ? L31_KV_LORA + 1u : L31_KV_LORA * sizeof(uint16_t);
    return latent + L31_ROPE * sizeof(uint16_t);
}
typedef enum { L31_PAYLOAD_SAVE, L31_PAYLOAD_LOAD } ling31_payload_dir;

static uint64_t ling33_ring_bytes(void) {
    return (uint64_t)DS4_L33_DRAFT_LAYERS * DS4_L33_RING * L31_KV_ROW * sizeof(uint16_t);
}

static uint64_t ling31_payload_body(const ds4_ling31_graph *g, uint32_t n, ling31_payload_kind kind) {
    const uint64_t keys = ling31_is_33() ? (uint64_t)(n / DS4_L33_POOL) * DS4_L33_KEY * sizeof(uint16_t) : 0u;
    const uint64_t draft = kind == L31_PAYLOAD_ROWS ? 0u
        : ling31_is_33() ? ling33_ring_bytes() : (uint64_t)(n - 1u) * ling31_payload_row(g);
    return (uint64_t)n * sizeof(uint32_t) + (uint64_t)DS4_N_VOCAB * sizeof(float) + g->state_bytes +
        LING31_MLA_LAYERS * (n * ling31_payload_row(g) + keys) + draft;
}

static ling31_payload_kind ling31_payload_kind_of(const ds4_ling31_graph *g) {
    return g->mtp_drafts ? L31_PAYLOAD_ROWS_AND_DRAFT : L31_PAYLOAD_ROWS;
}

static uint64_t ling31_payload_bytes(const ds4_ling31_graph *g, uint32_t n) {
    // Media spans (Ling-3.2) carry no serialized identity: never saved.
    if (!g->ready || g->failed || g->mtp_n || g->media.count || !n || n > g->ctx_cap ||
        g->position != n || (g->mtp_drafts && !ling31_is_33() && g->mtp_len != n - 1u) ||
        (ling31_is_33() && g->latent_mode != DS4_L31_LATENT_FP8)) { return 0; }
    return DS4_SESSION_PAYLOAD_U32_FIELDS * sizeof(uint32_t) + ling31_payload_body(g, n, ling31_payload_kind_of(g));
}

// A ring this session has no use for.
static int ling31_payload_skip(FILE *fp, uint64_t bytes, uint8_t *buf, uint64_t *left, char *err, size_t errlen) {
    int rc = 0;
    while (!rc && bytes) {
        const uint64_t n = bytes < DS4_SESSION_IO_CHUNK ? bytes : DS4_SESSION_IO_CHUNK;
        rc = payload_read_bytes(fp, buf, n, left, err, errlen);
        bytes -= n;
    }
    return rc;
}

// Where a snapshot's bytes come from or go to.
typedef struct {
    ling31_payload_dir dir;
    FILE *fp;
    uint8_t *buf;
    uint64_t *left;
    char *err;
    size_t errlen;
} l31_payload_io;

static int l31_payload_span(const l31_payload_io *io, ds4_gpu_tensor *t, uint64_t offset, uint64_t bytes) {
    if (!bytes) { return 0; }
    return io->dir == L31_PAYLOAD_LOAD
        ? payload_read_tensor_span(io->fp, t, offset, bytes, io->buf, DS4_SESSION_IO_CHUNK, io->left, io->err, io->errlen)
        : payload_write_tensor_span(io->fp, t, offset, bytes, io->buf, DS4_SESSION_IO_CHUNK, io->err, io->errlen);
}

#ifndef __APPLE__
/* Rows [0, n) of attention layer `a` in a tiered context, the same bytes a
 * resident one saves: from the file up to `filed`, then from the ring. A
 * restore writes every complete block to the file and the newest rows to the
 * ring too. */
static int l33_payload_rows(const l31_payload_io *io, l33_kv *kv, uint32_t a, uint32_t n) {
    const uint32_t full = n / DS4_L33_POOL * DS4_L33_POOL, ringed = n > kv->ring ? n - kv->ring : 0u;
    int rc = 0;
    for (uint32_t p = 0; p < L33_PLANES; p++) {
        const uint64_t width = l33_row_bytes[p];
        uint8_t *here = kv->stage[p] + kv->older * width;
        int8_t *exps = kv->exps + (size_t)a * kv->rows;
        for (uint32_t row = 0, k; !rc && row < n; row += k) {
            const uint64_t ring = l33_at(kv, p, (uint64_t)a * kv->ring + (row & (kv->ring - 1u)));
            bool ok = true;
            if (io->dir == L31_PAYLOAD_SAVE) {
                const bool filed = row < kv->filed;
                k = l33_run(kv, row, filed ? kv->filed : n);
                if (!filed) { ok = ds4_gpu_tensor_read(kv->range, ring, here, k * width) != 0; }
                else if (p == L33_EXPONENTS) { memcpy(here, exps + row, k); }
                else { ok = l33_io(kv, L33_READ, here, k * width, l33_file_at(kv, a, p, row)); }
                if (ok) { rc = payload_write_bytes(io->fp, here, k * width, io->err, io->errlen); }
            } else {
                k = l33_run(kv, row, n);
                rc = payload_read_bytes(io->fp, here, k * width, io->left, io->err, io->errlen);
                if (rc) { break; }
                const uint32_t whole = row + k < full ? k : full - row;
                if (p == L33_EXPONENTS) { memcpy(exps + row, here, k); }
                else { ok = l33_io(kv, L33_WRITE, here, whole * width, l33_file_at(kv, a, p, row)); }
                if (row + k > ringed) { ok = ok && ds4_gpu_tensor_write(kv->range, ring, here, k * width); }
            }
            if (!ok) {
                payload_set_err(io->err, io->errlen, "Ling-3.3 row file failed");
                rc = 1;
            }
        }
    }
    return rc;
}
#endif

static int ling31_payload_state(const l31_payload_io *io, ds4_ling31_graph *g, uint32_t n, ling31_payload_kind kind) {
    int rc = l31_payload_span(io, g->state_pool, 0u, g->state_bytes);
    const bool fp8 = g->latent_mode == DS4_L31_LATENT_FP8;
    const uint32_t layers = g->mtp_drafts && !ling31_is_33() ? LING31_LAYERS + 1u : LING31_LAYERS;
    for (uint32_t il = 0; !rc && il < layers; il++) {
        if (!ds4_ling31_layer_is_mla(il)) { continue; }
        const uint64_t rows = il == LING31_MTP ? n - 1u : n;
        if (g->kv.ring) {
#ifndef __APPLE__
            rc = l33_payload_rows(io, &g->kv, il / LING31_LAYER_GROUP, n);
#endif
        } else {
            rc = l31_payload_span(io, g->latent[il], 0u, rows * (fp8 ? L31_KV_LORA : L31_KV_LORA * sizeof(uint16_t)));
            if (!rc && fp8) { rc = l31_payload_span(io, g->latent[il], (uint64_t)g->ctx_cap * L31_KV_LORA, rows); }
            if (!rc) { rc = l31_payload_span(io, g->k_pe[il], 0u, rows * L31_ROPE * sizeof(uint16_t)); }
        }
        if (!rc && ling31_is_33()) {
            rc = l31_payload_span(io, g->keys[il], 0u, rows / DS4_L33_POOL * DS4_L33_KEY * sizeof(uint16_t));
        }
    }
    const bool rings = ling31_is_33() && kind == L31_PAYLOAD_ROWS_AND_DRAFT;
    for (uint32_t b = 0; !rc && rings && g->mtp_drafts && b < DS4_L33_DRAFT_LAYERS; b++) {
        rc = l31_payload_span(io, g->dspark.latent[b], 0u, (uint64_t)DS4_L33_RING * L31_KV_LORA * sizeof(uint16_t));
        if (!rc) { rc = l31_payload_span(io, g->dspark.k_pe[b], 0u, (uint64_t)DS4_L33_RING * L31_ROPE * sizeof(uint16_t)); }
    }
    if (!rc && rings && !g->mtp_drafts) {
        rc = ling31_payload_skip(io->fp, ling33_ring_bytes(), io->buf, io->left, io->err, io->errlen);
    }
    return rc;
}

static int ling31_payload_save(ds4_ling31_graph *g, const int *tokens, uint32_t n,
        const float *logits, FILE *fp, char *err, size_t errlen) {
    if (!fp || !tokens || !logits || !ling31_payload_bytes(g, n)) {
        payload_set_err(err, errlen, "invalid Ling-3.1 snapshot state");
        return 1;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "invalid Ling-3.1 snapshot token");
            return 1;
        }
    }
    for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
        if (!isfinite(logits[i])) { payload_set_err(err, errlen, "invalid Ling-3.1 snapshot logits"); return 1; }
    }
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    bool ready = buf && ds4_gpu_synchronize();
#ifndef __APPLE__
    ready = ready && ling31_state_home(g);
#endif
    if (!ready) {
        free(buf);
        payload_set_err(err, errlen, "Ling-3.1 snapshot allocation or synchronization failed");
        return 1;
    }
    const uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {
        DS4_SESSION_PAYLOAD_MAGIC, DS4_SESSION_PAYLOAD_VERSION, g->ctx_cap, g->row_cap,
        LING31_LAYERS, ling31_payload_tag(g), (uint32_t)g->state_bytes, n, g->mtp_drafts ? 1u : 0u, L31_KV_ROW,
        LING31_MLA_LAYERS, DS4_N_VOCAB, ling31_is_33() ? (g->dspark.low < n ? g->dspark.low : n) : n,
    };
    int rc = 0;
    for (uint32_t i = 0; !rc && i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) { rc = payload_write_u32(fp, h[i], err, errlen); }
    for (uint32_t i = 0; !rc && i < n; i++) { rc = payload_write_u32(fp, (uint32_t)tokens[i], err, errlen); }
    if (!rc) { rc = payload_write_logits(fp, logits, buf, err, errlen); }
    if (!rc) {
        rc = ling31_payload_state(&(l31_payload_io){L31_PAYLOAD_SAVE, fp, buf, NULL, err, errlen}, g, n, ling31_payload_kind_of(g));
    }
    free(buf);
    return rc;
}

static int ling31_payload_restore(ds4_ling31_graph *g, FILE *fp, uint64_t *left,
        const uint32_t *h, int **tokens_out, float *logits, char *err, size_t errlen) {
    if (!g || !fp || !left || !h || !tokens_out || !logits) { return 1; }
    /* A failed or partial restore can never be reused as a committed prefix. */
    g->failed = true;
    g->position = 0;
    /* The payload describes its own rows: spans left from a media request
     * would make the next sync rebuild from row 0 and discard the restore. */
    ds4_gpu_tensor_free(g->media.features);
    memset(&g->media, 0, sizeof(g->media));
    *tokens_out = NULL;
    const uint32_t n = h[7];
    // An MTP layer's rows are the session's own; DSpark's rings are optional.
    const ling31_payload_kind kind = h[8] ? L31_PAYLOAD_ROWS_AND_DRAFT : L31_PAYLOAD_ROWS;
    const bool draft_ok = ling31_is_33() ? h[12] <= n : h[8] == (g->mtp_drafts ? 1u : 0u) && h[12] == n;
#ifndef __APPLE__
    l33_draft_reset(g);
    l33_kv_reset(&g->kv);
#endif
    if (!g->ready || !n || n > g->ctx_cap || h[0] != DS4_SESSION_PAYLOAD_MAGIC ||
        h[1] != DS4_SESSION_PAYLOAD_VERSION || h[2] < n || h[2] > L31_CONTEXT || !h[3] || h[3] > h[2] ||
        h[4] != LING31_LAYERS || h[5] != ling31_payload_tag(g) || h[6] != (uint32_t)g->state_bytes ||
        h[8] > 1u || !draft_ok || h[9] != L31_KV_ROW || h[10] != LING31_MLA_LAYERS || h[11] != DS4_N_VOCAB ||
        *left != ling31_payload_body(g, n, kind)) {
        payload_set_err(err, errlen, "incompatible Ling-3.1 snapshot header or length");
        return 1;
    }
    // Cached rope keys carry the source context's static table.
    if (ling31_rope_factor(h[2]) != ling31_rope_factor(g->ctx_cap)) {
        payload_set_err(err, errlen, "session payload has a different Ling-3.1 YaRN factor");
        return 1;
    }
    int *tokens = malloc((size_t)n * sizeof(*tokens));
    uint8_t *buf = malloc(DS4_SESSION_IO_CHUNK);
    if (!tokens || !buf || !ds4_gpu_synchronize()) {
        free(tokens);
        free(buf);
        payload_set_err(err, errlen, "Ling-3.1 restore allocation or synchronization failed");
        return 1;
    }
    int rc = 0;
    for (uint32_t i = 0; !rc && i < n; i++) {
        uint32_t token = 0;
        rc = payload_read_u32(fp, &token, left, err, errlen);
        if (!rc && token >= DS4_N_VOCAB) { payload_set_err(err, errlen, "invalid Ling-3.1 snapshot token"); rc = 1; }
        tokens[i] = (int)token;
    }
    if (!rc) { rc = payload_read_bytes(fp, logits, (uint64_t)DS4_N_VOCAB * sizeof(float), left, err, errlen); }
    for (uint32_t i = 0; !rc && i < DS4_N_VOCAB; i++) {
        if (!isfinite(logits[i])) { payload_set_err(err, errlen, "invalid Ling-3.1 snapshot logits"); rc = 1; }
    }
    if (!rc) { rc = ling31_payload_state(&(l31_payload_io){L31_PAYLOAD_LOAD, fp, buf, left, err, errlen}, g, n, kind); }
    if (!rc && (*left || !ds4_gpu_tensor_write(g->logits, 0, logits, (uint64_t)DS4_N_VOCAB * sizeof(float)) ||
                !ds4_gpu_synchronize())) {
        payload_set_err(err, errlen, "Ling-3.1 restore finalization failed");
        rc = 1;
    }
    free(buf);
    if (rc) { free(tokens); return 1; }
    g->position = n;
    g->mtp_len = g->mtp_drafts ? n - 1u : 0u;
    g->dspark.low = kind == L31_PAYLOAD_ROWS_AND_DRAFT ? h[12] : n;
    g->dspark.high = n;
    g->kv.high = n;
    g->kv.filed = n / DS4_L33_POOL * DS4_L33_POOL;
    g->failed = false;
    *tokens_out = tokens;
    return 0;
}
