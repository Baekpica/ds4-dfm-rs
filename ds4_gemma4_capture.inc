/* ds4_gemma4_capture.inc — Gemma-4's decode-step capture orchestration.
 *
 * The family's counterpart of ds4_ds41_graph.inc: when a step is eligible,
 * which regime a step belongs to, and how a step is accounted. The CUDA
 * primitives live in cuda/gemma4_graph.cuh; this file never touches a graph
 * handle directly.
 *
 * One regime is one position bucket (G4_GRAPH_BUCKET = 1,024 positions) at one
 * row width. Inside a bucket the split-K grid and the combine's shared memory
 * are fixed, because the attention launch is sized from the bucket's ceiling
 * and each row reads its own position on the device (G4_POS_DEVICE). Crossing
 * a bucket boundary re-captures, so a long decode pays one capture per 1,024
 * tokens.
 *
 * Eligibility, all request-local:
 *   - the kill switch is off (DS4_GEMMA4_NO_GRAPH=1 runs every step direct);
 *   - the graph has walked one direct one-row step, so the persistent MoE
 *     tables, the q8-down scratch and the split scratch are warm;
 *   - the split scratch is pinned for this bucket, so no step allocates;
 *   - no full-layer output probe is active: the probe reads back inside the
 *     forward and would void the capture.
 *
 * Failure policy (ds41's, kept): a capture that is voided or fails to
 * instantiate never runs a partial graph. The step that attempted it is
 * re-run by direct dispatch at the same position, and a failed one-row
 * capture latches this graph to direct for the rest of the request. The latch
 * is per ds4_gemma4_graph, never process-global.
 *
 * Included from ds4.c after ds4_gemma4_graph.inc, in the same translation
 * unit: it calls that file's statics (gemma4_forward, the upload flag) and the
 * family's GPU entry points. */
#ifndef DS4_GEMMA4_CAPTURE_INC
#define DS4_GEMMA4_CAPTURE_INC

/* The position bucket a captured step is keyed on. The device side declares
 * the same width in ds4_gemma4_gpu.cuh; a capture crosses it only by
 * re-capturing, so the host must agree with the split scratch's sizing. */
#ifndef G4_GRAPH_BUCKET
#define G4_GRAPH_BUCKET 1024u
#endif

/* Rolled up at graph teardown: steps replayed, captures taken, and the host
 * time the capture itself cost (it is paid once per bucket, not per token). */
typedef struct ds4_gemma4_capture {
    void *exec[G4_HEAD_ROWS + 1];   /* one instance per row width; [0] unused */
    uint32_t lo[G4_HEAD_ROWS + 1];  /* the bucket this instance covers */
    uint32_t hi[G4_HEAD_ROWS + 1];  /* its last replayable position */
    uint64_t gen[G4_HEAD_ROWS + 1]; /* split-scratch generation at capture */
    int32_t *tokv;                  /* pinned [rows]: the zero-copy token upload's source */
    uint32_t *posv;                 /* pinned [rows]: positions, same upload path */
    int32_t *nextv;                 /* pinned [G4_HEAD_ROWS]: the argmax landing, one per verify row */
    uint32_t steps;                 /* replayed steps */
    uint32_t vsteps;                /* of those, verify-width steps */
    uint32_t captures;              /* instances captured (incl. re-captures) */
    double t_capture;               /* cumulative host time spent capturing */
    int off;                        /* a capture failed: this graph walks direct */
} ds4_gemma4_capture;

/* The last captured step's argmax, read from the pinned landing with no
 * cudaMemcpy. 0 when this forward was not a captured one, so the caller falls
 * back to the device read. Declared here and called from
 * ds4_gemma4_session.inc (included before this file). */
static int gemma4_capture_argmax(const ds4_gemma4_graph *g, int32_t *next) {
    if (!g || !g->capture) { return 0; }
    const int32_t id = g->capture->nextv[0];
    if (id < 0 || (uint32_t)id >= DS4_N_VOCAB) { return 0; }
    *next = id;
    return 1;
}

/* The capture's log, one line at teardown. Nothing is printed per step. */
static void gemma4_capture_free(struct ds4_gemma4_graph *g) {
    ds4_gemma4_capture *cap = g ? g->capture : NULL;
    if (!g) { return; }
    if (cap) {
        for (uint32_t rows = 1u; rows <= G4_HEAD_ROWS; rows++) {
            ds4_gpu_g4_graph_free(cap->exec[rows]);
            cap->exec[rows] = NULL;
        }
        if (cap->steps || cap->vsteps || cap->captures) {
            fprintf(stderr, "ds4: [gemma4-graph] replayed %u decode and %u verify steps "
                "in %u captures, capture host time %.1f ms\n",
                cap->steps, cap->vsteps, cap->captures, cap->t_capture * 1e3);
        }
        ds4_gpu_host_free(cap->tokv);
        ds4_gpu_host_free(cap->posv);
        ds4_gpu_host_free(cap->nextv);
        free(cap);
        g->capture = NULL;
    }
    /* The scratch is process-wide: release the pin so an eager caller can grow
     * it again after this graph is gone. */
    ds4_gpu_g4_split_scratch_unpin();
}

static ds4_gemma4_capture *gemma4_capture_alloc(ds4_gemma4_graph *g) {
    if (g->capture) { return g->capture; }
    ds4_gemma4_capture *cap = (ds4_gemma4_capture *)calloc(1, sizeof(*cap));
    if (!cap) { return NULL; }
    cap->tokv = (int32_t *)ds4_gpu_host_alloc((uint64_t)G4_HEAD_ROWS * sizeof(int32_t));
    cap->posv = (uint32_t *)ds4_gpu_host_alloc((uint64_t)G4_HEAD_ROWS * sizeof(uint32_t));
    cap->nextv = (int32_t *)ds4_gpu_host_alloc((uint64_t)G4_HEAD_ROWS * sizeof(int32_t));
    if (!cap->tokv || !cap->posv || !cap->nextv) {
        if (cap->tokv) { ds4_gpu_host_free(cap->tokv); }
        if (cap->posv) { ds4_gpu_host_free(cap->posv); }
        if (cap->nextv) { ds4_gpu_host_free(cap->nextv); }
        free(cap);
        return NULL;
    }
    g->capture = cap;
    return cap;
}

/* The bucket a position belongs to, and the last position the capture can
 * replay: the bucket's ceiling, clamped so `rows - 1` extra rows still fit
 * the context. */
static void gemma4_capture_span(const ds4_gemma4_graph *g, uint32_t first,
        uint32_t rows, uint32_t *lo, uint32_t *hi) {
    const uint32_t base = (first / G4_GRAPH_BUCKET) * G4_GRAPH_BUCKET;
    uint32_t last = base + G4_GRAPH_BUCKET - 1u;
    if (last + rows > g->ctx) { last = g->ctx - rows; }
    *lo = base;
    *hi = last;
}

/* One direct one-row decode step that a capture may follow. Counted here
 * rather than in the session so the ladder stays in one place: the capture
 * records only what the direct forward has already run, so the persistent MoE
 * bind, the q8-down scratch and the split scratch are all warm. */
static void gemma4_capture_note_direct(ds4_gemma4_graph *g) {
    if (!g || g->direct_steps == UINT32_MAX) { return; }
    g->direct_steps++;
}

/* Is this step recordable? Everything here is a fact about the request's
 * current state, so a negative answer never poisons a later step. */
static int gemma4_capture_ready(const ds4_gemma4_graph *g, uint32_t first, uint32_t rows) {
    if (ds4_gemma4_knob_no_graph()) { return 0; }
    if (!g || !g->ready || g->failed) { return 0; }
    /* The state is allocated on the first eligible step, so its absence is
     * not a reason to refuse one. */
    if (g->capture && g->capture->off) { return 0; }
    if (g->direct_steps == 0u) { return 0; }
    /* A readback probe inside the forward is a synchronous call: it would void
     * every capture on this thread, so the probe keeps the run direct. */
    if (getenv("DS4_GEMMA4_ATTN_CMP") || getenv("DS4_GEMMA4_DEBUG") ||
        getenv("DS4_GEMMA4_HASH_LAYER") || getenv("DS4_GEMMA4_HASH_LAYERS") ||
        getenv("DS4_GEMMA4_VQ_VERIFY") || getenv("DS4_GEMMA4_MOE_PERSIST_VERIFY") ||
        getenv("DS4_GEMMA4_Q4_DECODE_VERIFY")) {
        return 0;
    }
    /* The routed MoE must run its persistent kernel for every layer. The first
     * bind of a layer uploads its table with a blocking H2D copy, and the
     * grouped and staging fallbacks read the routes on the host; either voids
     * the capture. A bound layer count below G4_LAYERS therefore means this
     * step's lane is not recordable yet, and it walks direct. */
    if (ds4_gpu_g4_moe_persist_bound(g->moe) != (uint32_t)G4_LAYERS) { return 0; }
    /* The same bounds gemma4_forward enforces: the row count is capped by the
     * activation width, the position by the context. */
    if (!rows || rows > (uint32_t)G4_HEAD_ROWS) { return 0; }
    if (first + rows > g->ctx) { return 0; }
    if (rows > g->rows) { return 0; }
    return 1;
}

/* Capture one instance for (rows, bucket holding `first`), or report that this
 * width walks direct. Never leaves a partial graph: a voided capture returns 0
 * and no instance.
 *
 * Two shapes are recorded, distinguished by `verify`:
 *   - NULL: the one-row decode step. `tokens` is copied into the pinned buffer
 *     and the recorded upload reads it; the body ends with the tied head and
 *     its argmax, which the body itself issues when want_logits is true.
 *   - non-NULL: the MTP verify block. `tok_dev` holds the drafter's candidate
 *     rows on the device, so the recorded upload is a D2D copy, and the body
 *     is entered logits-free exactly as the direct verify does; the fused
 *     `verify`-row head and its argmax are this function's, because a captured
 *     step cannot return to the host between the body and the head.
 * Positions always come from the host: they are a function of the bucket. */
static int gemma4_capture_begin(ds4_gemma4_capture *cap, ds4_gemma4_graph *g,
        ds4_model *m, ds4_weights *w, const uint32_t *tokens,
        const ds4_gpu_tensor *tok_dev, ds4_gpu_tensor *verify,
        ds4_gpu_tensor *next, uint32_t rows,
        uint32_t first, uint32_t want_logits) {
    uint32_t lo = 0, hi = 0;
    gemma4_capture_span(g, first, rows, &lo, &hi);
    /* The body advances host position and high while recording, and a failed
     * capture must leave both where the caller's direct step expects them. */
    const uint32_t pos_before = g->position;
    const uint32_t high_before = g->high;
    const double t0 = (double)clock() / (double)CLOCKS_PER_SEC;
    /* Size and pin the split scratch for the bucket's ceiling before the
     * capture opens: a grow inside the step would move a pointer the recorded
     * kernels baked. Unpin first: a re-capture into a wider bucket needs a
     * larger buffer, and a pin held from the previous bucket refuses the grow
     * (ds4_gemma4_gpu.cuh g4_split_scratch). The instance this replaces is
     * already freed, so nothing recorded still points into it. */
    ds4_gpu_g4_split_scratch_unpin();
    if (!ds4_gpu_g4_split_scratch_pin(rows, hi)) {
        fprintf(stderr, "ds4: [gemma4-graph] split scratch pin failed for [%u, %u]\n", lo, hi);
        return 0;
    }
    /* The uploads are recorded, so they must be stable across replays: a
     * pinned host buffer for the host-fed row, a D2D copy from the drafter's
     * token tensor for the verify block. */
    for (uint32_t r = 0; r < rows; r++) {
        cap->tokv[r] = tokens ? (int32_t)tokens[r] : 0;
        cap->posv[r] = first + r;
    }
    __sync_synchronize();
    if (!ds4_gpu_g4_graph_capture_begin(g->gvq)) { return 0; }
    const int tok_ok = tok_dev
        ? ds4_gpu_tensor_copy(g->tokens, 0, tok_dev, 0, (uint64_t)rows * sizeof(int32_t)) != 0
        : ds4_gpu_tensor_write_zerocopy(g->tokens, 0, cap->tokv, (uint64_t)rows * sizeof(int32_t)) != 0;
    if (!tok_ok ||
        !ds4_gpu_tensor_write_zerocopy(g->positions, 0, cap->posv, (uint64_t)rows * sizeof(uint32_t))) {
        void *discard = ds4_gpu_g4_graph_capture_end();
        ds4_gpu_g4_graph_free(discard);
        return 0;
    }
    /* counts_at = hi: every position-dependent grid is sized for the bucket's
     * ceiling, and the kernels read the row's real position on the device.
     * The body is entered directly: the token/position upload above is the
     * zero-copy kernel, and gemma4_forward's own upload is a blocking memcpy
     * that would void the capture. */
    if (first + rows > g->high) { g->high = first + rows; }
    int ok = gemma4_forward_body(g, m, w, rows, first, want_logits != 0u, hi);
    /* The verify shape's head: the trunk's tied table, one fused pass, and
     * the per-row argmax. Identical to gemma4_mtp_verify's own sequence
     * (ds4_gemma4_mtp.inc), including its destination: the ids land in the
     * runtime's own `next` tensor, which is what the commit reads. */
    ds4_gpu_tensor *ids = g->next;
    if (ok && verify) {
        ids = next ? next : g->next;
        ok = ds4_gpu_g4_head_rows(g->gvq, verify, gemma4_index(m, w->token_embd),
                g->norm, rows, G4_SOFTCAP) != 0 &&
            ds4_gpu_argmax_rows_tensor(ids, verify, G4_VOCAB, rows) != 0;
    }
    /* Land the ids in pinned memory inside the graph: the host reads them
     * after the sync with no cudaMemcpy. A verify block lands one id per row,
     * a decode step one. */
    const int landed = ok &&
        ds4_gpu_tensor_read_zerocopy(cap->nextv, ids, 0,
            (uint64_t)rows * sizeof(int32_t)) != 0;
    void *exec = ds4_gpu_g4_graph_capture_end();
    if (!ok || !landed || !exec) {
        ds4_gpu_g4_graph_free(exec);
        g->position = pos_before;
        g->high = high_before;
        return 0;
    }
    if (cap->exec[rows]) { ds4_gpu_g4_graph_free(cap->exec[rows]); }
    cap->exec[rows] = exec;
    cap->lo[rows] = lo;
    cap->hi[rows] = hi;
    cap->gen[rows] = ds4_gpu_g4_split_scratch_generation();
    cap->captures++;
    cap->t_capture += (double)clock() / (double)CLOCKS_PER_SEC - t0;
    fprintf(stderr, "ds4: [gemma4-graph] %u-row step captured: bucket [%u, %u]\n", rows, lo, hi);
    return 1;
}

/* One captured one-row decode step. The caller has a valid checkpoint and a
 * token; this advances g->position and leaves the frontier in `next` exactly
 * as a direct forward would. Returns 0 when the step cannot be captured or
 * replayed, so the caller runs the direct forward for this position. */
static int gemma4_capture_step(ds4_gemma4_graph *g, ds4_model *m, ds4_weights *w,
        int token, int *next) {
    if (!gemma4_capture_ready(g, g->position, 1u)) { return 0; }
    ds4_gemma4_capture *cap = gemma4_capture_alloc(g);
    if (!cap) { return 0; }
    const uint32_t first = g->position;
    if (cap->exec[1] &&
        (first < cap->lo[1] || first > cap->hi[1] ||
         cap->gen[1] != ds4_gpu_g4_split_scratch_generation())) {
        ds4_gpu_g4_graph_free(cap->exec[1]);
        cap->exec[1] = NULL;
    }
    if (!cap->exec[1]) {
        const uint32_t ids[1] = {(uint32_t)token};
        if (!gemma4_capture_begin(cap, g, m, w, ids, NULL, NULL, NULL,
                1u, first, 1)) {
            /* Latch this request to direct. The step never ran, so the caller
             * re-runs it at the same position. */
            cap->off = 1;
            fprintf(stderr, "ds4: [gemma4-graph] capture failed: this request walks direct\n");
            return 0;
        }
        /* The capture recorded this step but did not execute it, and the
         * upload it recorded reads the pinned token set above. Replay it now:
         * the landing holds nothing until the graph runs once, and a stale
         * landing is a wrong token, not a slow one. */
    } else {
        cap->tokv[0] = (int32_t)token;
        cap->posv[0] = first;
        __sync_synchronize();
        if (!ds4_gpu_tensor_write_zerocopy(g->tokens, 0, cap->tokv, sizeof(int32_t)) ||
            !ds4_gpu_tensor_write_zerocopy(g->positions, 0, cap->posv, sizeof(uint32_t))) {
            return 0;
        }
    }
    if (!ds4_gpu_g4_graph_launch(cap->exec[1])) { return 0; }
    ds4_gpu_g4_graph_sync();
    *next = cap->nextv[0];
    if (*next < 0 || (uint32_t)*next >= DS4_N_VOCAB) { return 0; }
    g->position = first + 1u;
    if (g->position > g->high) { g->high = g->position; }
    if (g->mtp) { g->mtp->hidden_valid = true; }
    g->logits_src = g->logits;
    g->logits_src_off = 0;
    g->host_logits_valid = false;
    g->last_argmax = *next;
    cap->steps++;
    return 1;
}

/* One captured MTP verify step: the trunk body over the drafter's `n`-row
 * candidate block, then the fused tied-table head and the per-row argmax ---
 * the same sequence gemma4_mtp_verify runs directly, recorded as one graph.
 * `tok_dev` is the drafter's device token tensor (r->tokens), so the recorded
 * upload is a D2D copy; `verify` is the head's `n`-row output buffer and
 * `target` receives the `n` row ids from the pinned landing.
 *
 * The body is entered logits-free, exactly as the direct verify does, so the
 * frontier state it writes (g->position, g->high) is the same. A 0 return
 * means this round was not captured (or the replay failed its range check),
 * and the caller must run the whole direct sequence at the same position. */
static int gemma4_capture_verify_step(ds4_gemma4_graph *g, ds4_model *m,
        ds4_weights *w, const ds4_gpu_tensor *tok_dev, ds4_gpu_tensor *verify,
        ds4_gpu_tensor *next, uint32_t n, uint32_t pos, int32_t *target) {
    if (n < 1u || n > (uint32_t)G4_HEAD_ROWS) { return 0; }
    if (!gemma4_capture_ready(g, pos, n)) { return 0; }
    ds4_gemma4_capture *cap = gemma4_capture_alloc(g);
    if (!cap) { return 0; }
    const uint32_t first = pos;
    if (cap->exec[n] &&
        (first < cap->lo[n] || first > cap->hi[n] ||
         cap->gen[n] != ds4_gpu_g4_split_scratch_generation())) {
        ds4_gpu_g4_graph_free(cap->exec[n]);
        cap->exec[n] = NULL;
    }
    if (!cap->exec[n]) {
        if (!gemma4_capture_begin(cap, g, m, w, NULL, tok_dev, verify, next,
                n, first, 0)) {
            cap->off = 1;
            fprintf(stderr, "ds4: [gemma4-graph] verify capture failed: this request walks direct\n");
            return 0;
        }
    } else {
        /* The candidate block moved: re-stage it for this round. The tokens
         * live on the device, so this copy sits on the capture stream and
         * orders ahead of the graph's first node. */
        for (uint32_t r = 0; r < n; r++) { cap->posv[r] = first + r; }
        __sync_synchronize();
        if (!ds4_gpu_tensor_copy(g->tokens, 0, tok_dev, 0, (uint64_t)n * sizeof(int32_t)) ||
            !ds4_gpu_tensor_write_zerocopy(g->positions, 0, cap->posv,
                (uint64_t)n * sizeof(uint32_t))) {
            return 0;
        }
    }
    /* The capture only recorded the sequence; execute it once. */
    if (!ds4_gpu_g4_graph_launch(cap->exec[n])) { return 0; }
    ds4_gpu_g4_graph_sync();
    for (uint32_t r = 0; r < n; r++) {
        if (cap->nextv[r] < 0 || (uint32_t)cap->nextv[r] >= DS4_N_VOCAB) { return 0; }
        target[r] = cap->nextv[r];
    }
    g->position = first + n;
    if (g->position > g->high) { g->high = g->position; }
    /* The body was logits-free, so the previous frontier no longer describes
     * this forward; commit republishes `logits_src` for the kept row. */
    g->logits_src = NULL;
    g->logits_src_off = 0;
    g->last_argmax = -1;
    g->host_logits_valid = false;
    cap->vsteps++;
    return 1;
}

#endif
