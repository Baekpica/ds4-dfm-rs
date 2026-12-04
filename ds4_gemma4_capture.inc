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
 *   - the graph has walked one direct step at this row width, so every lazy
 *     allocation the recording bakes is warm for the shape it records;
 *   - the split scratch is pinned for this bucket, so no step allocates;
 *   - no full-layer output probe is active: the probe reads back inside the
 *     forward and would void the capture.
 *
 * Failure policy (ds41's, kept): a capture that is voided or fails to
 * instantiate never runs a partial graph. The step that attempted it is
 * re-run by direct dispatch at the same position. The latches are per lane,
 * the way ds41 keeps n1_off and batch_off apart: a failed one-row capture
 * retires the decode graph, a failed verify capture retires the verify
 * graphs, and neither takes the other down. Each is per ds4_gemma4_graph,
 * never process-global.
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
    int off1;                       /* a one-row capture failed: decode walks direct */
    int offn;                       /* a verify-width capture failed: verifies walk direct */
    int landed;                     /* nextv holds the preceding replay's argmax */
} ds4_gemma4_capture;

/* The last captured step's argmax, read from the pinned landing with no
 * cudaMemcpy. 0 when this forward was not a captured one, so the caller falls
 * back to the device read. Declared here and called from
 * ds4_gemma4_session.inc (included before this file). */
static int gemma4_capture_argmax(const ds4_gemma4_graph *g, int32_t *next) {
    /* Only the step that just replayed may serve its landing: a direct
     * forward, a prefill head or a verify round leaves the pinned value
     * describing an earlier step. */
    if (!g || !g->capture || !g->capture->landed) { return 0; }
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

/* One direct step at this row width that a capture may follow. Counted per
 * width rather than per graph so a verify width is recorded only after its
 * own direct call built the lazy state it bakes; a one-row decode warm does
 * not stand in for a four-row verify (ds41's n_direct1 / n_direct_n). */
static void gemma4_capture_note_direct(ds4_gemma4_graph *g, uint32_t rows) {
    if (!g || rows > (uint32_t)G4_HEAD_ROWS) { return; }
    if (g->capture) { g->capture->landed = 0; }
    if (g->direct_rows[rows] != UINT32_MAX) { g->direct_rows[rows]++; }
}

/* Is this step recordable? Everything here is a fact about the request's
 * current state, so a negative answer never poisons a later step. */
static int gemma4_capture_ready(const ds4_gemma4_graph *g, uint32_t first, uint32_t rows) {
    if (ds4_gemma4_knob_no_graph()) { return 0; }
    if (!g || !g->ready || g->failed) { return 0; }
    /* The width bounds come first because the warm counter is indexed by it. */
    if (!rows || rows > (uint32_t)G4_HEAD_ROWS) { return 0; }
    /* The state is allocated on the first eligible step, so its absence is
     * not a reason to refuse one. A failed capture latches only its own lane:
     * a verify width walking direct must not cost the decode graph (ds41 keeps
     * n1_off and batch_off apart, ds4_ds41_graph.inc:73-76). */
    if (g->capture && (rows == 1u ? g->capture->off1 : g->capture->offn)) { return 0; }
    /* This width must have walked direct once: the recording bakes whatever
     * the lazy allocations and the routed MoE bind left behind, and a width's
     * first direct call is what builds them (ds41 requires n_direct_n[n]). */
    if (g->direct_rows[rows] == 0u) { return 0; }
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
     * kernels baked. The geometry is the widest the split path takes, not this
     * instance's `rows`: the buffer is process-wide and the drafter's own step
     * pins the same one, so a per-width pin made the two evict each other every
     * round and the smaller pin left a wide graph pointing into too little
     * buffer (measured: 3,421,184 against 1,118,464 floats). One geometry means
     * a pin taken by either side serves both, and the generation counter still
     * re-captures if a grow moves it. */
    ds4_gpu_g4_split_scratch_unpin();
    if (!ds4_gpu_g4_split_scratch_pin((uint32_t)G4_HEAD_ROWS, hi)) {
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
            /* Latch only the one-row lane: the verify graphs stay live. The
             * step never ran, so the caller re-runs it at the same position. */
            cap->off1 = 1;
            fprintf(stderr, "ds4: [gemma4-graph] capture failed: decode walks direct "
                "(verify keeps its graphs)\n");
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
    cap->landed = 1;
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
            /* Latch only the verify lane: the decode graph keeps replaying
             * (ds41's batch_off, ds4_ds41_graph.inc:373-375). */
            cap->offn = 1;
            fprintf(stderr, "ds4: [gemma4-graph] verify capture failed: verifies walk direct "
                "(the decode graph keeps running)\n");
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
    /* The capture only recorded the sequence; execute it once. A verify is
     * not a one-row decode landing, so the pinned row 0 must not answer a
     * later argmax. */
    if (!ds4_gpu_g4_graph_launch(cap->exec[n])) { return 0; }
    ds4_gpu_g4_graph_sync();
    cap->landed = 0;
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

/* One captured drafter step. `gemma4_mtp_step` is the longest uncaptured host
 * sequence in a draft round: four layers of ~35 launches over fixed tensors,
 * with nothing read back until the step's own argmax. Its inputs are the
 * round's fixed position (r->positions, written once per round) and the token
 * it consumes: r->draft_tokv for step 0, r->tokens[step] for the rest. Both
 * are graph contents, so an instance is keyed on the draft index and the
 * position bucket only, exactly like the trunk's.
 *
 * Two values the direct step computed from `pos` cannot be baked, because a
 * graph replays a whole bucket past the position it was recorded at:
 *   - the key range. The drafter stops one row short of its own query, which
 *     G4_KEYS_BEFORE_SELF states as a constant resolved against the device
 *     position (ds4_gemma4_plan.h), so a replay sees the same range the
 *     direct step would;
 *   - the split grid and the combine's shared memory. Those are sized once,
 *     from the bucket ceiling (`counts_at`), and a replayed row derives its
 *     own split bounds from the position it reads, which is the same rule the
 *     trunk's captured step uses (ds4_gemma4_capture.inc gemma4_capture_begin).
 *
 * Returns 1 when the step replayed and its token is in r->draft_nextv; 0 when
 * this step must walk direct. The sync is per step because each step's input
 * is the previous step's output; ds41 defers it only because its whole block
 * runs in one launch (ds4_ds41_draft.inc:465-475). A failed capture latches
 * the drafter to direct for the rest of the request; it never runs a partial
 * graph. */
static int gemma4_capture_draft_begin(ds4_gemma4_mtp_runtime *r,
        ds4_gemma4_graph *g, const ds4_model *m, const ds4_weights *w,
        const ds4_gemma4_mtp *b, uint32_t step);
static int gemma4_capture_draft_step(ds4_gemma4_mtp_runtime *r,
        ds4_gemma4_graph *g, const ds4_model *m, const ds4_weights *w,
        const ds4_gemma4_mtp *b, uint32_t step, int token, uint32_t pos, int *next) {
    if (ds4_gemma4_knob_no_graph()) { return 0; }
    if (!r || !g || !m || !w || !b || !next || !r->draft_nextv || !r->draft_tokv) { return 0; }
    if (r->draft_off || !g->ready || g->failed) { return 0; }
    if (step >= (uint32_t)G4_MTP_DRAFTS || pos < 1u) { return 0; }
    /* Warm-up ladder (ds41's gwarm, ds4_ds41_draft.inc:507-519): the shape must
     * have walked direct at this step and position bucket before its graph is
     * taken. That direct step is what builds the lazy allocations and binds the
     * routed tables the recorded body reads; recording first would bake
     * whatever the very first call happened to leave unbuilt. */
    const uint32_t bucket = pos / G4_GRAPH_BUCKET;
    if (r->draft_warm[step][bucket & 1u] == 0u) { return 0; }
    if (getenv("DS4_GEMMA4_ATTN_CMP") || getenv("DS4_GEMMA4_DEBUG") ||
        getenv("DS4_GEMMA4_HASH_LAYER") || getenv("DS4_GEMMA4_HASH_LAYERS") ||
        getenv("DS4_GEMMA4_VQ_VERIFY") || getenv("DS4_GEMMA4_MOE_PERSIST_VERIFY") ||
        getenv("DS4_GEMMA4_Q4_DECODE_VERIFY")) {
        return 0;
    }
    if (r->draft_exec[step] &&
        (pos < r->draft_lo[step] || pos > r->draft_hi[step] ||
         r->draft_gen[step] != ds4_gpu_g4_split_scratch_generation())) {
        /* The stream may still hold a launch of this instance; the sync is
         * cheap and this path is one per bucket. */
        ds4_gpu_g4_graph_sync();
        ds4_gpu_g4_graph_free(r->draft_exec[step]);
        r->draft_exec[step] = NULL;
    }
    /* Step 0's token is the round's host-fed input; steps 1..n read what their
     * predecessor's argmax wrote on the device, so they take no slot. The
     * pinned slot is filled here and again just before the launch, the way
     * ds41 fills p_tok[0] on every path (ds4_ds41_draft.inc:253-261, 410-415):
     * a graph bakes only the slot's ADDRESS, so the value must be this round's
     * token at replay time. */
    if (step == 0u) {
        r->draft_tokv[step] = (int32_t)token;
        __sync_synchronize();
    }
    /* A capture records and does not run, so the first use of an instance is a
     * capture followed by this replay: the landing is empty until the graph
     * executes, and the replay is what produces this step's token. */
    if (!r->draft_exec[step] && !gemma4_capture_draft_begin(r, g, m, w, b, step)) {
        r->draft_off = 1;
        fprintf(stderr, "ds4: [gemma4-graph] drafter capture failed: "
            "this request drafts direct\n");
        return 0;
    }
    /* The token node reads this step's pinned slot, so every replay stages the
     * round's token into it — before the launch, which is what the recorded
     * kernel needs (ds41: v41_draft_slots then v41_draft_put,
     * ds4_ds41_draft.inc:455). This runs on the capture path too, and must:
     * gemma4_capture_draft_begin records the body with a placeholder token, so
     * without this the first replay of every bucket consumed 0 and re-emitted
     * the input token (measured, 2K draft 2: target row 1 came back as 108 for
     * every round). */
    if (step == 0u) {
        r->draft_tokv[step] = (int32_t)token;
        __sync_synchronize();
        ds4_gpu_tensor *dst = ds4_gpu_tensor_view(r->tokens, 0, sizeof(int32_t));
        const bool ok = dst && ds4_gpu_tensor_write_zerocopy(dst, 0,
            r->draft_tokv + step, sizeof(int32_t));
        ds4_gpu_tensor_free(dst);
        if (!ok) { return 0; }
    }
    if (!ds4_gpu_g4_graph_launch(r->draft_exec[step])) { return 0; }
    /* Each draft step's input is the previous step's output, so a step's
     * result is ready when this returns: wait here, as the pre-capture loop
     * did. Deferring the sync is safe only for a body whose steps are
     * independent, which these are not (ds41 can defer because its whole
     * block runs in one launch, ds4_ds41_draft.inc:465-475). */
    ds4_gpu_g4_graph_sync();
    /* The instances are indexed by slot (r->tokens[step]), and the direct
     * path's gemma4_mtp_step advances the same counter; a captured step must
     * leave it where the next step expects it. */
    r->step_idx = step + 1u;
    /* The argmax is a device token; the step's caller and the verify both read
     * r->tokens, so the host stays out of the chain. */
    r->draft_replays++;
    const int32_t id = r->draft_nextv[0];
    if (id < 0 || (uint32_t)id >= DS4_N_VOCAB) { return 0; }
    *next = id;
    return 1;
}

/* Record one drafter step as a graph over its position bucket. Returns 0
 * without leaving a partial graph. The argmax lands in pinned memory so a
 * replay reads it with no cudaMemcpy, the same shape the trunk's verify uses.
 *
 * The recording runs the same body the replay does, over the slots the caller
 * has already filled (ds41 records its round the same way: v41_draft_slots
 * then v41_draft_gpu_round inside the capture, ds4_ds41_draft.inc:410-415,
 * 426-438). A capture's kernels never execute, so the values in the slots at
 * this moment only have to be legal; the caller re-fills them before the
 * replay that produces the step's token. */
static int gemma4_capture_draft_begin(ds4_gemma4_mtp_runtime *r,
        ds4_gemma4_graph *g, const ds4_model *m, const ds4_weights *w,
        const ds4_gemma4_mtp *b, uint32_t step) {
    uint32_t lo = 0, hi = 0;
    const uint32_t pos = r->g->position;
    gemma4_capture_span(g, pos, 1u, &lo, &hi);
    const double t0 = (double)clock() / (double)CLOCKS_PER_SEC;
    /* Pin the split scratch for the bucket's ceiling before the capture opens:
     * a grow inside the step would move a pointer the recorded kernels baked.
     * The geometry is the same one the trunk's capture asks for
     * (gemma4_capture_begin, G4_HEAD_ROWS at the ceiling), so a pin either side
     * takes serves both and neither evicts the other round to round. Unpin
     * first only so a wider bucket can grow; the generation counter re-captures
     * anything recorded against the old buffer. */
    ds4_gpu_g4_split_scratch_unpin();
    if (!ds4_gpu_g4_split_scratch_pin((uint32_t)G4_HEAD_ROWS, hi)) {
        fprintf(stderr, "ds4: [gemma4-graph] drafter split scratch pin failed for [%u, %u]\n",
            lo, hi);
        return 0;
    }
    if (!ds4_gpu_g4_graph_capture_begin(r->gvq)) { return 0; }
    const uint32_t step_before = r->step_idx;
    int next = 0;
    r->step_idx = step;
    /* The step's argmax lands in r->tokens[step + 1] on the device; the
     * zerocopy read is a recorded kernel, not a memcpy. */
    const bool ok = gemma4_mtp_step(r, m, w, b, 0, pos, hi, 1, &next) &&
        ds4_gpu_tensor_read_zerocopy(r->draft_nextv, r->tokens,
            (uint64_t)(step + 1u) * sizeof(int32_t), sizeof(int32_t)) != 0;
    r->step_idx = step_before;
    void *exec = ds4_gpu_g4_graph_capture_end();
    if (!ok || !exec) {
        ds4_gpu_g4_graph_free(exec);
        return 0;
    }
    r->draft_exec[step] = exec;
    r->draft_lo[step] = lo;
    r->draft_hi[step] = hi;
    r->draft_gen[step] = ds4_gpu_g4_split_scratch_generation();
    r->draft_captures++;
    fprintf(stderr, "ds4: [gemma4-graph] drafter step %u captured: bucket [%u, %u] (%.1f ms)\n",
        step, lo, hi, ((double)clock() / (double)CLOCKS_PER_SEC - t0) * 1e3);
    return 1;
}

#endif
