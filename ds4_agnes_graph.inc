/* Agnes-3.1-Pro's passes: Qwen4Exp's blocks on their own kernels
 * (cuda/agnes_*.cuh), at every width and for the rows of several sessions.
 *
 * Between two blocks a visit adds the output of the last, ws->block in BF16,
 * to the four FP16 streams and leaves the input of the next, BF16 rows in
 * ws->x and S8 tiles in ws->codes. Only the n-gram block between blocks 0 and
 * 1 reads and writes the streams themselves, a slice in F32 at a time. */

static void agnes_ws_free(ds4_agnes_ws *ws) {
    ds4_gpu_tensor *const all[] = {
        ws->qkv, ws->z, ws->b, ws->log_decay, ws->index, ws->q, ws->k, ws->v,
        ws->rows, ws->ids, ws->weights, ws->logits, ws->gate, ws->up, ws->shared,
        ws->room, ws->f32, ws->block, ws->inner, ws->codes, ws->x, ws->injection,
        ws->streams};
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        ds4_gpu_tensor_free(all[i]);
    }
    free(ws->embedding);
    memset(ws, 0, sizeof(*ws));
}

typedef struct {
    ds4_gpu_tensor **at;
    uint32_t row;                                 // bytes
} agnes_view;

// Lays the tensors of one use of ws->room out behind each other.
static bool agnes_lay(ds4_agnes_ws *ws, const agnes_view *views, uint32_t n) {
    uint64_t at = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t bytes = (uint64_t)ws->cap * views[i].row;
        *views[i].at = ds4_gpu_tensor_view(ws->room, at, bytes);
        if (!*views[i].at) { return false; }
        at += align_up(bytes, DS4_AGNES_ALIGN);
    }
    return true;
}

static bool agnes_ws_alloc(ds4_agnes_ws *ws, uint32_t cap) {
    enum { BF16 = 2, F32 = 4 };
    const uint32_t hidden = DS4_N_EMBD, inner = DS4_N_HEAD * DS4_N_HEAD_DIM;
    const uint32_t index = (DS4_N_INDEXER_HEAD + 1u) * DS4_N_INDEXER_HEAD_DIM;
    const uint32_t kv = DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    const uint32_t heads = QWEN4EXP_GDN_VALUE_HEADS;
    const uint32_t qkv = (2u * QWEN4EXP_GDN_KEY_HEADS + heads) * QWEN4EXP_GDN_HEAD;
    const uint64_t rows = cap;

    memset(ws, 0, sizeof(*ws));
    ws->cap = cap;
    ws->embedding = xmalloc((size_t)(rows * hidden * sizeof(uint16_t)));
    ws->streams = ds4_gpu_tensor_alloc(ds4_agnes_streams_bytes(cap));
    ws->injection = ds4_gpu_tensor_alloc(rows * DS4_N_HC * F32);
    ws->x = ds4_gpu_tensor_alloc(rows * hidden * BF16);
    ws->codes = ds4_gpu_tensor_alloc(ds4_agnes_codes_bytes(hidden, cap));
    ws->inner = ds4_gpu_tensor_alloc(ds4_agnes_codes_bytes(inner, cap));
    ws->block = ds4_gpu_tensor_alloc(rows * hidden * BF16);
    ws->f32 = ds4_gpu_tensor_alloc((uint64_t)DS4_AGNES_NGRAM_ROWS * DS4_N_HC * hidden * F32);
    ws->room = ds4_gpu_tensor_alloc(rows * DS4_AGNES_ROOM_ROW + DS4_AGNES_VIEWS * DS4_AGNES_ALIGN);
    const agnes_view gdn[] = {
        {&ws->qkv, qkv * BF16}, {&ws->z, heads * QWEN4EXP_GDN_HEAD * BF16},
        {&ws->b, heads * F32}, {&ws->log_decay, heads * F32}};
    const agnes_view qsa[] = {
        {&ws->index, index * BF16}, {&ws->q, 2u * inner * BF16},
        {&ws->k, kv * BF16}, {&ws->v, kv * BF16}};
    const agnes_view moe[] = {
        {&ws->rows, DS4_AGNES_ROWS_BYTES}, {&ws->ids, DS4_N_EXPERT_USED * sizeof(int32_t)},
        {&ws->weights, DS4_N_EXPERT_USED * F32}, {&ws->logits, DS4_N_EXPERT * F32},
        {&ws->gate, DS4_N_FF_SHEXP * BF16}, {&ws->up, DS4_N_FF_SHEXP * BF16},
        {&ws->shared, hidden * BF16}};
    if (ws->streams && ws->injection && ws->x && ws->codes && ws->inner &&
        ws->block && ws->f32 && ws->room &&
        agnes_lay(ws, gdn, sizeof(gdn) / sizeof(gdn[0])) &&
        agnes_lay(ws, qsa, sizeof(qsa) / sizeof(qsa[0])) &&
        agnes_lay(ws, moe, sizeof(moe) / sizeof(moe[0]))) {
        return true;
    }
    agnes_ws_free(ws);
    return false;
}

// The table stays in the mapped file; F32 rows for what images replace.
static bool agnes_gather(ds4_agnes_ws *ws, ds4_gpu_tensor *out,
                         const ds4_model *model, const ds4_weights *weights,
                         const int *tokens, uint32_t rows) {
    const uint64_t row = (uint64_t)DS4_N_EMBD * sizeof(uint16_t);
    const uint8_t *table = tensor_data(model, weights->token_embd);
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    for (uint32_t r = 0; r < rows; r++) {
        if (tokens[r] < 0 || (uint32_t)tokens[r] >= DS4_N_VOCAB) { return false; }
    }
    for (uint32_t r = 0; rows > 1u && r < rows; r++) {
        const uintptr_t at = (uintptr_t)(table + (uint64_t)tokens[r] * row);
        const uintptr_t first = at / page * page;
        (void)madvise((void *)first, at + row - first, MADV_WILLNEED);
    }
    for (uint32_t r = 0; r < rows; r++) {
        memcpy((uint8_t *)ws->embedding + r * row, table + (uint64_t)tokens[r] * row, row);
    }
    return ds4_gpu_tensor_write(out, 0, ws->embedding, rows * row) != 0;
}

static bool agnes_embed(ds4_agnes_ws *ws, ds4_gpu_tensor *out,
                        const ds4_model *model, const ds4_weights *weights,
                        const int *tokens, uint32_t rows) {
    return agnes_gather(ws, ws->x, model, weights, tokens, rows) &&
           ds4_gpu_qwen4exp_bf16_to_f32_tensor(out, ws->x, (uint64_t)rows * DS4_N_EMBD);
}

// Rows of one session in a pass.
typedef struct {
    ds4_qwen_gpu_graph *graph;
    ds4_agnes_run run;
} agnes_lane;

typedef struct {
    ds4_agnes_ws *ws;
    const ds4_model *model;
    const agnes_lane *lane;
    uint32_t lanes, rows;
    ds4_agnes_state then;                         // LOOK: a trial of one session's drafts
} agnes_pass;

// A lane's rows, or those ahead of its mark and the rest.
static uint32_t agnes_parts(const agnes_lane *lane, ds4_agnes_run part[2]) {
    const uint32_t row = lane->graph->mark.row;
    const ds4_agnes_run run = lane->run;
    part[0] = run;
    if (row == 0u) { return 1u; }
    part[0].rows = row;
    part[1] = (ds4_agnes_run){run.first + row, run.rows - row, run.pos0 + row};
    return 2u;
}

static bool agnes_mark_state(ds4_agnes_mark *m, const ds4_gpu_tensor *state,
                             uint64_t bytes) {
    const uint64_t at = m->next;
    m->next += bytes;
    return ds4_gpu_tensor_copy(m->slab, at, state, 0, bytes) != 0;
}

static bool agnes_visit(const agnes_pass *p, const ds4_qwen_hc_weights *w,
                        const ds4_gpu_tensor *y, uint32_t first, uint32_t rows) {
    ds4_agnes_ws *ws = p->ws;
    return ds4_gpu_agnes_visit(ws->streams, y, ws->injection, ws->x, ws->codes,
                               w->packed, first, rows, DS4_RMS_EPS) != 0;
}

static ds4_agnes_product agnes_product(ds4_gpu_tensor *out, const ds4_tensor *w) {
    const ds4_agnes_product p = {
        out, {w->abs_offset, (uint32_t)w->dim[0], (uint32_t)w->dim[1]}};
    return p;
}

static bool agnes_project(const agnes_pass *p, const ds4_agnes_product *products,
                          uint32_t n, const ds4_gpu_tensor *codes) {
    return ds4_gpu_agnes_project(products, n, DS4_AGNES_BF16, p->model->map,
                                 codes, p->rows) != 0;
}

static bool agnes_bf16_matmul(const agnes_pass *p, ds4_gpu_tensor *out,
                              const ds4_tensor *w) {
    if (p->rows <= DS4_AGNES_FEW) {
        const ds4_agnes_product product = agnes_product(out, w);
        return ds4_gpu_agnes_project_bf16(&product, p->model->map, p->ws->x,
                                          p->rows) != 0;
    }
    return ds4_gpu_matmul_bf16_input_tensor(
               out, p->model->map, p->model->size, w->abs_offset, w->dim[0],
               w->dim[1], p->ws->x, p->rows) != 0;
}

static bool agnes_gates(const agnes_pass *p, ds4_gpu_tensor *b,
                        ds4_gpu_tensor *log_decay,
                        const ds4_qwen_linear_attention_weights *w) {
    ds4_agnes_ws *ws = p->ws;
    const ds4_agnes_gates gates = {w->in_a->abs_offset, w->in_b->abs_offset,
                                   w->a_log->abs_offset, w->dt_bias->abs_offset};
    if (p->rows <= DS4_AGNES_FEW) {
        return ds4_gpu_agnes_controls(b, log_decay, ws->x, p->model->map,
                                      &gates, p->rows) != 0;
    }
    return agnes_bf16_matmul(p, b, w->in_b) &&
           agnes_bf16_matmul(p, log_decay, w->in_a) &&
           ds4_gpu_qwen4exp_gdn_controls_tensor(
               b, log_decay, b, log_decay, p->model->map,
               p->model->size, gates.a_log, gates.dt_bias, p->rows,
               QWEN4EXP_GDN_VALUE_HEADS) != 0;
}

static bool agnes_gdn(const agnes_pass *p, uint32_t il,
                      const ds4_qwen_linear_attention_weights *w) {
    ds4_agnes_ws *ws = p->ws;
    const ds4_agnes_drafts *d = &p->lane->graph->drafts;
    const bool looks = p->then == DS4_AGNES_LOOK;  // its rows stay, to advance the state by those that match
    ds4_gpu_tensor *qkv = looks ? d->qkv[il] : ws->qkv;
    ds4_gpu_tensor *b = looks ? d->b[il] : ws->b;
    ds4_gpu_tensor *log_decay = looks ? d->log_decay[il] : ws->log_decay;
    const ds4_agnes_product in[] = {agnes_product(qkv, w->qkv),
                                    agnes_product(ws->z, w->z)};
    const ds4_agnes_product out = agnes_product(ws->block, w->out);
    if (!agnes_project(p, in, 2u, ws->codes) || !agnes_gates(p, b, log_decay, w)) {
        return false;
    }
    for (uint32_t i = 0; i < p->lanes; i++) {
        ds4_qwen_gpu_graph *graph = p->lane[i].graph;
        const ds4_qwen_gdn_state *state = &graph->gdn_state[il];
        ds4_agnes_run part[2];
        const uint32_t parts = agnes_parts(&p->lane[i], part);
        for (uint32_t k = 0; k < parts; k++) {
            if ((k && (!agnes_mark_state(&graph->mark, state->conv,
                                         ds4_gpu_tensor_bytes(state->conv)) ||
                       !agnes_mark_state(&graph->mark, state->recurrent,
                                         ds4_gpu_tensor_bytes(state->recurrent)))) ||
                !ds4_gpu_agnes_gdn(ws->inner, state->recurrent, state->conv,
                                   qkv, ws->z, b, log_decay,
                                   p->model->map, w->conv->abs_offset,
                                   w->norm->abs_offset, &part[k],
                                   DS4_RMS_EPS, p->then)) {
                return false;
            }
        }
    }
    return agnes_project(p, &out, 1u, ws->inner);
}

static ds4_agnes_history agnes_history_of(const ds4_qwen_qsa_state *state) {
    const ds4_agnes_history history = {
        state->k_cache, state->v_cache, state->kv_exps, state->pooled_index,
        state->index_scales, state->raw_index, state->context_cap};
    return history;
}

// A block's index projection; that of a trial stays like its GDN rows.
static ds4_gpu_tensor *agnes_index_rows(const agnes_pass *p, uint32_t il) {
    return p->then == DS4_AGNES_LOOK ? p->lane->graph->drafts.index[il] : p->ws->index;
}

static bool agnes_attend(const agnes_pass *p, const agnes_lane *lane,
                         uint32_t il, const ds4_qwen_qsa_weights *w) {
    const ds4_agnes_ws *ws = p->ws;
    ds4_qwen_gpu_graph *graph = lane->graph;
    ds4_qwen_qsa_state *state = &graph->qsa_state[il];
    const ds4_agnes_history history = agnes_history_of(state);
    const ds4_agnes_projections projected = {agnes_index_rows(p, il), ws->q,
                                             ws->k, ws->v};
    const ds4_agnes_norms norms = {
        w->index_q_norm->abs_offset, w->index_k_norm->abs_offset,
        w->q_norm->abs_offset, w->k_norm->abs_offset};
    const ds4_agnes_rope rope = {
        graph->mrope_active ? graph->mrope_positions : NULL, DS4_ROPE_FREQ_BASE,
        qwen4exp_yarn_factor_for_context(state->context_cap),
        (uint32_t)DS4_ROPE_ORIG_CTX};
    const ds4_agnes_run *run = &lane->run;
    ds4_agnes_run part[2];
    const bool marked = agnes_parts(lane, part) > 1u;

    if (run->pos0 != state->length ||
        !qwen4exp_qsa_state_ensure(state, run->pos0, run->rows) ||
        !ds4_gpu_agnes_attend(ws->inner, &history, &projected, p->model->map,
                              &norms, &rope, run, DS4_RMS_EPS,
                              marked ? DS4_AGNES_LOOK : p->then) ||
        (marked && (!ds4_gpu_agnes_open(&history, projected.index, &part[0]) ||
                    !agnes_mark_state(&graph->mark, state->raw_index,
                                      qwen4exp_raw_tail_bytes(state)) ||
                    !ds4_gpu_agnes_open(&history, projected.index, run)))) {
        return false;
    }
    state->length = run->pos0 + run->rows;
    return true;
}

static bool agnes_qsa(const agnes_pass *p, uint32_t il,
                      const ds4_qwen_qsa_weights *w) {
    ds4_agnes_ws *ws = p->ws;
    const ds4_agnes_product in[] = {
        agnes_product(agnes_index_rows(p, il), w->index_qk), agnes_product(ws->q, w->q),
        agnes_product(ws->k, w->k), agnes_product(ws->v, w->v)};
    const ds4_agnes_product out = agnes_product(ws->block, w->output);
    if (!agnes_project(p, in, 4u, ws->codes)) {
        return false;
    }
    for (uint32_t i = 0; i < p->lanes; i++) {
        if (!agnes_attend(p, &p->lane[i], il, w)) {
            return false;
        }
    }
    return agnes_project(p, &out, 1u, ws->inner);
}

static bool agnes_moe(const agnes_pass *p, const ds4_layer_weights *layer) {
    ds4_agnes_ws *ws = p->ws;
    const ds4_agnes_experts experts = {
        layer->agnes_experts->abs_offset, layer->agnes_experts->bytes,
        layer->agnes_books};
    const ds4_agnes_product in[] = {
        agnes_product(ws->gate, layer->ffn_gate_shexp),
        agnes_product(ws->up, layer->ffn_up_shexp)};
    const ds4_agnes_product out = agnes_product(ws->shared, layer->ffn_down_shexp);
    const uint32_t rows = p->rows;

    return agnes_bf16_matmul(p, ws->logits, layer->ffn_gate_inp) &&
           ds4_gpu_qwen4exp_softmax_topk_router_tensor(
               ws->ids, ws->weights, ws->logits, DS4_N_EXPERT,
               DS4_N_EXPERT_USED, rows) != 0 &&
           ds4_gpu_agnes_experts(ws->rows, ws->codes, ws->ids, p->model->map,
                                 &experts, rows) != 0 &&
           agnes_project(p, in, 2u, ws->codes) &&
           ds4_gpu_agnes_encode_glu(ws->inner, ws->gate, ws->up, DS4_N_FF_SHEXP,
                                    rows) != 0 &&
           agnes_project(p, &out, 1u, ws->inner) &&
           ds4_gpu_agnes_sum(ws->block, ws->rows, ws->weights, ws->shared,
                             ws->x, p->model->map,
                             layer->ffn_shexp_gate_inp->abs_offset, rows) != 0;
}

// The SSD-backed n-gram table, a pass's tokens and those of the chunk behind it.
typedef struct {
    ds4_ple_store *store;
    ds4_qwen38_ple_cuda *cuda;
    const int *tokens, *next;
    uint32_t next_rows;
} agnes_table;

/* A session's rows through the n-gram block. Their table rows gather at once,
 * in ws->x: between two visits nobody else needs it. */
static bool agnes_ngrams(const agnes_pass *p, const agnes_lane *lane,
                         const ds4_qwen_ple_weights *w,
                         const agnes_table *table) {
    const uint64_t row = (uint64_t)DS4_N_EMBD * sizeof(uint16_t);
    ds4_agnes_ws *ws = p->ws;
    ds4_qwen_ple_ws *ple = &lane->graph->ple;
    char error[256] = {0};
    bool ok = (ple->prepared_rows == lane->run.rows ||
               qwen4exp_ple_prepare(ple, table->store,
                                    table->tokens + lane->run.first,
                                    lane->run.rows, error, sizeof(error))) &&
              ds4_qwen38_ple_cuda_gather(
                  table->cuda, ple->row_ids, lane->run.rows,
                  (uint8_t *)ds4_gpu_tensor_ptr(ws->x) + lane->run.first * row,
                  NULL, error, sizeof(error));
    ple->prepared_rows = 0u;
    const ds4_agnes_mark *mark = &lane->graph->mark;
    for (uint32_t t = 0, n; ok && t < lane->run.rows; t += n) {
        const uint32_t first = lane->run.first + t;
        const uint32_t left = (t < mark->row ? mark->row : lane->run.rows) - t;
        n = left < DS4_AGNES_NGRAM_ROWS ? left : DS4_AGNES_NGRAM_ROWS;
        ds4_gpu_tensor *found = ds4_gpu_tensor_view(ws->x, first * row, n * row);
        ok = found &&
             (t == 0u || t != mark->row ||
              ds4_gpu_tensor_copy(mark->slab, mark->at, ple->conv_state, 0,
                                  ds4_gpu_tensor_bytes(ple->conv_state))) &&
             (p->then == DS4_AGNES_ADVANCE ||
              ds4_gpu_tensor_copy(ple->conv_state_checkpoint, 0, ple->conv_state, 0,
                                  ds4_gpu_tensor_bytes(ple->conv_state))) &&
             ds4_gpu_agnes_unfold(ws->f32, ws->streams, ws->block, ws->injection,
                                  first, n) &&
             ds4_gpu_qwen4exp_bf16_to_f32_tensor(
                 ple->embedding, found, (uint64_t)n * DS4_N_EMBD) &&
             qwen4exp_ple_compute(ple, p->model, w, ws->f32, n, 0u) &&
             ds4_gpu_agnes_stow(ws->streams, ws->f32, DS4_AGNES_FOUR, first, n);
        ds4_gpu_tensor_free(found);
    }
    if (!ok) {
        fprintf(stderr, "ds4: Agnes n-gram block failed: %s\n",
                error[0] ? error : "compute failure");
    }
    return ok;
}

/* Behind block il: what the drafter keeps of the pass's newest tokens, a
 * window of them at most. */
static bool agnes_tap(const agnes_pass *p, uint32_t il) {
    static const uint8_t taps[DS4_AGNES_TAPS] = {5, 15, 33, 43, 53};
    const ds4_agnes_ws *ws = p->ws;
    const ds4_agnes_drafts *d = &p->lane->graph->drafts;
    const uint32_t rows = p->rows < DS4_AGNES_DRAFT_WINDOW ? p->rows : DS4_AGNES_DRAFT_WINDOW;
    const uint32_t left = p->rows - rows;
    uint32_t k = 0;
    while (k < DS4_AGNES_TAPS && taps[k] != il) { k++; }
    if (!d->model || k == DS4_AGNES_TAPS) { return true; }
    if (!ds4_gpu_agnes_tap(d->taps, ws->streams, ws->block, ws->injection, k, left, rows)) {
        return false;
    }
    bool ok = true;
    for (uint32_t t = 0; ok && k + 1u == DS4_AGNES_TAPS && t < rows; t += AGNES_DRAFT_SLICE) {
        const uint32_t n = rows - t < AGNES_DRAFT_SLICE ? rows - t : AGNES_DRAFT_SLICE;
        const uint32_t in = DS4_AGNES_TAPS * DS4_N_EMBD;
        ds4_gpu_tensor *codes = ds4_gpu_tensor_view(
            d->taps, ds4_agnes_codes_bytes(in, t), ds4_agnes_codes_bytes(in, n));
        ok = codes && ds4_gpu_agnes_draft_kv(d->kv, d->rows, codes, agnes_drafter(d), n);
        // Several sessions have a row each: all of them lie in the first slice.
        for (uint32_t i = 0; ok && i < p->lanes; i++) {
            const ds4_agnes_run *run = &p->lane[i].run;
            const ds4_agnes_run part = p->lanes > 1u ? *run
                : (ds4_agnes_run){0u, n, run->pos0 + left + t};
            ds4_agnes_drafts *own = &p->lane[i].graph->drafts;
            ok = !own->model || ds4_gpu_agnes_remember(own->ring, d->kv, agnes_drafter(d), &part);
            if (ok) { agnes_drafts_saw(own, part.pos0, part.rows); }
        }
        ds4_gpu_tensor_free(codes);
    }
    return ok;
}

/* From embedded rows to the head: its input for the last `head_rows` rows in
 * ws->x and ws->codes. */
static bool agnes_blocks(const agnes_pass *p, const ds4_gpu_tensor *embedding,
                         const ds4_weights *weights, const agnes_table *table,
                         uint32_t head_rows) {
    enum { NGRAMS = 1, LOOKAHEAD = 5 };           // blocks in front of which the host works for the table
    ds4_agnes_ws *ws = p->ws;
    if (!ds4_gpu_agnes_stow(ws->streams, embedding, DS4_AGNES_ONE, 0u, p->rows) ||
        !agnes_visit(p, &weights->layer[0].qwen_attn_hc, NULL, 0u, p->rows)) {
        return false;
    }

    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *layer = &weights->layer[il];
        for (uint32_t i = 0; il == NGRAMS && i < p->lanes; i++) {
            if (!agnes_ngrams(p, &p->lane[i], &layer->qwen_ple, table)) {
                return false;
            }
        }
        if (il == NGRAMS && !agnes_visit(p, &layer->qwen_attn_hc, NULL, 0u, p->rows)) {
            return false;
        }
        // Hashing and queueing the next chunk takes as long as a block of this one: some are on their way.
        if (il == LOOKAHEAD) {
            qwen4exp_ple_lookahead(&p->lane->graph->ple, table->store, table->next,
                                   table->next_rows);
        }

        const bool attended = ds4_qwen4exp_layer_is_full_attention(il)
            ? agnes_qsa(p, il, &layer->qwen_qsa)
            : agnes_gdn(p, il, &layer->qwen_linear_attn);
        if (!attended ||
            !agnes_visit(p, &layer->qwen_ffn_hc, ws->block, 0u, p->rows) ||
            !agnes_moe(p, layer) || !agnes_tap(p, il)) {
            return false;
        }
        if (il + 1u != NGRAMS && il + 1u < DS4_N_LAYER &&
            !agnes_visit(p, &weights->layer[il + 1u].qwen_attn_hc, ws->block, 0u,
                         p->rows)) {
            return false;
        }
    }

    return head_rows == 0u || agnes_visit(p, &weights->qwen_input_hc, ws->block,
                                          p->rows - head_rows, head_rows);
}

// Logits of the last `n` of the `rows` rows in ws->x, on the device alone if `logits` is null.
static bool agnes_head(ds4_agnes_ws *ws, ds4_gpu_tensor *out,
                       const ds4_model *model, const ds4_weights *weights,
                       uint32_t rows, uint32_t n, float *logits) {
    const uint64_t row = (uint64_t)DS4_N_EMBD * sizeof(uint16_t);
    const ds4_agnes_product head = agnes_product(out, weights->output);
    if (rows != n) {                              // codes start at a tile
        ds4_gpu_tensor *last = ds4_gpu_tensor_view(ws->x, (rows - n) * row, n * row);
        const bool ok = last && ds4_gpu_agnes_encode(
            ws->codes, last, DS4_AGNES_BF16, DS4_N_EMBD, n) != 0;
        ds4_gpu_tensor_free(last);
        if (!ok) { return false; }
    }
    return ds4_gpu_agnes_project(&head, 1u, DS4_AGNES_F32, model->map, ws->codes,
                                 n) != 0 &&
           (!logits || ds4_gpu_tensor_read(out, 0, logits,
                                           (uint64_t)n * DS4_N_VOCAB * sizeof(float)) != 0);
}

// A session's chunk, its rows embedded in graph->embedding.
static bool agnes_chunk(ds4_qwen_gpu_graph *graph, const ds4_model *model,
                        const ds4_weights *weights, const agnes_table *table,
                        uint32_t rows, uint32_t pos0, uint32_t logits_rows,
                        float *logits) {
    const agnes_lane lane = {graph, {0u, rows, pos0}};
    const agnes_pass pass = {&graph->agnes, model, &lane, 1u, rows, DS4_AGNES_ADVANCE};
    const bool all = metal_graph_debug_wants("final", DS4_N_LAYER, pos0);
    const uint32_t head_rows = all ? rows : logits_rows;
    if (!agnes_blocks(&pass, graph->embedding, weights, table, head_rows)) {
        return false;
    }
    if (all) {
        const uint64_t values = (uint64_t)rows * DS4_N_EMBD;
        if (!ds4_gpu_qwen4exp_bf16_to_f32_tensor(graph->embedding, graph->agnes.x, values)) {
            return false;
        }
        metal_graph_debug_dump_tensor("final", graph->embedding, values, DS4_N_LAYER, pos0);
    }
    graph->length = pos0 + rows;
    return logits_rows == 0u ||
           agnes_head(&graph->agnes, graph->logits, model, weights, head_rows,
                      logits_rows, logits);
}

// The next token of each of `rows` sessions, in the first one's scratch.
static bool agnes_step(ds4_qwen_gpu_graph *const *graphs, const ds4_model *model,
                       const ds4_weights *weights, const agnes_table *table,
                       const int *tokens, const uint32_t *positions,
                       uint32_t rows, float *logits) {
    agnes_lane lanes[DS4_AGNES_FEW];
    ds4_qwen_gpu_graph *own = graphs[0];
    const agnes_pass pass = {&own->agnes, model, lanes, rows, rows, DS4_AGNES_ADVANCE};
    if (rows > DS4_AGNES_FEW) { return false; }
    for (uint32_t r = 0; r < rows; r++) {
        char error[256] = {0};
        lanes[r] = (agnes_lane){graphs[r], {r, 1u, positions[r]}};
        // The drive takes as long as the launches of block 0; hashing one token is nothing.
        if (!qwen4exp_ple_prepare(&graphs[r]->ple, table->store, &tokens[r], 1u,
                                  error, sizeof(error))) {
            fprintf(stderr, "ds4: Agnes n-gram rows failed: %s\n", error);
            return false;
        }
    }
    if (!agnes_embed(pass.ws, own->embedding, model, weights, tokens, rows) ||
        !agnes_blocks(&pass, own->embedding, weights, table, rows) ||
        !agnes_head(pass.ws, own->logits, model, weights, rows, rows, logits)) {
        return false;
    }
    for (uint32_t r = 0; r < rows; r++) { graphs[r]->length = positions[r] + 1u; }
    return true;
}

// A pending token alone is never rejected: its pass advances the state itself.
static ds4_agnes_state agnes_trial_state(uint32_t n) {
    return n > 1u ? DS4_AGNES_LOOK : DS4_AGNES_ADVANCE;
}

/* A trial: rows tokens[0 .. n) behind the session's, seen by every block but
 * not yet part of its state. Their logits stay in drafts.logits. */
static bool agnes_try(ds4_qwen_gpu_graph *graph, const ds4_model *model,
                      const ds4_weights *weights, ds4_ple_store *store,
                      ds4_qwen38_ple_cuda *cuda, const int *tokens, uint32_t n) {
    const agnes_lane lane = {graph, {0u, n, graph->length}};
    const agnes_pass pass = {&graph->agnes, model, &lane, 1u, n, agnes_trial_state(n)};
    const agnes_table table = {store, cuda, tokens, NULL, 0u};
    char error[256] = {0};
    if (!qwen4exp_ple_prepare(&graph->ple, store, tokens, n, error, sizeof(error))) {
        fprintf(stderr, "ds4: Agnes n-gram rows failed: %s\n", error);
        return false;
    }
    return qwen4exp_graph_ensure_mrope(graph, graph->length, n) &&
           agnes_embed(pass.ws, graph->embedding, model, weights, tokens, n) &&
           agnes_blocks(&pass, graph->embedding, weights, &table, n) &&
           agnes_head(pass.ws, graph->drafts.logits, model, weights, n, n, NULL);
}

// The first `keep` of a trial's `n` rows join the session.
static bool agnes_settle(ds4_qwen_gpu_graph *graph, const ds4_model *model,
                         const ds4_weights *weights, ds4_ple_store *store,
                         uint32_t n, uint32_t keep) {
    ds4_agnes_drafts *d = &graph->drafts;
    const ds4_agnes_run run = {0u, keep, graph->length};
    ds4_qwen_ple_ws *ple = &graph->ple;
    const ds4_tensor *conv = weights->layer[1].qwen_ple.conv;
    // Its convolution is ahead by all rows: from the state before them once more.
    if (keep < n &&
        (!qwen4exp_ple_ws_rollback(ple, store, keep) ||
         !ds4_gpu_qwen4exp_ple_conv_tensor(
             ple->conv, ple->conv_state, ple->conv_normed, model->map, model->size,
             conv->abs_offset, keep, DS4_N_EMBD * DS4_N_HC, 4u, DS4_PLE_NGRAM_SIZE))) {
        return false;
    }
    const bool looked = agnes_trial_state(n) == DS4_AGNES_LOOK;
    ds4_agnes_recurrence blocks[DS4_AGNES_LAYERS];
    uint32_t recurrent = 0u;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        if (ds4_qwen4exp_layer_is_full_attention(il)) {
            const ds4_agnes_history history = agnes_history_of(&graph->qsa_state[il]);
            if (looked && !ds4_gpu_agnes_open(&history, d->index[il], &run)) { return false; }
            graph->qsa_state[il].length = run.pos0 + keep;
            continue;
        }
        const ds4_qwen_gdn_state *state = &graph->gdn_state[il];
        blocks[recurrent++] = (ds4_agnes_recurrence){
            state->recurrent, state->conv, d->qkv[il], d->b[il], d->log_decay[il],
            weights->layer[il].qwen_linear_attn.conv->abs_offset};
    }
    if (looked && !ds4_gpu_agnes_advance(blocks, recurrent, model->map, keep)) { return false; }
    graph->length = d->end = run.pos0 + keep;
    return true;
}
