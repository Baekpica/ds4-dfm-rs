/* What a session of Agnes-3.1-Pro drafts with (cuda/agnes_draft.cuh), and what
 * of the past it answers for. */

// Its device copy's matrices as S8 tiles; its codebooks' pages in memory.
static bool agnes_draft_pack(const struct ds4_agnes_draft_model *d) {
    const ds4_model *m = d->file;
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        ds4_tensor *t = &m->tensors[i];
        if (t->type == DS4_TENSOR_Q8_0 && !agnes_pack(m, t)) { return false; }
        if (t->type == DS4_TENSOR_BF16) { agnes_page_in(m, t); }
    }
    return true;
}

static const ds4_agnes_drafter *agnes_drafter(const ds4_agnes_drafts *d) { return &d->model->w; }

static void agnes_drafts_free(ds4_agnes_drafts *d) {
    ds4_gpu_tensor *const all[] = {
        d->ring, d->taps, d->kv, d->room, d->rows, d->embedding, d->selector,
        d->logits, d->ids, d->values};
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        ds4_gpu_tensor_free(all[i]);
    }
    for (uint32_t il = 0; il < DS4_AGNES_LAYERS; il++) {
        ds4_gpu_tensor *const views[] = {d->qkv[il], d->b[il], d->log_decay[il], d->index[il]};
        for (uint32_t i = 0; i < sizeof(views) / sizeof(views[0]); i++) {
            ds4_gpu_tensor_free(views[i]);
        }
    }
    ds4_gpu_tensor_free(d->stash);
    memset(d, 0, sizeof(*d));
}

static bool agnes_drafts_alloc(ds4_qwen_gpu_graph *graph,
                               const struct ds4_agnes_draft_model *model) {
    if (!g_agnes_drafting) { return true; }
    enum { F32 = 4 };
    ds4_agnes_drafts *d = &graph->drafts;
    const uint32_t cap = graph->capacity, rows = DS4_AGNES_DRAFT_ROWS;
    const uint32_t window = cap < DS4_AGNES_DRAFT_WINDOW ? cap : DS4_AGNES_DRAFT_WINDOW;
    const uint32_t slice = cap < AGNES_DRAFT_SLICE ? cap : AGNES_DRAFT_SLICE;
    uint64_t stash = 0;
    memset(d, 0, sizeof(*d));
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        uint32_t size[3];
        for (uint32_t i = agnes_stash_sizes(il, &size); i--;) { stash += size[i]; }
    }
    d->ring = ds4_gpu_tensor_alloc(ds4_agnes_draft_kv_bytes(DS4_AGNES_DRAFT_CAP));
    d->taps = ds4_gpu_tensor_alloc(ds4_agnes_codes_bytes(DS4_AGNES_TAPS * DS4_N_EMBD, window));
    d->kv = ds4_gpu_tensor_alloc(ds4_agnes_draft_kv_bytes(slice));
    d->rows = ds4_gpu_tensor_alloc(ds4_agnes_draft_rows_room(slice));
    d->room = ds4_gpu_tensor_alloc((uint64_t)DS4_AGNES_DRAFT_ROOM);
    d->embedding = ds4_gpu_tensor_alloc(2u * DS4_N_EMBD * sizeof(uint16_t));
    d->selector = ds4_gpu_tensor_alloc(rows * DS4_AGNES_DRAFT_RANK * F32);
    d->logits = ds4_gpu_tensor_alloc((uint64_t)rows * DS4_N_VOCAB * F32);
    d->ids = ds4_gpu_tensor_alloc(rows * DS4_AGNES_DRAFT_TOP * sizeof(int32_t));
    d->values = ds4_gpu_tensor_alloc(rows * DS4_AGNES_DRAFT_TOP * F32);
    d->stash = ds4_gpu_tensor_alloc(stash);
    bool ok = d->ring && d->taps && d->kv && d->rows && d->room && d->embedding &&
        d->selector && d->logits && d->ids && d->values && d->stash &&
        // Attention reads a few slots past the last token, at a weight of zero: they must be finite.
        ds4_gpu_tensor_fill_f32(d->ring, 0.0f, ds4_gpu_tensor_bytes(d->ring) / F32) &&
        qwen4exp_ple_ws_checkpoint_ensure(&graph->ple);
    for (uint32_t il = 0, at = 0; ok && il < DS4_N_LAYER; il++) {
        const bool full = ds4_qwen4exp_layer_is_full_attention(il);
        ds4_gpu_tensor **const gdn[] = {&d->qkv[il], &d->b[il], &d->log_decay[il]};
        uint32_t size[3];
        const uint32_t n = agnes_stash_sizes(il, &size);
        for (uint32_t i = 0; i < n; i++) {
            ds4_gpu_tensor *view = ds4_gpu_tensor_view(d->stash, at, size[i]);
            *(full ? &d->index[il] : gdn[i]) = view;
            ok = ok && view;
            at += size[i];
        }
    }
    if (!ok) {
        fprintf(stderr, "ds4: Agnes drafter's scratch allocation failed\n");
        agnes_drafts_free(d);
        return false;
    }
    d->model = model;
    return true;
}

// The ring holds nothing of what comes next.
static void agnes_drafts_forget(ds4_agnes_drafts *d) { d->from = d->end = d->high = d->trial_rows = 0u; }

// A session goes on where another one is.
static bool agnes_drafts_copy(ds4_agnes_drafts *to, const ds4_agnes_drafts *from) {
    if (!to->model) { return true; }
    to->from = from->from;
    to->end = from->end;
    to->high = from->high;
    return ds4_gpu_tensor_copy(to->ring, 0, from->ring, 0, ds4_gpu_tensor_bytes(to->ring)) != 0;
}

/* Rows up to token `end` were written: each took the place of the token
 * DS4_AGNES_DRAFT_CAP before it, also for a session that goes back behind them. */
static void agnes_drafts_wrote(ds4_agnes_drafts *d, uint32_t end) {
    if (end > d->high) { d->high = end; }
    if (d->high > d->from + DS4_AGNES_DRAFT_CAP) { d->from = d->high - DS4_AGNES_DRAFT_CAP; }
}

// Tokens pos .. pos + rows went into the ring, which answers for an unbroken run of them.
static void agnes_drafts_saw(ds4_agnes_drafts *d, uint32_t pos, uint32_t rows) {
    if (pos > d->end || pos < d->from) { d->from = d->high = pos; }
    d->end = pos + rows;
    agnes_drafts_wrote(d, d->end);
}
