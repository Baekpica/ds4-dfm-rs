/* The DFlash 2 drafter of Agnes-3.1-Pro (cuda/agnes_draft.cuh): its file, the
 * tensors a session drafts with, and what of the past they answer for. */

// The host reads the selector's codebooks, BF16 [token][256] of a pair's first and second.
struct ds4_agnes_draft_model {
    ds4_agnes_drafter w;
    const ds4_model *file;
    const uint16_t *before, *after;
};

static ds4_agnes_matrix agnes_draft_matrix(const ds4_tensor *t) {
    return (ds4_agnes_matrix){t->abs_offset, (uint32_t)t->dim[0], (uint32_t)t->dim[1]};
}

// The Rust host has checked every tensor of the file (agnes_vq/dflash2.rs).
static bool agnes_draft_bind(struct ds4_agnes_draft_model *d, const ds4_model *m) {
    ds4_agnes_drafter *w = &d->w;
    ds4_str arch = {0};
    if (!model_get_string(m, "general.architecture", &arch) ||
        !ds4_streq(arch, "agnes_dflash2")) {
        return false;
    }
#define SELECTOR(name) required_tensor(m, "candidate_selector." name)
    w->map = m->map;
    w->context = agnes_draft_matrix(required_tensor(m, "fc.weight"));
    w->kv = agnes_draft_matrix(required_tensor(m, "kv.weight"));
    w->selector = agnes_draft_matrix(SELECTOR("hidden_projection.weight"));
    w->context_norm = required_tensor(m, "hidden_norm.weight")->abs_offset;
    w->norm = required_tensor(m, "norm.weight")->abs_offset;
    d->before = tensor_data(m, SELECTOR("predecessor_codebook"));
    d->after = tensor_data(m, SELECTOR("successor_codebook"));
#undef SELECTOR
    for (uint32_t il = 0; il < DS4_AGNES_DRAFT_LAYERS; il++) {
        ds4_agnes_draft_layer *l = &w->layer[il];
#define LAYER(name) required_tensorf(m, "layers.%u." name, il)
        l->q = agnes_draft_matrix(LAYER("self_attn.q_proj.weight"));
        l->o = agnes_draft_matrix(LAYER("self_attn.o_proj.weight"));
        l->gate = agnes_draft_matrix(LAYER("mlp.gate_proj.weight"));
        l->up = agnes_draft_matrix(LAYER("mlp.up_proj.weight"));
        l->down = agnes_draft_matrix(LAYER("mlp.down_proj.weight"));
        l->mix[0] = agnes_draft_matrix(LAYER("attention_conv.kernel_projection.weight"));
        l->mix[1] = agnes_draft_matrix(LAYER("mlp_conv.kernel_projection.weight"));
        l->q_norm = LAYER("self_attn.q_norm.weight")->abs_offset;
        l->k_norm = LAYER("self_attn.k_norm.weight")->abs_offset;
        l->norm[0] = LAYER("input_layernorm.weight")->abs_offset;
        l->norm[1] = LAYER("post_attention_layernorm.weight")->abs_offset;
        l->taps[0] = LAYER("attention_conv.base_kernel")->abs_offset;
        l->taps[1] = LAYER("mlp_conv.base_kernel")->abs_offset;
#undef LAYER
    }
    d->file = m;
    return true;
}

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

enum { AGNES_DRAFT_SLICE = 512 };                 // rows whose keys and values are made at a time

// What a trial leaves of each block: bytes of its tensors, in the order of their views.
static uint32_t agnes_stash_sizes(uint32_t il, uint32_t (*to)[3]) {
    enum { BF16 = 2, F32 = 4, ROWS = DS4_AGNES_DRAFT_ROWS };
    const uint32_t heads = QWEN4EXP_GDN_VALUE_HEADS;
    if (ds4_qwen4exp_layer_is_full_attention(il)) {
        (*to)[0] = ROWS * (DS4_N_INDEXER_HEAD + 1u) * DS4_N_INDEXER_HEAD_DIM * BF16;
        return 1u;
    }
    (*to)[0] = ROWS * (2u * QWEN4EXP_GDN_KEY_HEADS + heads) * QWEN4EXP_GDN_HEAD * BF16;
    (*to)[1] = (*to)[2] = ROWS * heads * F32;
    return 3u;
}

static uint64_t agnes_drafts_bytes(uint32_t cap) {
    enum { F32 = 4 };
    const uint64_t window = cap < DS4_AGNES_DRAFT_WINDOW ? cap : DS4_AGNES_DRAFT_WINDOW;
    const uint32_t slice = cap < AGNES_DRAFT_SLICE ? cap : AGNES_DRAFT_SLICE;
    uint64_t bytes = DS4_N_EMBD * DS4_N_HC * 9u * F32 +   // the n-gram convolution's rows before a trial
        ds4_agnes_draft_kv_bytes(DS4_AGNES_DRAFT_CAP) +
        ds4_agnes_codes_bytes(DS4_AGNES_TAPS * DS4_N_EMBD, (uint32_t)window) +
        ds4_agnes_draft_kv_bytes(slice) + ds4_agnes_draft_rows_room(slice) +
        (uint64_t)DS4_AGNES_DRAFT_ROOM + 2u * DS4_N_EMBD * sizeof(uint16_t) +
        DS4_AGNES_DRAFT_ROWS * ((uint64_t)DS4_AGNES_DRAFT_RANK + DS4_N_VOCAB +
                                2u * DS4_AGNES_DRAFT_TOP) * F32;
    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        uint32_t size[3];
        for (uint32_t i = agnes_stash_sizes(il, &size); i--;) { bytes += size[i]; }
    }
    return bytes;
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
    if (pos > d->end || pos < d->from) { d->from = pos; }
    d->end = pos + rows;
    agnes_drafts_wrote(d, d->end);
}
