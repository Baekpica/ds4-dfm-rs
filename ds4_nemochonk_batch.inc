/* Banks keep separate DSA keys and hot/cold K/V rows. The scheduler runs
 * one bank at a time so all banks borrow the first graph's forward scratch. */
typedef struct {
    uint32_t max_seq, prefill_cap;
    nemo_gpu_graph **graph;
    ds4_gpu_tensor *saved;
    uint32_t at[DS4_MULTISEQ_MAX_SEQ][2]; // last chunk boundary and end of prompt
    float *bank_logits;
    uint8_t *bank_logits_valid;
} nemo_batch_runtime;

static void nemo_batch_free(nemo_batch_runtime *rt) {
    if (!rt) { return; }
#ifndef __APPLE__
    for (unsigned i = rt->max_seq; i; i--) { ds4_gpu_nemochonk_free(rt->graph[i - 1]); }
#endif
    ds4_gpu_tensor_free(rt->saved);
    free(rt->graph);
    free(rt->bank_logits);
    free(rt->bank_logits_valid);
    free(rt);
}
static nemo_batch_runtime *nemo_batch_create(uint32_t ctx, uint32_t banks, uint32_t cap) {
#ifdef __APPLE__
    (void)ctx; (void)banks; (void)cap;
    return NULL;
#else
    char dir[PATH_MAX] = {0};
    if (!banks || banks > DS4_MULTISEQ_MAX_SEQ || (ctx > nemo_hot_rows(ctx) && minimax_kv_dir(dir, sizeof(dir)))) {
        return NULL;
    }
    nemo_batch_runtime *rt = xcalloc(1, sizeof(*rt));
    rt->max_seq = banks;
    rt->prefill_cap = cap;
    rt->graph = xcalloc(banks, sizeof(*rt->graph));
    rt->saved = ds4_gpu_tensor_alloc(banks * 2 * nemo_gdp_bytes());
    if (!rt->saved) { nemo_batch_free(rt); return NULL; }
    for (uint32_t i = 0; i < banks; i++) {
        rt->graph[i] = ds4_gpu_nemochonk_create(ctx, cap, dir, rt->graph[0], NULL);
        if (!rt->graph[i]) { nemo_batch_free(rt); return NULL; }
    }
    rt->bank_logits = xcalloc((size_t)banks * NEMO_VOCAB, sizeof(float));
    rt->bank_logits_valid = xcalloc(banks, sizeof(*rt->bank_logits_valid));
    return rt;
#endif
}
static void nemo_bank_reset(nemo_batch_runtime *rt, uint32_t bank) {
    ds4_gpu_nemochonk_reset(rt->graph[bank]);
    rt->at[bank][0] = rt->at[bank][1] = 0;
    rt->bank_logits_valid[bank] = 0;
}

/* A partial fork can move the cold/hot boundary. Each destination logical
 * span below the source's hot window is read from the source spill file. */
static bool nemo_copy_layer(nemo_gpu_graph *dst, nemo_gpu_graph *src, uint32_t il, uint32_t pos) {
    uint64_t key_off = (uint64_t)il * src->ctx * NEMO_KEY;
    if (!ds4_gpu_tensor_copy(dst->keys, key_off, src->keys, key_off, (uint64_t)pos * NEMO_KEY)) { return false; }
    const uint32_t src_cold = src->position > src->hot ? src->position - src->hot : 0;
    const uint32_t dst_cold = pos > dst->hot ? pos - dst->hot : 0;
    for (uint32_t row = 0; row < pos;) {
        const uint32_t slot = row % src->hot;
        uint32_t count = src->hot - slot;
        if (count > pos - row) { count = pos - row; }
        if (row < src_cold && count > src_cold - row) { count = src_cold - row; }
        if (row < dst_cold && count > dst_cold - row) { count = dst_cold - row; }
        if (row < src_cold && count > NEMO_TOPK) { count = NEMO_TOPK; }
        uint64_t bytes = (uint64_t)count * NEMO_KV;
        off_t file = ((off_t)il * src->ctx + row) * NEMO_KV;
        uint64_t off = ((uint64_t)il * src->hot + slot) * NEMO_KV;
        if (row >= src_cold) {
            if (!ds4_gpu_tensor_copy(dst->pool, off, src->pool, off, bytes)) { return false; }
        } else {
            if (!nemo_file_io(src->fd, false, dst->host_cold, bytes, file)) { return false; }
            bool ok = row < dst_cold ? nemo_file_io(dst->fd, true, dst->host_cold, bytes, file)
                                     : ds4_gpu_tensor_write(dst->pool, off, dst->host_cold, bytes);
            if (!ok) { return false; }
        }
        row += count;
    }
#ifdef __linux__
    if (dst_cold) {
        off_t offset = (off_t)il * dst->ctx * NEMO_KV;
        if (fdatasync(dst->fd)) { return false; }
        (void)posix_fadvise(dst->fd, offset, (off_t)dst_cold * NEMO_KV, POSIX_FADV_DONTNEED);
    }
#endif
    return true;
}

// A token prefix is reusable only where its recurrent state still exists.
static uint32_t nemo_bank_keep(const nemo_batch_runtime *rt, uint32_t bank, uint32_t limit) {
    uint32_t keep = 0;
    for (unsigned i = 0; i < 2; i++) {
        uint32_t pos = rt->at[bank][i];
        if (pos <= limit && pos > keep) { keep = pos; }
    }
    return keep;
}

typedef enum { NEMO_FORK_PREFIX, NEMO_FORK_EXACT } nemo_fork_mode;
static bool nemo_bank_transfer(nemo_batch_runtime *rt, uint32_t src, uint32_t dst, uint32_t pos, nemo_fork_mode mode) {
    if (src >= rt->max_seq || dst >= rt->max_seq || !pos) { return false; }
    nemo_gpu_graph *from = rt->graph[src], *to = rt->graph[dst];
    const uint64_t bytes = nemo_gdp_bytes();
    if (pos > from->position) { return false; }
    const bool exact = mode == NEMO_FORK_EXACT;
    if (exact && (pos != from->position || !rt->bank_logits_valid[src])) { return false; }
    const unsigned slot = rt->at[src][0] == pos ? 0 : 1;
    if (!exact && rt->at[src][slot] != pos) { return false; }
    if (src == dst && exact) { return true; }

    rt->bank_logits_valid[dst] = 0;
    if (src == dst) {
        if (!ds4_gpu_nemochonk_rewind(to, pos)) { return false; }
    } else {
        for (unsigned il = 0; il < NEMO_DSA; il++) {
            if (!nemo_copy_layer(to, from, il, pos)) { return false; }
        }
    }
    if (!ds4_gpu_tensor_copy(to->gdp, 0, exact ? from->gdp : rt->saved,
                             exact ? 0 : (src * 2 + slot) * bytes, bytes) || !ds4_gpu_synchronize()) {
        return false;
    }
    if (exact) {
        memcpy(rt->bank_logits + (size_t)dst * NEMO_VOCAB, rt->bank_logits + (size_t)src * NEMO_VOCAB,
               NEMO_VOCAB * sizeof(float));
    }
    rt->at[dst][0] = rt->at[dst][1] = 0;
    to->position = pos;
    rt->bank_logits_valid[dst] = exact;
    return true;
}

typedef enum { NEMO_MORE, NEMO_FINAL, NEMO_DECODE } nemo_phase;
static bool nemo_bank_forward(nemo_batch_runtime *rt, ds4_engine *e, uint32_t bank, const int *ids,
                              uint32_t n, uint32_t pos, nemo_phase phase) {
#ifdef __APPLE__
    (void)rt; (void)e; (void)bank; (void)ids; (void)n; (void)pos; (void)phase;
    return false;
#else
    if (bank >= rt->max_seq || !ids || !n || n > rt->prefill_cap) { return false; }
    nemo_gpu_graph *g = rt->graph[bank];
    rt->bank_logits_valid[bank] = 0;
    if (pos != g->position) { return false; }
    const uint16_t *embed = (const uint16_t *)(e->model.map + e->weights.token_embd->abs_offset);
    float *out = phase == NEMO_MORE ? NULL : rt->bank_logits + (size_t)bank * NEMO_VOCAB;
    if (!ds4_gpu_nemochonk_rows(g, e->weights.nemo->device, ids, n, embed, out) || (out && !nemo_finite_row(out))) {
        nemo_bank_reset(rt, bank);
        return false;
    }
    if (phase != NEMO_DECODE) {
        const unsigned slot = phase == NEMO_FINAL;
        const uint64_t bytes = nemo_gdp_bytes();
        if (!ds4_gpu_tensor_copy(rt->saved, (bank * 2 + slot) * bytes, g->gdp, 0, bytes)) { return false; }
        rt->at[bank][slot] = g->position;
    }
    rt->bank_logits_valid[bank] = out != NULL;
    return true;
#endif
}
