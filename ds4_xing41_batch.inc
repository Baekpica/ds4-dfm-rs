/* Banks keep separate DSA keys and hot/cold latent rows. The scheduler runs
 * one bank at a time so all banks borrow the first graph's forward scratch. */
typedef struct {
    uint32_t max_seq, prefill_cap;
    xing_gpu_graph **graph;
    float *bank_logits;
    uint8_t *bank_logits_valid;
} xing_batch_runtime;

static void xing_batch_free(xing_batch_runtime *rt) {
    if (!rt) { return; }
#ifndef __APPLE__
    for (unsigned i = rt->max_seq; i; i--) { ds4_gpu_xing41_free(rt->graph[i - 1]); }
#endif
    free(rt->graph);
    free(rt->bank_logits);
    free(rt->bank_logits_valid);
    free(rt);
}
static xing_batch_runtime *xing_batch_create(uint32_t ctx, uint32_t banks, uint32_t cap) {
#ifdef __APPLE__
    (void)ctx; (void)banks; (void)cap;
    return NULL;
#else
    char dir[PATH_MAX] = {0};
    if (!banks || banks > DS4_MULTISEQ_MAX_SEQ || (ctx > XING_HOT && minimax_kv_dir(dir, sizeof(dir)))) {
        return NULL;
    }
    xing_batch_runtime *rt = xcalloc(1, sizeof(*rt));
    rt->max_seq = banks;
    rt->prefill_cap = cap;
    rt->graph = xcalloc(banks, sizeof(*rt->graph));
    for (uint32_t i = 0; i < banks; i++) {
        rt->graph[i] = ds4_gpu_xing41_create(ctx, cap, dir, false, rt->graph[0]);
        if (!rt->graph[i]) { xing_batch_free(rt); return NULL; }
    }
    rt->bank_logits = xcalloc((size_t)banks * XING_VOCAB, sizeof(float));
    rt->bank_logits_valid = xcalloc(banks, sizeof(*rt->bank_logits_valid));
    return rt;
#endif
}
static void xing_bank_reset(xing_batch_runtime *rt, uint32_t bank) {
    rt->graph[bank]->position = 0;
    rt->bank_logits_valid[bank] = 0;
}

/* A partial fork can move the cold/hot boundary. Each destination logical
 * span below the source's hot window is read from the source spill file. */
static bool xing_copy_layer(xing_gpu_graph *dst, xing_gpu_graph *src, uint32_t il, uint32_t pos) {
    if (src == dst) { return xing_rewind_ring(src, il, src->position, pos); }
    uint64_t key_off = (uint64_t)il * src->ctx * XING_KEY;
    if (!ds4_gpu_tensor_copy(dst->keys, key_off, src->keys, key_off, (uint64_t)pos * XING_KEY)) { return false; }
    const uint32_t src_cold = src->position > src->hot ? src->position - src->hot : 0;
    const uint32_t dst_cold = pos > dst->hot ? pos - dst->hot : 0;
    for (uint32_t row = 0; row < pos;) {
        const uint32_t slot = row % src->hot;
        uint32_t count = src->hot - slot;
        if (count > pos - row) { count = pos - row; }
        if (row < src_cold && count > src_cold - row) { count = src_cold - row; }
        if (row < dst_cold && count > dst_cold - row) { count = dst_cold - row; }
        if (row < src_cold && count > XING_TOPK) { count = XING_TOPK; }
        uint64_t bytes = (uint64_t)count * XING_LATENT;
        off_t file = ((off_t)il * src->ctx + row) * XING_LATENT;
        uint64_t off = ((uint64_t)il * src->hot + slot) * XING_LATENT;
        if (row >= src_cold) {
            if (!ds4_gpu_tensor_copy(dst->pool, off, src->pool, off, bytes)) { return false; }
        } else {
            if (!xing_io(src->fd, XING_FILE_READ, dst->packed, bytes, file)) { return false; }
            bool ok = row < dst_cold ? xing_io(dst->fd, XING_FILE_WRITE, dst->packed, bytes, file)
                                     : ds4_gpu_tensor_write(dst->pool, off, dst->packed, bytes);
            if (!ok) { return false; }
        }
        row += count;
    }
#ifdef __linux__
    if (dst_cold) {
        off_t offset = (off_t)il * dst->ctx * XING_LATENT;
        if (fdatasync(dst->fd)) { return false; }
        (void)posix_fadvise(dst->fd, offset, (off_t)dst_cold * XING_LATENT, POSIX_FADV_DONTNEED);
    }
#endif
    return true;
}

typedef enum { XING_FORK_PREFIX, XING_FORK_EXACT } xing_fork_mode;
static bool xing_bank_transfer(xing_batch_runtime *rt, uint32_t src, uint32_t dst, uint32_t pos, xing_fork_mode mode) {
    if (src >= rt->max_seq || dst >= rt->max_seq || !pos) { return false; }
    xing_gpu_graph *from = rt->graph[src], *to = rt->graph[dst];
    if (pos > from->position || (mode == XING_FORK_EXACT && (pos != from->position || !rt->bank_logits_valid[src]))) {
        return false;
    }
    rt->bank_logits_valid[dst] = 0;
    for (unsigned il = 0; il < XING_LAYERS; il++) {
        if (!xing_copy_layer(to, from, il, pos)) { to->position = 0; return false; }
    }
    if (!ds4_gpu_synchronize()) { to->position = 0; return false; }
    if (mode == XING_FORK_EXACT && src != dst) {
        memcpy(rt->bank_logits + (size_t)dst * XING_VOCAB, rt->bank_logits + (size_t)src * XING_VOCAB,
               XING_VOCAB * sizeof(float));
    }
    to->position = pos;
    rt->bank_logits_valid[dst] = mode == XING_FORK_EXACT;
    return true;
}

static bool xing_bank_forward(xing_batch_runtime *rt, ds4_engine *e, uint32_t bank, const int *ids,
                              uint32_t n, uint32_t pos, bool last) {
#ifdef __APPLE__
    (void)rt; (void)e; (void)bank; (void)ids; (void)n; (void)pos; (void)last;
    return false;
#else
    if (bank >= rt->max_seq || !ids || !n || n > rt->prefill_cap) { return false; }
    xing_gpu_graph *g = rt->graph[bank];
    rt->bank_logits_valid[bank] = 0;
    if (pos != g->position || (unsigned)ids[0] >= XING_VOCAB) { return false; }
    const uint16_t *embed = (const uint16_t *)(e->model.map + e->weights.token_embd->abs_offset);
    const xing_gpu_weights *w = e->weights.xing->device;
    float *out = last ? rt->bank_logits + (size_t)bank * XING_VOCAB : NULL;
    bool ok = n == 1 ? ds4_gpu_xing41_token(g, w, pos, embed + (size_t)ids[0] * XING_H, out)
                     : ds4_gpu_xing41_prefill(g, w, pos, ids, n, embed, out);
    if (!ok || (last && !xing_finite_row(out))) { g->position = 0; return false; }
    rt->bank_logits_valid[bank] = last;
    return true;
#endif
}
