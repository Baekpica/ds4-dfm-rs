/* Ling-3.3 sparse attention over the rows ds4_ling31_graph.inc projected and
 * cached; ds4_ling33.h describes the blocks. Its row buffers are views of
 * KDA's, which are dead inside an attention layer:
 *
 *   k  absorbed queries   v  latent outputs   f  score rows, then BF16 rows
 *   g  index operands: raw + gate while keys are pooled,
 *      query + head weights + picked blocks while rows attend */

static ds4_l33_cache l33_cache(const ds4_ling31_graph *g, uint32_t il) {
    const l33_kv *kv = &g->kv;
    const uint32_t a = il / LING31_LAYER_GROUP;
    return (ds4_l33_cache){g->latent[il], g->k_pe[il], g->keys[il], g->recent[il], g->ctx_cap, g->latent_mode,
        l31_layout(g, il), kv->ring ? kv->ring - 1u : UINT32_MAX, kv->cold, kv->stage_at - a * kv->ring,
        kv->cached ? kv->slots[a] : NULL};
}

/* The older rows that `rows` picked rows of layer il read, staged. */
static bool l33_stage(ds4_ling31_graph *g, uint32_t il, const ds4_gpu_tensor *blocks, uint32_t rows) {
    const uint32_t a = il / LING31_LAYER_GROUP;
    if (!g->kv.cold) { return true; }
    return rows >= L33_STREAM_ROWS ? l33_stage_rows(&g->kv, a) : l33_stage_blocks(&g->kv, a, blocks, rows);
}

// A BF16 projection of the normalized rows, in whichever type they are.
static bool l33_mm(ds4_ling31_graph *g, const ds4_model *m, ds4_gpu_tensor *out, const ds4_tensor *w,
        const ds4_gpu_tensor *x, ds4_gvq_rows in_rows, uint32_t rows) {
    return in_rows == DS4_GVQ_ROWS_BF16
        ? ds4_gpu_gvq_linear_rows(g->gvq, out, ling31_index(m, w), x, in_rows, rows) != 0
        : l31_mm(g, m, out, w, x, rows, DS4_GVQ_BF16);
}

// Index keys of the blocks this chunk completes.
static bool l33_index(ds4_ling31_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
        uint32_t rows, uint32_t pos, ds4_gvq_rows in_rows) {
    const uint64_t bytes = (uint64_t)rows * DS4_L33_KEY * sizeof(float);
    const ds4_l33_cache cache = l33_cache(g, il);
    ds4_gpu_tensor *raw = ds4_gpu_tensor_view(g->g, 0u, bytes), *gate = ds4_gpu_tensor_view(g->g, bytes, bytes);
    const bool ok = raw && gate && l33_mm(g, m, raw, l->indexer_wk, g->norm, in_rows, rows) &&
        l33_mm(g, m, gate, l->indexer_compressor_gate, g->norm, in_rows, rows) &&
        ds4_gpu_l33_pool(g->gvq, &cache, raw, gate, ling31_index(m, l->indexer_compressor_ape),
            ling31_index(m, l->indexer_k_norm), ling31_index(m, l->indexer_k_norm_b), g->inv_freq, g->positions,
            g->carried, pos, rows);
    ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(raw);
    return ok;
}

// Rows of the chunk that still attend every row before them.
static uint32_t l33_dense_rows(uint32_t pos, uint32_t rows) {
    if (pos >= DS4_L33_DENSE) { return 0u; }
    return rows < DS4_L33_DENSE - pos ? rows : DS4_L33_DENSE - pos;
}

// Rows [row0, row0 + rows) of the chunk at `pos` over their picked blocks.
static bool l33_sparse(ds4_ling31_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il,
        uint32_t row0, uint32_t rows, uint32_t pos, ds4_gvq_rows in_rows, ds4_gvq_rows q_rows, float scale) {
    enum { NORM, RANK, POSITIONS, Q, HEADS, QUERY, WEIGHTS, BLOCKS, VIEWS };
    const uint64_t cell = in_rows == DS4_GVQ_ROWS_BF16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t qcell = q_rows == DS4_GVQ_ROWS_BF16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t query = (uint64_t)DS4_L33_HEADS * DS4_L33_KEY * sizeof(float), weights = DS4_L33_HEADS * sizeof(float);
    const struct { ds4_gpu_tensor *of; uint64_t skip, row; } spans[VIEWS] = {
        [NORM] = {g->norm, row0 * L31_EMBD * cell, L31_EMBD * cell},
        [RANK] = {g->q_rank_norm, (uint64_t)row0 * L31_Q_RANK * sizeof(float), L31_Q_RANK * sizeof(float)},
        [POSITIONS] = {g->positions, (uint64_t)row0 * 3u * sizeof(int32_t), 3u * sizeof(int32_t)},
        [Q] = {g->q, row0 * L31_QDIM * qcell, L31_QDIM * qcell},
        [HEADS] = {g->heads, row0 * L31_VDIM * qcell, L31_VDIM * qcell},
        [QUERY] = {g->g, 0u, query},
        [WEIGHTS] = {g->g, rows * query, weights},
        [BLOCKS] = {g->g, rows * (query + weights), DS4_L33_TOP * sizeof(int32_t)},
    };
    ds4_gpu_tensor *v[VIEWS] = {0};
    bool ok = true;
    for (uint32_t i = 0; i < VIEWS; i++) {
        v[i] = ds4_gpu_tensor_view(spans[i].of, spans[i].skip, rows * spans[i].row);
        ok = ok && v[i];
    }
    ds4_l33_cache cache = l33_cache(g, il);
    // Short calls keep F32 operands in the 64-row absorbed buffers.
    const bool wide = rows >= L31_MLA_EXPAND_MIN;
    const ds4_l33_scratch scratch = {wide ? g->k : g->q_abs, wide ? g->v : g->latent_out, g->f};
    ok = ok && l31_mm(g, m, v[QUERY], l->indexer_attn_q_b, v[RANK], rows, DS4_GVQ_BF16) &&
        l33_mm(g, m, v[WEIGHTS], l->indexer_proj, v[NORM], in_rows, rows) &&
        ds4_gpu_ling3vl_mrope(v[QUERY], v[POSITIONS], g->inv_freq, rows, DS4_L33_HEADS, DS4_L33_KEY, 0u, L31_ROPE,
            L31_ROPE / 2u, 0u, L31_HW_PAIRS, g->rope_attn) &&
        ds4_gpu_l33_select(g->gvq, v[BLOCKS], v[QUERY], v[WEIGHTS], &cache, pos + row0, rows, g->f) &&
        l33_stage(g, il, v[BLOCKS], rows);
    cache = l33_cache(g, il);
    ok = ok && ds4_gpu_l33_attend(g->gvq, v[HEADS], v[Q], q_rows, v[BLOCKS], &cache, g->k_b[il], g->v_b[il], pos + row0, rows,
            scale, &scratch) &&
        (!cache.cold || ds4_gpu_minimax_mark());
    for (uint32_t i = 0; i < VIEWS; i++) { ds4_gpu_tensor_free(v[i]); }
    if (!ok) { fprintf(stderr, "ds4: Ling-3.3 sparse attention failed (%u rows at %u)\n", rows, pos + row0); }
    return ok;
}
