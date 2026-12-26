/* Ling-3.3 DSpark on the serial graph (ds4_ling33.h describes the drafter).
 *
 *   forward   taps after layers 55, 63, 71  ->  context rows in the ring
 *   propose   one five-row block from the anchor, then the Markov chain
 *   verify    anchor + proposals as one forward; its KDA layers read the live
 *             state and write the twin, and keep their raw projections
 *   land      every row kept: the twin is live. Fewer: the kept rows run
 *             again from the live state into the twin, which is then live
 *
 * A snapshot per row (MTP's journal) would take 1.35 GiB and write it on
 * every pass; the twin and the projections take 0.32 GiB. */

#if !defined(DS4_NO_GPU) && !defined(__APPLE__)
static void l33_draft_free(ds4_ling31_graph *g) {
    ds4_l33_dspark *d = &g->dspark;
    ds4_gpu_l33_draft_free(d->gpu);
    for (uint32_t b = 0; b < DS4_L33_DRAFT_LAYERS; b++) {
        ds4_gpu_tensor *t[] = {d->latent[b], d->k_pe[b], d->norm_w[b], d->k_b[b], d->v_b[b]};
        for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) { ds4_gpu_tensor_free(t[i]); }
    }
    for (uint32_t il = 0; il < LING31_LAYERS; il++) {
        for (uint32_t i = 0; i < 2; i++) { ds4_gpu_tensor_free(d->span[i][il]); }
        for (uint32_t i = 0; i < 4; i++) { ds4_gpu_tensor_free(d->other[i][il]); }
    }
    ds4_gpu_tensor *t[] = {d->taps, d->twin, d->kept, d->logits, d->maps};
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) { ds4_gpu_tensor_free(t[i]); }
    memset(d, 0, sizeof(*d));
}

static bool l33_draft_alloc(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w) {
    ds4_l33_dspark *d = &g->dspark;
    const uint64_t row = L31_KV_LORA * sizeof(uint16_t), rope = L31_ROPE * sizeof(uint16_t);
    const uint64_t half = (uint64_t)L31_HEADS * L31_KV_LORA * L31_NOPE * sizeof(uint16_t);
    d->taps = ds4_gpu_tensor_alloc((uint64_t)ling33_tap_rows(g->row_cap) * DS4_L33_TAPS * L31_EMBD * sizeof(uint16_t));
    d->twin = ds4_gpu_tensor_alloc(ling33_twin_bytes());
    d->kept = ds4_gpu_tensor_alloc(ling33_kept_bytes());
    d->logits = ds4_gpu_tensor_alloc((uint64_t)DS4_L33_VERIFY * DS4_N_VOCAB * sizeof(float));
    d->maps = ds4_gpu_tensor_alloc(DS4_L33_DRAFT_LAYERS * ling33_map_bytes());
    if (!d->taps || !d->twin || !d->kept || !d->logits || !d->maps) { return false; }

    uint32_t matrices[DS4_L33_DRAFT_LAYERS][3 * DS4_L33_DRAFT_EXPERTS];
    uint64_t at = 0;
    for (uint32_t b = 0; b < DS4_L33_DRAFT_LAYERS; b++) {
        const ds4_layer_weights *l = &w->layer[LING31_LAYERS + b];
        const ds4_ling31_experts *e = &w->ling31[LING31_LAYERS + b];
        for (uint32_t x = 0; x < DS4_L33_DRAFT_EXPERTS; x++) {
            matrices[b][x] = ling31_index(m, e->gate[x]);
            matrices[b][DS4_L33_DRAFT_EXPERTS + x] = ling31_index(m, e->up[x]);
            matrices[b][2u * DS4_L33_DRAFT_EXPERTS + x] = ling31_index(m, e->down[x]);
        }
        d->latent[b] = ds4_gpu_tensor_alloc(DS4_L33_RING * row);
        d->k_pe[b] = ds4_gpu_tensor_alloc(DS4_L33_RING * rope);
        if (!d->latent[b] || !d->k_pe[b] ||
            !ling31_take(&d->norm_w[b], d->maps, &at, L31_KV_LORA * sizeof(float)) ||
            !ling31_take(&d->k_b[b], d->maps, &at, half) || !ling31_take(&d->v_b[b], d->maps, &at, half) ||
            !ling31_control(g, d->norm_w[b], m, l->attn_kv_a_norm, L31_KV_LORA) ||
            !ds4_gpu_l33_draft_kv_b(g->gvq, d->k_b[b], d->v_b[b], ling31_index(m, l->attn_kv_b))) { return false; }
    }
    // The twin mirrors the pool's KDA part, a layer's tile and tails at a time.
    const uint64_t tile = (uint64_t)L31_KDA_DIM * L31_KDA_HEAD * sizeof(float);
    const uint64_t tail = (uint64_t)L31_KDA_DIM * L31_CONV * sizeof(float);
    for (uint32_t il = 0, j = 0; il < LING31_LAYERS; il++) {
        if (ds4_ling31_layer_is_mla(il)) { continue; }
        const uint64_t bytes = ling31_kda_state_bytes();
        uint64_t cursor = j++ * bytes;
        d->span[0][il] = ds4_gpu_tensor_view(g->state_pool, cursor, bytes);
        d->span[1][il] = ds4_gpu_tensor_view(d->twin, cursor, bytes);
        if (!d->span[0][il] || !d->span[1][il] || !ling31_take(&d->other[0][il], d->twin, &cursor, tile) ||
            !ling31_take(&d->other[1][il], d->twin, &cursor, tail) || !ling31_take(&d->other[2][il], d->twin, &cursor, tail) ||
            !ling31_take(&d->other[3][il], d->twin, &cursor, tail)) { return false; }
    }
    d->gpu = ds4_gpu_l33_draft_create(g->gvq, g->moe, matrices);
    return d->gpu != NULL;
}

// The other of the two states becomes the live one.
static void l33_state_swap(ds4_ling31_graph *g) {
    for (uint32_t il = 0; il < LING31_LAYERS; il++) {
        ds4_gpu_tensor **live[] = {&g->recurrent[il], &g->q_tail[il], &g->k_tail[il], &g->v_tail[il]};
        for (uint32_t i = 0; i < 4; i++) {
            ds4_gpu_tensor *t = *live[i];
            *live[i] = g->dspark.other[i][il];
            g->dspark.other[i][il] = t;
        }
    }
    g->dspark.swapped = !g->dspark.swapped;
}

/* Checkpoints and payloads read the state pool as one block: bring the live
 * KDA state back into it. */
static bool ling31_state_home(ds4_ling31_graph *g) {
    if (!g->dspark.swapped) { return true; }
    if (!ds4_gpu_gvq_copy(g->state_pool, 0u, g->dspark.twin, 0u, ling33_twin_bytes(), 1u)) { return false; }
    l33_state_swap(g);
    return true;
}

static void l33_draft_reset(ds4_ling31_graph *g) {
    if (g->dspark.swapped) { l33_state_swap(g); }
    g->dspark.low = g->dspark.high = 0u;
}

// After a restore without the ring, the context starts over at `pos`.
static void l33_draft_restart(ds4_ling31_graph *g, uint32_t pos) { g->dspark.low = g->dspark.high = pos; }

// Ring rows [from, from + rows) are written: older rows in their slots are gone.
static void l33_ring_mark(ds4_ling31_graph *g, uint32_t from, uint32_t rows) {
    ds4_l33_dspark *d = &g->dspark;
    if (from + rows > d->high) { d->high = from + rows; }
    if (d->high > DS4_L33_RING && d->low < d->high - DS4_L33_RING) { d->low = d->high - DS4_L33_RING; }
}

static bool l33_tap(ds4_ling31_graph *g, uint32_t il, uint32_t rows, ds4_gvq_rows cur_rows) {
    const uint32_t tap = il == 55u ? 0u : il == 63u ? 1u : il == LING31_LAYERS - 1u ? 2u : DS4_L33_TAPS;
    if (!g->dspark.gpu || tap == DS4_L33_TAPS) { return true; }
    const uint32_t n = ling33_tap_rows(rows);
    return ds4_gpu_l33_tap(g->dspark.taps, g->cur, cur_rows, tap, rows - n, n) != 0;
}

/* Latent and rotary keys of `rows` rows of block b from normalized `x`, into
 * ring slots from row `pos` on; `positions` holds their (t, h, w). */
static bool l33_ring_store(ds4_ling31_graph *g, uint32_t b, const ds4_gpu_tensor *positions, uint32_t rows, uint32_t pos) {
    const ds4_l33_dspark *d = &g->dspark;
    if (!ds4_gpu_ling3vl_mrope(g->kv_raw, positions, g->inv_freq, rows, 1u, L31_KV_ROW, L31_KV_LORA, L31_ROPE,
            L31_ROPE / 2u, 0u, L31_HW_PAIRS, g->rope_attn) ||
        !ds4_gpu_l31_latent_norm(g->kv_norm, g->kv_raw, d->norm_w[b], rows, DS4_RMS_EPS)) { return false; }
    bool ok = true;
    for (uint32_t done = 0; ok && done < rows;) {
        const uint32_t slot = (pos + done) % DS4_L33_RING;
        const uint32_t n = rows - done < DS4_L33_RING - slot ? rows - done : DS4_L33_RING - slot;
        ds4_gpu_tensor *norm = ds4_gpu_tensor_view(g->kv_norm, (uint64_t)done * L31_KV_LORA * sizeof(float),
            (uint64_t)n * L31_KV_LORA * sizeof(float));
        ds4_gpu_tensor *raw = ds4_gpu_tensor_view(g->kv_raw, (uint64_t)done * L31_KV_ROW * sizeof(float),
            (uint64_t)n * L31_KV_ROW * sizeof(float));
        ok = norm && raw && ds4_gpu_l31_store_latent(d->latent[b], d->k_pe[b], norm, raw, n, slot, DS4_L33_RING,
            DS4_L31_LATENT_BF16);
        ds4_gpu_tensor_free(raw);
        ds4_gpu_tensor_free(norm);
        done += n;
    }
    return ok;
}

/* Context rows of the newest rows of a forward [pos, pos + rows), from their
 * taps. Leaves cur and norm for the head. */
static bool l33_context(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w, uint32_t rows, uint32_t pos) {
    if (!g->dspark.gpu) { return true; }
    g->dspark.drafted = 0u;
    const uint32_t n = ling33_tap_rows(rows), width = DS4_L33_TAPS * L31_EMBD;
    const uint32_t tile = (uint32_t)(ds4_gpu_tensor_bytes(g->k) / (width * sizeof(float)));
    const uint32_t project = ling31_index(m, w->ling33->target_proj);
    if (!tile) { return false; }
    for (uint32_t done = 0; done < n; done += tile) {
        const uint32_t t = n - done < tile ? n - done : tile, row = rows - n + done;
        ds4_gpu_tensor *positions = ds4_gpu_tensor_view(g->positions, (uint64_t)row * 3u * sizeof(int32_t),
            (uint64_t)t * 3u * sizeof(int32_t));
        bool ok = positions && ds4_gpu_l33_widen(g->k, g->dspark.taps, (uint64_t)done * width, (uint64_t)t * width) &&
            ds4_gpu_l33_q8(g->gvq, &g->attn_out, &project, 1u, g->k, t) &&
            l31_norm(g, m, g->ffn_out, g->attn_out, w->ling33->target_norm, t, L31_EMBD);
        for (uint32_t b = 0; ok && b < DS4_L33_DRAFT_LAYERS; b++) {
            const uint32_t kv = ling31_index(m, w->layer[LING31_LAYERS + b].attn_kv_a_mqa);
            ok = ds4_gpu_l33_q8(g->gvq, &g->kv_raw, &kv, 1u, g->ffn_out, t) && l33_ring_store(g, b, positions, t, pos + row);
        }
        ds4_gpu_tensor_free(positions);
        if (!ok) { fprintf(stderr, "ds4: Ling-3.3 drafter context failed (%u rows at %u)\n", rows, pos); return false; }
    }
    // A longer chunk leaves a gap before the rows it tapped.
    if (n < rows) { l33_draft_restart(g, pos + rows - n); }
    l33_ring_mark(g, pos + rows - n, n);
    return true;
}

// One drafter block over norm = attn_norm(cur); leaves norm = next(cur).
static bool l33_draft_layer(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w, uint32_t b,
        uint32_t pos, uint32_t keep, const ds4_tensor *next) {
    enum { N = DS4_L33_BLOCK };
    const ds4_layer_weights *l = &w->layer[LING31_LAYERS + b];
    const ds4_l33_dspark *d = &g->dspark;
    const float scale = 1.0f / sqrtf((float)L31_KEY);
    ds4_gpu_tensor *const lows[] = {g->q_rank, g->kv_raw}, *const mids[] = {g->k, g->v};
    const uint32_t lows_w[] = {ling31_index(m, l->attn_q_a), ling31_index(m, l->attn_kv_a_mqa)};
    const uint32_t mids_w[] = {ling31_index(m, l->ffn_gate_shexp), ling31_index(m, l->ffn_up_shexp)};
    const uint32_t q_b = ling31_index(m, l->attn_q_b), dense = ling31_index(m, l->attn_output);
    const uint32_t down = ling31_index(m, l->ffn_down_shexp);
    return ds4_gpu_l33_q8(g->gvq, lows, lows_w, 2u, g->norm, N) &&
        l31_mm(g, m, g->head_gate, l->attn_gate, g->norm, N, DS4_GVQ_BF16) &&
        l31_norm(g, m, g->q_rank_norm, g->q_rank, l->attn_q_a_norm, N, L31_Q_RANK) &&
        ds4_gpu_l33_q8(g->gvq, &g->q, &q_b, 1u, g->q_rank_norm, N) &&
        ds4_gpu_ling3vl_mrope(g->q, g->positions, g->inv_freq, N, L31_HEADS, L31_KEY, L31_NOPE, L31_ROPE,
            L31_ROPE / 2u, 0u, L31_HW_PAIRS, g->rope_attn) &&
        l33_ring_store(g, b, g->positions, N, pos) &&
        ds4_gpu_l31_absorb(g->q_abs, g->q, d->k_b[b], N) &&
        ds4_gpu_l33_window(g->gvq, g->latent_out, g->q, g->q_abs, d->latent[b], d->k_pe[b], N, pos - keep, keep + N, scale) &&
        ds4_gpu_l31_value(g->heads, g->latent_out, d->v_b[b], N) &&
        ds4_gpu_step37_gate(g->heads, g->head_gate, L31_HEADS, N) &&
        ds4_gpu_l33_q8(g->gvq, &g->attn_out, &dense, 1u, g->heads, N) &&
        l31_residual_norm(g, m, g->attn_out, DS4_GVQ_ROWS_F32, l->ffn_norm, N, DS4_GVQ_ROWS_F32, DS4_L31_RES_F32) &&
        l31_mm(g, m, g->router, l->ffn_gate_inp, g->norm, N, DS4_GVQ_F32) &&
        ds4_gpu_l33_draft_router(g->gvq, g->selected, g->route_weights, g->router, ling31_index(m, l->ffn_exp_probs_b), N,
            DS4_EXPERT_WEIGHT_SCALE) &&
        ds4_gpu_l33_q8(g->gvq, mids, mids_w, 2u, g->norm, N) &&
        ds4_gpu_l31_swiglu(g->f, g->k, g->v, N, L31_FF, INFINITY, DS4_GVQ_ROWS_F32) &&
        ds4_gpu_l33_q8(g->gvq, &g->attn_out, &down, 1u, g->f, N) &&
        ds4_gpu_l33_draft_moe(d->gpu, b, g->ffn_out, g->norm, g->selected, g->route_weights, N, g->attn_out) &&
        l31_residual_norm(g, m, g->ffn_out, DS4_GVQ_ROWS_F32, next, N, DS4_GVQ_ROWS_F32, DS4_L31_RES_F32);
}

/* Greedy proposals for rows pos + 1 .. pos + 5 after `anchor` at `pos`. The
 * block always runs its five rows: they attend each other. */
static bool l33_propose(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w, int anchor, uint32_t pos) {
    ds4_l33_dspark *d = &g->dspark;
    if (d->drafted == pos && d->anchor == anchor) { return true; }
    d->drafted = 0u;
    int block[DS4_L33_BLOCK] = {anchor};
    for (uint32_t i = 1; i < DS4_L33_BLOCK; i++) { block[i] = DS4_L33_MASK; }
    const uint32_t held = pos > d->low ? pos - d->low : 0u, keep = held < DS4_L33_WINDOW ? held : DS4_L33_WINDOW;
    if (d->high < pos || !l31_embed(g, m, w, block, DS4_L33_BLOCK, pos) ||
        !l31_norm(g, m, g->norm, g->cur, w->layer[LING31_LAYERS].attn_norm, DS4_L33_BLOCK, L31_EMBD)) { return false; }
    for (uint32_t b = 0; b < DS4_L33_DRAFT_LAYERS; b++) {
        const ds4_tensor *next = b + 1u < DS4_L33_DRAFT_LAYERS ? w->layer[LING31_LAYERS + b + 1u].attn_norm : w->ling33->final_norm;
        if (!l33_draft_layer(g, m, w, b, pos, keep, next)) { return false; }
    }
    l33_ring_mark(g, pos, DS4_L33_BLOCK);
    const ds4_l33_chain chain = {ling31_index(m, w->ling33->markov_w1), ling31_index(m, w->ling33->markov_w2),
        ling31_index(m, w->ling33->confidence), ling31_index(m, w->ling33->confidence_bias), g->cur};
    if (!l31_logits(g, m, w, d->logits, g->norm, DS4_L33_BLOCK) ||
        !ds4_gpu_l33_markov(g->gvq, d->proposed, d->confidence, d->logits, g->f, &chain, DS4_N_VOCAB, DS4_L33_BLOCK, anchor)) {
        return false;
    }
    for (uint32_t i = 0; i < DS4_L33_BLOCK; i++) {
        if (d->proposed[i] < 0 || (uint32_t)d->proposed[i] >= DS4_N_VOCAB || !isfinite(d->confidence[i])) { return false; }
    }
    d->anchor = anchor;
    d->drafted = pos;
    if (getenv("DS4_MTP_SPEC_LOG")) {
        fprintf(stderr, "ds4: Ling-3.3 DSpark at %u after %d:", pos, anchor);
        for (uint32_t i = 0; i < DS4_L33_BLOCK; i++) { fprintf(stderr, " %d (%.3f)", d->proposed[i], d->confidence[i]); }
        fprintf(stderr, "\n");
    }
    return true;
}

// KDA layer `il`'s raw rows of the current verify pass.
static bool l33_kept_rows(const ds4_ling31_graph *g, uint32_t il, uint32_t rows, ds4_gpu_tensor *out[L33_KEPT]) {
    const uint32_t cols[L33_KEPT] = {L31_KDA_DIM, L31_KDA_DIM, L31_KDA_DIM, L31_KDA_DIM, L31_HEADS};
    // Every eighth layer before `il` is attention.
    uint64_t at = (uint64_t)(il - il / LING31_LAYER_GROUP) * DS4_L33_VERIFY * L33_KEPT_COLS * sizeof(float);
    bool ok = true;
    for (uint32_t i = 0; i < L33_KEPT; i++) {
        out[i] = ds4_gpu_tensor_view(g->dspark.kept, at, (uint64_t)rows * cols[i] * sizeof(float));
        at += (uint64_t)DS4_L33_VERIFY * cols[i] * sizeof(float);
        ok = ok && out[i];
    }
    return ok;
}

static bool l33_recur(ds4_ling31_graph *g, uint32_t il, uint32_t rows, ds4_gpu_tensor *const in[L33_KEPT]) {
    const ds4_l33_dspark *d = &g->dspark;
    const uint32_t live = d->swapped ? 1u : 0u;
    const ds4_l33_kda kda = {in[0], in[1], in[2], in[3], in[4], g->q_conv[il], g->k_conv[il], g->v_conv[il],
        g->a_log[il], g->dt_bias[il]};
    return ds4_gpu_l33_kda(g->heads, d->span[live][il], d->span[1u - live][il], &kda, rows, L31_HEADS,
        DS4_KDA_GATE_CLAMP_MIN) != 0;
}

// l31_kda for a verify pass: from the live state into the other one.
static bool l33_kda_verify(ds4_ling31_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il, uint32_t rows) {
    ds4_gpu_tensor *in[L33_KEPT] = {0};
    bool ok = l33_kept_rows(g, il, rows, in);
    ds4_gpu_tensor *const outs[] = {in[0], in[1], in[2], g->g, in[3]};
    const ds4_tensor *const ws[] = {l->kda_q, l->kda_k, l->kda_v, l->kda_g_a, l->kda_f_a};
    ok = ok && l31_mm_many(g, m, outs, ws, 5u, g->norm, rows) &&
        l31_mm(g, m, in[4], l->kda_beta, g->norm, rows, DS4_GVQ_BF16) && l33_recur(g, il, rows, in) &&
        ds4_gpu_gvq_rms(g->gvq, g->heads, g->heads, g->g, ling31_index(m, l->kda_o_norm), rows * L31_HEADS, L31_KDA_HEAD,
            DS4_RMS_EPS, DS4_GVQ_GATED_RMS) &&
        l31_mm(g, m, g->attn_out, l->kda_output, g->heads, rows, DS4_GVQ_BF16);
    for (uint32_t i = 0; i < L33_KEPT; i++) { ds4_gpu_tensor_free(in[i]); }
    return ok;
}

// The target's rows for trial[0..n) at `pos`: argmax ids, and logits kept on the device.
static bool l33_verify(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w, uint32_t n, uint32_t pos, int *target) {
    if (n < 2u || n > DS4_L33_VERIFY || !l31_embed(g, m, w, g->mtp_trial, n, pos)) { return false; }
    g->dspark.verify = true;
    const bool ran = l31_trunk(g, m, w, n, pos);
    g->dspark.verify = false;
    bool ok = ran && l33_context(g, m, w, n, pos) && l31_norm(g, m, g->norm, g->cur, w->output_norm, n, L31_EMBD) &&
        l31_logits(g, m, w, g->dspark.logits, g->norm, n) &&
        ds4_gpu_argmax_rows_tensor(g->token, g->dspark.logits, DS4_N_VOCAB, n) &&
        l31_step_read(g->token, 0u, target, (uint64_t)n * sizeof(*target));
    for (uint32_t i = 0; ok && i < n; i++) { ok = target[i] >= 0 && (uint32_t)target[i] < DS4_N_VOCAB; }
    return ok;
}

/* Frontier after `keep` of the verified rows. Latent, key and context rows
 * past it are rewritten before any read. */
static bool l33_land(ds4_ling31_graph *g, uint32_t keep, float *logits) {
    const uint64_t vocab = (uint64_t)DS4_N_VOCAB * sizeof(float);
    if (!keep || keep > g->mtp_n) { return false; }
    for (uint32_t il = 0; keep < g->mtp_n && il < LING31_LAYERS; il++) {
        if (ds4_ling31_layer_is_mla(il)) { continue; }
        ds4_gpu_tensor *in[L33_KEPT] = {0};
        const bool ok = l33_kept_rows(g, il, keep, in) && l33_recur(g, il, keep, in);
        for (uint32_t i = 0; i < L33_KEPT; i++) { ds4_gpu_tensor_free(in[i]); }
        if (!ok) { return false; }
    }
    l33_state_swap(g);
    if (!ds4_gpu_gvq_copy(g->logits, 0u, g->dspark.logits, (keep - 1u) * vocab, vocab, 1u) ||
        !l31_step_read(g->dspark.logits, (keep - 1u) * vocab, logits, vocab)) { return false; }
    g->position = g->mtp_start + keep;
    g->mtp_n = 0u;
    return true;
}
#endif
