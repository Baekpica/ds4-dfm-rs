/* Agnes-3.1-Pro's wide passes: Qwen4Exp's blocks on their own kernels. The
 * four streams stay in FP16 in graph->hidden[0], where each visit between two
 * blocks rewrites them; graph->hidden[1] holds them in F32 for the n-gram
 * block. A block finds its input in graph->hc.mixed, F32,
 * graph->hc.normed_bf16 and graph->agnes_codes, S8 tiles, and writes
 * graph->block, BF16. */

static bool agnes_visit(ds4_qwen_gpu_graph *graph, const ds4_model *model,
                        const ds4_qwen_hc_weights *w, ds4_agnes_from from,
                        const ds4_gpu_tensor *y, uint32_t first, uint32_t rows) {
    const ds4_agnes_visit visit = {
        w->norm->abs_offset, w->mix_down->abs_offset,
        w->inject ? w->inject->abs_offset : 0u, w->mix_up->abs_offset};
    const ds4_gpu_tensor *f32 =
        from == DS4_AGNES_F32_ROW ? graph->embedding : graph->hidden[1];

    return ds4_gpu_agnes_hc(graph->hidden[0], f32, from, y, graph->hc.injection,
                            graph->hc.mixed, graph->hc.normed_bf16, model->map,
                            &visit, first, rows, DS4_RMS_EPS) != 0 &&
           (!w->inject ||
            ds4_gpu_agnes_encode(graph->agnes_codes, graph->hc.normed_bf16,
                                 DS4_AGNES_BF16, DS4_N_EMBD, rows) != 0);
}

// out = W codes, BF16.
static bool agnes_project(const ds4_model *model, ds4_gpu_tensor *out,
                          const ds4_tensor *w, const ds4_gpu_tensor *codes,
                          uint32_t rows) {
    const ds4_agnes_matrix m = {w->abs_offset, (uint32_t)w->dim[0],
                                (uint32_t)w->dim[1]};
    return ds4_gpu_agnes_project(out, DS4_AGNES_BF16, model->map, &m, codes,
                                 rows) != 0;
}

static bool agnes_bf16_matmul(const ds4_qwen_gpu_graph *graph,
                              const ds4_model *model, ds4_gpu_tensor *out,
                              const ds4_tensor *w, uint32_t rows) {
    return ds4_gpu_matmul_bf16_input_tensor(
               out, model->map, model->size, w->abs_offset, w->dim[0],
               w->dim[1], graph->hc.normed_bf16, rows) != 0;
}

static bool agnes_gdn(ds4_qwen_gpu_graph *graph, ds4_qwen_gdn_state *state,
                      const ds4_model *model,
                      const ds4_qwen_linear_attention_weights *w,
                      uint32_t rows) {
    ds4_qwen_gdn_ws *ws = &graph->gdn_ws;
    ds4_gpu_tensor *inner = graph->agnes_inner_codes;

    return agnes_project(model, ws->qkv_raw, w->qkv, graph->agnes_codes, rows) &&
           agnes_project(model, ws->z, w->z, graph->agnes_codes, rows) &&
           agnes_bf16_matmul(graph, model, ws->b, w->in_b, rows) &&
           agnes_bf16_matmul(graph, model, ws->a, w->in_a, rows) &&
           ds4_gpu_qwen4exp_gdn_controls_tensor(
               ws->beta, ws->g, ws->b, ws->a, model->map, model->size,
               w->a_log->abs_offset, w->dt_bias->abs_offset, rows,
               ws->value_heads) != 0 &&
           ds4_gpu_agnes_gdn(
               inner, state->recurrent, state->conv, ws->qkv_raw, ws->z,
               ws->beta, ws->g, model->map, w->conv->abs_offset,
               w->norm->abs_offset, rows, DS4_RMS_EPS) != 0 &&
           agnes_project(model, graph->block, w->out, inner, rows);
}

static bool agnes_qsa(ds4_qwen_gpu_graph *graph, ds4_qwen_qsa_state *state,
                      const ds4_model *model, const ds4_qwen_qsa_weights *w,
                      uint32_t rows, uint32_t pos0) {
    ds4_qwen_qsa_ws *ws = &graph->qsa_ws;
    ds4_gpu_tensor *inner = graph->agnes_inner_codes;

    return qwen4exp_qsa_forward_impl(
               ws, state, model, w, graph->hc.mixed, graph->block, rows, pos0,
               graph->mrope_active ? graph->mrope_positions : NULL, false,
               QWEN_QSA_ATTENTION) &&
           ds4_gpu_agnes_encode(inner, ws->attention, DS4_AGNES_F32,
                                ws->heads * ws->head_dim, rows) != 0 &&
           agnes_project(model, graph->block, w->output, inner, rows);
}

static bool agnes_moe(ds4_qwen_gpu_graph *graph, const ds4_model *model,
                      const ds4_layer_weights *layer, uint32_t rows) {
    ds4_qwen_moe_ws *ws = &graph->moe_ws;
    ds4_gpu_tensor *inner = graph->agnes_inner_codes;
    const ds4_agnes_experts experts = {
        layer->agnes_experts->abs_offset, layer->agnes_experts->bytes,
        layer->agnes_books};

    return agnes_bf16_matmul(graph, model, ws->router_logits,
                             layer->ffn_gate_inp, rows) &&
           ds4_gpu_qwen4exp_softmax_topk_router_tensor(
               ws->selected, ws->router_weights, ws->router_logits,
               ws->n_expert, ws->n_used, rows) &&
           ds4_gpu_agnes_experts(ws->routed_down, graph->hc.mixed,
                                 ws->selected, ws->router_weights, model->map,
                                 &experts, rows) &&
           agnes_project(model, ws->shared_gate, layer->ffn_gate_shexp,
                         graph->agnes_codes, rows) &&
           agnes_project(model, ws->shared_up, layer->ffn_up_shexp,
                         graph->agnes_codes, rows) &&
           ds4_gpu_agnes_encode_glu(inner, ws->shared_gate, ws->shared_up,
                                    ws->shared_ff, rows) != 0 &&
           agnes_project(model, ws->shared_out, layer->ffn_down_shexp, inner,
                         rows) &&
           agnes_bf16_matmul(graph, model, ws->router_logits,
                             layer->ffn_shexp_gate_inp, rows) &&
           ds4_gpu_agnes_sum(graph->block, ws->routed_down, ws->shared_out,
                             ws->router_logits, DS4_AGNES_BF16, rows);
}

// The n-gram block between blocks 0 and 1 reads and writes F32 streams.
static bool agnes_ngrams(ds4_qwen_gpu_graph *graph, const ds4_model *model,
                         const ds4_layer_weights *layer, ds4_ple_store *store,
                         ds4_qwen38_ple_cuda *cuda, uint32_t rows,
                         const int *next_tokens, uint32_t next_rows) {
    char error[256] = {0};
    if (!ds4_gpu_agnes_unfold(graph->hidden[1], graph->hidden[0], graph->block,
                              graph->hc.injection, rows)) {
        return false;
    }
    if (!qwen4exp_ple_forward(&graph->ple, cuda, model, &layer->qwen_ple,
                              graph->hidden[1], rows, 0u, error,
                              sizeof(error))) {
        fprintf(stderr, "ds4: Agnes n-gram block failed: %s\n",
                error[0] ? error : "compute failure");
        return false;
    }
    qwen4exp_ple_lookahead(&graph->ple, store, next_tokens, next_rows);
    return agnes_visit(graph, model, &layer->qwen_attn_hc,
                       DS4_AGNES_F32_STREAMS, NULL, 0u, rows);
}

/* From graph->embedding to the head's input: the last `head_rows` rows of it
 * in graph->hc.mixed. */
static bool agnes_blocks(ds4_qwen_gpu_graph *graph, const ds4_model *model,
                         const ds4_weights *weights, ds4_ple_store *store,
                         ds4_qwen38_ple_cuda *cuda, uint32_t rows,
                         uint32_t pos0, uint32_t head_rows,
                         const int *next_tokens, uint32_t next_rows) {
    if (!agnes_visit(graph, model, &weights->layer[0].qwen_attn_hc,
                     DS4_AGNES_F32_ROW, NULL, 0u, rows)) {
        return false;
    }

    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const ds4_layer_weights *layer = &weights->layer[il];
        if (il == 1u && !agnes_ngrams(graph, model, layer, store, cuda, rows,
                                      next_tokens, next_rows)) {
            return false;
        }

        const bool attended = ds4_qwen4exp_layer_is_full_attention(il)
            ? agnes_qsa(graph, &graph->qsa_state[il], model, &layer->qwen_qsa,
                        rows, pos0)
            : agnes_gdn(graph, &graph->gdn_state[il], model,
                        &layer->qwen_linear_attn, rows);
        if (!attended ||
            !agnes_visit(graph, model, &layer->qwen_ffn_hc, DS4_AGNES_STATE,
                         graph->block, 0u, rows) ||
            !agnes_moe(graph, model, layer, rows)) {
            return false;
        }
        if (il != 0u && il + 1u < DS4_N_LAYER &&
            !agnes_visit(graph, model, &weights->layer[il + 1u].qwen_attn_hc,
                         DS4_AGNES_STATE, graph->block, 0u, rows)) {
            return false;
        }
    }

    return head_rows == 0u ||
           agnes_visit(graph, model, &weights->qwen_input_hc, DS4_AGNES_STATE,
                       graph->block, rows - head_rows, head_rows);
}
