/* Agnes-3.1-Pro's vision tower, one image at a time: the largest image sets
 * the scratch, not the sum of four. Its 27 blocks are Ling-3.2's (16 heads of
 * 72, BF16), so that tower's fused passes (cuda/l32_vit_rows.cuh) run here.
 *
 *   patches -> hidden -> normed -[qkv]-> queries, sums -[attention]-> normed
 *           -[out]-> sums -> hidden -> normed -[up, GELU, down]-> sums -> ...
 *           -> normed -[merger]-> features
 *
 * DS4_AGNES_VISION=0 keeps Qwen's tower, every image in one pass. */

enum {
    AGNES_SIGHT_ROWS = 1024, // patches whose widest rows are held at a time
    AGNES_SIGHT_ALIGN = 256,
};

// Bytes for P patches, S of them in the wide rows.
#define AGNES_SIGHT_BUFFERS(X, P, S) \
    X(wide, (S) * DS4_QWEN_VISION_FF * sizeof(float)) /* patches, then QKV or FFN rows */ \
    X(active, (S) * DS4_QWEN_VISION_FF * sizeof(uint16_t)) \
    X(hidden, (P) * DS4_QWEN_VISION_HIDDEN * sizeof(float)) \
    X(normed, (P) * DS4_QWEN_VISION_HIDDEN * sizeof(uint16_t)) /* the next product's input */ \
    X(sums, (P) * DS4_QWEN_VISION_HIDDEN * sizeof(float)) /* a product's rows, or keys and values */ \
    X(queries, (P) * DS4_QWEN_VISION_HIDDEN * sizeof(uint16_t)) \
    X(taps, (P) * 4u * sizeof(int32_t)) \
    X(shares, (P) * 4u * sizeof(float)) \
    X(height, (P) * sizeof(int32_t)) \
    X(width, (P) * sizeof(int32_t))

typedef struct {
#define AGNES_SIGHT_FIELD(name, n) ds4_gpu_tensor *name;
    AGNES_SIGHT_BUFFERS(AGNES_SIGHT_FIELD, 0, 0)
#undef AGNES_SIGHT_FIELD
    ds4_gpu_tensor *slab; // what the others are views of
    const ds4_model *model;
    const ds4_qwen_vision_weights *tower;
} agnes_sight;

static uint64_t agnes_sight_slice(uint64_t patches) {
    return patches < AGNES_SIGHT_ROWS ? patches : AGNES_SIGHT_ROWS;
}

static uint64_t agnes_sight_aligned(uint64_t bytes) {
    return (bytes + AGNES_SIGHT_ALIGN - 1u) / AGNES_SIGHT_ALIGN * AGNES_SIGHT_ALIGN;
}

static uint64_t agnes_sight_bytes(uint64_t patches) {
    uint64_t bytes = 0u;
#define AGNES_SIGHT_ADD(name, n) bytes += agnes_sight_aligned(n);
    AGNES_SIGHT_BUFFERS(AGNES_SIGHT_ADD, patches, agnes_sight_slice(patches))
#undef AGNES_SIGHT_ADD
    return bytes;
}

// What ds4_qwen_vision_host holds of an image meanwhile.
static uint64_t agnes_sight_host_bytes(uint64_t patches) {
    return patches * (DS4_QWEN_VISION_PATCH_DIM * sizeof(float) + 4u * sizeof(int32_t) +
                      4u * sizeof(float) + 4u * sizeof(int32_t));
}

static void agnes_sight_free(agnes_sight *s) {
#define AGNES_SIGHT_FREE(name, n) ds4_gpu_tensor_free(s->name);
    AGNES_SIGHT_BUFFERS(AGNES_SIGHT_FREE, 0, 0)
#undef AGNES_SIGHT_FREE
    ds4_gpu_tensor_free(s->slab);
    memset(s, 0, sizeof(*s));
}

static bool agnes_sight_alloc(agnes_sight *s, uint64_t patches) {
    uint64_t at = 0u;
    s->slab = ds4_gpu_tensor_alloc(agnes_sight_bytes(patches));
    bool ok = s->slab != NULL;
#define AGNES_SIGHT_VIEW(name, n) \
    s->name = ok ? ds4_gpu_tensor_view(s->slab, at, n) : NULL; \
    ok = s->name != NULL; \
    at += agnes_sight_aligned(n);
    AGNES_SIGHT_BUFFERS(AGNES_SIGHT_VIEW, patches, agnes_sight_slice(patches))
#undef AGNES_SIGHT_VIEW
    return ok;
}

static bool agnes_sight_mul(const agnes_sight *s, ds4_gpu_tensor *out, const ds4_tensor *w,
                            const ds4_gpu_tensor *rows16, uint64_t rows) {
    return ds4_gpu_matmul_bf16_input_tensor(out, s->model->map, s->model->size, w->abs_offset,
                                            w->dim[0], w->dim[1], rows16, rows) != 0;
}

// hidden += sums + bias, then normed = LayerNorm(hidden); no bias, no sum.
static bool agnes_sight_norm(const agnes_sight *s, const ds4_tensor *bias, const ds4_tensor *gain,
                             const ds4_tensor *shift, uint32_t rows) {
    return ds4_gpu_l32_vit_norm(s->normed, s->hidden, bias ? s->sums : NULL, s->model->map,
                                s->model->size, (bias ? bias : gain)->abs_offset, gain->abs_offset,
                                shift->abs_offset, rows, 1e-6f) != 0;
}

static bool agnes_sight_embed(const agnes_sight *s, const ds4_qwen_vision_host *host) {
    const uint64_t in = DS4_QWEN_VISION_PATCH_DIM * sizeof(float);
    const uint64_t out = DS4_QWEN_VISION_HIDDEN * sizeof(float), word = sizeof(int32_t);
    const uint32_t rows = host->patch_rows;
    bool ok = true;
    for (uint32_t r = 0u; ok && r < rows; r += AGNES_SIGHT_ROWS) {
        const uint32_t n = (uint32_t)agnes_sight_slice(rows - r);
        ds4_gpu_tensor *to = ds4_gpu_tensor_view(s->hidden, r * out, n * out);
        ok = to && ds4_gpu_tensor_write(s->wide, 0, host->patches + (size_t)r * DS4_QWEN_VISION_PATCH_DIM, n * in) &&
             plain_graph_matmul_tensor(to, s->model, s->tower->patch_weight, DS4_QWEN_VISION_PATCH_DIM,
                                       DS4_QWEN_VISION_HIDDEN, s->wide, n);
        ds4_gpu_tensor_free(to);
    }
    return ok && ds4_gpu_tensor_write(s->taps, 0, host->position_indices, 4u * word * rows) &&
           ds4_gpu_tensor_write(s->shares, 0, host->position_weights, 4u * sizeof(float) * rows) &&
           ds4_gpu_tensor_write(s->height, 0, host->height_positions, word * rows) &&
           ds4_gpu_tensor_write(s->width, 0, host->width_positions, word * rows) &&
           ds4_gpu_qwen4exp_vision_patch_position_tensor(
               s->hidden, s->model->map, s->model->size, s->tower->patch_bias->abs_offset,
               s->tower->position_weight->abs_offset, s->tower->position_weight->type, s->taps,
               s->shares, rows, DS4_QWEN_VISION_HIDDEN);
}

static bool agnes_sight_attend(const agnes_sight *s, const ds4_qwen_vision_layer_weights *l, uint32_t rows) {
    const uint64_t in = DS4_QWEN_VISION_HIDDEN * sizeof(uint16_t);
    bool ok = true;
    for (uint32_t r = 0u; ok && r < rows; r += AGNES_SIGHT_ROWS) {
        const uint32_t n = (uint32_t)agnes_sight_slice(rows - r);
        ds4_gpu_tensor *from = ds4_gpu_tensor_view(s->normed, r * in, n * in);
        ok = from && agnes_sight_mul(s, s->wide, l->qkv_weight, from, n) &&
             ds4_gpu_l32_vit_qkv(s->queries, s->sums, s->wide, s->model->map, s->model->size,
                                 l->qkv_bias->abs_offset, s->height, s->width, r, n, rows, 10000.0f);
        ds4_gpu_tensor_free(from);
    }
    return ok && ds4_gpu_l32_vit_planes(s->normed, s->queries, s->sums, rows) &&
           agnes_sight_mul(s, s->sums, l->output_weight, s->normed, rows);
}

static bool agnes_sight_mlp(const agnes_sight *s, const ds4_qwen_vision_layer_weights *l, uint32_t rows) {
    const uint64_t in = DS4_QWEN_VISION_HIDDEN * sizeof(uint16_t), out = DS4_QWEN_VISION_HIDDEN * sizeof(float);
    bool ok = true;
    for (uint32_t r = 0u; ok && r < rows; r += AGNES_SIGHT_ROWS) {
        const uint32_t n = (uint32_t)agnes_sight_slice(rows - r);
        ds4_gpu_tensor *from = ds4_gpu_tensor_view(s->normed, r * in, n * in);
        ds4_gpu_tensor *to = ds4_gpu_tensor_view(s->sums, r * out, n * out);
        ok = from && to && agnes_sight_mul(s, s->wide, l->ffn_up_weight, from, n) &&
             ds4_gpu_l32_vit_gelu(s->active, s->wide, s->model->map, s->model->size, l->ffn_up_bias->abs_offset, n,
                                  DS4_QWEN_VISION_FF, DS4_L32_GELU_TANH) &&
             agnes_sight_mul(s, to, l->ffn_down_weight, s->active, n);
        ds4_gpu_tensor_free(from);
        ds4_gpu_tensor_free(to);
    }
    return ok;
}

// One image into its F32 rows of `features`.
static bool agnes_sight_run(const agnes_sight *s, const ds4_qwen_vision_host *host, ds4_gpu_tensor *features) {
    const ds4_qwen_vision_weights *v = s->tower;
    const uint32_t rows = host->patch_rows, merged = host->feature_rows;
    bool ok = agnes_sight_embed(s, host) &&
              agnes_sight_norm(s, NULL, v->layer[0].norm1_weight, v->layer[0].norm1_bias, rows);
    for (uint32_t il = 0u; ok && il < DS4_QWEN_VISION_LAYER_COUNT; il++) {
        const ds4_qwen_vision_layer_weights *l = &v->layer[il];
        const bool last = il + 1u == DS4_QWEN_VISION_LAYER_COUNT;
        ok = agnes_sight_attend(s, l, rows) &&
             agnes_sight_norm(s, l->output_bias, l->norm2_weight, l->norm2_bias, rows) &&
             agnes_sight_mlp(s, l, rows) &&
             agnes_sight_norm(s, l->ffn_down_bias, last ? v->merger_norm_weight : l[1].norm1_weight,
                              last ? v->merger_norm_bias : l[1].norm1_bias, rows);
    }
    return ok && agnes_sight_mul(s, s->hidden, v->merger_up_weight, s->normed, merged) &&
           ds4_gpu_l32_vit_gelu(s->normed, s->hidden, s->model->map, s->model->size, v->merger_up_bias->abs_offset,
                                merged, DS4_QWEN_VISION_MERGED, DS4_L32_GELU_EXACT) &&
           agnes_sight_mul(s, features, v->merger_down_weight, s->normed, merged) &&
           ds4_gpu_qwen4exp_vision_bias_tensor(features, s->model->map, s->model->size,
                                               v->merger_down_bias->abs_offset, merged, DS4_N_EMBD);
}

/* Projects the images that end past the `cached` tokens; a cached prefix
 * needs no rows of its own. `largest` is their most patches. */
static bool agnes_see(ds4_gpu_tensor *features, const ds4_model *model, const ds4_qwen_vision_weights *tower,
                      const ds4_qwen_image_input *images, uint32_t count, uint32_t cached, uint64_t largest,
                      char *error, size_t error_size) {
    const uint64_t row = (uint64_t)DS4_N_EMBD * sizeof(float);
    agnes_sight s = {.model = model, .tower = tower};
    bool ok = features && agnes_sight_alloc(&s, largest);
    uint64_t at = 0u;
    for (uint32_t i = 0u; ok && i < count; i++) {
        const uint32_t tokens = images[i].grid_h * images[i].grid_w / 4u;
        if (images[i].token_offset + tokens > cached) {
            ds4_qwen_vision_host host = {0};
            ds4_gpu_tensor *to = ds4_gpu_tensor_view(features, at * row, tokens * row);
            ok = to && qwen4exp_vision_host_prepare(&images[i], 1u, &host, error, error_size) &&
                 host.patch_rows <= largest && agnes_sight_run(&s, &host, to);
            ds4_gpu_tensor_free(to);
            qwen4exp_vision_host_free(&host);
        }
        at += tokens;
    }
    agnes_sight_free(&s);
    if (!ok && error && error_size && !error[0]) { snprintf(error, error_size, "vision tower failed"); }
    return ok;
}
