/* Ling-3.3 DSpark drafter and wide verify passes; included once by
 * ds4_cuda.cu after ds4_ernie55_gpu.cuh, whose Markov logits it reuses. */
#include "cuda/l33_draft.cuh"

enum { L33_Q8_0 = 8, L33_Q8_BLOCK = 32, L33_Q8_BYTES = 34, L33_DRAFT_TABLE = 3 * DS4_L33_DRAFT_EXPERTS };

// Union scratch, then one device table per drafter block.
static uint64_t l33_draft_tables() { return l33_union_plan().bytes; }
static uint64_t l33_draft_scratch() {
    return l33_draft_tables() + (uint64_t)DS4_L33_DRAFT_LAYERS * L33_DRAFT_TABLE * sizeof(uint32_t);
}

struct ds4_l33_draft {
    ds4_gvq_ctx *gvq = nullptr;   // borrowed
    ds4_l31_moe *moe = nullptr;   // borrowed: launch grid; its wide verify passes use this scratch
    ds4_gpu_tensor *scratch = nullptr;
    const void *book[DS4_L33_DRAFT_LAYERS] = {};
};

extern "C" uint64_t ds4_gpu_l33_draft_bytes(void) { return l33_draft_scratch(); }

extern "C" void ds4_gpu_l33_draft_free(ds4_l33_draft *draft) {
    if (!draft) { return; }
    if (draft->moe && draft->moe->wide == draft) { draft->moe->wide = nullptr; }
    ds4_gpu_tensor_free(draft->scratch);
    delete draft;
}

template <uint32_t BITS, uint32_t USED, uint32_t EXPERTS>
static cudaError_t l33_union_run(ds4_l33_draft *draft, float *out, const float *input, const int32_t *selected,
        const float *weights, const uint32_t *table, const void *book, uint32_t rows, float clamp, const float *shared) {
    return l33_union_launch<BITS, USED, EXPERTS>((uint8_t *)draft->scratch->ptr,
        (const glmvq_source *)draft->gvq->model->device->ptr, draft->moe->decode_blocks, out, input, selected, weights,
        table, book, rows, clamp, shared, draft->gvq->launch, ds4_current_stream());
}

// The trunk's verify passes of five or six rows (ds4_gpu_l31_moe).
static cudaError_t l33_union_trunk(ds4_l33_draft *draft, uint32_t bits, float *out, const float *input,
        const int32_t *selected, const float *weights, const uint32_t *table, const void *book, uint32_t rows,
        float clamp, const float *shared) {
    return bits == 13
        ? l33_union_run<13, L31_USED, L31_EXPERTS>(draft, out, input, selected, weights, table, book, rows, clamp, shared)
        : l33_union_run<12, L31_USED, L31_EXPERTS>(draft, out, input, selected, weights, table, book, rows, clamp, shared);
}

extern "C" ds4_l33_draft *ds4_gpu_l33_draft_create(ds4_gvq_ctx *ctx, ds4_l31_moe *moe,
        const uint32_t matrices[DS4_L33_DRAFT_LAYERS][3 * DS4_L33_DRAFT_EXPERTS]) {
    if (!ctx || !moe || !matrices) { return nullptr; }
    ds4_l33_draft *draft = new (std::nothrow) ds4_l33_draft;
    if (!draft) { return nullptr; }
    draft->gvq = ctx;
    draft->moe = moe;
    draft->scratch = ds4_gpu_tensor_alloc(l33_draft_scratch());
    bool ok = draft->scratch && cuda_ok(l33_union_prepare<12>(), "Ling-3.3 verify experts") &&
        cuda_ok(l33_union_prepare<13>(), "Ling-3.3 verify experts") &&
        cuda_ok(cudaFuncSetAttribute(l33_window_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, L31_FA_SMEM),
            "Ling-3.3 draft attention");
    const auto &sources = ctx->model->source;
    for (uint32_t b = 0; ok && b < DS4_L33_DRAFT_LAYERS; b++) {
        ok = matrices[b][0] < sources.size();
        draft->book[b] = ok ? sources[matrices[b][0]].vq.book : nullptr;
        for (uint32_t i = 0; ok && i < L33_DRAFT_TABLE; i++) {
            ok = matrices[b][i] < sources.size() &&
                l31_matrix_fits(sources[matrices[b][i]], i / DS4_L33_DRAFT_EXPERTS, draft->book[b], 12);
        }
        ok = ok && ds4_gpu_tensor_write(draft->scratch, l33_draft_tables() + b * L33_DRAFT_TABLE * sizeof(uint32_t),
            matrices[b], L33_DRAFT_TABLE * sizeof(uint32_t));
    }
    if (!ok) {
        fprintf(stderr, "ds4: Ling-3.3 drafter experts unavailable\n");
        ds4_gpu_l33_draft_free(draft);
        return nullptr;
    }
    moe->wide = draft;
    return draft;
}

static const void *l33_q8_weight(const ds4_gvq_ctx *ctx, uint32_t index, uint32_t *rows, uint32_t *cols) {
    if (!ctx || index >= ctx->model->source.size()) { return nullptr; }
    const ds4_gvq_record &r = ctx->model->records[index];
    *rows = r.rows;
    *cols = r.cols;
    return r.type == L33_Q8_0 && r.cols % L33_Q8_BLOCK == 0 &&
        r.bytes == (uint64_t)r.rows * r.cols / L33_Q8_BLOCK * L33_Q8_BYTES ? ctx->model->source[index].data : nullptr;
}

extern "C" int ds4_gpu_l33_q8(ds4_gvq_ctx *ctx, ds4_gpu_tensor *const *outs, const uint32_t *weights, uint32_t count,
        const ds4_gpu_tensor *input, uint32_t rows) {
    enum { MOST = 4, VECTOR_ROWS = 4 };
    const void *w[MOST];
    float *out[MOST];
    int m[MOST];
    uint32_t cols = 0;
    if (!count || count > MOST || !rows) { return 0; }
    for (uint32_t i = 0; i < count; i++) {
        uint32_t height = 0, width = 0;
        w[i] = l33_q8_weight(ctx, weights[i], &height, &width);
        if (!w[i] || (i && width != cols) || !gvq_floats(outs[i], (uint64_t)rows * height)) { return 0; }
        cols = width;
        m[i] = (int)height;
        out[i] = (float *)outs[i]->ptr;
    }
    if (!gvq_floats(input, (uint64_t)rows * cols)) { return 0; }
    const cudaStream_t stream = ds4_current_stream();
    const auto *x = (const float *)input->ptr;
    return rows > VECTOR_ROWS
        ? !ds4_mmq_q8_0_dense_bf16_many(w, out, m, (int)count, x, (int)rows, (int)cols, stream)
        : !ds4_mmq_q8_0_dense_vec_bf16_many(w, out, m, (int)count, x, (int)rows, (int)cols, stream,
            DS4_MMQ_LAUNCH_PLAIN, DS4_MMQ_ROWS_ONE);
}

// kv_b row h*256 + d (d < 128) is head h's key map row, h*256 + 128 + e its value row.
__global__ void l33_draft_kv_b(__nv_bfloat16 *k_b, __nv_bfloat16 *v_b, const __nv_bfloat16 *kv_b) {
    constexpr uint64_t R = DS4_L31_LATENT, D = DS4_L31_NOPE;
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, h = i / (R * D), r = i / D % R, d = i % D;
    if (h >= DS4_L31_HEADS) { return; }
    k_b[(h * R + r) * D + d] = kv_b[(h * 2 * D + d) * R + r];
    v_b[(h * D + d) * R + r] = kv_b[(h * 2 * D + D + d) * R + r];
}

extern "C" int ds4_gpu_l33_draft_kv_b(ds4_gvq_ctx *ctx, ds4_gpu_tensor *k_b, ds4_gpu_tensor *v_b, uint32_t kv_b) {
    constexpr uint64_t count = (uint64_t)DS4_L31_HEADS * DS4_L31_LATENT * DS4_L31_NOPE;
    const auto *w = (const __nv_bfloat16 *)gvq_weight(ctx, kv_b, GVQ_TYPE_BF16, 2 * count);
    if (!w || !k_b || !v_b || k_b->bytes < count * sizeof(*w) || v_b->bytes < count * sizeof(*w)) { return 0; }
    l33_draft_kv_b<<<(uint32_t)((count + GLMVQ_THREADS - 1) / GLMVQ_THREADS), GLMVQ_THREADS, 0, ds4_current_stream()>>>(
        (__nv_bfloat16 *)k_b->ptr, (__nv_bfloat16 *)v_b->ptr, w);
    return cuda_ok(cudaGetLastError(), "Ling-3.3 drafter maps");
}

extern "C" int ds4_gpu_l33_draft_router(ds4_gvq_ctx *ctx, ds4_gpu_tensor *ids, ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *logits, uint32_t bias, uint32_t rows, float scale) {
    const auto *b = (const float *)gvq_weight(ctx, bias, GVQ_TYPE_F32, DS4_L33_DRAFT_EXPERTS);
    const uint64_t routes = (uint64_t)rows * DS4_L33_DRAFT_USED;
    if (!b || !rows || !gvq_floats(logits, (uint64_t)rows * DS4_L33_DRAFT_EXPERTS) || !gvq_floats(weights, routes) ||
        !ids || ids->bytes < routes * sizeof(int32_t)) { return 0; }
    glmvq_launch_kernel(ctx->launch, l33_draft_router, rows, DS4_L33_DRAFT_EXPERTS, 0, ds4_current_stream(),
        (int32_t *)ids->ptr, (float *)weights->ptr, (const float *)logits->ptr, b, scale);
    return cuda_ok(cudaGetLastError(), "Ling-3.3 drafter router");
}

extern "C" int ds4_gpu_l33_draft_moe(ds4_l33_draft *draft, uint32_t layer, ds4_gpu_tensor *out, const ds4_gpu_tensor *input,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, uint32_t rows, const ds4_gpu_tensor *shared) {
    const uint64_t count = (uint64_t)rows * L31_HIDDEN, routes = (uint64_t)rows * DS4_L33_DRAFT_USED;
    if (!draft || layer >= DS4_L33_DRAFT_LAYERS || !rows || rows > DS4_L33_BLOCK || !gvq_floats(out, count) ||
        !gvq_floats(input, count) || !gvq_floats(shared, count) || !gvq_floats(weights, routes) || !selected ||
        selected->bytes < routes * sizeof(int32_t)) { return 0; }
    const auto *table = (const uint32_t *)((const uint8_t *)draft->scratch->ptr + l33_draft_tables()) + layer * L33_DRAFT_TABLE;
    return cuda_ok(l33_union_run<12, DS4_L33_DRAFT_USED, DS4_L33_DRAFT_EXPERTS>(draft, (float *)out->ptr,
        (const float *)input->ptr, (const int32_t *)selected->ptr, (const float *)weights->ptr, table, draft->book[layer],
        rows, INFINITY, (const float *)shared->ptr), "Ling-3.3 drafter experts");
}

extern "C" int ds4_gpu_l33_window(ds4_gvq_ctx *ctx, ds4_gpu_tensor *low, const ds4_gpu_tensor *q, const ds4_gpu_tensor *q_abs,
        const ds4_gpu_tensor *latent, const ds4_gpu_tensor *k_pe, uint32_t rows, uint32_t first, uint32_t keys, float scale) {
    constexpr uint64_t H = DS4_L31_HEADS, R = DS4_L31_LATENT;
    if (!ctx || !rows || rows > DS4_L33_BLOCK || !keys || keys > DS4_L33_RING || !gvq_floats(low, rows * H * R) ||
        !gvq_floats(q, rows * H * L31_FA_KEY) || !gvq_floats(q_abs, rows * H * R) || !latent ||
        latent->bytes < DS4_L33_RING * R * sizeof(__nv_bfloat16) || !k_pe ||
        k_pe->bytes < (uint64_t)DS4_L33_RING * DS4_L31_ROPE * sizeof(__nv_bfloat16) || !gvq_stream(ctx) ||
        ctx->scratch->bytes < l31_fa_scratch_bytes()) { return 0; }
    const uint32_t tiles = (keys + GLMVQ_FA_KEYS - 1) / GLMVQ_FA_KEYS, want = max(1u, min(tiles, (uint32_t)L31_FA_SPLITS / rows));
    const uint32_t per = (tiles + want - 1) / want, splits = (tiles + per - 1) / per;
    float *partial = splits > 1 ? (float *)ctx->scratch->ptr : nullptr;
    float *stats = splits > 1 ? partial + (uint64_t)rows * splits * H * R : nullptr;
    glmvq_launch_kernel(ctx->launch, l33_window_attn, dim3(rows, splits), GLMVQ_FA_THREADS, L31_FA_SMEM, ctx->stream,
        (float *)low->ptr, partial, stats, (const float *)q->ptr, (const float *)q_abs->ptr,
        (const __nv_bfloat16 *)latent->ptr, (const __nv_bfloat16 *)k_pe->ptr, l33_window{0, first, keys, DS4_L33_RING},
        splits > 1 ? per : UINT32_MAX, scale);
    if (splits > 1) {
        glmvq_launch_kernel(ctx->launch, l31_fa_combine, dim3(rows, GLMVQ_FA_HEADS), GLMVQ_FA_LATENT / 2, 0, ctx->stream,
            (float *)low->ptr, (const float *)partial, (const float *)stats, splits);
    }
    return cuda_ok(cudaGetLastError(), "Ling-3.3 draft attention");
}

extern "C" int ds4_gpu_l33_tap(ds4_gpu_tensor *taps, const ds4_gpu_tensor *cur, ds4_gvq_rows cur_rows, uint32_t tap,
        uint32_t first, uint32_t rows) {
    constexpr uint64_t H = DS4_L31_HIDDEN;
    if (!rows || tap >= DS4_L33_TAPS || !taps || taps->bytes < rows * DS4_L33_TAPS * H * sizeof(__nv_bfloat16) ||
        !gvq_floats(cur, (uint64_t)(first + rows) * H)) { return 0; }
    const auto kernel = cur_rows == DS4_GVQ_ROWS_BF16 ? l33_tap<__nv_bfloat16> : l33_tap<float>;
    glmvq_launch_kernel(gvq_mode(rows), kernel, dim3(rows, (uint32_t)(H / GLMVQ_THREADS)), GLMVQ_THREADS, 0, ds4_current_stream(),
        (__nv_bfloat16 *)taps->ptr, (const float *)cur->ptr + first * H, tap);
    return cuda_ok(cudaGetLastError(), "Ling-3.3 drafter taps");
}

extern "C" int ds4_gpu_l33_widen(ds4_gpu_tensor *out, const ds4_gpu_tensor *in, uint64_t skip, uint64_t count) {
    if (!count || !gvq_floats(out, count) || !in || in->bytes < (skip + count) * sizeof(__nv_bfloat16)) { return 0; }
    glmvq_convert<<<(uint32_t)((count + GLMVQ_THREADS - 1) / GLMVQ_THREADS), GLMVQ_THREADS, 0, ds4_current_stream()>>>(
        (const __nv_bfloat16 *)in->ptr + skip, (float *)out->ptr, count);
    return cuda_ok(cudaGetLastError(), "Ling-3.3 widened rows");
}

extern "C" int ds4_gpu_l33_markov(ds4_gvq_ctx *ctx, int32_t *tokens, float *confidence, const ds4_gpu_tensor *logits,
        ds4_gpu_tensor *scratch, const ds4_l33_chain *w, uint32_t vocab, uint32_t rows, int32_t anchor) {
    constexpr uint64_t H = DS4_L31_HIDDEN;
    if (!tokens || !confidence || !w || !rows || rows > DS4_L33_BLOCK) { return 0; }
    uint32_t height = 0, width = 0;
    const auto *embed = (const __nv_bfloat16 *)gvq_weight(ctx, w->w1, GVQ_TYPE_BF16, (uint64_t)vocab * DS4_L33_MARKOV);
    const auto *head = (const uint8_t *)l33_q8_weight(ctx, w->w2, &height, &width);
    const auto *cw = (const __nv_bfloat16 *)gvq_weight(ctx, w->confidence, GVQ_TYPE_BF16, H + DS4_L33_MARKOV);
    const auto *cb = (const __nv_bfloat16 *)gvq_weight(ctx, w->bias, GVQ_TYPE_BF16, 1);
    // Scratch: a step's logits, the embedding row, the token chain, the confidences.
    if (!embed || !head || !cw || !cb || height != vocab || width != DS4_L33_MARKOV || (uintptr_t)head % 16 ||
        anchor < 0 || (uint32_t)anchor >= vocab || !gvq_floats(logits, (uint64_t)rows * vocab) ||
        !gvq_floats(w->hidden, rows * H) || !gvq_floats(scratch, (uint64_t)vocab + DS4_L33_MARKOV + 2 * rows + 1)) { return 0; }
    const cudaStream_t stream = ds4_current_stream();
    float *step = (float *)scratch->ptr, *row = step + vocab;
    int32_t *chain = (int32_t *)(row + DS4_L33_MARKOV);
    if (!cuda_ok(cudaMemcpyAsync(chain, &anchor, sizeof(anchor), cudaMemcpyHostToDevice, stream), "Ling-3.3 anchor")) { return 0; }
    for (uint32_t i = 0; i < rows; i++) {
        l33_markov_row<<<1, DS4_L33_MARKOV, 0, stream>>>(row, embed, chain + i);
        ernie_markov_logits<ERNIE_ROW_STAGED><<<(vocab + ERNIE_MARKOV_WARPS - 1) / ERNIE_MARKOV_WARPS, ERNIE_MARKOV_WARPS * 32, 0,
            stream>>>(step, (const float *)logits->ptr + (uint64_t)i * vocab, row, head, (int)vocab);
        argmax_rows_kernel<<<1, 1024, 0, stream>>>(chain + i + 1, step, vocab, 1);
    }
    l33_confidence<<<rows, DS4_L33_MARKOV, 0, stream>>>((float *)(chain + 1 + rows), (const float *)w->hidden->ptr, embed, chain, cw, cb);
    return cuda_ok(cudaGetLastError(), "Ling-3.3 Markov chain") && cuda_ok(cudaStreamSynchronize(stream), "Ling-3.3 proposals") &&
        cuda_ok(cudaMemcpy(tokens, chain + 1, rows * sizeof(int32_t), cudaMemcpyDeviceToHost), "Ling-3.3 proposals") &&
        cuda_ok(cudaMemcpy(confidence, chain + 1 + rows, rows * sizeof(float), cudaMemcpyDeviceToHost), "Ling-3.3 confidence");
}

extern "C" int ds4_gpu_l33_kda(ds4_gpu_tensor *out, const ds4_gpu_tensor *from, ds4_gpu_tensor *to, const ds4_l33_kda *in,
        uint32_t rows, uint32_t heads, float lower_bound) {
    const uint64_t width = (uint64_t)heads * GLMVQ_KDA_DIM, count = rows * width, tail = width * GLMVQ_CONV;
    const uint64_t state = width * GLMVQ_KDA_DIM + 3 * tail;
    if (!in || !rows || rows > DS4_L33_VERIFY || !heads || !gvq_floats(out, count) || !gvq_floats(from, state) ||
        !gvq_floats(to, state) || from->ptr == to->ptr || !gvq_floats(in->q, count) || !gvq_floats(in->k, count) ||
        !gvq_floats(in->v, count) || !gvq_floats(in->forget, count) || !gvq_floats(in->beta, (uint64_t)rows * heads) ||
        !gvq_floats(in->q_conv, tail) || !gvq_floats(in->k_conv, tail) || !gvq_floats(in->v_conv, tail) ||
        !gvq_floats(in->a_log, heads) || !gvq_floats(in->dt_bias, width)) { return 0; }
    const auto f = [](const ds4_gpu_tensor *t) { return (const float *)t->ptr; };
    glmvq_launch_kernel(g_gvq_pdl, l33_kda, heads, GLMVQ_KDA_DIM, 0, ds4_current_stream(), (float *)out->ptr, f(from),
        (float *)to->ptr, f(in->q), f(in->k), f(in->v), f(in->forget), f(in->beta), f(in->q_conv), f(in->k_conv),
        f(in->v_conv), f(in->a_log), f(in->dt_bias), rows, heads, lower_bound);
    return cuda_ok(cudaGetLastError(), "Ling-3.3 verify recurrence");
}
