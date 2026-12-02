/* Xing layer-major prefill. Q8_0 weights feed the shared MMQ backend. Keys and
 * latent rows are appended chronologically to preserve causality across chunks. */
struct xing_batch {
#define XING_PTR(field, cols) float *field;
    XING_BATCH_FLOATS(XING_PTR)
#undef XING_PTR
};
static xing_batch xing_batch_view(xing_gpu_graph *g) {
    xing_batch b{};
    float *p = (float *)g->batch->ptr;
#define XING_SLICE(field, cols) b.field = p; p += (size_t)g->cap * (cols);
    XING_BATCH_FLOATS(XING_SLICE)
#undef XING_SLICE
    return b;
}

static bool xing_q8_rows(xing_gpu_graph *g, float *out, const uint8_t *w, const float *x,
                         int m, int n, int k, cudaStream_t stream) {
    if (g->batch_q8) {
        return !(n <= 4 ? ds4_mmq_q8_0_dense_vec(w, x, out, m, n, k, stream)
                        : ds4_mmq_q8_0_dense(w, x, out, m, n, k, stream));
    }
    xing41::matvec<<<dim3((m + 7) / 8, n), 256, 0, stream>>>(out, w, x, m, k);
    return cudaGetLastError() == cudaSuccess;
}

static bool xing_moe_ready() {
    static const bool ready = [] {
        if (!g_cuda_sm121) { return false; }
        const bool ok = cudaFuncSetAttribute(mw_kernel<GLMVQ_MMA_GATE, true, mw_device_count>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, mw_bytes<true>()) == cudaSuccess &&
                        cudaFuncSetAttribute(mw_kernel<GLMVQ_MMA_DOWN, true, mw_device_count>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, mw_bytes<true>()) == cudaSuccess;
        (void)cudaGetLastError();
        return ok;
    }();
    return ready;
}

__global__ void xing_moe_sum(float *h, const float *shared, const xing41::bf *down, const uint32_t *inverse,
                             const float *weights) {
    const unsigned t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.f;
    for (unsigned k = 0; k < XING_USED; k++) {
        unsigned pair = t * XING_USED + k;
        sum = fmaf(weights[pair], float(down[(size_t)inverse[pair] * XING_H + d]), sum);
    }
    h[t * XING_H + d] += sum + shared[t * XING_H + d];
}

// After attention the same scratch holds packed pairs and BF16 expert results.
static bool xing_moe_rows(const xing_gpu_layer &w, const xing_batch &b, unsigned n, cudaStream_t st) {
    constexpr unsigned ffn = 2048;
    const unsigned pairs = n * XING_USED, capacity = XING_EXPERTS + pairs / MW_BT;
    auto *items = (mw_item *)b.values;
    auto *count = (uint32_t *)b.kv, *ids = count + 1, *tokens = ids + pairs, *inverse = tokens + pairs;
    auto *act = (uint8_t *)b.q, *mid = act + n * XING_H;
    float *scales = b.iq, *midscales = scales + n * (XING_H / GLMVQ_MMA8_K);
    auto *gate = (xing41::bf *)b.gate, *up = gate + (size_t)pairs * ffn, *down = (xing41::bf *)b.up;
    xing41::route<<<n, XING_EXPERTS, 0, st>>>(ids, b.iw, b.router, (const float *)w.bias);
    mw_routed_items<XING_EXPERTS, XING_USED, XING_H, ffn><<<1, XING_EXPERTS, 0, st>>>(
        items, capacity, count, tokens, inverse, (const int *)ids, w.expert, pairs);
    mw_quant<<<n * 4, 256, 0, st>>>(act, scales, b.x, n * (XING_H / GLMVQ_MMA8_K));
    for (unsigned p = 0; p < 2; p++) {
        mw_kernel<GLMVQ_MMA_GATE, true, mw_device_count><<<g_cuda_sm_count, MW_THREADS, mw_bytes<true>(), st>>>(
            items + p * capacity, {count}, w.book, w.resbook, act, scales, tokens, p ? up : gate, nullptr, ffn, XING_H);
    }
    mw_swiglu_quant<GLMVQ_CLAMP_SILU><<<pairs * 2, 256, 0, st>>>(mid, midscales, gate, up, ffn, pairs, INFINITY);
    mw_kernel<GLMVQ_MMA_DOWN, true, mw_device_count><<<g_cuda_sm_count, MW_THREADS, mw_bytes<true>(), st>>>(
        items + 2 * capacity, {count}, w.book, w.resbook, mid, midscales, tokens, nullptr, down, XING_H, ffn);
    xing_moe_sum<<<dim3(XING_H / 256, n), 256, 0, st>>>(b.h, b.branch, down, inverse, b.iw);
    return cudaGetLastError() == cudaSuccess;
}

static bool xing_batch_block(xing_gpu_graph *g, const xing_gpu_layer &w, unsigned il, unsigned pos,
                             unsigned n, const xing_batch &b, cudaStream_t st) {
    using namespace xing41;
    auto *s = (xing_work *)g->work->ptr;
    rms<<<n, 256, 0, st>>>(b.x, b.h, (const bf *)w.an, XING_H, 1e-5f, XING_H, XING_H);
    if (!xing_q8_rows(g, b.qa, w.qa, b.x, 1536, n, XING_H, st) ||
        !xing_q8_rows(g, b.kv, w.ka, b.x, 576, n, XING_H, st)) { return false; }
    rms<<<n, 256, 0, st>>>(b.qa, b.qa, (const bf *)w.qn, 1536, 1e-6f, 1536, 1536);
    rms<<<n, 256, 0, st>>>(b.kv, b.kv, (const bf *)w.kn, 512, 1e-6f, 576, 576);
    if (!xing_q8_rows(g, b.q, w.qb, b.qa, 128 * 192, n, 1536, st)) { return false; }
    rope<<<dim3(128, n), 32, 0, st>>>(b.q + 128, 192, pos, false, 128 * 192);
    rope<<<dim3(1, n), 32, 0, st>>>(b.kv + 512, 64, pos, false, 576);
    matvec<<<dim3(16, n), 256, 0, st>>>(b.ik, (const bf *)w.ik, b.x, 128, XING_H);
    index_norm<<<n, 128, 0, st>>>(b.ik, (const float *)w.in, (const float *)w.ib);
    rope<<<dim3(1, n), 32, 0, st>>>(b.ik, 128, pos, true, 128);
    if (pos + n > XING_TOPK) {
        if (!xing_q8_rows(g, b.iq, w.iq, b.qa, 64 * 128, n, 1536, st)) { return false; }
        rope<<<dim3(64, n), 32, 0, st>>>(b.iq, 128, pos, true, 64 * 128);
        matvec<<<dim3(8, n), 256, 0, st>>>(b.iw, (const bf *)w.iw, b.x, 64, XING_H);
    }
    for (unsigned r = 0; r < n; r++) {
        xing_attn_row row{b.q + r * 128 * 192, b.kv + r * 576, b.iq + r * 64 * 128,
                          b.ik + r * 128, b.iw + r * 64, b.values + r * 128 * 128};
        if (!xing_attend_row(g, w, il, pos + r, s, row, st)) { return false; }
    }

    if (!xing_q8_rows(g, b.branch, w.o, b.values, XING_H, n, 16384, st)) { return false; }
    add<<<n * XING_H / 256, 256, 0, st>>>(b.h, b.branch, n * XING_H);
    rms<<<n, 256, 0, st>>>(b.x, b.h, (const bf *)w.fn, XING_H, 1e-5f, XING_H, XING_H);
    const unsigned width = il < 3 ? 18432 : 2048;
    if (!xing_q8_rows(g, b.gate, il < 3 ? w.gate : w.shared_gate, b.x, width, n, XING_H, st) ||
        !xing_q8_rows(g, b.up, il < 3 ? w.up : w.shared_up, b.x, width, n, XING_H, st)) { return false; }
    swiglu<<<n * width / 256, 256, 0, st>>>(b.gate, b.up, n * width);
    if (!xing_q8_rows(g, b.branch, il < 3 ? w.down : w.shared_down, b.gate, XING_H, n, width, st)) { return false; }
    if (il < 3) {
        add<<<n * XING_H / 256, 256, 0, st>>>(b.h, b.branch, n * XING_H);
    } else {
        matvec<<<dim3(32, n), 256, 0, st>>>(b.router, (const float *)w.router, b.x, XING_EXPERTS, XING_H);
        if (g->batch_moe && n >= 16 && xing_moe_ready()) { return xing_moe_rows(w, b, n, st); }
        for (unsigned r = 0; r < n; r++) {
            xing_expert_row(w, s, b.x + r * XING_H, b.h + r * XING_H, b.branch + r * XING_H,
                            b.router + r * XING_EXPERTS, st);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool xing_batch_embed(xing_gpu_graph *g, const xing_batch &b, float *out, unsigned n, cudaStream_t st) {
    // Gate scratch is dead before the block's first embedding read.
    auto *packed = (xing41::bf *)b.gate;
    if (cudaMemcpyAsync(packed, g->host_embed, (size_t)n * XING_H * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) { return false; }
    xing41::embed<<<n * XING_H / 256, 256, 0, st>>>(out, packed, n * XING_H);
    return cudaGetLastError() == cudaSuccess;
}

static bool xing_batch_predict(xing_gpu_graph *g, const xing_gpu_weights *w, const xing_batch &b,
                               unsigned pos, unsigned n, bool logits, cudaStream_t st) {
    using namespace xing41;
    auto *m = (xing_mtp_work *)g->mtp_work->ptr;
    auto *s = (xing_work *)g->work->ptr;
    const auto &l = w->layer[XING_LAYERS];
    unsigned skip = (pos == 0 || g->resume_mtp) ? 1 : 0;
    unsigned rows = n - skip;
    size_t bytes = XING_H * sizeof(float);
    // [previous hidden, hidden[0], ...] spans the chunk boundary. The first
    // token of a fresh prompt has no preceding hidden and makes no MTP row.
    if (!skip && cudaMemcpyAsync(b.h, m->last_hidden, bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
    }
    if (n > 1 && cudaMemcpyAsync(b.h + (1 - skip) * XING_H, b.x, (n - 1) * bytes,
                                 cudaMemcpyDeviceToDevice, st) != cudaSuccess) { return false; }
    if (cudaMemcpyAsync(m->last_hidden, b.x + (n - 1) * XING_H, bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return false;
    }
    if (!rows) { return true; }
    if (!xing_batch_embed(g, b, b.values, n, st)) { return false; }
    rms<<<rows, 256, 0, st>>>(b.q, b.values + skip * XING_H, (const float *)l.enorm, XING_H, 1e-5f, XING_H, 2 * XING_H);
    rms<<<rows, 256, 0, st>>>(b.q + XING_H, b.h, (const float *)l.hnorm, XING_H, 1e-5f, XING_H, 2 * XING_H);
    if (!xing_q8_rows(g, b.h, l.eh, b.q, XING_H, rows, 2 * XING_H, st) ||
        !xing_batch_block(g, l, XING_LAYERS, pos + skip - 1, rows, b, st)) { return false; }
    if (logits) {
        rms<<<1, 256, 0, st>>>(s->x, b.h + (rows - 1) * XING_H, (const float *)l.mtp_norm, XING_H, 1e-5f);
        if (!xing_output(s, w, s->x, g->mtp_logits, st)) { return false; }
        g->mtp_frontier = pos + n;
    }
    return true;
}

extern "C" bool ds4_gpu_xing41_prefill(xing_gpu_graph *g, const xing_gpu_weights *w, uint32_t pos, const int *ids,
                                       uint32_t n, const uint16_t *embedding, float *logits) {
    if (!g || !w || !ids || !embedding || !g->batch || !n || n > g->cap || pos != g->position || n > g->ctx - pos) {
        return false;
    }
    for (unsigned i = 0; i < n; i++) {
        if ((unsigned)ids[i] >= XING_VOCAB) { return false; }
        memcpy(g->host_embed + (size_t)i * XING_H, embedding + (size_t)ids[i] * XING_H, XING_H * sizeof(uint16_t));
    }
    auto st = ds4_current_stream();
    auto *s = (xing_work *)g->work->ptr;
    auto b = xing_batch_view(g);
    g->mtp_frontier = 0;
    if (!xing_batch_embed(g, b, b.h, n, st)) { return false; }
    for (unsigned il = 0; il < XING_LAYERS; il++) {
        if (!xing_batch_block(g, w->layer[il], il, pos, n, b, st)) { return false; }
    }
    if (logits || g->mtp_work) {
        xing41::rms<<<n, 256, 0, st>>>(b.x, b.h, w->norm, XING_H, 1e-5f, XING_H, XING_H);
    }
    if (logits && !xing_output(s, w, b.x + (n - 1) * XING_H, logits, st)) { return false; }
    if (g->mtp_work && !xing_batch_predict(g, w, b, pos, n, logits != NULL, st)) { return false; }
    if (cudaStreamSynchronize(st) != cudaSuccess) { return false; }
    if (g->mtp_frontier) {
        for (unsigned j = 0; j < XING_VOCAB; j++) {
            if (!std::isfinite(g->mtp_logits[j])) { return false; }
        }
    }
    unsigned cold = pos > g->hot ? pos - g->hot : 0;
    if (pos + n > g->hot && (pos + n - g->hot) / 256 > cold / 256) {
        if (fdatasync(g->fd) != 0) { return false; }
        (void)posix_fadvise(g->fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    g->position = pos + n;
    g->resume_mtp = false;
    return true;
}
