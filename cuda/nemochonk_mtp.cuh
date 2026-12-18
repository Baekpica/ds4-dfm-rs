/* MTP step one pairs token t+1 with the target's final hidden row t.
 * Draft steps append to that cache in place. Verification overwrites the
 * speculative keys with true step-one pairs before the prefix commits. */
namespace nemo {

template<class T>
__device__ __forceinline__ void mtp_norm(float *x, bf *xb, const T *src, const bf *weight, float *part) {
    float ss = 0;
    for (unsigned i = threadIdx.x; i < H; i += 256) {
        const float v = round_bf(float(src[i]));
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, part, 8) / H + EPS);
    for (unsigned i = threadIdx.x; i < H; i += 256) {
        const float v = round_bf(round_bf(float(src[i])) * inv * float(weight[i]));
        x[i] = v;
        if (xb) { xb[i] = __float2bfloat16_rn(v); }
    }
}

__global__ void mtp_pair(float *x, const bf *embed, const float *prev, const float *hidden,
                          const bf *e, const bf *h, unsigned skip) {
    __shared__ float part[8];
    const unsigned row = blockIdx.x / 2 + skip;
    x += (size_t)blockIdx.x * H;
    if (blockIdx.x & 1) {
        mtp_norm(x, nullptr, row ? hidden + (size_t)(row - 1) * H : prev, h, part);
    } else {
        mtp_norm(x, nullptr, embed + (size_t)row * H, e, part);
    }
}

__global__ void mtp_rms(float *x, bf *xb, const float *residual, const bf *weight) {
    __shared__ float part[8];
    const size_t p = (size_t)blockIdx.x * H;
    mtp_norm(x + p, xb ? xb + p : nullptr, residual + p, weight, part);
}
} // namespace nemo

static float *nemo_prev(nemo_gpu_graph *g) {
    return (float *)((uint8_t *)g->gdp->ptr + nemo_gdp_bytes());
}

static bool nemo_mtp_input(const nemo_run &r, const nemo_gpu_weights *w, const float *prev,
                           const float *hidden, unsigned skip) {
    using namespace nemo;
    const auto &l = w->layer[NEMO_SUBLAYERS];
    auto *pair = (float *)r.v.prep, *res = (float *)r.v.st;
    mtp_pair<<<r.n * 2, 256, 0, r.st>>>(pair, (const bf *)r.g->embed->ptr, prev, hidden, w->me, w->mh, skip);
    if (!nemo_lin1(r, w->linear, res, H, NEMO_Q8_0, pair, 2 * H)) { return false; }
    mtp_rms<<<r.n, 256, 0, r.st>>>((float *)r.v.x, (bf *)r.v.xb, res, (const bf *)l.an);
    return cudaGetLastError() == cudaSuccess;
}

// Prepared pairs need only the drafter's K/V and index keys, never its MoE.
static bool nemo_mtp_append(nemo_run r, const nemo_gpu_weights *w, const float *hidden) {
    using namespace nemo;
    auto *g = r.g;
    float *prev = nemo_prev(g);
    // x is reused by the predictor. Preserve the aligned hidden rows first.
    auto *copy = (float *)r.v.mid8;
    if (cudaMemcpyAsync(copy, hidden, (size_t)r.n * H * sizeof(float), cudaMemcpyDeviceToDevice, r.st) != cudaSuccess) {
        return false;
    }
    hidden = copy;
    const unsigned skip = r.pos == 0;
    const size_t bytes = H * sizeof(float);
    const unsigned n = r.n;
    for (unsigned i = 0; i + 1 < g->trial_n; i++) {
        uint8_t *cut = (uint8_t *)g->cuts->ptr + i * nemo_draft_state() + nemo_gdp_bytes();
        if (cudaMemcpyAsync(cut, hidden + (size_t)i * H, bytes, cudaMemcpyDeviceToDevice, r.st) != cudaSuccess) {
            return false;
        }
    }
    r.pos = r.pos + skip - 1;
    r.n -= skip;
    if (r.n) {
        if (!nemo_mtp_input(r, w, prev, hidden, skip)) { return false; }
        if (!nemo_dsa_cache(r, w->layer[NEMO_SUBLAYERS], NEMO_DSA, (float *)r.v.big)) { return false; }
    }
    return cudaMemcpyAsync(prev, hidden + (size_t)(n - 1) * H, bytes, cudaMemcpyDeviceToDevice, r.st) == cudaSuccess;
}

extern "C" bool ds4_gpu_nemo_draft(nemo_gpu_graph *g, const nemo_gpu_weights *w, const uint16_t *embed,
                                    int *tokens, unsigned n) {
    using namespace nemo;
    if (!g || !g->draft_kv || !w || !embed || !tokens || !g->position || n < 2 || n > NEMO_VERIFY ||
        n > g->cap || n > g->ctx - g->position || g->trial_n) { return false; }
    const auto &l = w->layer[NEMO_SUBLAYERS];
    const auto st = ds4_current_stream();
    nemo_run r{g, nemo_view_of(g), st, g->position - 1, 1, false};
    auto *x = (float *)r.v.x, *res = (float *)r.v.st, *update = (float *)r.v.update;
    auto *xb = (bf *)r.v.xb;
    const float *prev = nemo_prev(g);
    if (cublasSetStream(g_cublas, st) != CUBLAS_STATUS_SUCCESS) { return false; }
    for (unsigned i = 1; i < n; i++, r.pos++) {
        if ((unsigned)tokens[i - 1] >= NEMO_VOCAB ||
            cudaMemcpyAsync(g->embed->ptr, embed + (size_t)tokens[i - 1] * H, H * sizeof(bf),
                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
            !nemo_mtp_input(r, w, prev, nullptr, 0) || !nemo_dsa(r, l, NEMO_DSA)) { return false; }
        add_rows<<<nemo_blocks(H), 256, 0, st>>>(res, update, H);
        mtp_rms<<<1, 256, 0, st>>>(x, xb, res, (const bf *)l.fn);
        if (!nemo_route(r, l, x, xb) || !nemo_moe(r, l)) { return false; }
        add_rows<<<nemo_blocks(H), 256, 0, st>>>(update, x, H);
        add_rows<<<nemo_blocks(H), 256, 0, st>>>(res, update, H);
        mtp_rms<<<1, 256, 0, st>>>(x, nullptr, res, w->mn);
        if (!nemo_lin1(r, w->output, (float *)g->logits->ptr, NEMO_VOCAB, NEMO_Q4_K, x, H) ||
            !ds4_gpu_argmax_tensor(g->items, g->logits, NEMO_VOCAB) ||
            !ds4_gpu_tensor_read(g->items, 0, tokens + i, sizeof(int))) { return false; }
        prev = x;
    }
    g->trial_n = n;
    memcpy(g->trial, tokens, n * sizeof(int));
    return true;
}
