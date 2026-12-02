/* Standalone Xing primitives. No model or Rust host required. Build on a CUDA
 * host; running the binary needs one GPU and a writable local scratch dir.
 * The wrappers only provide allocation and the stream used by the real graph. */
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>
#include <tuple>
#include <cstdint>
struct ds4_gpu_tensor {
    void *ptr;
};
static ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes) {
    auto *t = new ds4_gpu_tensor{};
    if (cudaMalloc(&t->ptr, bytes) != cudaSuccess) {
        delete t;
        return nullptr;
    }
    return t;
}
static void ds4_gpu_tensor_free(ds4_gpu_tensor *t) {
    if (t) {
        cudaFree(t->ptr);
        delete t;
    }
}
static bool ds4_gpu_tensor_write(ds4_gpu_tensor *t, uint64_t off, const void *src, uint64_t bytes) {
    return cudaMemcpy((uint8_t *)t->ptr + off, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}
static const void *cuda_model_range_ptr(const void *p, uint64_t offset, uint64_t, const char *) {
    return (const uint8_t *)p + offset;
}
static cudaStream_t ds4_current_stream() { return nullptr; }
#include "cuda/axk2_flash.cuh"
#include "cuda/axk2_index.cuh"
#include "cuda/glm_vq_decode.cuh"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_attn.cuh"
static bool g_cuda_sm121;
static int g_cuda_sm_count;
extern "C" int ds4_cuda_q8_fold_take_q81(const void *, uint64_t, void *) { return 0; }
#include "../ds4_xing41_gpu.cuh"
#include "../cuda/xing41_fa8.cuh"
#include "../cuda/xing41_spill.cuh"
#include "../cuda/xing41_s8.cuh"
#ifdef DS4_CUDA_HAVE_MXF4
#include "../cuda/xing41_index4.cuh"
#endif

#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            fprintf(stderr, "failed at line %d: %s (%s)\n", __LINE__, #x, cudaGetErrorString(cudaGetLastError()));     \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)
template <typename T> static bool send(T *dst, const std::vector<T> &src) {
    return cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}

#ifdef DS4_CUDA_HAVE_MXF4
// Groups with a peak of six encode exactly at unit scale. This checks both MMA operands and the causal tail.
static int check_index4() {
    using namespace xing_index4;
    constexpr unsigned queries = 5, keys = 137, pos = keys - queries, heads = 64;
    std::vector<uint8_t> key(keys * XING_KEY), q(queries * heads * 128);
    std::vector<float> weight(queries * heads);
    const uint8_t exact[] = {0x4c, 0xc8, 0x44, 0xc0, 0x38, 0};
    for (unsigned k = 0; k < keys; k++) {
        auto *at = key.data() + k * XING_KEY;
        for (unsigned j = 0; j < 128; j++) { at[j] = j % 16 ? exact[(k + j) % 6] : exact[0]; }
        const float unit = .5f + float(k % 8) / 8;
        memcpy(at + 128, &unit, sizeof(unit));
    }
    for (unsigned h = 0; h < weight.size(); h++) {
        weight[h] = (int(h % 9) - 3) / 16.f;
        for (unsigned j = 0; j < 128; j++) { q[h * 128 + j] = j % 16 ? exact[(h + j * 5) % 6] : exact[0]; }
    }
    uint8_t *dk, *dq;
    float *dw, *base, *trial;
    row *k4, *q4;
    CHECK(cudaMalloc(&dk, key.size()) == cudaSuccess && cudaMalloc(&dq, q.size()) == cudaSuccess);
    CHECK(cudaMalloc(&dw, weight.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&k4, keys * sizeof(row)) == cudaSuccess && cudaMalloc(&q4, weight.size() * sizeof(row)) == cudaSuccess);
    CHECK(cudaMalloc(&base, queries * keys * sizeof(float)) == cudaSuccess && cudaMalloc(&trial, queries * keys * sizeof(float)) == cudaSuccess);
    CHECK(send(dk, key) && send(dq, q) && send(dw, weight));
    pack<true><<<(keys + 7) / 8, 256>>>(k4, dk, keys);
    pack<false><<<queries * 8, 256>>>(q4, dq, queries * heads);
    CHECK(cudaFuncSetAttribute(ernie_score_fp8<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, ernie_score_smem<4>()) == cudaSuccess);
    CHECK(ernie_score_launch<4>(base, dq, dw, dk, queries, pos, keys, keys, g_cuda_sm_count, nullptr) == cudaSuccess);
    CHECK(launch(trial, q4, dw, k4, queries, pos, keys, keys, g_cuda_sm_count, nullptr) == cudaSuccess);
    float old[queries * keys], current[queries * keys];
    CHECK(cudaMemcpy(old, base, sizeof(old), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(current, trial, sizeof(current), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned i = 0; i < queries * keys; i++) {
        CHECK(current[i] == old[i]);
        CHECK(std::isfinite(current[i]) == (i % keys <= pos + i / keys));
    }
    constexpr unsigned shortlist = 17;
    uint32_t *list;
    std::vector<uint32_t> indices(queries * shortlist);
    CHECK(cudaMalloc(&list, indices.size() * sizeof(*list)) == cudaSuccess);
    axk2_topk_kernel<shortlist, true><<<queries, AXK2_TOPK_THREADS>>>(list, base, keys, keys);
    CHECK(cudaMemcpy(indices.data(), list, indices.size() * sizeof(*list), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned r = 0; r < queries; ++r) {
        std::vector<unsigned> order(keys);
        for (unsigned j = 0; j < keys; ++j) { order[j] = j; }
        std::stable_sort(order.begin(), order.end(), [&](unsigned l, unsigned h) { return old[r * keys + l] > old[r * keys + h]; });
        std::sort(order.begin(), order.begin() + shortlist);
        CHECK(std::equal(order.begin(), order.begin() + shortlist, indices.begin() + r * shortlist));
    }
    ernie_score_fp8<1, true><<<dim3(queries, 1), ERNIE_SC_WARPS * 32, ernie_score_smem<1>()>>>(
        trial, dq, dw, dk, queries, shortlist - 1, shortlist, shortlist, list);
    CHECK(cudaMemcpy(current, trial, indices.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned i = 0; i < indices.size(); ++i) { CHECK(current[i] == old[i / shortlist * keys + indices[i]]); }
    cudaFree(list);
    cudaFree(trial); cudaFree(base); cudaFree(q4); cudaFree(k4); cudaFree(dw); cudaFree(dq); cudaFree(dk);
    puts("Xing NVFP4 index PASS on exactly representable rows and causal tails");
    return 0;
}
#endif

// A sparse mean and a dense rotary score check the two prefix layouts.
static int check_masked_prefix() {
    constexpr unsigned n = 3, pos = XING_TOPK - 1, keys = pos + n, words = (keys + 31) / 32;
    std::vector<unsigned> ids(n * XING_TOPK, UINT32_MAX);
    for (unsigned k = 0; k < XING_TOPK; k++) {
        ids[XING_TOPK + k] = k + 1;
        ids[2 * XING_TOPK + k] = k + 1 == XING_TOPK ? keys - 1 : k;
    }
    std::vector<xing41::bf> joined(keys * 256), latent(keys * 576);
    joined[128] = 1.f;
    joined[XING_TOPK * 256 + 128] = 4.f;
    joined[(keys - 1) * 256 + 128] = 8.f;
    latent[512] = 1.f;
    unsigned *di, *bits;
    xing41::bf *kv, *rows;
    float *q, *out;
    CHECK(cudaMalloc(&di, ids.size() * sizeof(unsigned)) == cudaSuccess);
    CHECK(cudaMalloc(&bits, n * words * sizeof(unsigned)) == cudaSuccess);
    CHECK(cudaMalloc(&q, n * 192 * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&kv, joined.size() * sizeof(*kv)) == cudaSuccess);
    CHECK(cudaMalloc(&rows, latent.size() * sizeof(*rows)) == cudaSuccess);
    CHECK(cudaMalloc(&out, n * 128 * sizeof(float)) == cudaSuccess);
    CHECK(send(di, ids) && send(kv, joined) && send(rows, latent));
    xing41::selected_bits<<<n, 128>>>(bits, di, pos, words);
    std::vector<float> query(n * 192);
    for (const unsigned *mask : {bits, (unsigned *)nullptr}) {
        // A unit rotary dot at key zero tests its separate row stride in the dense path.
        if (!mask) { for (unsigned t = 0; t < n; t++) { query[t * 192 + 128] = 1.f; } }
        CHECK(send(q, query));
        CHECK(ds4_mmq_xing_prefix_attn(out, q, kv, rows, mask, n, pos, 1, 1.f, nullptr) == 0);
        float got[n * 128];
        CHECK(cudaMemcpy(got, out, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess);
        const double weighted = std::exp(1.);
        const double sparse[] = {1., 4., 9.}, dense[] = {weighted, weighted + 4., weighted + 12.};
        for (unsigned t = 0; t < n; t++) {
            const double expected = mask ? sparse[t] / XING_TOPK : dense[t] / (pos + t + weighted);
            CHECK(mask ? got[t * 128] == (float)expected : std::abs(got[t * 128] - expected) < 2e-5);
            for (unsigned d = 1; d < 128; d++) { CHECK(got[t * 128 + d] == 0.f); }
        }
    }
    cudaFree(out); cudaFree(rows); cudaFree(kv); cudaFree(q); cudaFree(bits); cudaFree(di);
    puts("Xing joined prefix PASS for causal and selected keys across the top-k boundary");
    return 0;
}

// At 2,048 keys the first row attends to every key. The next row's
// selection discards the positive row and retains its own negative row.
static int check_flash_policy() {
    constexpr unsigned rows = 2, heads = 128, keys = XING_TOPK + 1;
    const size_t elements = rows * heads * 512;
    std::vector<uint8_t> latent(keys * XING_LATENT);
    std::vector<float> q(rows * heads * 192), qlat(elements), got(elements);
    std::vector<unsigned> selected(rows * XING_TOPK, UINT32_MAX);
    for (unsigned k : {0u, keys - 1}) {
        uint8_t *p = latent.data() + k * XING_LATENT;
        std::fill_n(p, 512, k ? 0xb8 : 0x38);
        for (unsigned i = 0; i < 4; i++) { reinterpret_cast<float *>(p + 512)[i] = 1.f; }
        for (unsigned i = 0; i < 64; i++) { reinterpret_cast<xing41::bf *>(p + 528)[i] = k ? -1.f : 1.f; }
    }
    for (unsigned i = 0; i < XING_TOPK; i++) { selected[XING_TOPK + i] = i + 1; }
    for (unsigned i = 0; i < rows * heads; i++) {
        std::fill_n(qlat.data() + i * 512, 64, (i % heads) < 64 ? 1.f : -1.f);
        std::fill_n(q.data() + i * 192 + 128, 8, i % 2 ? 1.f : -1.f);
    }
    auto *l = ds4_gpu_tensor_alloc(latent.size()), *s = ds4_gpu_tensor_alloc(selected.size() * sizeof(unsigned));
    auto *qr = ds4_gpu_tensor_alloc(q.size() * sizeof(float)), *ql = ds4_gpu_tensor_alloc(elements * sizeof(float));
    CHECK(l && s && qr && ql);
    CHECK(send((uint8_t *)l->ptr, latent) && send((unsigned *)s->ptr, selected));
    CHECK(send((float *)qr->ptr, q) && send((float *)ql->ptr, qlat));
    CHECK(cudaFuncSetAttribute(ax_fa_kernel<float, ax_fa_keys::xing>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_FA_SMEM) == cudaSuccess);
    ax_fa_kernel<float, ax_fa_keys::xing><<<dim3(rows, 1, 2), GLMVQ_FA_THREADS, ERNIE_FA_SMEM>>>(
        (float *)ql->ptr, nullptr, nullptr, (const float *)qr->ptr, (const float *)ql->ptr,
        {(const uint8_t *)l->ptr, nullptr}, nullptr, nullptr, s->ptr, XING_TOPK - 1, UINT32_MAX, xing41::mla_scale);
    CHECK(cudaMemcpy(got.data(), ql->ptr, elements * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned i = 0; i < rows * heads; i++) {
        const float sign = i < heads ? 1.f : -1.f;
        const float e = std::exp(sign * ((i % heads < 64 ? 64.f : -64.f) + (i % 2 ? 8.f : -8.f)) * xing41::mla_scale);
        const float want = sign * e / (2047.f + e);
        for (unsigned d = 0; d < 512; d++) { CHECK(std::abs(got[i * 512 + d] - want) < 0.004f); }
    }
    ds4_gpu_tensor_free(ql); ds4_gpu_tensor_free(qr); ds4_gpu_tensor_free(s); ds4_gpu_tensor_free(l);
    return 0;
}

// The Q4_K body's MMVQ path and the scalar fallback read the same weights.
static int check_q4k_linear() {
    constexpr unsigned m = 64, k = 512;
    std::vector<uint8_t> w(m * k / DS4_Q4_K_BLOCK * DS4_Q4_K_BYTES);
    std::vector<float> x(k), fast(m), slow(m);
    srand(7);
    for (auto &b : w) { b = rand() & 255; }
    for (size_t b = 0; b < w.size(); b += DS4_Q4_K_BYTES) {
        const __half scales[2] = {__float2half(0.01f), __float2half(0.02f)};
        memcpy(&w[b], scales, sizeof(scales));
    }
    for (auto &v : x) { v = rand() / float(RAND_MAX) - 0.5f; }
    auto *wt = ds4_gpu_tensor_alloc(w.size()), *xt = ds4_gpu_tensor_alloc(k * sizeof(float));
    auto *ot = ds4_gpu_tensor_alloc(2 * m * sizeof(float));
    CHECK(wt && xt && ot && send((uint8_t *)wt->ptr, w) && send((float *)xt->ptr, x));
    auto *out = (float *)ot->ptr;
    CHECK(xing_linear(out, (const uint8_t *)wt->ptr, XING_Q4_K, (const float *)xt->ptr, m, k, nullptr));
    xing41::matvec<<<m / 8, 256>>>(out + m, (const uint8_t *)wt->ptr, (const float *)xt->ptr, m, k, XING_Q4_K);
    CHECK(cudaMemcpy(fast.data(), out, m * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(slow.data(), out + m, m * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    double err = 0, ref = 0;
    for (unsigned r = 0; r < m; r++) {
        err += (fast[r] - slow[r]) * (fast[r] - slow[r]);
        ref += slow[r] * slow[r];
    }
    // Q8_1 activations bound the MMVQ difference (relative RMS 2^-7 per 32-block).
    CHECK(ref > 0 && std::sqrt(err / ref) < 1e-2);
    printf("Xing Q4_K linear PASS: relative RMS %.2e\n", std::sqrt(err / ref));
    ds4_gpu_tensor_free(ot); ds4_gpu_tensor_free(xt); ds4_gpu_tensor_free(wt);
    return 0;
}

// Sliced Q4_K absorb/value kernels match the per-weight reference up to summation order.
static int check_s8_output() {
    constexpr unsigned m = 32, n = 17, k = 256;
    std::vector<uint8_t> weights(m * DS4_Q4_K_BYTES);
    std::vector<float> x(n * k);
    for (unsigned r = 0; r < m; r++) {
        uint8_t *block = weights.data() + r * DS4_Q4_K_BYTES;
        const float step = r % 2 ? .0625f : .03125f;
        const __half d = __float2half(step), min = __float2half(8.f * step);
        memcpy(block, &d, 2); memcpy(block + 2, &min, 2);
        memset(block + 4, 1, 8); memset(block + 12, 0x11, 4);
        for (unsigned j = 16; j < DS4_Q4_K_BYTES; j++) { block[j] = uint8_t(23 * j + r * 41); }
    }
    for (unsigned i = k; i < x.size(); ++i) { x[i] = (int(i * 17 % 255) - 127) * .03125f; }
    const size_t scratch = (m + n) * (k + sizeof(float));
    auto *buf = ds4_gpu_tensor_alloc(scratch), *wd = ds4_gpu_tensor_alloc(weights.size());
    auto *xd = ds4_gpu_tensor_alloc(x.size() * sizeof(float)), *raw = ds4_gpu_tensor_alloc(n * m * sizeof(int32_t));
    CHECK(buf && wd && xd && raw && send((uint8_t *)wd->ptr, weights) && send((float *)xd->ptr, x));
    cublasHandle_t blas;
    CHECK(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS);
    float *ws, *xs;
    CHECK(xing_s8::project(blas, buf->ptr, (int32_t *)raw->ptr, (const uint8_t *)wd->ptr,
                          (const float *)xd->ptr, m, n, k, ws, xs, nullptr) == CUBLAS_STATUS_SUCCESS);
    std::vector<float> wu(m), xu(n);
    std::vector<int32_t> got(n * m);
    CHECK(cudaMemcpy(wu.data(), ws, m * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(xu.data(), xs, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(got.data(), raw->ptr, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned row = 0; row < n; ++row) {
        for (unsigned col = 0; col < m; ++col) {
            int sum = 0;
            for (unsigned j = 0; j < k; ++j) {
                const unsigned g = j / 32;
                const auto packed = weights[col * DS4_Q4_K_BYTES + 16 + (g / 2) * 32 + j % 32];
                const float v = (int(g % 2 ? packed >> 4 : packed & 15) - 8) * (col % 2 ? .0625f : .03125f);
                sum += int(std::nearbyint(v * (1.f / wu[col]))) * int(std::nearbyint(x[row * k + j] * (1.f / xu[row])));
            }
            CHECK(got[row * m + col] == sum);
        }
    }
    // One nonzero row and one zero row exercise the wide O packing and its unit fallback.
    constexpr unsigned quads = 128 * 128 / 4, rows = 2;
    std::vector<float> wide(rows * quads * 4);
    for (unsigned i = 0; i < quads * 4; ++i) { wide[i] = float(int(i % 255) - 127); }
    auto *src = ds4_gpu_tensor_alloc(wide.size() * sizeof(float));
    auto *packed = ds4_gpu_tensor_alloc(rows * (quads + 1) * sizeof(uint32_t));
    CHECK(src && packed && send((float *)src->ptr, wide));
    auto *words = (uint32_t *)packed->ptr;
    float *unit = (float *)(words + rows * quads);
    xing_s8::inputs<quads / xing_s8::THREADS><<<rows, xing_s8::THREADS>>>(words, unit, (const float4 *)src->ptr, quads);
    std::vector<int8_t> bytes(wide.size());
    float scale[rows];
    CHECK(cudaMemcpy(bytes.data(), words, bytes.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(scale, unit, sizeof(scale), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned i = 0; i < wide.size(); ++i) { CHECK(bytes[i] == int(wide[i])); }
    CHECK(scale[0] == 1.f && scale[1] == 1.f);
    ds4_gpu_tensor_free(packed); ds4_gpu_tensor_free(src);
    cublasDestroy(blas);
    ds4_gpu_tensor_free(raw); ds4_gpu_tensor_free(xd); ds4_gpu_tensor_free(wd); ds4_gpu_tensor_free(buf);
    puts("Xing S8 output PASS on signed weights and a zero activation row");
    return 0;
}

static int check_q4k_mla() {
    const size_t blocks = size_t(128) * 256 * 512 / DS4_Q4_K_BLOCK;
    std::vector<uint8_t> w(blocks * DS4_Q4_K_BYTES);
    std::vector<float> q(128 * 192), lat(128 * 512);
    srand(11);
    for (auto &b : w) { b = rand() & 255; }
    for (size_t b = 0; b < blocks; b++) {
        const __half scales[2] = {__float2half(0.01f), __float2half(0.02f)};
        memcpy(&w[b * DS4_Q4_K_BYTES], scales, sizeof(scales));
    }
    for (auto &v : q) { v = rand() / float(RAND_MAX) - 0.5f; }
    for (auto &v : lat) { v = rand() / float(RAND_MAX) - 0.5f; }
    auto *wt = ds4_gpu_tensor_alloc(w.size()), *io = ds4_gpu_tensor_alloc((q.size() + 3 * lat.size() + 2 * 128 * 128) * 4);
    CHECK(wt && io);
    auto *qd = (float *)io->ptr, *latd = qd + q.size(), *fast = latd + lat.size(), *slow = fast + lat.size();
    auto *vfast = slow + lat.size(), *vslow = vfast + 128 * 128;
    CHECK(send((uint8_t *)wt->ptr, w) && send(qd, q) && send(latd, lat));
    const auto *kb = (const uint8_t *)wt->ptr;
    xing41::absorb_q4k<<<128, 256>>>(fast, qd, kb);
    xing41::absorb<<<dim3(4, 128), 128>>>(slow, qd, kb, XING_Q4_K);
    xing41::value_q4k<<<dim3(16, 128), 256>>>(vfast, latd, kb);
    xing41::value_proj<<<dim3(16, 128), 256>>>(vslow, latd, kb, XING_Q4_K);
    for (auto [a, b, n] : {std::make_tuple(fast, slow, lat.size()), std::make_tuple(vfast, vslow, size_t(128 * 128))}) {
        std::vector<float> x(n), y(n);
        CHECK(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        double err = 0, ref = 0;
        for (size_t i = 0; i < n; i++) { err += (x[i] - y[i]) * (x[i] - y[i]); ref += y[i] * y[i]; }
        CHECK(ref > 0 && std::sqrt(err / ref) < 1e-5);
    }
    printf("Xing Q4_K absorb/value PASS\n");
    ds4_gpu_tensor_free(io); ds4_gpu_tensor_free(wt);
    return 0;
}

// index_pack<true, true> turns the query rope pairs as rope(half_split) then
// index_pack<true> would: the same codes and folded weights, up to an ulp.
static int check_index_rope() {
    constexpr unsigned rows = 3, heads = 64, pos = 777;
    srand(9);
    std::vector<float> iq(rows * heads * 128), iw(rows * heads);
    std::vector<float2> phases(rows * 32);
    for (auto &v : iq) { v = (rand() / float(RAND_MAX) * 2.f - 1.f) * 4.f; }
    for (auto &v : iw) { v = rand() / float(RAND_MAX); }
    for (unsigned r = 0; r < rows; r++) {
        for (unsigned j = 0; j < 32; j++) {
            const float a = 0.37f * j + r;
            phases[r * 32 + j] = make_float2(std::cos(a), std::sin(a));
        }
    }
    const size_t floats = iq.size() + 2 * iw.size(), codes = iq.size();
    auto *t = ds4_gpu_tensor_alloc(2 * floats * 4 + phases.size() * sizeof(float2) + 2 * codes);
    CHECK(t);
    auto *q = (float *)t->ptr, *w = q + iq.size(), *w2 = w + iw.size(), *q2 = w2 + iw.size();
    auto *ph = (float2 *)(q2 + floats);
    auto *c = (uint8_t *)(ph + phases.size()), *c2 = c + codes;
    CHECK(send(q, iq) && send(q2, iq) && send(w, iw) && send(w2, iw) && send(ph, phases));
    xing41::rope<<<dim3(heads, rows), 32>>>(q, 128, pos, true, heads * 128, ph);
    xing41::index_pack<true><<<dim3(heads, rows), 128>>>(c, q, w);
    xing41::index_pack<true, true><<<dim3(heads, rows), 128>>>(c2, q2, w2, ph, pos);
    std::vector<uint8_t> a(codes), b(codes);
    std::vector<float> wa(iw.size()), wb(iw.size());
    CHECK(cudaMemcpy(a.data(), c, codes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(b.data(), c2, codes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(wa.data(), w, wa.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(wb.data(), w2, wb.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    // The two rotations may contract a * c - b * s differently: an ulp apart.
    size_t codes_off = 0;
    double weight_off = 0;
    for (size_t i = 0; i < a.size(); i++) { codes_off += a[i] != b[i]; }
    for (size_t i = 0; i < wa.size(); i++) { weight_off = std::max(weight_off, std::fabs((double)wa[i] - wb[i]) / wa[i]); }
    CHECK(codes_off * 1000 <= a.size() && weight_off < 1e-6);
    printf("Xing index query rope in index_pack PASS: %zu codes and %.1e weight apart\n", codes_off, weight_off);
    ds4_gpu_tensor_free(t);
    return 0;
}

// The E4M3 tile follows the BF16 tile: two causal rows (2,047 and 2,048 keys)
// and two rows reading 2,048 selected keys. Absorbed queries are E4M3 values
// times 2^-6 with a +-7 in every 128-channel group, so they round exactly and
// only P's E4M3 rounding separates the tiles; a misplaced key or channel
// moves the output by its own size. The E4M3 tile turns Q's rope pairs by
// random phases itself; the BF16 tile reads them turned on the host.
static int check_spill(const char *dir) {
    constexpr unsigned rows = 2195, hot = 101, cold = rows - hot;
    std::vector<float> kv(rows * 576);
    for (unsigned i = 0; i < kv.size(); i++) { kv[i] = float(int((i * 37 + i / 576) % 251) - 125) / 128; }
    auto *g = new xing_gpu_graph{};
    g->ctx = rows;
    g->hot = hot;
    std::string path = std::string(dir) + "/xing-ring-XXXXXX";
    g->fd = mkstemp(path.data());
    CHECK(g->fd >= 0 && unlink(path.c_str()) == 0);

    uint8_t *ring, *flat, *tile;
    float *input;
    uint32_t *ids, *bits;
    CHECK(cudaMalloc(&input, kv.size() * sizeof(float)) == cudaSuccess && send(input, kv));
    CHECK(cudaMalloc(&ring, hot * XING_LATENT) == cudaSuccess);
    CHECK(cudaMalloc(&flat, rows * XING_LATENT) == cudaSuccess && cudaMalloc(&tile, cold * XING_LATENT) == cudaSuccess);
    xing41::latent_pack<<<dim3(4, rows), 128>>>(flat, input);
    CHECK(xing_store_ring(g, 1, 0, hot - 3, ring, input, nullptr));
    CHECK(xing_store_ring(g, 1, hot - 3, rows - hot + 3, ring, input + (hot - 3) * 576, nullptr));
    CHECK(g->evicted_rows == cold);
    std::vector<uint8_t> ref(rows * XING_LATENT), disk(cold * XING_LATENT), slots(hot * XING_LATENT);
    CHECK(cudaMemcpy(ref.data(), flat, ref.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(slots.data(), ring, slots.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(xing_io(g->fd, XING_FILE_READ, disk.data(), disk.size(), (off_t)rows * XING_LATENT));
    CHECK(memcmp(disk.data(), ref.data(), disk.size()) == 0);
    for (unsigned t = cold; t < rows; ++t) {
        CHECK(memcmp(ref.data() + t * XING_LATENT, slots.data() + t % hot * XING_LATENT, XING_LATENT) == 0);
    }
    // Distinct queries share one old page, skip a gap and touch both sides of the ring boundary.
    std::vector<uint32_t> selected(2 * XING_TOPK, rows - 1);
    selected[0] = 3;
    selected[1] = cold;
    selected[XING_TOPK] = 5;
    selected[XING_TOPK + 1] = cold - 1;
    CHECK(cudaMalloc(&ids, selected.size() * sizeof(*ids)) == cudaSuccess && send(ids, selected));
    CHECK(cudaMalloc(&bits, ((cold + 1023) / 1024) * sizeof(*bits)) == cudaSuccess);
    CHECK(cudaMemset(tile, 0xcc, disk.size()) == cudaSuccess);
    CHECK(xing_load_cold(g, 1, cold, 2, tile, bits, ids, nullptr));
    CHECK(cudaMemcpy(disk.data(), tile, disk.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    const unsigned last = (cold - 1) / XING_SPILL_ROWS * XING_SPILL_ROWS;
    CHECK(g->cold_reads == 2 && g->cold_bytes == (XING_SPILL_ROWS + cold - last) * XING_LATENT);
    CHECK(memcmp(disk.data(), ref.data(), XING_SPILL_ROWS * XING_LATENT) == 0);
    CHECK(memcmp(disk.data() + last * XING_LATENT, ref.data() + last * XING_LATENT, (cold - last) * XING_LATENT) == 0);
    CHECK(disk[XING_SPILL_ROWS * XING_LATENT] == 0xcc);
    cudaFree(bits); cudaFree(ids); cudaFree(input); cudaFree(tile); cudaFree(flat); cudaFree(ring);
    close(g->fd); delete g;
    puts("Xing batched disk rows, wrapped slots and selected cold pages PASS");
    return 0;
}

static int check_fa8() {
    constexpr unsigned keys = 4096, rows = 4, pos0 = 2046, row_bytes = xing_fa8::ROW;
    constexpr size_t heads = size_t(rows) * 128;
    srand(5);
    auto uniform = [](float span) { return (rand() / float(RAND_MAX) * 2.f - 1.f) * span; };
    std::vector<uint8_t> latent(size_t(keys) * row_bytes);
    for (unsigned k = 0; k < keys; k++) {
        uint8_t *row = &latent[size_t(k) * row_bytes];
        for (unsigned c = 0; c < 512; c++) { row[c] = __nv_cvt_float_to_fp8(uniform(4.f), __NV_SATFINITE, __NV_E4M3); }
        for (unsigned g = 0; g < 4; g++) {
            const float scale = 0.05f + 0.25f * rand() / float(RAND_MAX);
            memcpy(row + 512 + 4 * g, &scale, 4);
        }
        for (unsigned d = 0; d < 64; d++) {
            const __nv_bfloat16 v = __float2bfloat16(uniform(1.f));
            memcpy(row + 528 + 2 * d, &v, 2);
        }
    }
    std::vector<uint32_t> selected(size_t(rows) * XING_TOPK);
    for (unsigned r = 0; r < rows; r++) {
        std::vector<uint32_t> ids(pos0 + r + 1);
        for (unsigned i = 0; i < ids.size(); i++) { ids[i] = i; }
        for (unsigned i = 0; i < XING_TOPK && i < ids.size(); i++) {
            std::swap(ids[i], ids[i + rand() % (ids.size() - i)]);
            selected[size_t(r) * XING_TOPK + i] = ids[i];
        }
    }
    std::vector<float> q(heads * 192), turned;
    std::vector<__nv_bfloat16> qabs(heads * 512);
    std::vector<float2> phases(rows * 32);
    for (auto &v : q) { v = uniform(1.f); }
    for (auto &p : phases) {
        const float angle = uniform(3.14159265f);
        p = make_float2(std::cos(angle), std::sin(angle));
    }
    turned = q;
    for (size_t h = 0; h < heads; h++) {
        for (unsigned j = 0; j < 32; j++) {
            const float2 cs = phases[h / 128 * 32 + j];
            const float a = q[h * 192 + 128 + 2 * j], b = q[h * 192 + 129 + 2 * j];
            turned[h * 192 + 128 + 2 * j] = a * cs.x - b * cs.y;
            turned[h * 192 + 129 + 2 * j] = a * cs.y + b * cs.x;
        }
    }
    for (size_t i = 0; i < qabs.size(); i++) {
        const float x = i % 128 == (i / 128 * 37) % 128 ? (rand() & 1 ? 7.f : -7.f) : uniform(3.f);
        qabs[i] = __float2bfloat16(float(__nv_fp8_e4m3(x * 64.f)) / 64.f);
    }
    const size_t kv_bytes = size_t(keys) * (GLMVQ_FA_ROW + L31_FA_PE_ROW), out_bytes = heads * 512 * 2;
    auto *t = ds4_gpu_tensor_alloc(latent.size() + kv_bytes + selected.size() * 4 + 2 * q.size() * 4 +
                                   phases.size() * sizeof(float2) + 3 * out_bytes);
    CHECK(t);
    auto *lat = (uint8_t *)t->ptr, *kv = lat + latent.size();
    auto *sel = (uint32_t *)(kv + kv_bytes);
    auto *qd = (float *)(sel + selected.size()), *qt = qd + q.size();
    auto *ph = (float2 *)(qt + q.size());
    auto *qa = (__nv_bfloat16 *)(ph + phases.size()), *o16 = qa + heads * 512, *o8 = o16 + heads * 512;
    CHECK(send(lat, latent) && send(sel, selected) && send(qd, q) && send(qt, turned) && send(ph, phases) &&
          send(qa, qabs));
    CHECK(cudaFuncSetAttribute(ax_fa_kernel<xing41::bf, ax_fa_keys::xing_bf16, xing41::bf>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_FA_SMEM) == cudaSuccess);
    CHECK(cudaFuncSetAttribute(xing_fa8::kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, xing_fa8::SMEM) == cudaSuccess);
    CHECK(cudaFuncSetAttribute(xing_fa8::kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, xing_fa8::SMEM) == cudaSuccess);
    constexpr float unit = 1.f / 128; // The largest synthetic value is 4 * 0.3.
    auto recoded = latent;
    for (unsigned k = 0; k < keys; k++) {
        uint8_t *row = recoded.data() + size_t(k) * row_bytes;
        for (unsigned g = 0; g < 4; g++) {
            float scale;
            memcpy(&scale, row + 512 + 4 * g, sizeof(scale));
            for (unsigned i = g * 128; i < (g + 1) * 128; i++) {
                __nv_fp8_e4m3 code;
                code.__x = row[i];
                row[i] = __nv_cvt_float_to_fp8(float(code) * (scale / unit), __NV_SATFINITE, __NV_E4M3);
            }
            memcpy(row + 512 + 4 * g, &unit, sizeof(unit));
        }
    }
    for (bool common : {false, true}) {
        CHECK(send(lat, common ? recoded : latent));
        xing_expand_latent<<<keys, 32>>>(kv, lat);
        ax_fa_kernel<xing41::bf, ax_fa_keys::xing_bf16, xing41::bf><<<dim3(rows, 1, 2), GLMVQ_FA_THREADS, ERNIE_FA_SMEM>>>(
            o16, nullptr, nullptr, qt, qa, {kv, nullptr}, nullptr, nullptr, sel, pos0, UINT32_MAX, xing41::mla_scale);
        if (common) {
            CHECK(send(lat, latent));
            xing_fa8::pack<<<(keys + 7) / 8, 256>>>(kv, lat, keys, unit);
            xing_fa8::kernel<true><<<dim3(rows, 1, 2), xing_fa8::THREADS, xing_fa8::SMEM>>>(
                o8, qd, qa, kv, sel, pos0, xing41::mla_scale, ph, unit);
        } else {
            xing_fa8::kernel<false><<<dim3(rows, 1, 2), xing_fa8::THREADS, xing_fa8::SMEM>>>(
                o8, qd, qa, lat, sel, pos0, xing41::mla_scale, ph, 1.f);
        }
        std::vector<__nv_bfloat16> a(heads * 512), b(heads * 512);
        CHECK(cudaMemcpy(a.data(), o16, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(b.data(), o8, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        if (!common) {
            // Remap the same selected logical IDs across an SSD prefix and a wrapped hot ring.
            constexpr unsigned extent = pos0 + rows, hot = 97, oldest = extent - hot;
            std::vector<uint8_t> ring(hot * row_bytes);
            for (unsigned p = oldest; p < extent; ++p) {
                memcpy(ring.data() + (p % hot) * row_bytes, latent.data() + p * row_bytes, row_bytes);
            }
            CHECK(send(kv, ring));
            CHECK(cudaFuncSetAttribute(xing_fa8::kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       xing_fa8::SMEM) == cudaSuccess);
            xing_fa8::kernel<false, true><<<dim3(rows, 1, 2), xing_fa8::THREADS, xing_fa8::SMEM>>>(
                o8, qd, qa, kv, sel, pos0, xing41::mla_scale, ph, 1.f, lat, oldest, hot, extent - extent % hot);
            std::vector<__nv_bfloat16> spilled(b.size());
            CHECK(cudaMemcpy(spilled.data(), o8, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(memcmp(b.data(), spilled.data(), out_bytes) == 0);
        }
        double err = 0, ref = 0;
        for (size_t i = 0; i < a.size(); i++) {
            const double x = __bfloat162float(a[i]), y = __bfloat162float(b[i]);
            CHECK(std::isfinite(y));
            err += (x - y) * (x - y);
            ref += x * x;
        }
        const double rel = std::sqrt(err / ref);
        CHECK(ref > 0 && rel < 3e-2);
        printf("Xing E4M3 sparse MLA (%s) PASS: relative RMS %.2e vs BF16 tile\n", common ? "common" : "canonical", rel);
    }
    ds4_gpu_tensor_free(t);
    return 0;
}

// Parallel top-8 keeps the serial argmax order: higher rank first, ties to the lower ID.
static int check_route() {
    std::vector<float> logits(XING_EXPERTS, 0.f), bias(XING_EXPERTS);
    for (unsigned e = 0; e < XING_EXPERTS; e++) { bias[e] = float((e * 37) % 64) / 1024.f; }
    for (unsigned e : {200u, 7u, 3u}) { bias[e] = 0.125f; }
    std::vector<float> rank(XING_EXPERTS);
    for (unsigned e = 0; e < XING_EXPERTS; e++) { rank[e] = 0.5f + bias[e]; }
    unsigned want[XING_USED];
    for (unsigned k = 0; k < XING_USED; k++) {
        unsigned best = 0;
        for (unsigned j = 1; j < XING_EXPERTS; j++) { best = rank[j] > rank[best] ? j : best; }
        rank[best] = -INFINITY;
        want[k] = best;
    }
    auto *t = ds4_gpu_tensor_alloc(2 * XING_EXPERTS * sizeof(float) + XING_USED * 8);
    CHECK(t);
    auto *l = (float *)t->ptr, *b = l + XING_EXPERTS, *w = b + XING_EXPERTS;
    auto *ids = (uint32_t *)(w + XING_USED);
    CHECK(send(l, logits) && send(b, bias));
    xing41::route<<<1, XING_EXPERTS>>>(ids, w, l, b);
    unsigned got[XING_USED];
    float weight[XING_USED];
    CHECK(cudaMemcpy(got, ids, sizeof(got), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(weight, w, sizeof(weight), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (unsigned k = 0; k < XING_USED; k++) { CHECK(got[k] == want[k] && weight[k] == 0.3125f); }
    CHECK(got[0] == 3 && got[1] == 7 && got[2] == 200);
    ds4_gpu_tensor_free(t);
    return 0;
}

int main(int argc, char **argv) {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
    g_cuda_sm121 = prop.major == 12 && prop.minor == 1;
    g_cuda_sm_count = prop.multiProcessorCount;
    CHECK(ds4_mmq_init(0) == 0);
    using namespace xing41;
    if (argc != 2) {
        fprintf(stderr, "usage: %s LOCAL_SCRATCH_DIR\n", argv[0]);
        return 2;
    }
    CHECK(check_flash_policy() == 0);
    CHECK(check_masked_prefix() == 0);
#ifdef DS4_CUDA_HAVE_MXF4
    if (g_cuda_sm121) { CHECK(check_index4() == 0); }
#endif
    CHECK(check_q4k_linear() == 0);
    CHECK(check_q4k_mla() == 0);
    CHECK(check_s8_output() == 0);
    CHECK(check_index_rope() == 0);
    CHECK(check_fa8() == 0);
    CHECK(check_spill(argv[1]) == 0);
    CHECK(check_route() == 0);
    auto *g = new xing_gpu_graph{};
    const unsigned pos = 2050;
    g->ctx = pos + 1;
    g->hot = 2;
    std::string name = std::string(argv[1]) + "/xing-test-XXXXXX";
    g->fd = mkstemp(name.data());
    CHECK(g->fd != -1 && !unlink(name.c_str()));
    g->work = ds4_gpu_tensor_alloc(sizeof(xing_work));
    g->scores = ds4_gpu_tensor_alloc(g->ctx * sizeof(float));
    g->keys = ds4_gpu_tensor_alloc(g->ctx * XING_KEY);
    g->pool = ds4_gpu_tensor_alloc(2 * XING_LATENT);
    CHECK(g->work && g->scores && g->keys && g->pool);
    auto *s = (xing_work *)g->work->ptr;
    CHECK(cudaMemset(s, 0, sizeof(*s)) == cudaSuccess);
    std::vector<byte> keys(g->ctx * XING_KEY), rows(g->ctx * XING_LATENT);
    for (unsigned t = 0; t < pos; ++t) {
        byte *k = keys.data() + t * XING_KEY;
        // A single positive input component becomes a constant after the normalized Hadamard.
        memset(k, 0x7e, 128);
        float scale = (t + 1 == pos ? 4000.f : float(3000 - t)) * (1.f / std::sqrt(128.f)) / 448.f;
        memcpy(k + 128, &scale, 4);
        for (unsigned j = 0; j < XING_LATENT; ++j)
            rows[t * XING_LATENT + j] = byte(t * 17 + j * 31 + t / 256);
    }
    CHECK(send((byte *)g->keys->ptr, keys));
    CHECK(xing_io(g->fd, XING_FILE_WRITE, rows.data(), (pos - 2) * XING_LATENT, 0));
    CHECK(cudaMemcpy(g->pool->ptr, rows.data() + (pos - 2) * XING_LATENT, 2 * XING_LATENT, cudaMemcpyHostToDevice) ==
          cudaSuccess);
    // Last hot row and newly appended row outrank the cold prefix.
    std::vector<float> q(64 * 128), k(128), weight(64), kv(576);
    q[0] = 1;
    k[0] = 5000;
    weight[0] = 1;
    CHECK(send(s->iq, q) && send(s->ik, k) && send(s->iw, weight) && send(s->kv, kv));
    xing_attn_row row{s->q, s->kv, s->iq, s->ik, s->iw, s->values};
    CHECK(xing_cache(g, 0, pos, s, row, nullptr));
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<unsigned> selected(XING_TOPK);
    std::vector<byte> gathered(XING_TOPK * XING_LATENT);
    CHECK(cudaMemcpy(selected.data(), s->selected, selected.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(gathered.data(), s->rows, gathered.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    byte *current = rows.data() + pos * XING_LATENT;
    const float minimum_scale = 1e-4f / 448.f;
    for (unsigned b = 0; b < 4; ++b)
        memcpy(current + 512 + 4 * b, &minimum_scale, 4);
    for (unsigned j = 0; j < XING_TOPK; ++j) {
        unsigned t = selected[j];
        CHECK(t <= pos && !memcmp(gathered.data() + j * XING_LATENT, rows.data() + t * XING_LATENT, 512));
        CHECK(!memcmp(gathered.data() + j * XING_LATENT + 528, rows.data() + t * XING_LATENT + 528, 128));
        if (t != pos)
            CHECK(!memcmp(gathered.data() + j * XING_LATENT + 512, rows.data() + t * XING_LATENT + 512, 16));
        else {
            for (unsigned b = 0; b < 4; ++b) {
                float actual;
                memcpy(&actual, gathered.data() + j * XING_LATENT + 512 + b * 4, 4);
                CHECK(fabsf(actual - minimum_scale) < 1e-12f);
            }
        }
    }
    std::sort(selected.begin(), selected.end());
    for (unsigned i = 0; i < 2046; ++i)
        CHECK(selected[i] == i);
    CHECK(selected[2046] == 2049 && selected[2047] == 2050 && g->evicted_rows == 1 &&
          g->cold_bytes == 2046 * XING_LATENT);
    byte victim[XING_LATENT];
    CHECK(xing_io(g->fd, XING_FILE_READ, victim, sizeof(victim), (pos - 2) * XING_LATENT));
    CHECK(!memcmp(victim, rows.data() + (pos - 2) * XING_LATENT, sizeof(victim)));

    // Rewind across both ring slots to an odd frontier and append on the new branch.
    CHECK(xing_rewind_ring(g, 0, pos + 1, 9));
    byte hot[2 * XING_LATENT];
    CHECK(cudaMemcpy(hot, g->pool->ptr, sizeof(hot), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(!memcmp(hot, rows.data() + 8 * XING_LATENT, XING_LATENT));
    CHECK(!memcmp(hot + XING_LATENT, rows.data() + 7 * XING_LATENT, XING_LATENT));
    CHECK(xing_cache(g, 0, 9, s, row, nullptr));
    CHECK(xing_io(g->fd, XING_FILE_READ, victim, sizeof(victim), 7 * XING_LATENT));
    CHECK(!memcmp(victim, rows.data() + 7 * XING_LATENT, sizeof(victim)));

    // Gate rows alternate two different low-12 codes, high-plane bits and residual codes.
    constexpr unsigned nr = 2048, nc = 4096, ng = nc / 8, lowstart = 128 + nr * 2,
                       histart = lowstart + nr * nc * 3 / 16;
    std::vector<byte> base(histart + nr * nc / 64), res(128 + nr * ng), book(8192 * 8), rb(256 * 8);
    for (unsigned r = 0; r < 8; ++r) {
        uint16_t half = 0x3800;
        memcpy(base.data() + 128 + 2 * r, &half, 2); // FP16 0.5
        for (unsigned j = 0; j < ng; j += 2) {
            unsigned off = lowstart + (r * ng + j) / 2 * 3;
            base[off] = 0xff;
            base[off + 1] = 0x1f; // 4095, then low ID 1
            base[histart + (r * ng + j) / 8] |= byte(1u << ((j + 1) % 8));
            res[128 + r * ng + j] = 217;
            res[128 + r * ng + j + 1] = 3;
        }
    }
    memset(book.data() + 4095 * 8, 0x38, 8);
    memset(book.data() + 4097 * 8, 0x40, 8); // 1,2
    memset(rb.data() + 217 * 8, 0x40, 8);
    memset(rb.data() + 3 * 8, 0x48, 8); // 2,4
    ds4_gpu_tensor *packed[] = {ds4_gpu_tensor_alloc(base.size()), ds4_gpu_tensor_alloc(res.size()),
                                ds4_gpu_tensor_alloc(book.size()), ds4_gpu_tensor_alloc(rb.size()),
                                ds4_gpu_tensor_alloc(sizeof(expert))};
    for (auto *t : packed)
        CHECK(t);
    CHECK(send((byte *)packed[0]->ptr, base) && send((byte *)packed[1]->ptr, res));
    CHECK(send((byte *)packed[2]->ptr, book) && send((byte *)packed[3]->ptr, rb));
    expert e{};
    e.slot[0] = (byte *)packed[0]->ptr;
    e.slot[3] = (byte *)packed[1]->ptr;
    CHECK(ds4_gpu_tensor_write(packed[4], 0, &e, sizeof(e)));
    CHECK(send(s->x, std::vector<float>(4096, 1.f)));
    vq_dot<0>
        <<<1, 256>>>(s->gate, s->x, (expert *)packed[4]->ptr, s->ids, (byte *)packed[2]->ptr, (byte *)packed[3]->ptr);
    float gate[8];
    CHECK(cudaMemcpy(gate, s->gate, sizeof(gate), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (float a : gate)
        CHECK(a == 9216.f);
    printf("Xing CUDA PASS, selected=%u cold_bytes=%llu evicted=%llu R13+8 gate=%g\n", XING_TOPK,
           (unsigned long long)g->cold_bytes, (unsigned long long)g->evicted_rows, gate[0]);
    for (auto *t : packed)
        ds4_gpu_tensor_free(t);
    // The pinned MTP enorm, hnorm and shared-head norm are FP32. The learned
    // projection consumes the normalized embedding half before the prior-hidden half.
    auto *mtp = ds4_gpu_tensor_alloc(sizeof(xing_mtp_work));
    auto *projection = ds4_gpu_tensor_alloc(35651584);
    auto *ew = ds4_gpu_tensor_alloc(XING_H * sizeof(float));
    auto *hw = ds4_gpu_tensor_alloc(XING_H * sizeof(float));
    CHECK(mtp && projection && ew && hw);
    auto *m = (xing_mtp_work *)mtp->ptr;
    auto *eh = (byte *)projection->ptr;
    const byte one[] = {0, 0x3c, 1}; // Q8_0 scale=1, first code=1
    CHECK(cudaMemset(eh, 0, 35651584) == cudaSuccess);
    CHECK(cudaMemcpy(eh, one, sizeof(one), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(eh + (2 * XING_H + XING_H) / 32 * 34, one, sizeof(one), cudaMemcpyHostToDevice) == cudaSuccess);
    const float eweight = 1.002234f, hweight = 6.05213f;
    CHECK(send(m->last_hidden, std::vector<float>(XING_H, -3.f)));
    CHECK(send(s->h, std::vector<float>(XING_H, 2.f)));
    CHECK(send((float *)ew->ptr, std::vector<float>(XING_H, eweight)));
    CHECK(send((float *)hw->ptr, std::vector<float>(XING_H, hweight)));
    xing_gpu_layer l{};
    l.quant = XING_Q8_0;
    l.eh = eh;
    l.enorm = (byte *)ew->ptr;
    l.hnorm = (byte *)hw->ptr;
    CHECK(xing_mtp_input(s, m, l, nullptr));
    float pair[2];
    CHECK(cudaMemcpy(pair, s->h, sizeof(pair), cudaMemcpyDeviceToHost) == cudaSuccess);
    // Q8_1 activations round each 32-block scale to FP16 (relative 2^-11).
    CHECK(fabsf(pair[0] - eweight * 2 / std::sqrt(4.f + 1e-5f)) < 1e-3f * eweight);
    CHECK(fabsf(pair[1] + hweight * 3 / std::sqrt(9.f + 1e-5f)) < 1e-3f * hweight);
    printf("Xing MTP FP32 norms + Q8_0 embedding-first projection PASS: %g %g\n", pair[0], pair[1]);
    ds4_gpu_tensor_free(hw);
    ds4_gpu_tensor_free(ew);
    ds4_gpu_tensor_free(projection);
    ds4_gpu_tensor_free(mtp);
    ds4_gpu_xing41_free(g);
    return 0;
}
