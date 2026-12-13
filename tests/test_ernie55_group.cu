/* Different features in every token, group and weight row catch BLAS stride
 * errors. Three groups per batch exercises a two-group tail. */
#include "cuda/glm_vq_decode.cuh"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_attn.cuh"
#include "cuda/mmq/quantize.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

template <class T> static T *managed(size_t count) {
    T *p;
    if (cudaMallocManaged(&p, count * sizeof(T)) != cudaSuccess) {
        std::abort();
    }
    return p;
}

// Compare every scale and signed code, including zero groups and short appends.
template <bool ROUND> static void check_gate_q8(int n, int k) {
    const size_t count = size_t(n) * k, bytes = count / 128 * sizeof(ernie_d4);
    auto *x = managed<float>(count), *gate = managed<float>(count);
    auto *want = managed<ernie_d4>(count / 128), *got = managed<ernie_d4>(count / 128);
    for (size_t i = 0; i < count; i++) {
        x[i] = i / 32 % 29 ? float(int(i * 179 % 4099) - 2049) / 713.f : 0.f;
        gate[i] = float(int(i * 47 % 511) - 255) / 32.f;
    }
    ernie_gate_q8<ROUND><<<dim3(n, k / 512), 128>>>(got, x, gate);
    ernie_apply_gate<ROUND><<<count / 256, 256>>>(x, gate, count);
    quantize_mmq_q8_1_cuda(x, nullptr, want, GGML_TYPE_Q8_0, k, k, 0, 0, k, n, 1, 1, nullptr);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(!memcmp(want, got, bytes));
    cudaFree(got);
    cudaFree(want);
    cudaFree(gate);
    cudaFree(x);
}

// The two-launch mHC mix against the FP32 BLAS projection and the three
// kernels it replaces, for the 24-weight block mix and the 4-weight head.
template <int COLS> static void check_hc_mix(cublasHandle_t handle) {
    constexpr int rows = 5;
    auto *h = managed<float>(rows * 16384), *matrix = managed<float>(16384 * COLS), *base = managed<float>(COLS);
    auto *mix = managed<float>(rows * COLS), *mix2 = managed<float>(rows * COLS);
    auto *in = managed<float>(rows * 4096), *in2 = managed<float>(rows * 4096);
    auto *part = managed<float>(ERNIE_HC_SPLITS * rows * (COLS + 1)), *scales = managed<float>(3);
    auto *weight = managed<ernie_bf>(4096);
    for (int i = 0; i < rows * 16384; i++) { h[i] = float(int((i * 7919u) % 255) - 127) / 32.f; }
    for (int i = 0; i < 16384 * COLS; i++) { matrix[i] = float(int((i * 104729u) % 2001) - 1000) / 4e5f; }
    for (int i = 0; i < COLS; i++) { base[i] = float(i % 7 - 3) / 4.f; }
    for (int i = 0; i < 4096; i++) { weight[i] = __float2bfloat16(1.f + float(i % 13) / 16.f); }
    scales[0] = .5f, scales[1] = .75f, scales[2] = 1.25f;
    const float *post = COLS == 24 ? scales + 1 : nullptr, *res = COLS == 24 ? scales + 2 : nullptr;
    const float one = 1, zero = 0;
    assert(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, COLS, rows, 16384, &one, matrix, COLS, h, 16384, &zero,
                       mix, COLS) == CUBLAS_STATUS_SUCCESS);
    ernie_hc_mix<<<rows, 256>>>(mix, h, base, scales, post, res, COLS == 4);
    ernie_hc_pre<<<dim3(rows, 16), 256>>>(in, h, mix, COLS);
    ernie_norm<<<rows, 256>>>(in, weight, 4096, 4096);
    ernie_hc_dots<COLS><<<dim3(ERNIE_HC_SPLITS, 1), ERNIE_HC_WARPS * 32>>>(part, h, matrix, rows);
    ernie_hc_split<COLS><<<rows, 256>>>(mix2, in2, part, h, base, scales, post, res, weight, rows);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < rows * COLS; i++) {
        assert(fabsf(mix2[i] - mix[i]) <= 1e-5f * fmaxf(1.f, fabsf(mix[i])));
    }
    int same = 0;
    for (int i = 0; i < rows * 4096; i++) {
        const ernie_bf a = __float2bfloat16(in[i]), b = __float2bfloat16(in2[i]);
        assert(abs(int(*(const uint16_t *)&a) - int(*(const uint16_t *)&b)) <= 1);
        same += in[i] == in2[i];
    }
    assert(same * 100 >= rows * 4096 * 99);
    if constexpr (COLS == 24) {
        assert(cudaMemset(mix, 0xff, rows * COLS * sizeof(float)) == cudaSuccess);
        assert(cudaMemset(in, 0xff, rows * 4096 * sizeof(float)) == cudaSuccess);
        ernie_hc_split<COLS, true><<<rows, 256>>>(mix, in, part, h, base, scales, post, res, weight, rows);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::memcmp(mix, mix2, rows * COLS * sizeof(float)) == 0);
        assert(std::memcmp(in, in2, rows * 4096 * sizeof(float)) == 0);
    }
    // BF16 streams hold these BF16-valued rows exactly: same mix and input,
    // and the packed operand is the input's BF16 copy.
    auto *hb = managed<ernie_bf>(rows * 16384), *packed = managed<ernie_bf>(rows * 4096);
    for (int i = 0; i < rows * 16384; i++) {
        hb[i] = __float2bfloat16(h[i]);
        assert(float(hb[i]) == h[i]);
    }
    for (bool prefetch : {false, true}) {
        assert(cudaMemset(mix, 0xff, rows * COLS * sizeof(float)) == cudaSuccess);
        assert(cudaMemset(in, 0xff, rows * 4096 * sizeof(float)) == cudaSuccess);
        ernie_hc_dots<COLS><<<dim3(ERNIE_HC_SPLITS, 1), ERNIE_HC_WARPS * 32>>>(part, hb, matrix, rows);
        if (prefetch && COLS == 24) {
            ernie_hc_split<COLS, true><<<rows, 256>>>(mix, in, part, hb, base, scales, post, res, weight, rows, packed);
        } else {
            ernie_hc_split<COLS><<<rows, 256>>>(mix, in, part, hb, base, scales, post, res, weight, rows, packed);
        }
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::memcmp(mix, mix2, rows * COLS * sizeof(float)) == 0);
        assert(std::memcmp(in, in2, rows * 4096 * sizeof(float)) == 0);
        for (int i = 0; i < rows * 4096; i++) {
            assert(float(packed[i]) == in2[i]);
        }
    }
    if constexpr (COLS == 24) {
        // ernie_add, then ernie_hc_post, against the post that adds the shared
        // expert itself, on F32 and BF16 streams.
        auto *branch = managed<float>(rows * 4096), *shared = managed<float>(rows * 4096);
        auto *added = managed<float>(rows * 4096), *want = managed<float>(rows * 16384);
        for (int i = 0; i < rows * 4096; i++) {
            branch[i] = float(int((i * 31u) % 211) - 105) / 64.f;
            shared[i] = float(int((i * 53u) % 197) - 98) / 128.f;
        }
        std::memcpy(added, branch, rows * 4096 * sizeof(float));
        std::memcpy(want, h, rows * 16384 * sizeof(float));
        ernie_add<<<16 * rows, 256>>>(added, shared, rows * 4096);
        ernie_hc_post<<<dim3(rows, 16), 256>>>(want, added, mix2);
        ernie_hc_post<<<dim3(rows, 16), 256>>>(h, branch, mix2, shared);
        ernie_hc_post<<<dim3(rows, 16), 256>>>(hb, branch, mix2, shared);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::memcmp(want, h, rows * 16384 * sizeof(float)) == 0);
        for (int i = 0; i < rows * 16384; i++) {
            assert(float(hb[i]) == want[i]);
        }
        for (void *p : {(void *)branch, (void *)shared, (void *)added, (void *)want}) {
            assert(cudaFree(p) == cudaSuccess);
        }
    }
    for (void *p : {(void *)hb, (void *)packed}) {
        assert(cudaFree(p) == cudaSuccess);
    }
}

// Warps that take several prefill rows write the same slice dots per row.
static void check_hc_rows() {
    constexpr int rows = 37, per = 4, span = ERNIE_HC_WARPS * per;
    auto *h = managed<ernie_bf>(rows * 16384);
    auto *matrix = managed<float>(16384 * 24);
    auto *want = managed<float>(ERNIE_HC_SPLITS * rows * 25), *got = managed<float>(ERNIE_HC_SPLITS * rows * 25);
    for (int i = 0; i < rows * 16384; i++) { h[i] = __float2bfloat16(float(int((i * 7919u) % 255) - 127) / 32.f); }
    for (int i = 0; i < 16384 * 24; i++) { matrix[i] = float(int((i * 104729u) % 2001) - 1000) / 4e5f; }
    ernie_hc_dots<24><<<dim3(ERNIE_HC_SPLITS, (rows + ERNIE_HC_WARPS - 1) / ERNIE_HC_WARPS), ERNIE_HC_WARPS * 32>>>(
        want, h, matrix, rows);
    ernie_hc_dots<24><<<dim3(ERNIE_HC_SPLITS, (rows + span - 1) / span), ERNIE_HC_WARPS * 32>>>(got, h, matrix, rows,
                                                                                                 per);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(std::memcmp(want, got, ERNIE_HC_SPLITS * rows * 25 * sizeof(float)) == 0);
    for (void *p : {(void *)h, (void *)matrix, (void *)want, (void *)got}) {
        assert(cudaFree(p) == cudaSuccess);
    }
}

// The fused head norm and RoPE against ernie_norm, then ernie_rope, on the
// same BF16 q_up rows, at a plain and a YaRN position.
static void check_qnorm_rope() {
    constexpr int rows = 3, count = rows * 32768;
    auto *product = managed<ernie_bf>(count);
    auto *want = managed<float>(count), *got = managed<float>(count);
    for (int i = 0; i < count; i++) {
        product[i] = __float2bfloat16(float(int(((unsigned)i * 2654435761u) >> 21) - 1024) / 256.f);
    }
    for (bool yarn : {false, true}) {
        const int pos = yarn ? 70001 : 9;
        for (int i = 0; i < count; i++) { want[i] = float(product[i]); }
        ernie_norm<<<rows * 64, 128>>>(want, nullptr, 512, 512);
        ernie_rope<<<dim3(64, rows), 32>>>(want, 512, 64, pos, yarn, false);
        ernie_qnorm_rope<<<rows * 64, 128>>>(got, product, pos, yarn);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        int same = 0;
        for (int i = 0; i < count; i++) {
            assert(fabsf(got[i] - want[i]) <= ldexpf(fabsf(want[i]), -7));
            same += got[i] == want[i];
        }
        std::printf("fused head norm and RoPE: %d of %d values identical\n", same, count);
        assert(same * 1000 >= count * 999);
        // In place over F32 rows, as decode runs it.
        for (int i = 0; i < count; i++) { got[i] = float(product[i]); }
        ernie_qnorm_rope<<<rows * 64, 128>>>(got, (const float *)got, pos, yarn);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        same = 0;
        for (int i = 0; i < count; i++) { same += got[i] == want[i]; }
        assert(same * 1000 >= count * 999);
    }
    // Both latent norms and the kv RoPE in one launch against the three kernels.
    constexpr int n = 5;
    auto *ql = managed<float>(n * 1024), *kv = managed<float>(n * 512);
    auto *ql2 = managed<float>(n * 1024), *kv2 = managed<float>(n * 512);
    auto *qw = managed<ernie_bf>(1024), *kw = managed<ernie_bf>(512);
    for (int i = 0; i < n * 1024; i++) { ql[i] = ql2[i] = float(int((i * 7919u) % 255) - 127) / 32.f; }
    for (int i = 0; i < n * 512; i++) { kv[i] = kv2[i] = float(int((i * 104729u) % 251) - 125) / 16.f; }
    for (int i = 0; i < 1024; i++) { qw[i] = __float2bfloat16(1.f + float(i % 11) / 16.f); }
    for (int i = 0; i < 512; i++) { kw[i] = __float2bfloat16(1.f - float(i % 7) / 32.f); }
    for (bool yarn : {false, true}) {
        const int pos = yarn ? 70001 : 9;
        ernie_norm<<<n, 256>>>(ql, qw, 1024, 1024);
        ernie_norm<<<n, 256>>>(kv, kw, 512, 512);
        ernie_rope<<<dim3(1, n), 32>>>(kv, 512, 1, pos, yarn, false);
        ernie_qkv_norm<<<2 * n, 256>>>(ql2, qw, kv2, kw, n, pos, yarn);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::memcmp(ql, ql2, n * 1024 * sizeof(float)) == 0);
        int same = 0;
        for (int i = 0; i < n * 512; i++) {
            assert(fabsf(kv[i] - kv2[i]) <= ldexpf(fabsf(kv[i]), -7));
            same += kv[i] == kv2[i];
        }
        assert(same * 1000 >= n * 512 * 999);
    }
    for (void *p : {(void *)ql, (void *)kv, (void *)ql2, (void *)kv2, (void *)qw, (void *)kw}) {
        assert(cudaFree(p) == cudaSuccess);
    }
    for (void *p : {(void *)product, (void *)want, (void *)got}) {
        assert(cudaFree(p) == cudaSuccess);
    }
}

// grouped_q8_0_a_preq_warp8_kernel's arithmetic for one token per blockIdx.y,
// its 34-byte blocks read byte by byte as dot_i8x32_dp4a does.
__global__ void reference_group_q8(float *low, const uint8_t *w, const int8_t *xq, const float *xscale) {
    const uint32_t row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31, t = blockIdx.y;
    const uint32_t xrow = t * 8 + row / 1024;
    float acc = 0.f;
    for (uint32_t b = lane; b < 128; b += 32) {
        const uint8_t *block = w + ((size_t)row * 128 + b) * 34;
        int dot = 0;
        for (int i = 0; i < 32; i += 4) {
            const uint8_t *q = block + 2 + i;
            const int a = int(uint32_t(q[0]) | uint32_t(q[1]) << 8 | uint32_t(q[2]) << 16 | uint32_t(q[3]) << 24);
            dot = __dp4a(a, *(const int *)(xq + ((size_t)xrow * 128 + b) * 32 + i), dot);
        }
        acc += __half2float(*(const __half *)block) * xscale[xrow * 128 + b] * (float)dot;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (!lane) {
        low[(size_t)t * 8192 + row] = acc;
    }
}

// Rows staged by 16-byte copies give the retained kernel's bits at every width,
// with the inputs read as words or 16-byte vectors.
static void check_group_rows() {
    constexpr size_t bytes = size_t(ERNIE_GQ_ROWS) * ERNIE_GQ_ROW;
    auto *w = managed<uint8_t>(bytes);
    auto *xq = managed<int8_t>(8 * 8 * 4096);
    auto *xscale = managed<float>(8 * 8 * 128), *want = managed<float>(8 * 8192), *low = managed<float>(8 * 8192);
    for (size_t i = 0; i < bytes; i++) { w[i] = uint8_t((i * 2654435761u) >> 13); }
    for (size_t b = 0; b < bytes / 34; b++) {
        *(__half *)(w + b * 34) = __float2half(float(int(b % 97) - 48) / 4096.f);
    }
    for (int i = 0; i < 8 * 8 * 4096; i++) { xq[i] = int8_t((i * 7919u) >> 5); }
    for (int i = 0; i < 8 * 8 * 128; i++) { xscale[i] = float(1 + i % 13) / 512.f; }
    for (int n : {1, 3, 8}) {
        reference_group_q8<<<dim3(ERNIE_GQ_ROWS / 8, n), 256>>>(want, w, xq, xscale);
        ernie_group_q8_launch<ERNIE_X_WORDS>(low, w, xq, xscale, n, nullptr);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::memcmp(want, low, sizeof(float) * n * ERNIE_GQ_ROWS) == 0);
        ernie_group_q8_launch<ERNIE_X_VECTORS>(low, w, xq, xscale, n, nullptr);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::memcmp(want, low, sizeof(float) * n * ERNIE_GQ_ROWS) == 0);
    }
    for (void *p : {(void *)w, (void *)xq, (void *)xscale, (void *)want, (void *)low}) {
        assert(cudaFree(p) == cudaSuccess);
    }
}

// Staged Markov rows give the direct kernel's logits, a partial last CTA included.
static void check_markov() {
    constexpr int rows = 1001;
    auto *w2 = managed<uint8_t>(rows * ERNIE_MARKOV_ROW);
    auto *embedding = managed<float>(256), *base = managed<float>(rows);
    auto *want = managed<float>(rows), *got = managed<float>(rows);
    for (int i = 0; i < rows * ERNIE_MARKOV_ROW; i++) { w2[i] = uint8_t((i * 2654435761u) >> 9); }
    for (int b = 0; b < rows * 8; b++) {
        *(__half *)(w2 + b * 34) = __float2half(float(b % 89 - 44) / 2048.f);
    }
    for (int k = 0; k < 256; k++) { embedding[k] = float(k % 29 - 14) / 16.f; }
    for (int r = 0; r < rows; r++) { base[r] = float(r % 31) / 8.f; }
    const int blocks = (rows + ERNIE_MARKOV_WARPS - 1) / ERNIE_MARKOV_WARPS;
    ernie_markov_logits<ERNIE_ROW_DIRECT><<<blocks, ERNIE_MARKOV_WARPS * 32>>>(want, base, embedding, w2, rows);
    ernie_markov_logits<ERNIE_ROW_STAGED><<<blocks, ERNIE_MARKOV_WARPS * 32>>>(got, base, embedding, w2, rows);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(std::memcmp(want, got, sizeof(float) * rows) == 0);
    for (void *p : {(void *)w2, (void *)embedding, (void *)base, (void *)want, (void *)got}) {
        assert(cudaFree(p) == cudaSuccess);
    }
}

// Staged MLA projections against ernie_absorb and ernie_grouped<true>.
static void check_mla_rows() {
    constexpr size_t bytes = size_t(64) * 448 * ERNIE_MLA_ROW;
    constexpr int most = 3;
    auto *w = managed<uint8_t>(bytes);
    auto *q = managed<float>(most * 64 * 256), *x = managed<float>(most * 64 * 512);
    auto *want = managed<float>(most * 64 * 512), *got = managed<float>(most * 64 * 512);
    for (size_t i = 0; i < bytes; i++) { w[i] = uint8_t((i * 2654435761u) >> 11); }
    for (size_t b = 0; b < bytes / 34; b++) {
        *(__half *)(w + b * 34) = __float2half(float(int(b % 89) - 44) / 2048.f);
    }
    for (int i = 0; i < most * 64 * 256; i++) { q[i] = float(int((i * 7919u) % 251) - 125) / 64.f; }
    for (int i = 0; i < most * 64 * 512; i++) { x[i] = float(int((i * 104729u) % 241) - 120) / 32.f; }
    for (int rows : {1, most}) {
        ernie_absorb<<<dim3(64, rows, 4), 128>>>(want, q, w);
        ernie_absorb_rows<<<dim3(64, 4), 128>>>(got, q, w, rows);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::memcmp(want, got, sizeof(float) * rows * 64 * 512) == 0);
        ernie_grouped<true><<<dim3(32, rows, 64), 256>>>(want, x, w);
        ernie_value_rows<<<dim3(64, 256 / ERNIE_MLA_CHUNK), 256>>>(got, x, w, rows);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::memcmp(want, got, sizeof(float) * rows * 64 * 256) == 0);
    }
    for (void *p : {(void *)w, (void *)q, (void *)x, (void *)want, (void *)got}) {
        assert(cudaFree(p) == cudaSuccess);
    }
}

int main() {
    constexpr int n = 33, groups = 8, k = 4096, m = 1024, batch = 3;
    const size_t weight_bytes = size_t(groups) * m * k / 32 * 34;
    auto *w = managed<uint8_t>(weight_bytes);
    auto *x = managed<float>(n * groups * k), *y = managed<float>(n * groups * k);
    auto *xb = managed<ernie_bf>(n * groups * k), *wb = managed<ernie_bf>(ERNIE_MLA_WEIGHTS);
    static_assert(ERNIE_MLA_WEIGHTS >= batch * m * k);
    std::memset(w, 0, weight_bytes);
    for (int row = 0; row < m * groups; row++) {
        const int col = (row * 17) % k;
        uint8_t *block = w + ((size_t)row * k + col) / 32 * 34;
        *(__half *)block = __float2half(.25f);
        ((int8_t *)(block + 2))[col % 32] = row % 2 ? -3 : 5;
    }
    for (int t = 0; t < n; t++) {
        for (int g = 0; g < groups; g++) {
            for (int d = 0; d < k; d++) {
                x[(t * groups + g) * k + d] = float((t * 5 + g * 7 + d) % 23 - 11) / 8.f;
            }
        }
    }
    cublasHandle_t handle;
    assert(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    ernie_pack<<<n * 128, 256>>>(xb, x, n * groups * k);
    assert(ernie_group_gemm(handle, nullptr, y, xb, w, wb, n, batch) == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int t = 0; t < n; t++) {
        for (int row = 0; row < m * groups; row++) {
            const int col = (row * 17) % k, g = row / m;
            const float want = x[(t * groups + g) * k + col] * .25f * (row % 2 ? -3 : 5);
            assert(y[t * groups * m + row] == want);
        }
    }
    auto *ref = managed<float>(n * 32768);
    ernie_group_weights<<<ERNIE_MLA_WEIGHTS / 256, 256>>>(wb, w, ERNIE_MLA_WEIGHTS);
    for (bool value : {false, true}) {
        if (value) {
            ernie_grouped<true><<<dim3(32, n, 64), 256>>>(ref, x, w);
            assert(ernie_mla_gemm<true>(handle, nullptr, y, x, xb, wb, n) == CUBLAS_STATUS_SUCCESS);
        } else {
            ernie_absorb<<<dim3(64, n, 4), 128>>>(ref, x, w);
            assert(ernie_mla_gemm<false>(handle, nullptr, y, x, xb, wb, n) == CUBLAS_STATUS_SUCCESS);
        }
        assert(cudaDeviceSynchronize() == cudaSuccess);
        for (int i = 0; i < n * (value ? 16384 : 32768); i++) {
            assert(y[i] == ref[i]);
        }
    }
    // The fused FP32 head mix against the inverse RoPE kernel and an FP32
    // BLAS mix: BF16 outputs within one step, nearly all identical.
    constexpr int hn = 5;
    auto *hin = managed<float>(hn * 32768), *mix = managed<float>(64 * 64);
    auto *hb = managed<ernie_bf>(hn * 32768), *hout = managed<ernie_bf>(hn * 32768);
    for (int i = 0; i < hn * 32768; i++) {
        hin[i] = float(int((i * 37u) % 255) - 127) / 64.f;
        hb[i] = __float2bfloat16_rn(hin[i]);
    }
    for (int i = 0; i < 64 * 64; i++) {
        mix[i] = (i % 65 ? 0.f : 1.f) + float(int((i * 13u) % 97) - 48) / 3001.f;
    }
    const float one = 1, zero = 0;
    for (bool yarn : {false, true}) {
        const int pos = yarn ? 70001 : 9;
        ernie_hca_vha<<<dim3(4, hn), 128>>>(hout, hb, mix, pos, yarn);
        std::memcpy(ref, hin, sizeof(float) * hn * 32768);
        ernie_rope<<<dim3(64, hn), 32>>>(ref, 512, 64, pos, yarn, true);
        assert(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 512, 64, 64, &one, ref, 512, 32768, mix,
                                         64, 0, &zero, y, 512, 32768, hn) == CUBLAS_STATUS_SUCCESS);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        int same = 0;
        for (int i = 0; i < hn * 32768; i++) {
            const ernie_bf want = __float2bfloat16_rn(y[i]);
            const int a = *(const uint16_t *)&hout[i], b = *(const uint16_t *)&want;
            assert(abs(a - b) <= 1);
            same += a == b;
        }
        assert(same * 100 >= hn * 32768 * 99);
    }
    check_hc_mix<24>(handle);
    check_hc_mix<4>(handle);
    check_hc_rows();
    check_qnorm_rope();
    for (int n : {9, 2048}) {
        check_gate_q8<true>(n, 8192);
        check_gate_q8<false>(n, 16384);
    }
    check_group_rows();
    check_mla_rows();
    check_markov();
    assert(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    std::puts("ERNIE HCA and MLA projections agree across all groups and token rows");
}
