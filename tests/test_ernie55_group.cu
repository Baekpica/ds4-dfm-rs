/* Different features in every token, group and weight row catch BLAS stride
 * errors. Three groups per batch exercises a two-group tail. */
#include "cuda/glm_vq_decode.cuh"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_attn.cuh"
#include <cassert>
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
    assert(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    std::puts("ERNIE HCA and MLA projections agree across all groups and token rows");
}
