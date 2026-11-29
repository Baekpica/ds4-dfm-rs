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
    auto *x = managed<float>(n * groups * k), *y = managed<float>(n * groups * m);
    auto *xb = managed<ernie_bf>(n * groups * k), *wb = managed<ernie_bf>(batch * m * k);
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
    assert(ernie_group_gemm(handle, nullptr, y, x, w, xb, wb, n, batch) == CUBLAS_STATUS_SUCCESS);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int t = 0; t < n; t++) {
        for (int row = 0; row < m * groups; row++) {
            const int col = (row * 17) % k, g = row / m;
            const float want = x[(t * groups + g) * k + col] * .25f * (row % 2 ? -3 : 5);
            assert(y[t * groups * m + row] == want);
        }
    }
    assert(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
    std::puts("ERNIE grouped projection: eight groups, partial last batch, all rows agree");
}
