/* Parity gate for Gemma's dense-down Q8_0 twin.
 *
 * The production twin (cuda/gemma4_q8_down_kernel.cuh) must reproduce the
 * shared entry's arithmetic exactly at tile 4. The model-free check below
 * runs both kernels over the same synthetic Q8_0 matrix and activations and
 * requires a bit-identical result. The shared kernel is copied here because
 * it is static in ds4_cuda.cu; its call shape (runtime n and use_dp4a) is the
 * part under test. Run by `make gate-gemma4`.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while (0)

enum : uint32_t {
    OUT_DIM = 640,
    IN_DIM = 2112,
    Q8_BLOCK = 32,
    Q8_BYTES = 34,
    BLOCKS = IN_DIM / Q8_BLOCK,
    TOKENS = 256,
    ROWS_PER_BLOCK = 16,
    THREADS = 256,
};

__device__ __forceinline__ static int32_t load_i8x4_unaligned(const int8_t *p) {
    const uint8_t *u = (const uint8_t *)p;
    return (int32_t)((uint32_t)u[0] | ((uint32_t)u[1] << 8) |
                     ((uint32_t)u[2] << 16) | ((uint32_t)u[3] << 24));
}

__device__ __forceinline__ static int32_t load_i8x4_aligned(const int8_t *p) {
    return *(const int32_t *)p;
}

__device__ __forceinline__ static int32_t dot_i8x32_dp4a(const int8_t *a, const int8_t *b) {
    int32_t dot = 0;
#pragma unroll
    for (uint32_t i = 0; i < 32u; i += 4u) {
        dot = __dp4a(load_i8x4_unaligned(a + i), load_i8x4_aligned(b + i), dot);
    }
    return dot;
}

/* ds4_cuda.cu's dot_i8_block, kept with its runtime n and use_dp4a. */
__device__ __forceinline__ static int32_t dot_i8_block(const int8_t *a, const int8_t *b,
                                                       uint64_t n, int use_dp4a) {
    if (use_dp4a && n == 32u) { return dot_i8x32_dp4a(a, b); }
    int32_t dot = 0;
    for (uint64_t i = 0; i < n; i++) { dot += (int32_t)a[i] * (int32_t)b[i]; }
    return dot;
}

#include "../cuda/gemma4_q8_down_kernel.cuh"

/* The shared entry's batch kernel (ds4_cuda.cu), tile 4. */
__global__ static void shared_q8_down_kernel(
        float *out, const unsigned char *w, const int8_t *xq, const float *xscale,
        uint64_t in_dim, uint64_t out_dim, uint64_t out_stride, uint64_t n_tok,
        uint64_t blocks, int use_dp4a) {
    constexpr uint32_t group_width = 16u;
    const uint64_t row = (uint64_t)blockIdx.x * (THREADS / group_width) +
                         threadIdx.x / group_width;
    const uint64_t tok0 = (uint64_t)blockIdx.y * 4u;
    const uint32_t lane = threadIdx.x & (group_width - 1u);
    if (row >= out_dim || tok0 >= n_tok) { return; }

    const unsigned char *wr = w + row * blocks * Q8_BYTES;
    float acc[4], acc_hi[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; j++) { acc[j] = 0.0f; acc_hi[j] = 0.0f; }
    for (uint64_t b = lane; b < blocks; b += group_width) {
        const uint64_t i0 = b * Q8_BLOCK;
        const uint64_t bn = in_dim - i0 < Q8_BLOCK ? in_dim - i0 : Q8_BLOCK;
        const __half *scale_h = (const __half *)(wr + b * Q8_BYTES);
        const int8_t *qs = (const int8_t *)(wr + b * Q8_BYTES + 2);
        const float ws = __half2float(*scale_h);
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++) {
            if (tok0 + j >= n_tok) { break; }
            const int8_t *xqb = xq + (tok0 + j) * blocks * Q8_BLOCK + b * Q8_BLOCK;
            const int dot = dot_i8_block(qs, xqb, bn, use_dp4a);
            const float term = ws * xscale[(tok0 + j) * blocks + b] * (float)dot;
            if (b < group_width) { acc[j] += term; }
            else { acc_hi[j] += term; }
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; j++) {
        if (tok0 + j >= n_tok) { break; }
        float v = acc[j] + acc_hi[j];
        for (uint32_t offset = group_width / 2u; offset > 0u; offset >>= 1u) {
            v += __shfl_down_sync(0xffffffffu, v, offset, group_width);
        }
        if (lane == 0) { out[(tok0 + j) * out_stride + row] = v; }
    }
}

int main(void) {
    const size_t w_bytes = (size_t)OUT_DIM * BLOCKS * Q8_BYTES;
    const size_t xq_bytes = (size_t)TOKENS * BLOCKS * Q8_BLOCK;
    const size_t xs_bytes = (size_t)TOKENS * BLOCKS * sizeof(float);

    std::vector<unsigned char> hw(w_bytes);
    std::vector<int8_t> hxq(xq_bytes);
    std::vector<float> hxs(TOKENS * BLOCKS);
    for (size_t row = 0; row < OUT_DIM; row++) {
        for (size_t b = 0; b < BLOCKS; b++) {
            unsigned char *blk = &hw[(row * BLOCKS + b) * Q8_BYTES];
            const __half scale = __float2half(0.01f);
            blk[0] = ((const unsigned char *)&scale)[0];
            blk[1] = ((const unsigned char *)&scale)[1];
            for (size_t i = 0; i < Q8_BLOCK; i++) {
                blk[2 + i] = (unsigned char)(int8_t)((int)((row * 7 + b * 13 + i * 29) % 255) - 127);
            }
        }
    }
    for (size_t i = 0; i < hxq.size(); i++) { hxq[i] = (int8_t)((int)((i * 17 + 5) % 255) - 127); }
    for (size_t t = 0; t < TOKENS; t++) {
        for (size_t b = 0; b < BLOCKS; b++) { hxs[t * BLOCKS + b] = 0.5f + (float)(b % 7) * 0.01f; }
    }

    unsigned char *w = nullptr;
    int8_t *xq = nullptr;
    float *xs = nullptr, *a = nullptr, *b = nullptr;
    CK(cudaMalloc(&w, w_bytes));
    CK(cudaMalloc(&xq, xq_bytes));
    CK(cudaMalloc(&xs, xs_bytes));
    CK(cudaMalloc(&a, (size_t)TOKENS * OUT_DIM * sizeof(float)));
    CK(cudaMalloc(&b, (size_t)TOKENS * OUT_DIM * sizeof(float)));
    CK(cudaMemcpy(w, hw.data(), w_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(xq, hxq.data(), xq_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(xs, hxs.data(), xs_bytes, cudaMemcpyHostToDevice));

    const dim3 grid(OUT_DIM / ROWS_PER_BLOCK, TOKENS / 4, 1);
    shared_q8_down_kernel<<<grid, THREADS>>>(a, w, xq, xs, IN_DIM, OUT_DIM, OUT_DIM,
                                             TOKENS, BLOCKS, 1);
    CK(cudaGetLastError());
    gemma4_q8_down_tok_kernel<4><<<grid, THREADS>>>(b, w, xq, xs, OUT_DIM, OUT_DIM,
                                                    TOKENS, BLOCKS);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<float> ha((size_t)TOKENS * OUT_DIM), hb((size_t)TOKENS * OUT_DIM);
    CK(cudaMemcpy(ha.data(), a, ha.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, hb.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double worst = 0.0, scale = 0.0;
    for (size_t i = 0; i < ha.size(); i++) {
        if (!std::isfinite(ha[i]) || !std::isfinite(hb[i])) {
            printf("FAIL: nonfinite output at %zu: reference %g, candidate %g\n", i, ha[i], hb[i]);
            return 1;
        }
        worst = std::max(worst, (double)std::fabs(hb[i] - ha[i]));
        scale = std::max(scale, (double)std::fabs(ha[i]));
    }
    printf("gemma4 q8 down: %u rows x %u blocks x %u tokens, max abs diff %.3g, peak %.3g\n",
           (unsigned)OUT_DIM, (unsigned)BLOCKS, (unsigned)TOKENS, worst, scale);
    if (!(scale > 0.0)) { printf("FAIL: reference output is zero\n"); return 1; }
    if (std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(float)) != 0) {
        printf("FAIL: twin is not bit-identical at tile 4\n");
        return 1;
    }
    printf("PASS\n");

    CK(cudaFree(w));
    CK(cudaFree(xq));
    CK(cudaFree(xs));
    CK(cudaFree(a));
    CK(cudaFree(b));
    return 0;
}
