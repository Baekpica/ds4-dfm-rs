// Model-free recurrence and branch cuts at release widths.
#include "ds4_nemochonk.h"
#include "cuda/axk2_flash.cuh"
#include "cuda/axk2_index.cuh"
#include "cuda/glm_vq_decode.cuh"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_attn.cuh"
#include "cuda/glm_vq_linear.cuh"
#include "cuda/minimax_mma8w.cuh"
#include "cuda/nemochonk_kernels.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace nemo;

template <class T> static T *managed(size_t n) {
    T *p;
    if (cudaMallocManaged(&p, n * sizeof(T)) != cudaSuccess) { std::abort(); }
    return p;
}

static void sync_gpu() {
    if (cudaDeviceSynchronize() != cudaSuccess) { std::abort(); }
}

static void recurrence() {
    constexpr unsigned rows = 257, state = GDP_O * GDP_K;
    std::mt19937 rng(10);
    auto *x = managed<float>(rows * GDP_IN), *w = managed<float>(rows * GDP_GATES);
    auto *a = managed<float>(state), *b = managed<float>(state);
    auto *u = managed<float>(rows * GDP_O), *v = managed<float>(rows * GDP_O);
    for (unsigned i = 0; i < rows * GDP_IN; i++) { x[i] = (int(rng() % 1024) - 512) / 4096.f; }
    for (unsigned i = 0; i < rows * GDP_GATES; i++) { w[i] = i % GDP_GATES < GDP_HEADS ? .997f : .4f; }
    std::fill_n(a, state, 0.f);
    std::fill_n(b, state, 0.f);
    const dim3 grid(GDP_HEADS, GDP_V / GDP_ROWS_PER_BLOCK);
    gdp_step<false><<<grid, GDP_ROWS_PER_BLOCK * 32>>>(a, u, x, w, rows);
    gdp_pair<<<dim3(GDP_HEADS, GDP_V / (2 * GDP_PAIR_WARPS)), GDP_PAIR_WARPS * 32>>>(b, v, x, w, rows);
    sync_gpu();
    assert(std::equal(a, a + state, b));
    assert(std::equal(u, u + rows * GDP_O, v));

    // Each rejected suffix leaves the accepted state and three pre-convolution rows.
    constexpr size_t stride = NEMO_GDP * NEMO_GDP_FLOATS + H;
    auto *cuts = managed<float>(stride * (NEMO_VERIFY - 1));
    auto *tail = managed<float>(3 * GDP_IN);
    std::fill_n(tail, 3 * GDP_IN, -1.f);
    const gdp_in proj{{x, x + NEMO_VERIFY * GDP_Q, x + NEMO_VERIFY * (GDP_Q + GDP_KD)}, {}};
    gdp_step<true><<<grid, GDP_ROWS_PER_BLOCK * 32>>>(a, u, x, w, NEMO_VERIFY, cuts);
    gdp_tail<<<GDP_IN / 256, 256>>>(tail, proj, NEMO_VERIFY, cuts + state);
    sync_gpu();
    for (unsigned n = 1; n < NEMO_VERIFY; n++) {
        gdp_step<false><<<grid, GDP_ROWS_PER_BLOCK * 32>>>(b, v, x + (n - 1) * GDP_IN, w + (n - 1) * GDP_GATES, 1);
        sync_gpu();
        const float *cut = cuts + (n - 1) * stride;
        assert(std::equal(b, b + state, cut));
        for (unsigned r = 0; r < 3; r++) {
            for (unsigned c = 0; c < GDP_IN; c++) {
                const int t = int(n + r) - 3;
                const unsigned p = c < GDP_Q ? 0 : c < GDP_Q + GDP_KD ? 1 : 2;
                const unsigned width[] = {GDP_Q, GDP_KD, GDP_VD}, off[] = {0, GDP_Q, GDP_Q + GDP_KD};
                const float expected = t < 0 ? -1.f : proj.y[p][t * width[p] + c - off[p]];
                assert(cut[state + r * GDP_IN + c] == expected);
            }
        }
    }
    for (auto *p : {x, w, a, b, u, v, cuts, tail}) { cudaFree(p); }
}

int main() {
    recurrence();
    puts("NemoChonk CUDA checks passed");
}
