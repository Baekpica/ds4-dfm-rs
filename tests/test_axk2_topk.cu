// axk2_topk_kernel against a stable CPU sort (score descending, index
// ascending): the same K indices for random rows, rows with ties and
// prefill rows whose keys past the position are -inf, and axk2_topk_wide
// equal to it in order; then its latency for one decode row and a prefill
// slice.
#include "cuda/axk2_topk.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

enum class Fill { Random, Ties, Causal };

static bool check(const char *what, cudaError_t err) {
    if (err != cudaSuccess) { fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err)); }
    return err == cudaSuccess;
}

template <uint32_t K> static std::vector<float> make(uint32_t rows, uint32_t n, Fill fill, std::mt19937 &rng) {
    std::vector<float> s((size_t)rows * n);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    std::uniform_int_distribution<int> coarse(0, 40);
    for (uint32_t r = 0; r < rows; r++) {
        // Causal rows see keys [0, valid); the rest is -inf, as a prefill row.
        const uint32_t valid = fill == Fill::Causal ? std::min(n, K / 2 + r * (n / rows)) : n;
        for (uint32_t i = 0; i < n; i++) {
            float v = fill == Fill::Ties ? coarse(rng) * 0.25f : normal(rng);
            if (fill == Fill::Ties && i % 7 == 0) { v = 0.0f; }
            s[(size_t)r * n + i] = i < valid ? v : -INFINITY;
        }
    }
    return s;
}

template <uint32_t K> static bool run(uint32_t rows, uint32_t n, Fill fill, std::mt19937 &rng) {
    const std::vector<float> s = make<K>(rows, n, fill, rng);
    const uint32_t stride = n + 7;
    float *ds = nullptr;
    uint32_t *dsel = nullptr;
    if (!check("alloc", cudaMalloc(&ds, (size_t)rows * stride * 4)) ||
        !check("alloc", cudaMalloc(&dsel, (size_t)rows * K * 4)) ||
        !check("copy", cudaMemcpy2D(ds, stride * 4, s.data(), n * 4, n * 4, rows, cudaMemcpyHostToDevice))) {
        return false;
    }
    axk2_topk_kernel<K><<<rows, AXK2_TOPK_THREADS>>>(dsel, ds, n, stride);
    std::vector<uint32_t> got((size_t)rows * K), wide(got.size());
    bool ok = check("kernel", cudaDeviceSynchronize()) &&
        check("copy", cudaMemcpy(got.data(), dsel, got.size() * 4, cudaMemcpyDeviceToHost));
    // Rows split over CTAs place the same keys in the same order.
    uint32_t *scratch = nullptr;
    ok = ok && check("alloc", cudaMalloc(&scratch, (size_t)rows * axk2_topk_wide_words(48) * 4));
    for (uint32_t parts : {2u, 5u, 16u, 48u}) {
        ok = ok && check("clear", cudaMemset(dsel, 0xff, got.size() * 4)) &&
            check("wide", axk2_topk_wide<K>(dsel, ds, rows, n, stride, scratch, parts, nullptr)) &&
            check("copy", cudaMemcpy(wide.data(), dsel, wide.size() * 4, cudaMemcpyDeviceToHost));
        if (ok && wide != got) {
            fprintf(stderr, "FAIL wide rows=%u n=%u fill=%d parts=%u\n", rows, n, (int)fill, parts);
            ok = false;
        }
    }
    cudaFree(scratch);
    cudaFree(ds);
    cudaFree(dsel);
    if (!ok) { return false; }
    std::vector<uint32_t> idx(n);
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t i = 0; i < n; i++) { idx[i] = i; }
        const float *row = s.data() + (size_t)r * n;
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return row[a] > row[b]; });
        const float threshold = row[idx[K - 1]];
        std::vector<uint32_t> want;
        for (uint32_t i = 0; i < n; i++) { if (row[i] > threshold) { want.push_back(i); } }
        for (uint32_t i = 0; want.size() < K && i < n; i++) {
            if (row[i] == threshold) { want.push_back(i); }
        }
        if (!std::equal(want.begin(), want.end(), got.begin() + (size_t)r * K)) {
            fprintf(stderr, "FAIL K=%u rows=%u n=%u fill=%d row=%u\n", K, rows, n, (int)fill, r);
            return false;
        }
    }
    return true;
}

static float time_ms(uint32_t rows, uint32_t n, std::mt19937 &rng) {
    constexpr uint32_t K = 2048;
    const std::vector<float> s = make<K>(rows, n, Fill::Random, rng);
    float *ds = nullptr;
    uint32_t *dsel = nullptr;
    cudaMalloc(&ds, s.size() * 4);
    cudaMalloc(&dsel, (size_t)rows * K * 4);
    cudaMemcpy(ds, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    axk2_topk_kernel<K><<<rows, AXK2_TOPK_THREADS>>>(dsel, ds, n, n);
    const int reps = 20;
    cudaEventRecord(a);
    for (int i = 0; i < reps; i++) { axk2_topk_kernel<K><<<rows, AXK2_TOPK_THREADS>>>(dsel, ds, n, n); }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaFree(ds);
    cudaFree(dsel);
    return ms / reps;
}

int main() {
    std::mt19937 rng(7);
    bool ok = true;
    for (uint32_t n : {2049u, 4096u, 8192u, 8193u, 20000u, 65536u, 262144u}) {
        for (Fill fill : {Fill::Random, Fill::Ties, Fill::Causal}) {
            const uint32_t rows = n > 65536 ? 2 : 6;
            ok = ok && run<2048>(rows, n, fill, rng) && run<512>(rows, n, fill, rng);
        }
    }
    if (!ok) { return 1; }
    printf("axk2 topk: ordered K=2048 and K=512 match CPU\n");
    for (uint32_t n : {4096u, 8192u, 65536u, 262144u}) { printf("  1 row x %6u keys: %7.1f us\n", n, 1000.0f * time_ms(1, n, rng)); }
    printf("  2048 rows x 8192 keys: %6.2f ms\n", time_ms(2048, 8192, rng));
    printf("  512 rows x 65536 keys: %6.2f ms\n", time_ms(512, 65536, rng));
    return 0;
}
