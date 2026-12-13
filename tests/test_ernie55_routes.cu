/* Check hot and empty experts, partial 64-pair tiles, inverse lookup and
 * reduction in the original top-k order without loading model weights. */
#include "cuda/glm_vq_linear.cuh"
#include "cuda/minimax_mma8w.cuh"
#include "cuda/glm_vq_decode.cuh"
#include "ds4_ernie55.h"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_moe.cuh"
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <vector>

template <class T> static T *managed(size_t n) {
    T *p;
    if (cudaMallocManaged(&p, n * sizeof(T)) != cudaSuccess) {
        std::abort();
    }
    return p;
}

static void check_verify_tiles(ernie_expert *experts, uint8_t *matrix, int *ids) {
    constexpr unsigned width = 2048, count = 8 * ERNIE_USED * width;
    auto *book = managed<uint4>(67584 / sizeof(uint4));
    auto *input = managed<float>(count), *want = managed<float>(count), *got = managed<float>(count);
    for (unsigned i = 0; i < 67584; i++) { ((uint8_t *)book)[i] = 0x28 + i % 19; }
    for (unsigned i = 0; i < 856192; i++) { matrix[i] = uint8_t(i * 37); }
    for (unsigned i = 0; i < width; i++) { ((__half *)(matrix + 128))[i] = __float2half(0.125f + (i % 8) / 64.f); }
    for (auto &slot : experts[0].slot) { slot = matrix; }
    std::fill_n(ids, 8 * ERNIE_USED, 0);
    for (unsigned i = 0; i < count; i++) { input[i] = float(int(i % 37) - 15) / 64; }
    assert(cudaFuncSetAttribute(ernie_experts<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 71680) == cudaSuccess);
    for (unsigned rows = 2; rows <= 8; rows++) {
        const unsigned pairs = rows * ERNIE_USED;
        assert(cudaMemset(got, 0xff, pairs * width * sizeof(float)) == cudaSuccess);
        ernie_experts<true><<<dim3(2, pairs), 256, 71680>>>(experts, ids, input, want, book, book + 4096);
        ernie_experts<true><<<dim3(ernie_expert_tiles(rows, true), pairs), 256, 71680>>>(
            experts, ids, input, got, book, book + 4096);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::equal(want, want + pairs * width, got));
    }
}

// Persistent decode kernels against the per-pair ones on three distinct
// mock experts at every decode and verify width: identical gate/up and down.
static void check_decode_experts() {
    constexpr unsigned width = 2048, count = ERNIE_DEC_ROWS * ERNIE_USED * width, bytes = 856192;
    auto *experts = managed<ernie_expert>(3);
    auto *weights = managed<uint8_t>(3 * bytes);
    auto *book = managed<uint4>(ERNIE_DEC_BOOKS / sizeof(uint4));
    auto *ids = managed<int>(ERNIE_DEC_ROWS * ERNIE_USED);
    auto *latent = managed<float>(ERNIE_DEC_ROWS * width), *mid = managed<float>(count), *mid2 = managed<float>(count);
    auto *down = managed<float>(count), *down2 = managed<float>(count);
    auto *norm = managed<ernie_bf>(width);
    auto *probs = managed<float>(ERNIE_DEC_ROWS * ERNIE_USED);
    for (unsigned i = 0; i < width; i++) { norm[i] = __float2bfloat16(0.5f + (i % 13) / 16.f); }
    for (unsigned p = 0; p < ERNIE_DEC_ROWS * ERNIE_USED; p++) { probs[p] = (p % 11 + 1) / 64.f; }
    for (unsigned i = 0; i < ERNIE_DEC_BOOKS; i++) { ((uint8_t *)book)[i] = 0x28 + i % 19; }
    for (unsigned e = 0; e < 3; e++) {
        uint8_t *matrix = weights + e * bytes;
        for (unsigned i = 0; i < bytes; i++) { matrix[i] = uint8_t(i * 37 + e * 101); }
        for (unsigned i = 0; i < width; i++) { ((__half *)(matrix + 128))[i] = __float2half(0.125f + (i % 8 + e) / 64.f); }
        for (auto &slot : experts[e].slot) { slot = matrix; }
    }
    for (unsigned p = 0; p < ERNIE_DEC_ROWS * ERNIE_USED; p++) { ids[p] = (p * 7) % 3; }
    for (unsigned i = 0; i < ERNIE_DEC_ROWS * width; i++) { latent[i] = float(int(i % 41) - 20) / 64; }
    assert(cudaFuncSetAttribute(ernie_experts<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 71680) == cudaSuccess);
    assert(cudaFuncSetAttribute(ernie_decode_gu, cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_DEC_GU_SMEM) ==
           cudaSuccess);
    assert(cudaFuncSetAttribute(ernie_decode_down, cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_DEC_DOWN_SMEM) ==
           cudaSuccess);
    int sms = 0;
    assert(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess);
    for (unsigned rows = 1; rows <= ERNIE_DEC_ROWS; rows++) {
        const unsigned pairs = rows * ERNIE_USED, grid = ernie_decode_grid(rows, sms);
        ernie_experts<false><<<dim3(16, pairs), 256, 71680>>>(experts, ids, latent, mid, book, book + 4096);
        ernie_experts<true><<<dim3(16, pairs), 256, 71680>>>(experts, ids, mid, down, book, book + 4096);
        ernie_decode_gu<<<grid, ERNIE_DEC_WARPS * 32, ERNIE_DEC_GU_SMEM>>>(experts, ids, latent, mid2, book,
                                                                           book + 4096, rows);
        ernie_decode_down<<<grid, ERNIE_DEC_WARPS * 32, ERNIE_DEC_DOWN_SMEM>>>(experts, ids, mid, down2, book,
                                                                               book + 4096, rows);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::equal(mid, mid + pairs * width, mid2));
        assert(std::equal(down, down + pairs * width, down2));
        // Asking L2 for the next task's rows leaves every value unchanged.
        ernie_decode_gu<<<grid, ERNIE_DEC_WARPS * 32, ERNIE_DEC_GU_SMEM>>>(experts, ids, latent, mid2, book,
                                                                           book + 4096, rows, 1);
        ernie_decode_down<<<grid, ERNIE_DEC_WARPS * 32, ERNIE_DEC_DOWN_SMEM>>>(experts, ids, mid, down2, book,
                                                                               book + 4096, rows, 1);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::equal(mid, mid + pairs * width, mid2));
        assert(std::equal(down, down + pairs * width, down2));

        // Both intermediate buffers are free once the down projection finishes.
        ernie_reduce<<<dim3(rows, 8), 256>>>(mid, down, probs);
        ernie_norm<<<rows, 256>>>(mid, norm, width, width);
        ernie_latent_norm<<<rows, ERNIE_LAT_THREADS>>>(mid2, norm, down2, probs);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::equal(mid, mid + rows * width, mid2));
    }
    assert(cudaFree(norm) == cudaSuccess);
    assert(cudaFree(probs) == cudaSuccess);
}

template<unsigned experts_n, unsigned used, unsigned hidden, unsigned ffn>
static void check_routes() {
    constexpr unsigned rows = 137, pairs = rows * used, capacity = experts_n + pairs / MW_BT;
    auto *experts = managed<ernie_expert>(experts_n);
    auto *mock = managed<uint8_t>(128 + 2 * hidden + hidden * ffn * 3 / 16 + 6 * experts_n * 8);
    auto *ids = managed<int>(pairs);
    auto *items = managed<mw_item>(3 * capacity);
    auto *count = managed<uint32_t>(1), *tokens = managed<uint32_t>(pairs), *inverse = managed<uint32_t>(pairs);
    unsigned counts[experts_n] = {};
    for (unsigned e = 0; e < experts_n; e++) {
        for (int slot = 0; slot < 6; slot++) {
            experts[e].slot[slot] = mock + (e * 6 + slot) * 8;
        }
    }
    for (unsigned p = 0; p < pairs; p++) {
        const unsigned k = p % used;
        ids[p] = k < 2 ? k : 2 + ((p / used) * 13 + k) % (experts_n - used);
        counts[ids[p]]++;
    }
    mw_routed_items<experts_n, used, hidden, ffn><<<1, experts_n>>>(items, capacity, count, tokens, inverse, ids, experts, pairs);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<unsigned> owner(pairs, experts_n);
    unsigned index = 0, first = 0;
    for (unsigned e = 0; e < experts_n; e++) {
        for (unsigned off = 0; off < counts[e]; off += MW_BT, index++) {
            unsigned take = std::min(unsigned(MW_BT), counts[e] - off);
            for (unsigned m = 0; m < 3; m++) {
                auto &item = items[m * capacity + index];
                assert(item.offset == first + off && item.tokens == take);
                assert((const uint8_t *)item.gain == experts[e].slot[m] + 128);
                assert(item.main == experts[e].slot[m] + 128 + 2 * (m == 2 ? hidden : ffn));
                assert(item.plane == item.main + hidden * ffn * 3 / 16);
                assert(item.res == experts[e].slot[m + 3] + 128);
            }
            std::fill_n(owner.begin() + first + off, take, e);
        }
        first += counts[e];
    }
    assert(index == *count && first == pairs);
    std::vector<bool> visited(pairs);
    for (unsigned p = 0; p < pairs; p++) {
        const unsigned packed = inverse[p];
        assert(packed < pairs && !visited[packed] && owner[packed] == unsigned(ids[p]));
        assert(tokens[packed] == p / used);
        visited[packed] = true;
    }
    if constexpr (hidden != 2048) { return; }

    auto *down = managed<ernie_bf>(pairs * 2048);
    auto *weights = managed<float>(pairs), *out = managed<float>(rows * 2048);
    for (unsigned p = 0; p < pairs; p++) {
        const unsigned packed = inverse[p];
        weights[p] = float((p % ERNIE_USED) + 1) / 32;
        for (unsigned d = 0; d < 2048; d++) {
            down[packed * 2048 + d] = __float2bfloat16(float((p + d) % 29) - 14);
        }
    }
    ernie_moe_gather<<<dim3(rows, 8), 256>>>(out, down, inverse, weights);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (unsigned t = 0; t < rows; t++) {
        for (unsigned d = 0; d < 2048; d++) {
            float sum = 0;
            for (unsigned k = 0; k < ERNIE_USED; k++) {
                unsigned p = t * ERNIE_USED + k;
                sum = std::fma(float((p + d) % 29) - 14, weights[p], sum);
            }
            assert(out[t * 2048 + d] == float(__float2bfloat16(sum)));
        }
    }
    std::printf("ERNIE routes: %u pairs, %u tiles, gather agrees\n", pairs, *count);
    check_verify_tiles(experts, mock, ids);
}

static void check_router() {
    constexpr int rows = 8, count = rows * ERNIE_USED;
    auto *a = managed<float>(rows * ERNIE_EXPERTS), *b = managed<float>(rows * ERNIE_EXPERTS);
    auto *bias = managed<float>(ERNIE_EXPERTS), *scale = managed<float>(ERNIE_EXPERTS);
    auto *ids = managed<int>(2 * count);
    auto *probs = managed<float>(2 * count);
    for (int e = 0; e < ERNIE_EXPERTS; e++) {
        scale[e] = 1.f + (e % 7) / 8.f;
        for (int t = 0; t < rows; t++) {
            const int i = t * ERNIE_EXPERTS + e;
            a[i] = t ? ((i * 17) % 31 - 15) / 8.f : 0.f;
            b[i] = t ? ((i * 23) % 19 - 9) / 4.f : 0.f;
        }
    }
    // Ties across all warps, negative ranks, and biased selection.
    for (int pass = 0; pass < 3; pass++) {
        for (int e = 0; e < ERNIE_EXPERTS; e++) {
            bias[e] = pass == 0 ? -1.f : pass == 1 ? -3.f : (e % 33 - 15) / 16.f;
        }
        ernie_router<false><<<rows, ERNIE_EXPERTS>>>(ids, probs, a, b, bias, scale);
        ernie_router<true><<<rows, ERNIE_EXPERTS>>>(ids + count, probs + count, a, b, bias, scale);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(std::equal(ids, ids + count, ids + count));
        assert(std::equal(probs, probs + count, probs + count));
        if (!pass) {
            for (int k = 0; k < ERNIE_USED; k++) { assert(ids[count + k] == k); }
        }
    }
    for (auto *p : {a, b, bias, scale, probs}) { assert(cudaFree(p) == cudaSuccess); }
    assert(cudaFree(ids) == cudaSuccess);
}

int main() {
    check_router();
    check_routes<ERNIE_EXPERTS, ERNIE_USED, 2048, 2048>();
    check_routes<256, 8, 4096, 2048>();
    check_decode_experts();
}
