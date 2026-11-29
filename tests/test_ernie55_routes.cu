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
int main() {
    constexpr unsigned rows = 137, pairs = rows * ERNIE_USED, capacity = ERNIE_EXPERTS + pairs / MW_BT;
    auto *experts = managed<ernie_expert>(ERNIE_EXPERTS);
    auto *mock = managed<uint8_t>(856192 + 6 * ERNIE_EXPERTS * 8);
    auto *ids = managed<int>(pairs);
    auto *items = managed<mw_item>(3 * capacity);
    auto *count = managed<uint32_t>(1), *tokens = managed<uint32_t>(pairs), *inverse = managed<uint32_t>(pairs);
    unsigned counts[ERNIE_EXPERTS] = {};
    for (unsigned e = 0; e < ERNIE_EXPERTS; e++) {
        for (int slot = 0; slot < 6; slot++) {
            experts[e].slot[slot] = mock + (e * 6 + slot) * 8;
        }
    }
    for (unsigned p = 0; p < pairs; p++) {
        const unsigned k = p % ERNIE_USED;
        ids[p] = k < 2 ? k : 2 + ((p / ERNIE_USED) * 13 + k) % 300;
        counts[ids[p]]++;
    }
    ernie_moe_items<<<1, ERNIE_EXPERTS>>>(items, capacity, count, tokens, inverse, ids, experts, pairs);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<unsigned> owner(pairs, ERNIE_EXPERTS);
    unsigned index = 0, first = 0;
    for (unsigned e = 0; e < ERNIE_EXPERTS; e++) {
        for (unsigned off = 0; off < counts[e]; off += MW_BT, index++) {
            unsigned take = std::min(unsigned(MW_BT), counts[e] - off);
            for (unsigned m = 0; m < 3; m++) {
                auto &item = items[m * capacity + index];
                assert(item.offset == first + off && item.tokens == take);
                assert((const uint8_t *)item.gain == experts[e].slot[m] + 128);
                assert(item.res == experts[e].slot[m + 3] + 128);
            }
            std::fill_n(owner.begin() + first + off, take, e);
        }
        first += counts[e];
    }
    assert(index == *count && first == pairs);
    auto *down = managed<ernie_bf>(pairs * 2048);
    auto *weights = managed<float>(pairs), *out = managed<float>(rows * 2048);
    std::vector<bool> visited(pairs);
    for (unsigned p = 0; p < pairs; p++) {
        const unsigned packed = inverse[p];
        assert(packed < pairs && !visited[packed] && owner[packed] == unsigned(ids[p]));
        assert(tokens[packed] == p / ERNIE_USED);
        visited[packed] = true;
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
}
