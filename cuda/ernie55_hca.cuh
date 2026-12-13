#ifndef DS4_ERNIE55_HCA_CUH
#define DS4_ERNIE55_HCA_CUH
#include "../ds4_axk2.h"
#include "../ds4_ernie55.h"
#include "l31_flash.cuh"
#include <algorithm>

// HCA has already applied RoPE to its 512-wide Q and K. A row sees the latest
// 128 ring positions and every complete 128-token compressor block through it.
struct ernie_hca_rows {
    static constexpr uint32_t heads = 64, query_dim = 0;
    static constexpr bool contiguous = false, has_sinks = true;
    uint32_t pos0, ring;
    const __nv_bfloat16 *compressed;
    const float *sinks;

    __device__ uint32_t count(uint32_t pos) const { return min(pos + 1, 128u) + (pos + 1) / 128; }
    __device__ uint32_t at(uint32_t, uint32_t pos, uint32_t slot) const {
        const uint32_t recent = min(pos + 1, 128u);
        return slot < recent ? (pos + 1 - recent + slot) % ring : ring + slot - recent;
    }
    __device__ const __nv_bfloat16 *values(const __nv_bfloat16 *raw, uint32_t slot) const {
        return slot < ring ? raw + slot * 512 : compressed + (slot - ring) * 512;
    }
};
static constexpr uint32_t ERNIE_HCA_SMEM =
    2 * GLMVQ_FA_TILE + L31_FA_EXCHANGE + 2 * GLMVQ_FA_KEYS * sizeof(uint32_t);

// OUT = __nv_bfloat16 stores the rounding the F32 rows take, for a BF16 consumer.
// Q = __nv_bfloat16 reads BF16-valued queries as the A fragments they become.
// With `partial`, CTA (row, split) leaves `per` tiles' unnormalized O and
// stats for l31_fa_combine.
template <typename OUT, typename Q = float>
__global__ void __launch_bounds__(GLMVQ_FA_THREADS, 1) ernie_hca_flash(
        OUT *out, const Q *q, const __nv_bfloat16 *raw, ernie_hca_rows rows, float *partial = nullptr,
        float *stats = nullptr, uint32_t per = UINT32_MAX) {
    l31_fa_tile<false>(out, partial, stats, nullptr, q, raw, nullptr, nullptr, rows, per, .04419417382415922f);
}

// After the window fills, four tiles wrap at most once. The rest
// read complete compressor blocks in order, with padding only at the end.
struct ernie_hca_span : ernie_hca_rows {
    uint32_t start;

    static constexpr uint32_t window = 128;
    static constexpr uint32_t min_pos = 32768;  // Short spans gain little from the specialized copy.
    static_assert(window % GLMVQ_FA_KEYS == 0);

    __device__ void stage(uint8_t *dst, const __nv_bfloat16 *raw, uint32_t tile, uint32_t slots) const {
        constexpr uint32_t keys = GLMVQ_FA_KEYS / (GLMVQ_FA_THREADS / 32);
        const uint32_t first = (threadIdx.x / 32) * keys;
        #pragma unroll
        for (uint32_t i = 0; i < keys; i++) {
            const uint32_t slot = tile * GLMVQ_FA_KEYS + first + i;
            const uint32_t k = start + slot;
            const auto *src = tile < window / GLMVQ_FA_KEYS
                ? raw + (k >= ring ? k - ring : k) * GLMVQ_FA_LATENT
                : compressed + (min(slot, slots - 1) - window) * GLMVQ_FA_LATENT;
            #pragma unroll
            for (uint32_t c = threadIdx.x % 32; c < GLMVQ_FA_ROW / 16; c += 32) {
                glmvq_fa_copy(dst + glmvq_fa_swz(first + i, c), src + c * 8, slot < slots ? 16 : 0);
            }
        }
    }
};

__global__ void __launch_bounds__(GLMVQ_FA_THREADS, 1) ernie_hca_prefill(
        __nv_bfloat16 *out, const __nv_bfloat16 *q, const __nv_bfloat16 *raw, ernie_hca_rows rows) {
    const ernie_hca_span keys{rows, (rows.pos0 + blockIdx.x + 1 - ernie_hca_span::window) % rows.ring};
    l31_fa_tile<false, true>(out, nullptr, nullptr, nullptr, q, raw, nullptr, nullptr,
                             keys, UINT32_MAX, .04419417382415922f);
}

// Both attention paths keep each split's output, max and sum in the expert
// intermediate. A single split writes the output directly and needs no scratch.
static inline uint32_t ernie_flash_splits(uint32_t slots, uint32_t rows, uint32_t cap, uint32_t *per) {
    constexpr uint32_t floats_per_split = GLMVQ_FA_HEADS * (GLMVQ_FA_LATENT + 2);
    const uint32_t budget = std::min<uint64_t>(L31_FA_SPLITS, uint64_t(cap) * ERNIE_MID_FLOATS / floats_per_split);
    const uint32_t tiles = (slots + GLMVQ_FA_KEYS - 1) / GLMVQ_FA_KEYS;
    const uint32_t splits = std::max(1u, std::min(tiles, budget / rows));
    *per = (tiles + splits - 1) / splits;
    return splits;
}

static inline uint32_t ernie_fa_splits(uint32_t pos, uint32_t rows, uint32_t cap, uint32_t *per) {
    const uint32_t last = pos + rows, recent = std::min(last, 128u);
    return ernie_flash_splits(recent + std::min<uint32_t>(last - recent, DS4_AXK2_TOPK), rows, cap, per);
}

// Below six key tiles (about 8K positions) the scalar rows are faster: one
// row took 11.7 us against 13.9 at 2K, 71.5 against 20.1 at 131K.
enum { ERNIE_HCA_SPLIT_MIN = 6 };
static inline uint32_t ernie_hca_splits(uint32_t pos, uint32_t rows, uint32_t cap, uint32_t *per) {
    const uint32_t last = pos + rows;
    return ernie_flash_splits(std::min(last, 128u) + last / 128, rows, cap, per);
}
#endif
