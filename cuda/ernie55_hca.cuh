#ifndef DS4_ERNIE55_HCA_CUH
#define DS4_ERNIE55_HCA_CUH
#include "l31_flash.cuh"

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
template <typename OUT>
__global__ void __launch_bounds__(GLMVQ_FA_THREADS, 1) ernie_hca_flash(
        OUT *out, const float *q, const __nv_bfloat16 *raw, ernie_hca_rows rows) {
    l31_fa_tile<false>(out, nullptr, nullptr, nullptr, q, raw, nullptr, nullptr, rows, UINT32_MAX, .04419417382415922f);
}
#endif
