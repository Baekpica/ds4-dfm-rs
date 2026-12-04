#ifndef DS4_GEMMA4_Q8_DOWN_KERNEL_CUH
#define DS4_GEMMA4_Q8_DOWN_KERNEL_CUH

/* Dense-down Q8_0 matmul tile, shared by the runtime entry
 * (cuda/gemma4_q8_down.cuh) and the model-free parity gate
 * (tests/gemma4_q8_down_gate.cu). The caller supplies dot_i8x32_dp4a: the
 * runtime uses the shared int8 helper, the gate its own copy.
 *
 * One block covers 16 output rows x TOK tokens; each of the 16 lanes per row
 * walks whole 32-value Q8_0 blocks. Every block is whole here, so the dot is
 * the fixed dp4a sequence and the per-block n test disappears. */

template <uint32_t TOK>
__global__ static void gemma4_q8_down_tok_kernel(
        float *out,
        const unsigned char *w,
        const int8_t *xq,
        const float *xscale,
        uint64_t out_dim,
        uint64_t out_stride,
        uint64_t n_tok,
        uint64_t blocks) {
    constexpr uint32_t group_width = 16u;
    const uint64_t row = (uint64_t)blockIdx.x * (256u / group_width) +
                         threadIdx.x / group_width;
    const uint64_t tok0 = (uint64_t)blockIdx.y * TOK;
    const uint32_t lane = threadIdx.x & (group_width - 1u);
    if (row >= out_dim || tok0 >= n_tok) { return; }

    const unsigned char *wr = w + row * blocks * 34u;
    float acc[TOK], acc_hi[TOK];
#pragma unroll
    for (uint32_t j = 0; j < TOK; j++) { acc[j] = 0.0f; acc_hi[j] = 0.0f; }
    for (uint64_t b = lane; b < blocks; b += group_width) {
        const __half *scale_h = (const __half *)(wr + b * 34u);
        const int8_t *qs = (const int8_t *)(wr + b * 34u + 2);
        const float ws = __half2float(*scale_h);
#pragma unroll
        for (uint32_t j = 0; j < TOK; j++) {
            if (tok0 + j >= n_tok) { break; }
            const int8_t *xqb = xq + (tok0 + j) * blocks * 32u + b * 32u;
            const int dot = dot_i8x32_dp4a(qs, xqb);
            const float term = ws * xscale[(tok0 + j) * blocks + b] * (float)dot;
            if (b < group_width) { acc[j] += term; }
            else { acc_hi[j] += term; }
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < TOK; j++) {
        if (tok0 + j >= n_tok) { break; }
        float v = acc[j] + acc_hi[j];
        for (uint32_t offset = group_width / 2u; offset > 0u; offset >>= 1u) {
            v += __shfl_down_sync(0xffffffffu, v, offset, group_width);
        }
        if (lane == 0) { out[(tok0 + j) * out_stride + row] = v; }
    }
}

#endif
