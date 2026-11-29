#ifndef DS4_GEMMA4_Q8_DOWN_CUH
#define DS4_GEMMA4_Q8_DOWN_CUH

/* Gemma's dense FFN down is Q8_0 with K = 2,112 = 66 whole 32-value blocks.
 * The shared entry (ds4_gpu_matmul_q8_0_dense_batch) calls dot_i8_block with
 * a runtime n and use_dp4a, so ptxas carries the generic scalar path: 1,416
 * SASS instructions against 328 for a fixed 32-wide dot, 13.36 against 5.91 ms
 * at 2,816 rows x 2,048 tokens on an RTX 4070 SUPER.
 * This twin keeps the shared quantizer and the shared block order, drops the
 * per-block n test because the shape guarantees whole blocks, and selects the
 * dot at compile time.
 *
 * The token tile is the other lever: one launch covers `tok` tokens per block,
 * so the weight row is loaded once per tile. tok 4 keeps the production sum
 * (bit-identical; the parity gate is tests/gemma4_q8_down_gate.cu); 8/16/32
 * reassociate the fp32 sum by at most 3.7e-4 on synthetic data (~7e-8
 * relative) and need the family's token and NLL gate before they become a
 * default.
 *
 * Included from ds4_gemma4_gpu.cuh, after the shared helpers it reuses. */

#include "gemma4_q8_down_kernel.cuh"

/* Dense down over a chunk: quantize the rows with the shared Q8_0 kernel, then
 * one matmul launch over the whole chunk. `tok` is 4, 8, 16 or 32. Returns 0
 * when the shape or the range cannot use the twin, so the caller can keep the
 * shared entry as the fallback. */
extern "C" int ds4_gpu_gemma4_q8_down_batch(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint64_t n_tok, uint32_t tok) {
    if (!out || !x || !model_map || !in_dim || !out_dim || !n_tok) { return 0; }
    if (in_dim % 32u) { return 0; }

    const uint64_t blocks = in_dim / 32u;
    if (weight_offset > model_size || out_dim > UINT64_MAX / (blocks * 34u)) { return 0; }
    const uint64_t weight_bytes = out_dim * blocks * 34u;
    if (weight_bytes > model_size - weight_offset) { return 0; }
    if (x->bytes < n_tok * in_dim * sizeof(float) ||
        out->bytes < n_tok * out_dim * sizeof(float)) { return 0; }
    const char *wptr = cuda_model_range_ptr(model_map, weight_offset, weight_bytes, "q8_0");
    if (!wptr) { return 0; }

    const uint64_t xq_bytes = n_tok * blocks * 32u;
    const uint64_t scale_offset = (xq_bytes + 15u) & ~15ull;
    const uint64_t tmp_bytes = scale_offset + n_tok * blocks * sizeof(float);
    void *tmp = cuda_tmp_alloc(tmp_bytes, "q8_0 dense batch");
    if (!tmp) { return 0; }
    int8_t *xq = (int8_t *)tmp;
    float *xscale = (float *)((char *)tmp + scale_offset);
    const dim3 qgrid((unsigned)blocks, (unsigned)n_tok, 1);
    quantize_q8_0_f32_kernel<<<qgrid, 32, 0, ds4_current_stream()>>>(xq, xscale,
        (const float *)x->ptr, in_dim, blocks);
    if (!cuda_ok(cudaGetLastError(), "gemma4 q8 down quantize")) { return 0; }

    const dim3 grid((unsigned)((out_dim + 15u) / 16u),
                    (unsigned)((n_tok + tok - 1u) / tok), 1);
    const unsigned char *wq = reinterpret_cast<const unsigned char *>(wptr);
    switch (tok) {
        case 8:
            gemma4_q8_down_tok_kernel<8><<<grid, 256, 0, ds4_current_stream()>>>((float *)out->ptr, wq,
                xq, xscale, out_dim, out_dim, n_tok, blocks);
            break;
        case 16:
            gemma4_q8_down_tok_kernel<16><<<grid, 256, 0, ds4_current_stream()>>>((float *)out->ptr, wq,
                xq, xscale, out_dim, out_dim, n_tok, blocks);
            break;
        case 32:
            gemma4_q8_down_tok_kernel<32><<<grid, 256, 0, ds4_current_stream()>>>((float *)out->ptr, wq,
                xq, xscale, out_dim, out_dim, n_tok, blocks);
            break;
        default:
            gemma4_q8_down_tok_kernel<4><<<grid, 256, 0, ds4_current_stream()>>>((float *)out->ptr, wq,
                xq, xscale, out_dim, out_dim, n_tok, blocks);
            break;
    }
    return cuda_ok(cudaGetLastError(), "gemma4 q8 down launch");
}

#endif
