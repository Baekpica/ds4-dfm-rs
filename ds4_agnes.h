#ifndef DS4_AGNES_H
#define DS4_AGNES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ds4_gpu_tensor ds4_gpu_tensor;

// One block's 512 packed gate/up/down records in the model map and its books.
typedef struct {
    uint64_t offset, bytes;
    const ds4_gpu_tensor *books;
} ds4_agnes_experts;

/* FP8 K/V rows of one sparse-attention block: [cap][2][256] E4M3 bytes each,
 * and per token the exponents (K head 0, K head 1, V head 0, V head 1) of the
 * power of two every byte of that head is multiplied by. */
typedef struct {
    ds4_gpu_tensor *k, *v, *exps;
    uint32_t cap;
} ds4_agnes_kv;

// Append `rows` F32 key and value rows [rows][512] at pos0.
int ds4_gpu_agnes_store_kv(const ds4_agnes_kv *kv, const ds4_gpu_tensor *key, const ds4_gpu_tensor *value,
                           uint32_t rows, uint32_t pos0);

// ds4_gpu_qwen4exp_qsa_attention_tensor over those rows, 24 query heads of 256.
int ds4_gpu_agnes_attention(ds4_gpu_tensor *out, ds4_gpu_tensor *scores, const ds4_gpu_tensor *query,
                            const ds4_gpu_tensor *gate, const ds4_agnes_kv *kv, const ds4_gpu_tensor *selected,
                            const ds4_gpu_tensor *counts, uint32_t rows, uint32_t selected_cap);

// S8 form of the gate, up and down books: 4,096 magnitude and 64 residual E4M3 words each.
ds4_gpu_tensor *ds4_gpu_agnes_books(const uint8_t *const book[3], const uint8_t *const residual[3]);

/* Reorders a block's records, in their device copy, into the order the expert
 * kernels read. Bytes that are packed already stay. */
int ds4_gpu_agnes_pack(const void *map, uint64_t size, uint64_t offset, uint64_t bytes);

// Ten routed rows of a token: 2,560 S8 codes each, then 20 F32 scales each.
enum { DS4_AGNES_ROWS_BYTES = 10 * (2560 + 20 * 4) };

// Routed experts of `tokens` rows, ten ids and weights each: weighted rows of DS4_AGNES_ROWS_BYTES a token.
int ds4_gpu_agnes_experts(ds4_gpu_tensor *rows, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
                          const ds4_gpu_tensor *weights, const void *map, const ds4_agnes_experts *w,
                          uint32_t tokens);

// out[t] = the ten rows of token t + sigmoid(gate[t]) * shared[t], F32.
int ds4_gpu_agnes_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *shared,
                      const ds4_gpu_tensor *gate, uint32_t tokens);

#ifdef __cplusplus
}
#endif
#endif
