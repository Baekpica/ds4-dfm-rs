#ifndef DS4_AGNES_H
#define DS4_AGNES_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// DS4_AGNES_<NAME>=0 keeps the path a switch replaced.
static inline bool agnes_on(const char *name) {
    const char *env = getenv(name);
    return !(env && !strcmp(env, "0"));
}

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

// How a tensor holds rows of values.
typedef enum { DS4_AGNES_F32, DS4_AGNES_BF16 } ds4_agnes_form;

// A dense matrix in the model map: `out` rows of `in` columns.
typedef struct {
    uint64_t offset;
    uint32_t in, out;
} ds4_agnes_matrix;

/* Reorders a Q8_0 matrix, in its device copy, into the S8 tiles of
 * cuda/agnes_dense.cuh, 3 % smaller. One that is packed already stays. */
int ds4_gpu_agnes_pack_dense(const void *map, uint64_t size, const ds4_agnes_matrix *w);

// Inputs of those matrices: bytes of `rows` rows of `in` values as S8 tiles.
uint64_t ds4_agnes_codes_bytes(uint32_t in, uint32_t rows);
int ds4_gpu_agnes_encode(ds4_gpu_tensor *codes, const ds4_gpu_tensor *x, ds4_agnes_form form, uint32_t in, uint32_t rows);
// The same of silu(gate) * up, BF16 rows.
int ds4_gpu_agnes_encode_glu(ds4_gpu_tensor *codes, const ds4_gpu_tensor *gate, const ds4_gpu_tensor *up, uint32_t in, uint32_t rows);

// out = W x from encoded rows, and from F32 rows to F32 rows.
int ds4_gpu_agnes_project(ds4_gpu_tensor *out, ds4_agnes_form form, const void *map, const ds4_agnes_matrix *w,
                          const ds4_gpu_tensor *codes, uint32_t rows);
int ds4_gpu_agnes_matmul(ds4_gpu_tensor *out, const void *map, const ds4_agnes_matrix *w, const ds4_gpu_tensor *x, uint32_t rows);

// Ten routed rows of a token: 2,560 S8 codes each, then 20 F32 scales each.
enum { DS4_AGNES_ROWS_BYTES = 10 * (2560 + 20 * 4) };

// Routed experts of `tokens` rows, ten ids and weights each: weighted rows of DS4_AGNES_ROWS_BYTES a token.
int ds4_gpu_agnes_experts(ds4_gpu_tensor *rows, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
                          const ds4_gpu_tensor *weights, const void *map, const ds4_agnes_experts *w,
                          uint32_t tokens);

// out[t] = the ten rows of token t + sigmoid(gate[t]) * shared[t]; `form` is out's and shared's.
int ds4_gpu_agnes_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *shared,
                      const ds4_gpu_tensor *gate, ds4_agnes_form form, uint32_t tokens);

// Matrices of one hyper-connection visit in the model map; no `inject` at the head.
typedef struct {
    uint64_t norm, down, inject, up;
} ds4_agnes_visit;

// What a visit starts from: its FP16 streams, or F32 rows of four streams or of one that all four copy.
typedef enum { DS4_AGNES_STATE, DS4_AGNES_F32_STREAMS, DS4_AGNES_F32_ROW } ds4_agnes_from;

/* One visit of rows first .. first + rows. Adds `y`, the BF16 output of the
 * block that ran (null before any), through `injection` to the [rows][4][2560] FP16
 * streams in `state`; leaves the next block's input in row 0 on of `x`, F32,
 * and of `x16`, BF16, and its injection in `injection`. */
int ds4_gpu_agnes_hc(ds4_gpu_tensor *state, const ds4_gpu_tensor *f32, ds4_agnes_from from, const ds4_gpu_tensor *y,
                     ds4_gpu_tensor *injection, ds4_gpu_tensor *x, ds4_gpu_tensor *x16, const void *map,
                     const ds4_agnes_visit *w, uint32_t first, uint32_t rows, float eps);

// The streams with `y` added, as F32 rows.
int ds4_gpu_agnes_unfold(ds4_gpu_tensor *out, const ds4_gpu_tensor *state, const ds4_gpu_tensor *y,
                         const ds4_gpu_tensor *injection, uint32_t rows);

/* Gated DeltaNet of `rows` tokens: causal convolution, recurrence, gated norm.
 * `qkv` and `z` are projected BF16 rows, `b` the input gates, `log_decay` the
 * state's; `codes` takes the output projection's input. Advances `state` and
 * `past`, the convolution's last four rows. `conv` and `norm` are weights'
 * offsets in the map. */
int ds4_gpu_agnes_gdn(ds4_gpu_tensor *codes, ds4_gpu_tensor *state, ds4_gpu_tensor *past, const ds4_gpu_tensor *qkv,
                      const ds4_gpu_tensor *z, const ds4_gpu_tensor *b, const ds4_gpu_tensor *log_decay,
                      const void *map, uint64_t conv, uint64_t norm, uint32_t rows, float eps);

#ifdef __cplusplus
}
#endif
#endif
