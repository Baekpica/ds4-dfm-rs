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

/* Weights as the kernels read them. Packing works in a tensor's device copy
 * and leaves one alone that is packed already. */

// How a tensor holds rows of values.
typedef enum { DS4_AGNES_F32, DS4_AGNES_BF16 } ds4_agnes_form;

// A dense matrix in the model map: `out` rows of `in` columns.
typedef struct {
    uint64_t offset;
    uint32_t in, out;
} ds4_agnes_matrix;

// Q8_0 to the S8 tiles of cuda/agnes_dense.cuh, 3 % smaller.
int ds4_gpu_agnes_pack_dense(const void *map, uint64_t size, const ds4_agnes_matrix *w);

// One block's 512 gate/up/down records in the model map and its books.
typedef struct {
    uint64_t offset, bytes;
    const ds4_gpu_tensor *books;
} ds4_agnes_experts;

int ds4_gpu_agnes_pack(const void *map, uint64_t size, uint64_t offset, uint64_t bytes);

// S8 form of the gate, up and down books: 4,096 magnitude and 64 residual E4M3 words each.
ds4_gpu_tensor *ds4_gpu_agnes_books(const uint8_t *const book[3], const uint8_t *const residual[3]);

/* One hyper-connection visit's matrices as S8 (cuda/agnes_hc.cuh): their
 * bytes, and the packing from the release's F32 norm and BF16 matrices in
 * host memory. `inject` is null at the head. */
uint64_t ds4_agnes_visit_bytes(void);
int ds4_gpu_agnes_pack_visit(ds4_gpu_tensor *visit, const void *norm, const void *down, const void *inject, const void *up);

/* Rows of `in` values as S8 tiles, what the matrices multiply: their bytes,
 * and the encoding of x, or of silu(gate) * up in BF16. */
static inline uint64_t ds4_agnes_codes_bytes(uint32_t in, uint32_t rows) {
    enum { TOKENS = 256, STAGE = 64, STAGE_BYTES = TOKENS * STAGE + TOKENS / 2 * 4 };
    return ((uint64_t)rows + TOKENS - 1) / TOKENS * (in / STAGE) * STAGE_BYTES;
}
int ds4_gpu_agnes_encode(ds4_gpu_tensor *codes, const ds4_gpu_tensor *x, ds4_agnes_form form, uint32_t in, uint32_t rows);
int ds4_gpu_agnes_encode_glu(ds4_gpu_tensor *codes, const ds4_gpu_tensor *gate, const ds4_gpu_tensor *up, uint32_t in, uint32_t rows);

// out = W x of one input for each of `n` matrices, at most DS4_AGNES_PRODUCTS.
enum { DS4_AGNES_PRODUCTS = 4 };
typedef struct {
    ds4_gpu_tensor *out;
    ds4_agnes_matrix w;
} ds4_agnes_product;
int ds4_gpu_agnes_project(const ds4_agnes_product *p, uint32_t n, ds4_agnes_form form, const void *map,
                          const ds4_gpu_tensor *codes, uint32_t rows);

// The same for one BF16 matrix, BF16 rows x, at most DS4_AGNES_FEW, and F32 rows out.
int ds4_gpu_agnes_project_bf16(const ds4_agnes_product *p, const void *map, const ds4_gpu_tensor *x, uint32_t rows);

/* The four streams of `rows` tokens, FP16, in the order the visits walk them:
 * their bytes, and F32 rows [n][4][2560] of tokens `first` on into them and,
 * with a block's output y added, out of them. */
static inline uint64_t ds4_agnes_streams_bytes(uint32_t rows) {
    enum { PART = 512, ROW = 4 * 2560 * 2 };
    return ((uint64_t)rows + PART - 1) / PART * PART * ROW;
}
typedef enum { DS4_AGNES_FOUR, DS4_AGNES_ONE } ds4_agnes_streams;      // ONE: [n][2560], which all four copy
int ds4_gpu_agnes_stow(ds4_gpu_tensor *streams, const ds4_gpu_tensor *rows, ds4_agnes_streams kind, uint32_t first, uint32_t n);
int ds4_gpu_agnes_unfold(ds4_gpu_tensor *rows, ds4_gpu_tensor *streams, const ds4_gpu_tensor *y,
                         const ds4_gpu_tensor *injection, uint32_t first, uint32_t n);

/* One visit of tokens first .. first + rows. Adds `y`, the BF16 rows of the
 * block that ran (null if they are in), through `injection` to the streams;
 * leaves the next block's input in rows 0 on of `x`, BF16, and of `codes`,
 * and its injection in `injection`. A `first` above 0 takes at most
 * DS4_AGNES_FEW rows. */
enum { DS4_AGNES_FEW = 8 };
int ds4_gpu_agnes_visit(ds4_gpu_tensor *streams, const ds4_gpu_tensor *y, ds4_gpu_tensor *injection, ds4_gpu_tensor *x,
                        ds4_gpu_tensor *codes, const ds4_gpu_tensor *visit, uint32_t first, uint32_t rows, float eps);

// Rows of one session in a pass: first .. first + rows, at its position pos0.
typedef struct {
    uint32_t first, rows, pos0;
} ds4_agnes_run;

/* Input gates b and decays of Gated DeltaNet, [rows][48] F32, for at most
 * DS4_AGNES_FEW BF16 rows x: BF16 in_a and in_b, F32 a_log and dt_bias in the
 * map. */
typedef struct {
    uint64_t in_a, in_b, a_log, dt_bias;
} ds4_agnes_gates;
int ds4_gpu_agnes_controls(ds4_gpu_tensor *b, ds4_gpu_tensor *log_decay, const ds4_gpu_tensor *x, const void *map,
                           const ds4_agnes_gates *w, uint32_t rows);

/* Gated DeltaNet of a run: causal convolution, recurrence, gated norm.
 * `qkv` and `z` are projected BF16 rows; `codes` takes the output
 * projection's input. Advances `state` and `past`, the convolution's last
 * four rows. `conv` and `norm` are weights' offsets in the map. */
int ds4_gpu_agnes_gdn(ds4_gpu_tensor *codes, ds4_gpu_tensor *state, ds4_gpu_tensor *past, const ds4_gpu_tensor *qkv,
                      const ds4_gpu_tensor *z, const ds4_gpu_tensor *b, const ds4_gpu_tensor *log_decay,
                      const void *map, uint64_t conv, uint64_t norm, const ds4_agnes_run *run, float eps);

/* What one sparse-attention block keeps of its tokens.
 *
 * k, v    [cap][2][256] E4M3 bytes; exps holds four exponents a token, K of
 *         both heads and V of both, of the power of two that scales a head
 * keys    [cap / 4][128] S8 index keys of complete blocks of four tokens,
 *         each times its F32 in scales
 * open    [4][128] F32 raw index keys of the tokens after the last one */
typedef struct {
    ds4_gpu_tensor *k, *v, *exps, *keys, *scales, *open;
    uint32_t cap;
} ds4_agnes_history;

/* A block's projections, BF16 rows: index queries of four heads and a raw
 * index key (640), a query and a gate for each of 24 heads (12,288), keys
 * and values of two (512 each). */
typedef struct {
    const ds4_gpu_tensor *index, *q, *k, *v;
} ds4_agnes_projections;

// Its RMS-norm weights in the model map.
typedef struct {
    uint64_t index_q, index_k, q, k;
} ds4_agnes_norms;

// Rotary angles: of a token's position, or of an image token's three in `axes`, [token][3] int32.
typedef struct {
    const ds4_gpu_tensor *axes;
    float base, factor;
    uint32_t orig;
} ds4_agnes_rope;

/* Sparse attention of a run: appends it to the history, picks 512 blocks for
 * each token and attends to their tokens and the open block's. `codes` takes
 * the gated rows as the output projection's input. */
int ds4_gpu_agnes_attend(ds4_gpu_tensor *codes, const ds4_agnes_history *h, const ds4_agnes_projections *p,
                         const void *map, const ds4_agnes_norms *w, const ds4_agnes_rope *rope,
                         const ds4_agnes_run *run, float eps);

// Ten routed rows of a token: 2,560 S8 codes each, then a byte of scale for sixteen of them.
enum { DS4_AGNES_ROWS_BYTES = 10 * (2560 + 160) };

// Routed experts of `tokens` encoded rows, ten ids each: rows of DS4_AGNES_ROWS_BYTES a token.
int ds4_gpu_agnes_experts(ds4_gpu_tensor *rows, const ds4_gpu_tensor *codes, const ds4_gpu_tensor *ids,
                          const void *map, const ds4_agnes_experts *w, uint32_t tokens);

/* out[t] = the ten weighted rows of token t + sigmoid(gate) * shared[t]; the
 * gate is the product of BF16 rows x with the 2,560 BF16 values at `gate` in
 * the map. */
int ds4_gpu_agnes_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *weights,
                      const ds4_gpu_tensor *shared, const ds4_gpu_tensor *x, const void *map, uint64_t gate,
                      uint32_t tokens);

/* What Qwen's loop needs of the same weights and K/V rows over F32 rows
 * (DS4_AGNES_GRAPH=0). The expert rows' gate is already a logit there. */
int ds4_gpu_agnes_matmul(ds4_gpu_tensor *out, const void *map, const ds4_agnes_matrix *w, const ds4_gpu_tensor *x, uint32_t rows);
int ds4_gpu_agnes_moe(ds4_gpu_tensor *rows, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids, const void *map,
                      const ds4_agnes_experts *w, uint32_t tokens);
int ds4_gpu_agnes_moe_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *shared,
                          const ds4_gpu_tensor *logit, uint32_t tokens);
int ds4_gpu_agnes_store_kv(const ds4_agnes_history *h, const ds4_gpu_tensor *key, const ds4_gpu_tensor *value,
                           uint32_t rows, uint32_t pos0);
int ds4_gpu_agnes_attention(ds4_gpu_tensor *out, ds4_gpu_tensor *scores, const ds4_gpu_tensor *query,
                            const ds4_gpu_tensor *gate, const ds4_agnes_history *h, const ds4_gpu_tensor *selected,
                            const ds4_gpu_tensor *counts, uint32_t rows, uint32_t selected_cap);

/* Scratch of a pass of up to `cap` rows. Blocks run in turn, so what they
 * project lies in one place: `room`, a view for each tensor. */
typedef struct {
    uint32_t cap;
    uint16_t *embedding;                          // rows gathered on the host
    ds4_gpu_tensor *streams, *injection;
    ds4_gpu_tensor *x, *codes, *inner, *block;    // a block's input, BF16 and S8; its last projection's input; its output
    ds4_gpu_tensor *f32;                          // streams of DS4_AGNES_NGRAM_ROWS for the n-gram block
    ds4_gpu_tensor *room;
    ds4_gpu_tensor *qkv, *z, *b, *log_decay;
    ds4_gpu_tensor *index, *q, *k, *v;
    ds4_gpu_tensor *rows, *ids, *weights, *logits, *gate, *up, *shared;
} ds4_agnes_ws;

// Bytes a row of `room`'s tensors, the most of its three uses, and what aligns them.
enum {
    DS4_AGNES_ROOM_ROW = DS4_AGNES_ROWS_BYTES + 10 * (4 + 4) + 512 * 4 + 2 * 640 * 2 + 2560 * 2,
    DS4_AGNES_ALIGN = 256, DS4_AGNES_VIEWS = 7,
    DS4_AGNES_NGRAM_ROWS = 256,
};

#ifdef __cplusplus
}
#endif
#endif
