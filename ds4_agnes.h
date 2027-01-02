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

/* What a pass does with the state that holds a session's past: a draft's
 * rows only look at it, and those that matched advance it afterwards. */
typedef enum { DS4_AGNES_ADVANCE, DS4_AGNES_LOOK } ds4_agnes_state;
enum { DS4_AGNES_LAYERS = 56, DS4_AGNES_TILE = 16 };   // rows the recurrence takes at a time

/* Gated DeltaNet of a run: causal convolution, recurrence, gated norm.
 * `qkv` and `z` are projected BF16 rows; `codes` takes the output
 * projection's input. The state is `state` and `past`, the convolution's last
 * four rows. `conv` and `norm` are weights' offsets in the map. */
int ds4_gpu_agnes_gdn(ds4_gpu_tensor *codes, ds4_gpu_tensor *state, ds4_gpu_tensor *past, const ds4_gpu_tensor *qkv,
                      const ds4_gpu_tensor *z, const ds4_gpu_tensor *b, const ds4_gpu_tensor *log_decay,
                      const void *map, uint64_t conv, uint64_t norm, const ds4_agnes_run *run, float eps,
                      ds4_agnes_state then);

// The same states behind the first `rows` of a pass that only looked, `n` blocks at once.
typedef struct {
    ds4_gpu_tensor *state, *past;
    const ds4_gpu_tensor *qkv, *b, *log_decay;
    uint64_t conv;
} ds4_agnes_recurrence;
int ds4_gpu_agnes_advance(const ds4_agnes_recurrence *blocks, uint32_t n, const void *map, uint32_t rows);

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
 * the gated rows as the output projection's input. Rows that only look leave
 * `open` to ds4_gpu_agnes_open; the rest of a history goes by position. */
int ds4_gpu_agnes_attend(ds4_gpu_tensor *codes, const ds4_agnes_history *h, const ds4_agnes_projections *p,
                         const void *map, const ds4_agnes_norms *w, const ds4_agnes_rope *rope,
                         const ds4_agnes_run *run, float eps, ds4_agnes_state then);
int ds4_gpu_agnes_open(const ds4_agnes_history *h, const ds4_gpu_tensor *index, const ds4_agnes_run *run);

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

/* The DFlash 2 drafter (cuda/agnes_draft.cuh): five layers over a block of
 * eight rows, [anchor, mask x 7], which see each other and up to 2,047
 * earlier tokens through what the target left behind its blocks 5, 15, 33,
 * 43 and 53. Its file's matrices, packed like the target's, and F32 vectors,
 * by their offsets in the map. */
enum {
    DS4_AGNES_TAPS = 5, DS4_AGNES_DRAFT_LAYERS = 5, DS4_AGNES_DRAFT_ROWS = 8, DS4_AGNES_DRAFT_WINDOW = 2048,
    DS4_AGNES_DRAFT_CAP = 4096, DS4_AGNES_DRAFT_RANK = 256, DS4_AGNES_DRAFT_TOP = 16,
};
typedef struct {
    ds4_agnes_matrix q, o, gate, up, down, mix[2];// mix: what a row adds to the taps of its two convolutions
    uint64_t q_norm, k_norm, norm[2], taps[2];
} ds4_agnes_draft_layer;
typedef struct {
    const void *map;
    ds4_agnes_matrix context, kv, selector;       // kv: K, then V, of a layer behind those of the last
    uint64_t context_norm, norm;
    ds4_agnes_draft_layer layer[DS4_AGNES_DRAFT_LAYERS];
} ds4_agnes_drafter;

/* Scratch of a proposal, and of the keys and values of `rows` tokens: BF16,
 * ten times 1,024 a token. The ring keeps those of the newest
 * DS4_AGNES_DRAFT_CAP tokens, FP16, at token % cap. */
enum { DS4_AGNES_DRAFT_ROOM = 2637824 };
static inline uint64_t ds4_agnes_draft_rows_room(uint32_t rows) { return (uint64_t)rows * 2560 * 4 + ds4_agnes_codes_bytes(2560, rows); }
static inline uint64_t ds4_agnes_draft_kv_bytes(uint32_t rows) { return (uint64_t)rows * DS4_AGNES_DRAFT_LAYERS * 2 * 1024 * 2; }

/* A target block's contribution: the mean of the streams of tokens first ..
 * with its output `y` added, as part k of the rows in `codes`, 12,800 wide. */
int ds4_gpu_agnes_tap(ds4_gpu_tensor *codes, ds4_gpu_tensor *streams, const ds4_gpu_tensor *y, const ds4_gpu_tensor *injection,
                      uint32_t k, uint32_t first, uint32_t rows);
// Keys and values of `rows` tapped tokens, and of some of them, from row `first` on, into the ring at token pos0.
int ds4_gpu_agnes_draft_kv(ds4_gpu_tensor *kv, ds4_gpu_tensor *room, const ds4_gpu_tensor *codes, const ds4_agnes_drafter *w, uint32_t rows);
int ds4_gpu_agnes_remember(ds4_gpu_tensor *ring, const ds4_gpu_tensor *kv, const ds4_agnes_drafter *w, const ds4_agnes_run *run);

/* A block at tokens pos .., over the ring's from token `from` on: its rows as
 * the head's input in `codes` and their selector projections, [8][256] F32.
 * `embedding` holds the anchor's and the mask's, BF16. */
int ds4_gpu_agnes_draft(ds4_gpu_tensor *codes, ds4_gpu_tensor *selector, ds4_gpu_tensor *room, ds4_gpu_tensor *ring,
                        const ds4_gpu_tensor *embedding, const ds4_agnes_drafter *w, uint32_t from, uint32_t pos);
// The DS4_AGNES_DRAFT_TOP largest of each row's `vocab` logits from row `first` on, in order.
int ds4_gpu_agnes_candidates(ds4_gpu_tensor *ids, ds4_gpu_tensor *values, const ds4_gpu_tensor *logits, uint32_t vocab,
                             uint32_t first, uint32_t rows);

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

/* What a session's drafts need besides: the ring and the tokens it can
 * answer for, from .. end, of `high` it ever held; scratch of the taps, of
 * proposals and of their logits; and, until a trial commits, what its rows
 * would do to the recurrent state, layer by layer: [rows] of qkv, b and decay,
 * or of the index projection. */
typedef struct {
    const struct ds4_agnes_draft_model *model;    // null without a drafter
    ds4_gpu_tensor *ring, *taps, *kv, *room, *rows, *embedding, *selector, *logits, *ids, *values, *stash;
    ds4_gpu_tensor *qkv[DS4_AGNES_LAYERS], *b[DS4_AGNES_LAYERS], *log_decay[DS4_AGNES_LAYERS], *index[DS4_AGNES_LAYERS];
    uint32_t from, end, high;
    int trial[DS4_AGNES_DRAFT_ROWS];
    uint32_t trial_rows;
} ds4_agnes_drafts;

/* Where a pass leaves a copy of the session's recurrent state as it was ahead
 * of its row `row`, 0 for nowhere: the n-gram convolution's at `at` of `slab`,
 * then, from `next` on, each block's. */
typedef struct {
    ds4_gpu_tensor *slab;
    uint64_t at, next;
    uint32_t row;
} ds4_agnes_mark;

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
