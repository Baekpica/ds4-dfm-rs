#ifndef DS4_LING33_H
#define DS4_LING33_H

#include "ds4_ling31.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Ling-3.3 compressed sparse attention (CSA) over Ling's latent rows.
 *
 *   rows   0 1 2 3 | 4 5 6 7 | ... | q-1 q        one index key per complete
 *   keys     k0    |   k1    | ... | tail         block of four rows
 *
 * Row q sees the (q + 1) / 4 complete blocks before it. It attends the rows
 * of the 512 with the highest scores and the rows of its unfinished block.
 * Until row 2,050 that is every row, so the dense kernels serve those. */
enum { DS4_L33_POOL = 4, DS4_L33_KEY = 128, DS4_L33_HEADS = 32, DS4_L33_TOP = 512,
       DS4_L33_SLOTS = DS4_L33_TOP * DS4_L33_POOL + DS4_L33_POOL - 1,
       DS4_L33_DENSE = DS4_L33_TOP * DS4_L33_POOL - 1,
       /* Newest rows whose index operands stay in the session state: the
        * unfinished block and one verify pass. */
       DS4_L33_RECENT = 16, DS4_L33_OPERANDS = 2 * DS4_L33_KEY };

typedef struct {
    const ds4_gpu_tensor *latent, *k_pe; /* Ling's latent rows in `mode` and BF16 rotary keys */
    ds4_gpu_tensor *keys;                /* BF16 [cap / 4][128] */
    ds4_gpu_tensor *recent;              /* F32 [16][raw 128, gate 128] ring */
    uint32_t cap;
    ds4_l31_latent mode;
    /* Where row r lies (ds4_ling33_kv.inc): at r & mask from `cold` on; below
     * it `stage` rows further, by row or, with `slots`, by the block's slot.
     * FP8 exponents start `layout` rows of latents after the first. */
    uint32_t layout, mask, cold, stage;
    const ds4_gpu_tensor *slots;
} ds4_l33_cache;

/* BF16 k_b [heads][latent][nope] and v_b [heads][value][latent] from the
 * checkpoint's w_kc [heads][nope][latent] and w_vc [heads][latent][value]. */
int ds4_gpu_l33_kv_b(ds4_gvq_ctx *ctx, ds4_gpu_tensor *k_b, ds4_gpu_tensor *v_b, uint32_t w_kc, uint32_t w_vc);

/* Index keys of the blocks that rows [pos, pos + rows) complete. `raw` and
 * `gate` are the chunk's F32 projections, `ape`, `norm` and `bias` weight
 * indices, `carried` the (t, h, w) position of the block's first row when
 * that row came before `pos`. */
int ds4_gpu_l33_pool(ds4_gvq_ctx *ctx, const ds4_l33_cache *cache, const ds4_gpu_tensor *raw,
    const ds4_gpu_tensor *gate, uint32_t ape, uint32_t norm, uint32_t bias, const ds4_gpu_tensor *inv_freq,
    const ds4_gpu_tensor *positions, const int32_t carried[3], uint32_t pos, uint32_t rows);

/* The 512 best blocks of rows [pos, pos + rows), pos >= DS4_L33_DENSE:
 * `query` [rows][32][128] with its leading 64 channels rotated, `weights`
 * [rows][32]. `scratch` holds score rows. */
int ds4_gpu_l33_select(ds4_gvq_ctx *ctx, ds4_gpu_tensor *blocks, const ds4_gpu_tensor *query,
    const ds4_gpu_tensor *weights, const ds4_l33_cache *cache, uint32_t pos, uint32_t rows, ds4_gpu_tensor *scratch);

/* Scratch of an attention call; short calls use only q_abs and low (F32). */
typedef struct {
    ds4_gpu_tensor *q_abs, *low; /* [tile][64][512] */
    ds4_gpu_tensor *work;        /* BF16 queries and values of a tile */
} ds4_l33_scratch;

/* heads [rows][64][128] of rows [pos, pos + rows) over their blocks. Queries
 * and heads are F32 rows, or both BF16 where ds4_gpu_l33_compact allows. */
int ds4_gpu_l33_compact(ds4_l31_latent mode, uint32_t rows);
int ds4_gpu_l33_gate(ds4_gpu_tensor *heads, const ds4_gpu_tensor *gate, uint32_t rows);
int ds4_gpu_l33_attend(ds4_gvq_ctx *ctx, ds4_gpu_tensor *heads, const ds4_gpu_tensor *q, ds4_gvq_rows q_rows,
    const ds4_gpu_tensor *blocks, const ds4_l33_cache *cache, const ds4_gpu_tensor *k_b,
    const ds4_gpu_tensor *v_b, uint32_t pos, uint32_t rows, float scale, const ds4_l33_scratch *scratch);

/* The DSpark drafter (the release's `drafter` parts): three MLA + MoE blocks
 * over what the target computed, five proposals a pass.
 *
 *   taps      the target's residual after layers 55, 63 and 71, every row
 *   context   per block, latent and rotary key of target_norm(target_proj taps)
 *   block     [anchor, MASK x 4] at p .. p + 4, each row over the 2,048 context
 *             rows before p and all five block rows; row k proposes p + 1 + k
 *
 * Context rows and a block's own rows share one ring of slots by position. */
enum { DS4_L33_DRAFT_LAYERS = 3, DS4_L33_BLOCK = 5, DS4_L33_VERIFY = DS4_L33_BLOCK + 1, DS4_L33_TAPS = 3,
       DS4_L33_WINDOW = 2048, DS4_L33_RING = DS4_L33_WINDOW + 16, DS4_L33_DRAFT_EXPERTS = 128,
       DS4_L33_DRAFT_USED = 4, DS4_L33_MARKOV = 256, DS4_L33_MASK = 156894 };

/* Scratch and routing tables of the drafter's experts and of verify passes
 * past four rows. `matrices` lists each block's gate, up and down records. */
typedef struct ds4_l33_draft ds4_l33_draft;
uint64_t ds4_gpu_l33_draft_bytes(void);
ds4_l33_draft *ds4_gpu_l33_draft_create(ds4_gvq_ctx *ctx, ds4_l31_moe *moe,
    const uint32_t matrices[DS4_L33_DRAFT_LAYERS][3 * DS4_L33_DRAFT_EXPERTS]);
void ds4_gpu_l33_draft_free(ds4_l33_draft *draft);

/* BF16-rounded Q8_0 projections of one F32 input. */
int ds4_gpu_l33_q8(ds4_gvq_ctx *ctx, ds4_gpu_tensor *const *outs, const uint32_t *weights, uint32_t count,
    const ds4_gpu_tensor *input, uint32_t rows);
/* k_b and v_b (ds4_gpu_l33_kv_b's layouts) of a BF16 kv_b [heads * (nope + value)][latent]. */
int ds4_gpu_l33_draft_kv_b(ds4_gvq_ctx *ctx, ds4_gpu_tensor *k_b, ds4_gpu_tensor *v_b, uint32_t kv_b);
int ds4_gpu_l33_draft_router(ds4_gvq_ctx *ctx, ds4_gpu_tensor *ids, ds4_gpu_tensor *weights,
    const ds4_gpu_tensor *logits, uint32_t bias, uint32_t rows, float scale);
/* Routed experts of a drafter block, plus the shared expert's rows. */
int ds4_gpu_l33_draft_moe(ds4_l33_draft *draft, uint32_t layer, ds4_gpu_tensor *out, const ds4_gpu_tensor *input,
    const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights, uint32_t rows, const ds4_gpu_tensor *shared);
/* Latent rows [rows][64][512] of block rows over ring rows [first, first + keys). */
int ds4_gpu_l33_window(ds4_gvq_ctx *ctx, ds4_gpu_tensor *low, const ds4_gpu_tensor *q, const ds4_gpu_tensor *q_abs,
    const ds4_gpu_tensor *latent, const ds4_gpu_tensor *k_pe, uint32_t rows, uint32_t first, uint32_t keys, float scale);
/* `rows` rows of cur from `first` on into tap `tap` of the BF16 tap rows. */
int ds4_gpu_l33_tap(ds4_gpu_tensor *taps, const ds4_gpu_tensor *cur, ds4_gvq_rows cur_rows, uint32_t tap,
    uint32_t first, uint32_t rows);
int ds4_gpu_l33_widen(ds4_gpu_tensor *out, const ds4_gpu_tensor *in, uint64_t skip, uint64_t count);
/* Greedy chain over `rows` rows of base logits: row k adds the Markov bias of
 * the token before it (row 0: `anchor`). Reads back the proposals and, for
 * each, the probability the drafter gives it once those before it held. */
typedef struct {
    uint32_t w1, w2;              /* Markov embedding [vocab][256] and head */
    uint32_t confidence, bias;    /* W [1][4096 + 256] and b over [hidden ; w1 row] */
    const ds4_gpu_tensor *hidden; /* the block's F32 rows before the final norm */
} ds4_l33_chain;
int ds4_gpu_l33_markov(ds4_gvq_ctx *ctx, int32_t *tokens, float *confidence, const ds4_gpu_tensor *logits,
    ds4_gpu_tensor *scratch, const ds4_l33_chain *chain, uint32_t vocab, uint32_t rows, int32_t anchor);

/* One KDA layer over 1-6 rows from state `from` into `to` (each a layer's
 * span of the state pool). */
typedef struct {
    const ds4_gpu_tensor *q, *k, *v, *forget, *beta;
    const ds4_gpu_tensor *q_conv, *k_conv, *v_conv, *a_log, *dt_bias;
} ds4_l33_kda;
int ds4_gpu_l33_kda(ds4_gpu_tensor *out, const ds4_gpu_tensor *from, ds4_gpu_tensor *to, const ds4_l33_kda *in,
    uint32_t rows, uint32_t heads, float lower_bound);

#ifdef __cplusplus
}
#endif
#endif
