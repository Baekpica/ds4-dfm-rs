#ifndef DS4_LING31_H
#define DS4_LING31_H

#include <stdint.h>

#include "ds4_glmvq.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Ling-3.1-flash VQ device runtime. Weights stay in the GVQ pointer plan
 * (Rust validated every part); this adds what GLM's adapter does not cover:
 * 512 x (4096 -> 1280 -> 4096) routed experts on K4096 (12-bit) or K8192
 * (13-bit) layer books, Ling's post-SiLU SwiGLU clamp, and the MLA absorb
 * weights restored once from the FP8 kv_b. */
typedef struct ds4_l31_moe ds4_l31_moe;

enum { DS4_L31_EXPERTS = 512, DS4_L31_USED = 8, DS4_L31_HIDDEN = 4096, DS4_L31_FFN = 1280,
       DS4_L31_HEADS = 64, DS4_L31_LATENT = 512, DS4_L31_NOPE = 128, DS4_L31_ROPE = 64,
       DS4_L31_VALUE = 128, DS4_L31_MOE_LAYERS = 69 };

typedef enum { DS4_LING_ROUTE_SERIAL, DS4_LING_ROUTE_GROUPED } ds4_ling_route;
int ds4_gpu_l31_router(ds4_gpu_tensor *ids, ds4_gpu_tensor *weights, const ds4_gpu_tensor *logits,
    const void *map, uint64_t size, uint64_t offset, uint32_t rows, float scale, ds4_ling_route mode);

/* Best-effort read-ahead for the directly mapped vision sidecar. */
void ds4_gpu_l32_prefetch(const void *map, uint64_t bytes);

/* `rows` F32 patch rows of a frame's bytes from `skip` on, by the channel
 * table; F32 values as BF16 from `skip` on. */
int ds4_gpu_l32_patches(ds4_gpu_tensor *out, const ds4_gpu_tensor *bytes, const ds4_gpu_tensor *table, uint64_t skip,
    uint32_t rows);
int ds4_gpu_l32_narrow(ds4_gpu_tensor *out, uint64_t skip, const ds4_gpu_tensor *in, uint64_t count);

/* A Ling-3.2 frame pair is one unmasked vision segment. */
int ds4_gpu_l32_vit_attn(ds4_gpu_tensor *out, const ds4_gpu_tensor *qkv, ds4_gpu_tensor *q,
    ds4_gpu_tensor *kv, const ds4_gpu_tensor *start, const ds4_gpu_tensor *end, uint32_t rows);

/* The tower with one pass between products (cuda/l32_vit_rows.cuh); the
 * offsets name F32 vectors in the mapped file. Rows out are the next
 * product's BF16 input. DS4_LING32_VIT_FUSED=0 keeps a pass per step. */
typedef enum { DS4_L32_GELU_TANH, DS4_L32_GELU_EXACT } ds4_l32_gelu;
int ds4_gpu_l32_vit_fuses(void);
/* `x` NULL: `hidden` is normed as it is. */
int ds4_gpu_l32_vit_norm(ds4_gpu_tensor *out, ds4_gpu_tensor *hidden, const ds4_gpu_tensor *x, const void *map,
    uint64_t size, uint64_t bias, uint64_t gain, uint64_t shift, uint32_t rows, float eps);
/* Rows `first`..`first + n` of `rows` into BF16 planes: q, then k and v. */
int ds4_gpu_l32_vit_qkv(ds4_gpu_tensor *q, ds4_gpu_tensor *kv, const ds4_gpu_tensor *qkv, const void *map,
    uint64_t size, uint64_t bias, const ds4_gpu_tensor *height, const ds4_gpu_tensor *width, uint32_t first,
    uint32_t n, uint32_t rows, float base);
int ds4_gpu_l32_vit_planes(ds4_gpu_tensor *out, const ds4_gpu_tensor *q, const ds4_gpu_tensor *kv, uint32_t rows);
int ds4_gpu_l32_vit_gelu(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *map, uint64_t size, uint64_t bias,
    uint32_t rows, uint32_t width, ds4_l32_gelu form);

/* Routed-expert scratch for `rows` (prefill FP8 planes, decode/verify items
 * and the per-layer device routing tables). */
uint64_t ds4_gpu_l31_moe_bytes(uint32_t rows);
ds4_l31_moe *ds4_gpu_l31_moe_create(ds4_gvq_ctx *gvq, uint32_t rows);
/* Dense Q4_K prefill on E4M3 MMA (Ling-3.2; DS4_LING31_Q4F8=0 keeps FP16). */
void ds4_gpu_l32_linear(ds4_gvq_ctx *gvq);
void ds4_gpu_l31_moe_free(ds4_l31_moe *moe);
/* `matrices` holds the layer's gate[512], up[512], down[512] GVQ indices.
 * `shared` (optional) is the shared expert's output, added after the routed
 * F32 sum is rounded. `clamp` is +inf on unclamped layers. BF16 input rows
 * take the grouped prefill paths only (0 at decode and verify widths). */
int ds4_gpu_l31_moe(ds4_l31_moe *moe, ds4_gpu_tensor *out, const ds4_gpu_tensor *input,
    ds4_gvq_rows in_rows, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
    const uint32_t *matrices, uint32_t rows, float clamp, const ds4_gpu_tensor *shared);
/* ds4_gpu_l31_moe of a wide chunk straight into the compact BF16 residual
 * `cur` and the next norm: no rows of its own. `shared` holds BF16 rows and
 * `weight` indexes the RMS norm. ds4_gpu_l31_moe_sinks: `rows` can take it. */
typedef struct {
    ds4_gpu_tensor *cur, *norm;
    ds4_gvq_rows norm_rows;
    uint32_t weight;
    float eps;
} ds4_l31_moe_sink;
int ds4_gpu_l31_moe_sinks(const ds4_l31_moe *moe, uint32_t rows);
int ds4_gpu_l31_moe_residual(ds4_l31_moe *moe, const ds4_l31_moe_sink *sink, const ds4_gpu_tensor *input,
    ds4_gvq_rows in_rows, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
    const uint32_t *matrices, uint32_t rows, float clamp, const ds4_gpu_tensor *shared);

/* SwiGLU and fused Q4_K gate/up (decode/verify widths) in Ling's clamp form. */
int ds4_gpu_l31_swiglu(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate,
    const ds4_gpu_tensor *up, uint32_t rows, uint32_t width, float limit, ds4_gvq_rows out_rows);
int ds4_gpu_l31_gate_up(ds4_gvq_ctx *ctx, ds4_gpu_tensor *mid, uint32_t gate, uint32_t up,
    const ds4_gpu_tensor *input, uint32_t rows, float limit);
int ds4_gpu_l31_mlp(ds4_gvq_ctx *ctx, ds4_gpu_tensor *out, ds4_gvq_rows out_rows, uint32_t down,
    const ds4_gpu_tensor *gate, const ds4_gpu_tensor *up, uint32_t rows, float limit);

/* BF16 k_b [heads][latent][nope] and v_b [heads][value][latent] from the FP8
 * kv_b [heads*(nope+value), latent] (FP8 x scale, then BF16 RNE). */
int ds4_gpu_l31_kv_b(ds4_gvq_ctx *ctx, ds4_gpu_tensor *k_b, ds4_gpu_tensor *v_b, uint32_t kv_b);
int ds4_gpu_l31_absorb(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
    const ds4_gpu_tensor *k_b, uint32_t rows);
/* Latent rows of a `cap`-row cache. BF16: [cap][512] BF16. FP8: [cap][512]
 * E4M3 bytes, then one int8 exponent per row (cap rounded up to 32). SIM:
 * the BF16 layout holding the FP8 rows' values (FP8 reads back the same).
 * k_pe stays [cap][64] BF16. */
typedef enum { DS4_L31_LATENT_BF16, DS4_L31_LATENT_SIM, DS4_L31_LATENT_FP8 } ds4_l31_latent;
enum { DS4_L31_EXP_ALIGN = 32 };
static inline uint64_t ds4_l31_latent_bytes(uint32_t cap, ds4_l31_latent mode) {
    const uint64_t exps = ((uint64_t)cap + DS4_L31_EXP_ALIGN - 1) / DS4_L31_EXP_ALIGN * DS4_L31_EXP_ALIGN;
    return mode == DS4_L31_LATENT_FP8 ? (uint64_t)cap * DS4_L31_LATENT + exps
                                      : (uint64_t)cap * DS4_L31_LATENT * sizeof(uint16_t);
}
/* Absorbed attention of rows at pos0.. over every cached latent and rope key
 * on tensor cores (normalized F32 latent rows): 1-4 rows from BF16 latents,
 * fewer than 64 from FP8 ones; 0 when the shape or scratch needs the FP32
 * kernel (BF16 only). */
int ds4_gpu_l31_flash(ds4_gvq_ctx *ctx, ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
    const ds4_gpu_tensor *q_abs, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *k_pe,
    uint32_t rows, uint32_t pos0, float scale, uint32_t cap, ds4_l31_latent mode);
int ds4_gpu_l31_value(ds4_gpu_tensor *out, const ds4_gpu_tensor *latent,
    const ds4_gpu_tensor *v_b, uint32_t rows);
/* Range attention of n_query rows at query_pos0 over one expanded segment
 * [kv_pos0, kv_pos0 + n_kv). The first segment writes normalized heads and
 * their LSE; a merged one folds into them in place. */
typedef enum { DS4_L31_SEGMENT_FIRST, DS4_L31_SEGMENT_MERGE } ds4_l31_segment;
int ds4_gpu_l31_expanded_attn(ds4_gpu_tensor *out, ds4_gpu_tensor *lse, const ds4_gpu_tensor *q,
    const ds4_gpu_tensor *k_full, const ds4_gpu_tensor *value, const ds4_gpu_tensor *pe, uint32_t n_query,
    uint32_t query_pos0, uint32_t n_kv, uint32_t kv_pos0, float scale, ds4_l31_segment segment);
/* Expanded-MLA prefill operand for latent rows [slot0, slot0 + rows); FP8
 * rows are first converted to BF16 in `scratch` (rows x 1 KiB).
 * For split K, pass the rotary cache to attention instead of expansion.
 * Optional flat_k holds the transpose from slot zero through the last segment. */
int ds4_gpu_l31_expand(ds4_gpu_tensor *k_full, ds4_gpu_tensor *value,
    const ds4_gpu_tensor *latent_cache, const ds4_gpu_tensor *k_pe_cache,
    const ds4_gpu_tensor *k_b, const ds4_gpu_tensor *v_b, uint32_t slot0, uint32_t rows,
    uint32_t cap, ds4_l31_latent mode, ds4_gpu_tensor *scratch, ds4_gpu_tensor *flat_k);
/* RMS norm of each 576-wide kv_a row's first 512 values (F32 weight copy). */
int ds4_gpu_l31_latent_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *in,
    const ds4_gpu_tensor *weight, uint32_t rows, float eps);
/* Latent rows pos0.. of the cache in `mode`'s layout, k_pe as BF16. */
int ds4_gpu_l31_store_latent(ds4_gpu_tensor *latent, ds4_gpu_tensor *k_pe,
    const ds4_gpu_tensor *kv_norm, const ds4_gpu_tensor *kv_raw, uint32_t rows, uint32_t pos0,
    uint32_t cap, ds4_l31_latent mode);
typedef enum {
    DS4_L31_RES_F32, DS4_L31_RES_PACK, DS4_L31_RES_BF16
} ds4_l31_residual;

/* cur = bf16(cur + branch) and norm = weighted RMS of cur (BF16 weight
 * `weight`) as F32 or BF16 rows, bit-identical to the separate add,
 * rounding and RMS kernels. */
int ds4_gpu_l31_residual_rms(ds4_gvq_ctx *ctx, ds4_gpu_tensor *cur, const ds4_gpu_tensor *branch,
    ds4_gvq_rows branch_rows, ds4_gpu_tensor *norm, ds4_gvq_rows norm_rows, ds4_l31_residual mode,
    uint32_t weight, uint32_t rows, uint32_t width, float eps);
/* Add the last branch to compact cur and restore each original F32 row. */
int ds4_gpu_l31_residual_unpack(ds4_gpu_tensor *cur, const ds4_gpu_tensor *branch,
    uint32_t rows, uint32_t width);

#ifdef __cplusplus
}
#endif
#endif
