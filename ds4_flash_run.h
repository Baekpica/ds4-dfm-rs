#ifndef DS4_FLASH_RUN_H
#define DS4_FLASH_RUN_H

#include <stdint.h>

/* A long run of one DeepSeek V4 Flash sequence on E4M3 tensor cores. */

struct ds4_gpu_tensor;

typedef enum { DS4_FLASH_F32, DS4_FLASH_BF16 } ds4_flash_float;

/* Its attention (cuda/flash_attn.cuh). */
typedef struct {
    uint64_t sinks_offset, q_b_offset;
    uint32_t n_tokens;
    uint32_t pos0;                /* absolute position of its first token */
    uint32_t before;              /* raw rows kept ahead of it, below the window */
    uint32_t bank;
    uint32_t raw_cap, comp_cap;   /* rows a bank */
    uint32_t n_comp, ratio;
    uint32_t seen;                /* a token at p sees (p + seen) / ratio compressed rows */
    float    unit;                /* power of two: 448 units bound every cached channel */
    float    eps;
    uint32_t n_ctx_orig;
    float    freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
} ds4_gpu_flash_attn_run;

/* Its routed experts (cuda/flash_hvq.cuh). */
typedef struct {
    struct ds4_gpu_tensor *work;               /* also takes the input, as the tiles read it */
    struct ds4_gpu_tensor *mid;
    struct ds4_gpu_tensor *rows;               /* BF16, six a token, not yet summed */
    const struct ds4_gpu_tensor *selected, *weights;
} ds4_gpu_flash_experts;

/* A visit to its hyper-connection state (cuda/flash_hc.cuh): the block that
 * ran hands over its output, the next one finds its input. */
typedef struct {
    uint32_t n_tokens;
    struct ds4_gpu_tensor *state;              /* BF16 */
    struct ds4_gpu_tensor *mixes;              /* 24 a token: the last block's in, the next one's out */
    const struct ds4_gpu_tensor *open;         /* F32 state to start from: nothing ran yet */
    struct ds4_gpu_tensor *close;              /* F32 state to end in: nothing follows */

    const struct ds4_gpu_tensor *f;            /* BF16 output of the block that ran */
    const ds4_gpu_flash_experts *ran;          /* and the experts it still has to add */

    uint64_t fn, scale, base, norm;            /* offsets of the next block's weights */
    uint32_t sinkhorn;
    float    hc_eps, eps;
    struct ds4_gpu_tensor *half;               /* its input as F16 */
    struct ds4_gpu_tensor *codes;              /* as E4M3 for its dense matrices */
    uint64_t reader;                           /* offset of one of them, for the scale */
    const ds4_gpu_flash_experts *next;         /* experts that read it too */
} ds4_gpu_flash_hc;

#endif
