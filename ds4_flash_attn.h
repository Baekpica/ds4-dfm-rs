#ifndef DS4_FLASH_ATTN_H
#define DS4_FLASH_ATTN_H

#include <stdint.h>

/* A long run of one DeepSeek V4 Flash sequence on E4M3 tensor cores
 * (cuda/flash_attn.cuh). */
typedef struct {
    uint64_t sinks_offset;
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

#endif
