#include "native/mapped_rows.h"

/* Native GPU state only. Rust owns artifact validation and input processing.
 *
 * Ling-3.1-flash alternates 63 recurrent KDA blocks with 9 latent MLA blocks
 * (every eighth) over a plain BF16 residual. A KDA block owns a fixed
 * 64 x 128 x 128 F32 recurrent tile plus three convolution tails and never
 * grows with context; an MLA block owns a linear BF16 latent cache of
 * 512 + 64 values per token (10,368 bytes per token over the nine blocks).
 *
 *   embed ─▶ [ rms ─▶ KDA | MLA ─▶ +res ─▶ rms ─▶ dense | MoE+shared ─▶ +res ] x72 ─▶ rms ─▶ head
 *
 * Weights stay in the GVQ pointer plan: Q4_K / FP8 / BF16 projections and
 * the KDA kernels are GLM VQ's, the routed experts Ling's own runtime
 * (ds4_ling31_gpu.cuh), MLA rope/cache/attention Ling-3.0's primitives with
 * k_b/v_b restored once from the FP8 kv_b. */

/* Ling-3.2 media: one span per still image or video temporal patch, in
 * prompt order. `features` holds the projected rows only while the prompt is
 * prefilled; the span geometry stays, since every later position (decode,
 * MTP, verify) is shifted by it. */
/* One request places at most ling_media_rows() rows (the host's limit too);
 * Ling-3.3 samples a video at up to 512 frames, a span per pair. */
enum { L32_MEDIA_SPANS = 256, L32_MEDIA_ROWS = 16384, L33_MEDIA_ROWS = 36864 };
static uint32_t ling_media_rows(void) { return ling31_is_33() ? L33_MEDIA_ROWS : L32_MEDIA_ROWS; }

typedef struct {
    ds4_gpu_tensor *features; // BF16 rows of the spans this prefill reads
    ds4_ling3vl_image_span spans[L32_MEDIA_SPANS];
    uint64_t ids[L32_MEDIA_SPANS];
    uint32_t count;
} ds4_l32_media;

static ds4_l3v_tower ling32_tower(void) { return ds4_gpu_l32_vit_fuses() ? L3V_TOWER_FUSED : L3V_TOWER_STEPS; }

/* Media work at its limits: the BF16 feature rows, the host's frame bytes,
 * and what the largest frame pair needs past the graph's row buffers. */
static uint64_t ling32_media_bytes(uint32_t ctx) {
    const uint64_t rows = ctx < ling_media_rows() ? ctx : ling_media_rows();
    const uint64_t tower = ling3vl_pair_bytes(L3V_VIT_PATCH_LIMIT, L31_EMBD, ling32_tower());
    const uint64_t slab = ling31_row_bytes(ling31_prefill_cap(ctx));
    return rows * (L31_EMBD * sizeof(uint16_t) + 4u * 2u * L3V_VIT_PATCH_DIM) + (tower > slab ? tower - slab : 0u);
}

/* Ling-3.3 rows of a context longer than the ring (ds4_ling33_kv.inc). */
enum { L33_LATENTS, L33_EXPONENTS, L33_ROPES, L33_PLANES };
enum {
    L33_STREAM_ROWS = 256, // a chunk this wide stages every older row
    L33_AIO_DEPTH = 1024,
};

typedef struct {
    uint8_t *to;
    uint64_t at, bytes;
} l33_read;

typedef struct {
    uint32_t ring;             // resident rows of a layer; 0: no tier
    uint32_t rows, older;      // the context in whole blocks, and what the ring leaves of it
    uint32_t stage_at;         // the stage's first row in the address range, `span` rows a plane
    uint64_t span;
    uint32_t high;             // rows ever written since the last rewind
    uint32_t filed, cold;      // rows below: in the file; staged for this forward
    ds4_gpu_tensor *range;
    uint8_t *stage[L33_PLANES];
    int8_t *exps;              // [attention layer][row], rows in the file
    // The stage as a cache: block -> stage block, and per stage block its owner and last call.
    bool cached;
    int32_t *slot;             // pinned [attention layer][block]
    ds4_gpu_tensor *slot_gpu, *slots[LING31_MLA_LAYERS];
    uint32_t *owner, *used, hand, call;
    bool *again;
    int32_t *picks;
    l33_read *reads;
    uint32_t queued;
    int fd;
    unsigned long aio;
} l33_kv;

/* Ling-3.3 DSpark on a graph that drafts (ds4_ling33_draft.inc). */
typedef struct {
#ifndef __APPLE__
    ds4_l33_draft *gpu;
#endif
    ds4_gpu_tensor *taps, *twin, *kept, *logits, *maps;
    ds4_gpu_tensor *latent[DS4_L33_DRAFT_LAYERS], *k_pe[DS4_L33_DRAFT_LAYERS]; // context rings
    ds4_gpu_tensor *norm_w[DS4_L33_DRAFT_LAYERS], *k_b[DS4_L33_DRAFT_LAYERS], *v_b[DS4_L33_DRAFT_LAYERS];
    ds4_gpu_tensor *span[2][LING31_LAYERS];  // a KDA layer's state in the pool and in the twin
    ds4_gpu_tensor *other[4][LING31_LAYERS]; // tile and tails of the state that is not live
    uint32_t low, high;                      // context rows held: [low, high)
    bool verify, swapped;                    // inside a verify pass; the twin is live
    /* Proposals after `anchor` at row `drafted` (0: none) for the next trial. */
    int32_t proposed[DS4_L33_BLOCK];
    float confidence[DS4_L33_BLOCK];
    int anchor;
    uint32_t drafted;
} ds4_l33_dspark;

typedef struct {
    uint32_t ctx_cap, row_cap, position;
    bool ready, failed, borrowed;
    /* Diagnostic switches, default on: fused residual-norm passes and BF16
     * decay/gate/heads rows (DS4_LING31_FUSED=0, bit-identical either way),
     * BF16 q/k/v prefill rows (DS4_LING31_QKV_BF16=0 keeps them F32), the
     * tensor-core decode/verify attention (DS4_LING31_FLASH=0: Motif's) and
     * the pipelined prefill range attention (DS4_LING31_FA_PIPE=0: Ling-3.0's,
     * bit-identical) and SSD embedding row prefetch (DS4_LING31_EMBED_PREFETCH=0,
     * bit-identical). Latent rows are FP8 (ling31_latent_mode). */
    bool vision_prefetch; // DS4_LING32_VIT_PREFETCH=0: the GPU faults the tower's pages in.
    bool fused, qkv_bf16, flash, pipe, split_rope, flat_k, router_tf32, q4_many, norm_bf16, residual_bf16, fold, embed_prefetch;
    ds4_l31_latent latent_mode;
    ds4_ling_route route_mode;
    uint64_t workspace_bytes, state_bytes, control_bytes, kv_bytes;
    ds4_gpu_tensor *row_slab;                    // holds the row buffers; the vision tower's between prompts
#define L31_FIELD(field, cols, type) ds4_gpu_tensor *field;
    L31_ROW_BUFFERS(L31_FIELD)
#undef L31_FIELD
    ds4_gpu_tensor *q_abs, *latent_out;          // absorbed MLA, L31_MLA_EXPAND_MIN rows
    ds4_gpu_tensor *k_full, *value, *attn_tmp, *lse, *lse_tmp; // views (expanded MLA)
    ds4_gpu_tensor *logits, *inv_freq;
    float rope_attn;                             // YaRN amplitude of the rotated tails
    ds4_gpu_tensor *state_pool, *control_pool, *last_hidden;
    ds4_gpu_tensor *recurrent[DS4_MAX_LAYER], *q_tail[DS4_MAX_LAYER], *k_tail[DS4_MAX_LAYER],
        *v_tail[DS4_MAX_LAYER];
    ds4_gpu_tensor *q_conv[DS4_MAX_LAYER], *k_conv[DS4_MAX_LAYER], *v_conv[DS4_MAX_LAYER],
        *a_log[DS4_MAX_LAYER], *dt_bias[DS4_MAX_LAYER];
    ds4_gpu_tensor *kv_norm_w[DS4_MAX_LAYER], *k_b[DS4_MAX_LAYER], *v_b[DS4_MAX_LAYER];
    ds4_gpu_tensor *latent[DS4_MAX_LAYER], *k_pe[DS4_MAX_LAYER];
    // Ling-3.3 (ds4_ling33_csa.inc): index keys, and views of the operands the state carries.
    ds4_gpu_tensor *keys[DS4_MAX_LAYER], *recent[DS4_MAX_LAYER];
    int32_t carried[3]; // position of the unfinished block's first row
    l33_kv kv;
    uint32_t matrices[LING31_LAYERS + 1u][3u * L31_EXPERTS];
    int32_t *host_positions;
    float *host_embed; // 1019: requested BF16 SSD rows widened exactly for cur.
    ds4_l32_media media;
    /* MTP (mtp_drafts > 0): the recursive draft hidden, a verify's hidden
     * rows (row 0 is the pre-trial hidden) and logits, and the KDA journal
     * (slot r: state after verify row r). Draft-layer rows [0, mtp_len) are
     * filled from true hidden rows. */
    ds4_gpu_tensor *mtp_hidden, *mtp_rows, *mtp_logits, *mtp_journal;
    uint32_t mtp_drafts, mtp_len, mtp_start, mtp_n;
    bool mtp_capture;
    int mtp_trial[DS4_L33_VERIFY];
    ds4_l33_dspark dspark;
#ifndef __APPLE__
    ds4_gvq_ctx *gvq;
    ds4_l31_moe *moe;
#endif
} ds4_ling31_graph;

/* Every graph owns its state pool (and the views into it) and its latent
 * rows. A bank graph borrows everything else from graph 0: forwards are
 * serialized, so scratch, controls and MTP verify buffers are shared. */
static void l33_draft_free(ds4_ling31_graph *g);
static void l33_draft_reset(ds4_ling31_graph *g);
#ifndef __APPLE__
#include "ds4_ling33_kv.inc"
#endif

static void ling31_graph_free(ds4_ling31_graph *g) {
    if (!g) { return; }
#ifndef __APPLE__
    if (!g->borrowed) { l33_draft_free(g); }
#endif
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor *t[] = {g->recurrent[il], g->q_tail[il], g->k_tail[il], g->v_tail[il],
            g->latent[il], g->k_pe[il], g->keys[il], g->recent[il]};
        for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) { ds4_gpu_tensor_free(t[i]); }
    }
#ifndef __APPLE__
    l33_kv_close(&g->kv);
#endif
    ds4_gpu_tensor_free(g->last_hidden);
    ds4_gpu_tensor_free(g->state_pool);
    ds4_gpu_tensor_free(g->media.features);
    if (g->borrowed) {
        memset(g, 0, sizeof(*g));
        return;
    }
#ifndef __APPLE__
    ds4_gpu_l31_moe_free(g->moe);
    ds4_gpu_gvq_free(g->gvq);
#endif
#define L31_FREE(field, cols, type) ds4_gpu_tensor_free(g->field);
    L31_ROW_BUFFERS(L31_FREE)
#undef L31_FREE
    ds4_gpu_tensor_free(g->row_slab);
    ds4_gpu_tensor *views[] = {g->k_full, g->value, g->attn_tmp, g->lse, g->lse_tmp};
    for (size_t i = 0; i < sizeof(views) / sizeof(views[0]); i++) { ds4_gpu_tensor_free(views[i]); }
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        ds4_gpu_tensor *t[] = {g->q_conv[il], g->k_conv[il], g->v_conv[il], g->a_log[il],
            g->dt_bias[il], g->kv_norm_w[il], g->k_b[il], g->v_b[il]};
        for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) { ds4_gpu_tensor_free(t[i]); }
    }
    ds4_gpu_tensor_free(g->q_abs);
    ds4_gpu_tensor_free(g->latent_out);
    ds4_gpu_tensor_free(g->logits);
    ds4_gpu_tensor_free(g->inv_freq);
    ds4_gpu_tensor *mtp[] = {g->mtp_hidden, g->mtp_rows, g->mtp_logits, g->mtp_journal};
    for (size_t i = 0; i < sizeof(mtp) / sizeof(mtp[0]); i++) { ds4_gpu_tensor_free(mtp[i]); }
    ds4_gpu_tensor_free(g->control_pool);
    free(g->host_positions);
    free(g->host_embed);
    memset(g, 0, sizeof(*g));
}

static bool ling31_graph_reset(ds4_ling31_graph *g) {
    if (!g || !g->ready) { return false; }
    if (g->failed && !ds4_gpu_synchronize()) { return false; }
    g->position = 0u;
    g->failed = false;
    g->mtp_len = g->mtp_n = 0u;
#ifndef __APPLE__
    l33_draft_reset(g);
    l33_kv_reset(&g->kv);
#endif
    ds4_gpu_tensor_free(g->media.features);
    memset(&g->media, 0, sizeof(g->media));
    /* A recurrent block's state is its history: a reset zeroes it. */
    return ds4_gpu_tensor_fill_f32(g->state_pool, 0.0f, g->state_bytes / sizeof(float)) != 0;
}

static bool ling31_take(ds4_gpu_tensor **out, ds4_gpu_tensor *pool, uint64_t *cursor, uint64_t bytes) {
    return solar_pool_take(out, pool, cursor, bytes);
}

typedef enum { LING31_HEAD_LAST, LING31_HEAD_SKIP } ling31_head_mode;

#ifndef __APPLE__
static bool ling31_control(ds4_ling31_graph *g, ds4_gpu_tensor *out, const ds4_model *m,
        const ds4_tensor *weight, uint64_t count) {
    return ds4_gpu_gvq_control(g->gvq, out, ling31_index(m, weight), count) != 0;
}

/* Per-graph controls (conv taps, A_log, dt_bias, latent norm as F32; k_b/v_b
 * restored from FP8), uploaded once; banks borrow the owner's pool. */
static bool ling31_graph_controls(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        uint32_t layers) {
    g->control_bytes = ling31_control_bytes();
    g->control_pool = ds4_gpu_tensor_alloc(g->control_bytes);
    if (!g->control_pool) { return false; }
    const uint64_t conv = (uint64_t)L31_KDA_DIM * L31_CONV * sizeof(float);
    const uint64_t half = (uint64_t)L31_HEADS * L31_KV_LORA * L31_NOPE * sizeof(uint16_t);
    uint64_t cursor = 0u;
    for (uint32_t il = 0; il < layers; il++) {
        const ds4_layer_weights *l = &w->layer[il];
        if (ds4_ling31_layer_is_mla(il)) {
            if (!ling31_take(&g->kv_norm_w[il], g->control_pool, &cursor, L31_KV_LORA * sizeof(float)) ||
                !ling31_take(&g->k_b[il], g->control_pool, &cursor, half) ||
                !ling31_take(&g->v_b[il], g->control_pool, &cursor, half) ||
                !ling31_control(g, g->kv_norm_w[il], m, l->attn_kv_a_norm, L31_KV_LORA) ||
                !(l->attn_kv_b ? ds4_gpu_l31_kv_b(g->gvq, g->k_b[il], g->v_b[il], ling31_index(m, l->attn_kv_b))
                               : ds4_gpu_l33_kv_b(g->gvq, g->k_b[il], g->v_b[il], ling31_index(m, l->attn_k_b),
                                     ling31_index(m, l->attn_v_b)))) {
                return false;
            }
            continue;
        }
        if (!ling31_take(&g->q_conv[il], g->control_pool, &cursor, conv) ||
            !ling31_take(&g->k_conv[il], g->control_pool, &cursor, conv) ||
            !ling31_take(&g->v_conv[il], g->control_pool, &cursor, conv) ||
            !ling31_take(&g->a_log[il], g->control_pool, &cursor, L31_HEADS * sizeof(float)) ||
            !ling31_take(&g->dt_bias[il], g->control_pool, &cursor, L31_KDA_DIM * sizeof(float)) ||
            !ling31_control(g, g->q_conv[il], m, l->kda_q_conv, conv / sizeof(float)) ||
            !ling31_control(g, g->k_conv[il], m, l->kda_k_conv, conv / sizeof(float)) ||
            !ling31_control(g, g->v_conv[il], m, l->kda_v_conv, conv / sizeof(float)) ||
            !ling31_control(g, g->a_log[il], m, l->kda_a_log, L31_HEADS) ||
            !ling31_control(g, g->dt_bias[il], m, l->kda_dt_bias, L31_KDA_DIM)) {
            return false;
        }
    }
    return cursor <= g->control_bytes;
}

// FP8 caches start with finite (zero) row exponents: the flash kernel reads
// those of masked rows past the live keys.
static bool ling31_latent_zero_exps(const ds4_ling31_graph *g, ds4_gpu_tensor *latent) {
    if (g->latent_mode != DS4_L31_LATENT_FP8) { return true; }
    const uint64_t at = (uint64_t)g->ctx_cap * L31_KV_LORA;
    ds4_gpu_tensor *exps = ds4_gpu_tensor_view(latent, at, ds4_gpu_tensor_bytes(latent) - at);
    const bool ok = exps && ds4_gpu_tensor_fill_f32(exps, 0.0f, ds4_gpu_tensor_bytes(exps) / sizeof(float));
    ds4_gpu_tensor_free(exps);
    return ok;
}

// Rows of latents before the exponents in attention layer il's FP8 layout.
static uint32_t l31_layout(const ds4_ling31_graph *g, uint32_t il) {
    return g->kv.ring ? l33_layout(&g->kv, il / LING31_LAYER_GROUP) : g->ctx_cap;
}

static bool ling31_graph_state(ds4_ling31_graph *g, uint32_t layers) {
    g->state_bytes = ling31_state_bytes();
    g->state_pool = ds4_gpu_tensor_alloc(g->state_bytes);
    if (!g->state_pool) { return false; }
    const uint64_t tile = (uint64_t)L31_KDA_DIM * L31_KDA_HEAD * sizeof(float);
    const uint64_t tail = (uint64_t)L31_KDA_DIM * L31_CONV * sizeof(float);
    uint64_t cursor = 0u;
    for (uint32_t il = 0; il < LING31_LAYERS; il++) {
        if (ds4_ling31_layer_is_mla(il)) { continue; }
        if (!ling31_take(&g->recurrent[il], g->state_pool, &cursor, tile) ||
            !ling31_take(&g->q_tail[il], g->state_pool, &cursor, tail) ||
            !ling31_take(&g->k_tail[il], g->state_pool, &cursor, tail) ||
            !ling31_take(&g->v_tail[il], g->state_pool, &cursor, tail)) { return false; }
    }
    if (!ling31_take(&g->last_hidden, g->state_pool, &cursor, (uint64_t)L31_EMBD * sizeof(float))) { return false; }
    for (uint32_t il = 0; ling31_is_33() && il < LING31_LAYERS; il++) {
        if (ds4_ling31_layer_is_mla(il) &&
            !ling31_take(&g->recent[il], g->state_pool, &cursor, ling33_recent_bytes())) { return false; }
    }
    if (cursor != g->state_bytes || !l33_kv_open(&g->kv, g->ctx_cap)) { return false; }
    for (uint32_t il = 0; il < layers; il++) {
        if (!ds4_ling31_layer_is_mla(il)) { continue; }
        const uint64_t latents = ds4_l31_latent_bytes(l31_layout(g, il), g->latent_mode);
        const uint64_t ropes = (uint64_t)l31_layout(g, il) * L31_ROPE * sizeof(uint16_t);
        if (g->kv.ring) {
            const uint64_t first = (uint64_t)(il / LING31_LAYER_GROUP) * g->kv.ring;
            g->latent[il] = ds4_gpu_tensor_view(g->kv.range, l33_at(&g->kv, L33_LATENTS, first), latents);
            g->k_pe[il] = ds4_gpu_tensor_view(g->kv.range, l33_at(&g->kv, L33_ROPES, first), ropes);
        } else {
            g->latent[il] = ds4_gpu_tensor_alloc(latents);
            g->k_pe[il] = ds4_gpu_tensor_alloc(ropes);
        }
        if (!g->latent[il] || !g->k_pe[il] || (!g->kv.ring && !ling31_latent_zero_exps(g, g->latent[il]))) { return false; }
        if (ling31_is_33()) {
            g->keys[il] = ds4_gpu_tensor_alloc(ling33_key_bytes(g->ctx_cap));
            if (!g->keys[il]) { return false; }
        }
        g->kv_bytes += ling31_latent_bytes(g->ctx_cap);
    }
    if (g->kv.ring) { g->kv_bytes = ling31_kv_bytes(g->ctx_cap); }
    return true;
}

// The checkpoint's theta over the 64 rotary dims; factor 1 is the plain table bit for bit.
static bool ling31_rope_table(ds4_ling31_graph *g) {
    const uint32_t factor = ling31_rope_factor(g->ctx_cap);
    float inv[L31_ROPE / 2u];
    if (!factor) { return false; }
    ling_yarn_table(inv, &g->rope_attn, DS4_ROPE_FREQ_BASE, L31_ROPE, L31_CONTEXT_ORIG, factor);
    return ds4_gpu_tensor_write(g->inv_freq, 0, inv, sizeof(inv)) != 0;
}

static bool l33_draft_alloc(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w);

static bool ling31_mtp_alloc(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w, uint32_t drafts) {
    if (!drafts) { return true; }
    g->mtp_drafts = drafts;
    if (ling31_is_33()) { return l33_draft_alloc(g, m, w); }
    g->mtp_hidden = ds4_gpu_tensor_alloc((uint64_t)L31_EMBD * sizeof(float));
    g->mtp_rows = ds4_gpu_tensor_alloc((L31_MTP_ROWS + 1u) * (uint64_t)L31_EMBD * sizeof(float));
    g->mtp_logits = ds4_gpu_tensor_alloc((uint64_t)L31_MTP_ROWS * DS4_N_VOCAB * sizeof(float));
    g->mtp_journal = ds4_gpu_tensor_alloc((uint64_t)drafts * g->state_bytes);
    return g->mtp_hidden && g->mtp_rows && g->mtp_logits && g->mtp_journal;
}

// `drafts` > 0 runs the MTP layer (its part must be mapped).
static bool ling31_graph_alloc(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        uint32_t ctx, uint32_t cap, uint32_t drafts) {
    memset(g, 0, sizeof(*g));
    if (DS4_MODEL_FAMILY != DS4_MODEL_FAMILY_LING31_VQ || !w->glmvq_gpu || !ctx || !cap ||
        cap > ctx || ctx > L31_CONTEXT || drafts > ling31_max_drafts() ||
        (drafts && !ling31_has_mtp(m))) { return false; }
    g->ctx_cap = ctx;
    g->row_cap = cap;
    g->latent_mode = ling31_latent_mode();
    const uint32_t layers = drafts && !ling31_is_33() ? LING31_LAYERS + 1u : LING31_LAYERS;
    g->gvq = ds4_gpu_gvq_create_linear(w->glmvq_gpu, ling31_gvq_scratch(cap), cap);
    g->moe = g->gvq ? ds4_gpu_l31_moe_create(g->gvq, cap) : NULL;
    if (!g->gvq || !g->moe) { ling31_graph_free(g); return false; }
    if (ling31_since_32()) { ds4_gpu_l32_linear(g->gvq); }
    g->row_slab = ds4_gpu_tensor_alloc(ling31_row_bytes(cap));
    bool rows_ok = g->row_slab != NULL;
    uint64_t at = 0u;
#define L31_VIEW(field, cols, type) \
    rows_ok = rows_ok && ling31_take(&g->field, g->row_slab, &at, (uint64_t)cap * (cols) * sizeof(type)); \
    at = (at + L31_ROW_ALIGN - 1u) / L31_ROW_ALIGN * L31_ROW_ALIGN;
    L31_ROW_BUFFERS(L31_VIEW)
#undef L31_VIEW
    if (!rows_ok) {
        fprintf(stderr, "ds4: Ling-3.1 graph allocation failed: row buffers\n");
        ling31_graph_free(g);
        return false;
    }
    const uint32_t absorbed = cap < L31_MLA_EXPAND_MIN ? cap : L31_MLA_EXPAND_MIN;
    g->q_abs = ds4_gpu_tensor_alloc((uint64_t)absorbed * L31_LATENT * sizeof(float));
    g->latent_out = ds4_gpu_tensor_alloc((uint64_t)absorbed * L31_LATENT * sizeof(float));
    g->logits = ds4_gpu_tensor_alloc((uint64_t)DS4_N_VOCAB * sizeof(float));
    g->inv_freq = ds4_gpu_tensor_alloc(L31_ROPE / 2u * sizeof(float));
    // A key segment can fill the K/V storage left by KDA after the query projections finish.
    const char *pipe = getenv("DS4_LING31_FA_PIPE");
    g->pipe = !(pipe && !strcmp(pipe, "0"));
    const char *split = getenv("DS4_LING32_SHARED_ROPE");
    g->split_rope = ling31_since_32() && g->pipe && !(split && !strcmp(split, "0"));
    const char *wide = getenv("DS4_LING32_WIDE_K");
    const uint32_t key_dim = g->split_rope ? L31_HEADS * L31_NOPE : L31_QDIM;
    const uint32_t budget = wide && !strcmp(wide, "0") ? L31_QDIM : key_dim;
    uint32_t keys = cap;
    const char *segment = getenv("DS4_LING32_MLA_SEGMENT");
    if (ling31_since_32() && cap >= L31_MLA_EXPAND_MIN && !(segment && !strcmp(segment, "0"))) {
        const uint64_t space = ds4_gpu_tensor_bytes(g->k);
        const uint32_t fit = (uint32_t)(space / (budget * sizeof(uint16_t)));
        const uint32_t tiled = fit / L31_MLA_KEY_TILE * L31_MLA_KEY_TILE;
        if (tiled > keys) { keys = tiled; }
    }
    const uint64_t k_bytes = (uint64_t)keys * key_dim * sizeof(uint16_t);
    const uint64_t v_bytes = (uint64_t)keys * L31_VDIM * sizeof(uint16_t);
    const uint64_t lse_bytes = (uint64_t)cap * L31_HEADS * sizeof(float);
    g->k_full = ds4_gpu_tensor_view(g->k, 0u, k_bytes);
    g->value = ds4_gpu_tensor_view(g->v, 0u, v_bytes);
    g->attn_tmp = ds4_gpu_tensor_view(g->f, 0u, (uint64_t)cap * L31_VDIM * sizeof(float));
    g->lse = ds4_gpu_tensor_view(g->g, 0u, lse_bytes);
    g->lse_tmp = ds4_gpu_tensor_view(g->g, lse_bytes, lse_bytes);
    g->host_positions = xmalloc((size_t)cap * 3u * sizeof(*g->host_positions));
    if (ling31_embedding_ssd(m)) {
        g->host_embed = xmalloc((size_t)cap * L31_EMBD * sizeof(float));
    }
    if (!g->q_abs || !g->latent_out || !g->logits || !g->inv_freq || !g->k_full || !g->value ||
        !g->attn_tmp || !g->lse || !g->lse_tmp || k_bytes > ds4_gpu_tensor_bytes(g->k) ||
        v_bytes > ds4_gpu_tensor_bytes(g->v) || !ling31_rope_table(g) ||
        !ling31_graph_controls(g, m, w, layers) || !ling31_graph_state(g, layers) ||
        !ling31_mtp_alloc(g, m, w, drafts)) {
        fprintf(stderr, "ds4: Ling-3.1 graph allocation failed\n");
        ling31_graph_free(g);
        return false;
    }
    for (uint32_t il = LING31_DENSE; il < layers; il++) {
        const ds4_ling31_experts *e = &w->ling31[il];
        for (uint32_t x = 0; x < L31_EXPERTS; x++) {
            g->matrices[il][x] = ling31_index(m, e->gate[x]);
            g->matrices[il][L31_EXPERTS + x] = ling31_index(m, e->up[x]);
            g->matrices[il][2u * L31_EXPERTS + x] = ling31_index(m, e->down[x]);
        }
    }
    g->workspace_bytes = ling31_workspace_bytes(cap);
    const char *fused = getenv("DS4_LING31_FUSED"), *qkv = getenv("DS4_LING31_QKV_BF16");
    const char *flash = getenv("DS4_LING31_FLASH");
    const char *router = getenv("DS4_LING31_ROUTER_TF32"), *many = getenv("DS4_LING31_Q4_MANY");
    const char *norm16 = getenv("DS4_LING31_NORM_BF16"), *residual16 = getenv("DS4_LING31_RESIDUAL_BF16");
    const char *prefetch = getenv("DS4_LING31_EMBED_PREFETCH");
    const char *group = getenv("DS4_LING32_GROUP_ROUTER");
    g->route_mode = ling31_since_32() && !(group && !strcmp(group, "0")) ? DS4_LING_ROUTE_GROUPED : DS4_LING_ROUTE_SERIAL;
    g->fused = !(fused && !strcmp(fused, "0"));
    g->flash = !(flash && !strcmp(flash, "0"));
    const char *flat = getenv("DS4_LING32_FLAT_K");
    g->flat_k = g->split_rope && !(flat && !strcmp(flat, "0"));
    g->qkv_bf16 = !(qkv && !strcmp(qkv, "0"));
    g->router_tf32 = !(router && !strcmp(router, "0"));
    g->q4_many = !(many && !strcmp(many, "0"));
    g->norm_bf16 = !(norm16 && !strcmp(norm16, "0"));
    g->residual_bf16 = !(residual16 && !strcmp(residual16, "0"));
    const char *fold = getenv("DS4_LING33_FOLD");
    g->fold = !(fold && !strcmp(fold, "0"));
    const char *vision = getenv("DS4_LING32_VIT_PREFETCH");
    g->vision_prefetch = ling31_since_32() && !(vision && !strcmp(vision, "0"));
    g->embed_prefetch = !(prefetch && !strcmp(prefetch, "0"));
    g->ready = true;
    if (!ling31_graph_reset(g)) { ling31_graph_free(g); return false; }
    ds4_log(stderr, DS4_LOG_TIMING,
        "ds4: Ling-3.1 graph ctx=%u chunk=%u rope=x%u KV=%.2f GiB state=%.1f MiB control=%.1f MiB "
        "workspace=%.2f GiB\n", ctx, cap, ling31_rope_factor(ctx), (double)g->kv_bytes / 1073741824.0,
        (double)g->state_bytes / 1048576.0, (double)g->control_bytes / 1048576.0,
        (double)g->workspace_bytes / 1073741824.0);
    return true;
}

// A bank graph: its own state pool and latent rows, everything else borrowed.
static bool ling31_graph_bank(ds4_ling31_graph *g, const ds4_ling31_graph *owner) {
    *g = *owner;
    memset(&g->kv, 0, sizeof(g->kv));
    g->borrowed = true;
    memset(&g->media, 0, sizeof(g->media)); // media stays on the serial graph
    memset(&g->dspark, 0, sizeof(g->dspark)); // so does DSpark
    g->state_pool = g->last_hidden = NULL;
    for (uint32_t il = 0; il < DS4_MAX_LAYER; il++) {
        g->recurrent[il] = g->q_tail[il] = g->k_tail[il] = g->v_tail[il] = NULL;
        g->latent[il] = g->k_pe[il] = g->keys[il] = g->recent[il] = NULL;
    }
    g->kv_bytes = 0;
    g->ready = false;
    if (!ling31_graph_state(g, owner->mtp_drafts && !ling31_is_33() ? LING31_LAYERS + 1u : LING31_LAYERS)) {
        ling31_graph_free(g);
        return false;
    }
    g->ready = true;
    if (!ling31_graph_reset(g)) { ling31_graph_free(g); return false; }
    return true;
}

static bool l31_mm(ds4_ling31_graph *g, const ds4_model *m, ds4_gpu_tensor *out,
        const ds4_tensor *w, const ds4_gpu_tensor *x, uint32_t rows, ds4_gvq_math math) {
    const bool ok = ds4_gpu_gvq_linear(g->gvq, out, ling31_index(m, w), x, rows, math) != 0;
    if (!ok && w) {
        fprintf(stderr, "ds4: Ling-3.1 linear %.*s failed (rows=%u)\n", (int)w->name.len, w->name.ptr, rows);
    }
    return ok;
}

// Head rows past the tokenizer score near -1.6 from untrained weights: mask
// them so sampling and argmax never emit a token without text.
static bool l31_logits(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t rows) {
    if (!l31_mm(g, m, out, w->output, x, rows, DS4_GVQ_BF16)) { return false; }
    const uint64_t pad = DS4_N_VOCAB - L31_TOKENS;
    for (uint32_t r = 0; r < rows; r++) {
        ds4_gpu_tensor *tail = ds4_gpu_tensor_view(out,
            ((uint64_t)r * DS4_N_VOCAB + L31_TOKENS) * sizeof(float), pad * sizeof(float));
        const bool ok = tail && ds4_gpu_tensor_fill_f32(tail, L31_PAD_LOGIT, pad);
        ds4_gpu_tensor_free(tail);
        if (!ok) { return false; }
    }
    return true;
}

// The read that ends a step. Waiting for the device first returns 0.5 ms
// sooner than the wait inside the copy (51.28 -> 50.78 ms a token).
static bool l31_step_read(const ds4_gpu_tensor *t, uint64_t offset, void *out, uint64_t bytes) {
    return ds4_gpu_synchronize() && ds4_gpu_tensor_read(t, offset, out, bytes);
}

// Projections of one input: prefill prepares it once (Q8_1 / FP16 / BF16);
// one decode token streams KDA's five 8192 x 4096 Q4_K matrices in a single
// launch (410 -> 380 us per layer), each output equal to its own launch:
// a split-2 group moved one-row logits past the MTP gate's tie (0.625 > 0.5).
// MLA's small q_a/kv_a keep the scalar kernel. DS4_LING31_Q4_MANY=0: one each.
static bool l31_mm_many(ds4_ling31_graph *g, const ds4_model *m, ds4_gpu_tensor *const *outs,
        const ds4_tensor *const *ws, uint32_t count, const ds4_gpu_tensor *x, uint32_t rows) {
    uint32_t index[5];
    for (uint32_t c = 0; c < count && c < 5u; c++) { index[c] = ling31_index(m, ws[c]); }
    const bool one = rows == 1u && g->q4_many;
    const bool ok = count <= 5 && ((one && ds4_gpu_gvq_q4_decode_group(g->gvq, outs, index, count, x, 1u)) ||
        ds4_gpu_gvq_linear_many(g->gvq, outs, index, count, x, rows, DS4_GVQ_BF16));
    if (!ok) { fprintf(stderr, "ds4: Ling-3.1 linear group of %u failed (rows=%u)\n", count, rows); }
    return ok;
}

static bool l31_norm(ds4_ling31_graph *g, const ds4_model *m, ds4_gpu_tensor *out,
        const ds4_gpu_tensor *x, const ds4_tensor *w, uint32_t rows, uint32_t width) {
    return ds4_gpu_gvq_rms(g->gvq, out, x, NULL, ling31_index(m, w), rows, width,
        DS4_RMS_EPS, DS4_GVQ_RMS) != 0;
}

// Residual add at the source's BF16 boundary.
static bool l31_residual(ds4_gpu_tensor *cur, const ds4_gpu_tensor *branch, uint32_t rows) {
    const uint64_t count = (uint64_t)rows * L31_EMBD;
    return ds4_gpu_add_tensor(cur, cur, branch, (uint32_t)count) && ds4_gpu_gvq_round(cur, count);
}

// The residual, then the next RMS norm of cur into norm: one pass that
// matches the three kernels bit for bit.
static bool l31_residual_norm(ds4_ling31_graph *g, const ds4_model *m, const ds4_gpu_tensor *branch,
        ds4_gvq_rows branch_rows, const ds4_tensor *w, uint32_t rows, ds4_gvq_rows norm_rows, ds4_l31_residual mode) {
    if (g->fused) {
        return ds4_gpu_l31_residual_rms(g->gvq, g->cur, branch, branch_rows, g->norm, norm_rows, mode, ling31_index(m, w),
            rows, L31_EMBD, DS4_RMS_EPS) != 0;
    }
    return l31_residual(g->cur, branch, rows) && l31_norm(g, m, g->norm, g->cur, w, rows, L31_EMBD);
}

/* KDA: q/k/v (Q4_K), full-rank decay f and output gate g (FP8; Q4_K in the
 * v2 recipe), beta (BF16). GVQ's recurrence takes raw projections (it applies
 * conv + SiLU, the l2 norms, beta's sigmoid and -5*sigmoid(exp(A_log)*(f+
 * dt_bias)) itself). A Q4_K gate joins q/k/v's batch (one q4p input). */
static bool l33_kda_verify(ds4_ling31_graph *g, const ds4_model *m, const ds4_layer_weights *l, uint32_t il, uint32_t rows);
static bool l33_tap(ds4_ling31_graph *g, uint32_t il, uint32_t rows, ds4_gvq_rows cur_rows);

// `out_rows`: F32 rows, or BF16 ones where the caller asks and the output projection writes them.
static bool l31_kda(ds4_ling31_graph *g, const ds4_model *m, const ds4_layer_weights *l,
        uint32_t il, uint32_t rows, ds4_gvq_rows in_rows, ds4_gvq_rows *out_rows) {
    const ds4_gvq_rows wanted = *out_rows;
    *out_rows = DS4_GVQ_ROWS_F32;
    if (g->dspark.verify) { return in_rows == DS4_GVQ_ROWS_F32 && l33_kda_verify(g, m, l, il, rows); }
    const bool gate_q4 = l->kda_g_a->type == DS4_TENSOR_Q4_K, decay_q4 = l->kda_f_a->type == DS4_TENSOR_Q4_K;
    // With both Q4_K, the decay joins the group too: one prepared input per layer.
    const bool join = gate_q4 && decay_q4 && g->fused && g->qkv_bf16;
    ds4_gpu_tensor *const qkv[] = {g->q, g->k, g->v, g->g, g->f};
    const ds4_tensor *const qkv_w[] = {l->kda_q, l->kda_k, l->kda_v, l->kda_g_a, l->kda_f_a};
    ds4_gpu_tensor *const gates[] = {g->f, g->g};
    const ds4_tensor *const gates_w[] = {l->kda_f_a, l->kda_g_a};
    const uint32_t nq = join ? 5u : gate_q4 ? 4u : 3u, ng = gate_q4 ? 1u : 2u;
    // Prefill chunks read q/k/v (decode's BF16 rounding), the FP8 decay and
    // gate (cuBLAS's BF16 results, unwidened) as BF16 rows, and the output
    // projection reads the gated norm's already rounded BF16 heads.
    const bool fused = !g->mtp_capture && ds4_gpu_gvq_kda_fused(g->gvq, rows);
    const uint32_t qkv_index[] = {ling31_index(m, l->kda_q), ling31_index(m, l->kda_k), ling31_index(m, l->kda_v),
        ling31_index(m, l->kda_g_a), ling31_index(m, l->kda_f_a)};
    const uint32_t gates_index[] = {ling31_index(m, l->kda_f_a), ling31_index(m, l->kda_g_a)};
    // BF16 input rows (l31_attn_rows) imply the joined q4p group.
    const bool bf16_in = in_rows == DS4_GVQ_ROWS_BF16;
    if (bf16_in && !ds4_gpu_gvq_linear_many_rows(g->gvq, qkv, qkv_index, nq, g->norm, rows, DS4_GVQ_ROWS_BF16)) {
        fprintf(stderr, "ds4: Ling-3.1 KDA projections of BF16 rows failed (rows=%u)\n", rows);
        return false;
    }
    const ds4_gvq_rows qkv_rows = bf16_in || (fused && g->qkv_bf16 &&
        ds4_gpu_gvq_linear_many_bf16(g->gvq, qkv, qkv_index, nq, g->norm, rows)) ? DS4_GVQ_ROWS_BF16 : DS4_GVQ_ROWS_F32;
    const ds4_gvq_rows gate_rows = join ? qkv_rows : fused && g->fused &&
        (decay_q4 ? ds4_gpu_gvq_linear_many_bf16(g->gvq, gates, gates_index, ng, g->norm, rows)
                  : ds4_gpu_gvq_fp8_many_bf16(g->gvq, gates, gates_index, ng, g->norm, rows))
        ? DS4_GVQ_ROWS_BF16 : DS4_GVQ_ROWS_F32;
    if ((qkv_rows == DS4_GVQ_ROWS_F32 && !l31_mm_many(g, m, qkv, qkv_w, nq, g->norm, rows)) ||
        (!join && gate_rows == DS4_GVQ_ROWS_F32 && !l31_mm_many(g, m, gates, gates_w, ng, g->norm, rows)) ||
        !(bf16_in ? ds4_gpu_gvq_linear_rows(g->gvq, g->beta, ling31_index(m, l->kda_beta), g->norm, in_rows, rows) != 0
                  : l31_mm(g, m, g->beta, l->kda_beta, g->norm, rows, DS4_GVQ_BF16))) { return false; }
    if (fused) {
        const uint32_t output = ling31_index(m, l->kda_output);
        const ds4_gvq_rows heads = g->fused && ds4_gpu_gvq_bf16_input(g->gvq, output, rows)
            ? DS4_GVQ_ROWS_BF16 : DS4_GVQ_ROWS_F32;
        const int done = ds4_gpu_gvq_kda_gated(g->gvq, g->heads, g->recurrent[il],
            g->q_tail[il], g->k_tail[il], g->v_tail[il], g->q, g->k, g->v, qkv_rows,
            g->f, gate_rows, g->beta, g->q_conv[il], g->k_conv[il], g->v_conv[il],
            g->a_log[il], g->dt_bias[il], g->g, gate_q4 ? qkv_rows : gate_rows, ling31_index(m, l->kda_o_norm),
            rows, L31_HEADS, DS4_KDA_GATE_CLAMP_MIN, DS4_RMS_EPS, heads);
        if (done <= 0) { return false; }
        if (heads == DS4_GVQ_ROWS_F32) { return l31_mm(g, m, g->attn_out, l->kda_output, g->heads, rows, DS4_GVQ_BF16); }
        if (wanted == DS4_GVQ_ROWS_BF16 && ds4_gpu_gvq_linear_rows_bf16(g->gvq, g->attn_out, output, g->heads, heads, rows)) {
            *out_rows = DS4_GVQ_ROWS_BF16;
            return true;
        }
        const bool ok = ds4_gpu_gvq_linear_rows(g->gvq, g->attn_out, output, g->heads, heads, rows) != 0;
        if (!ok) { fprintf(stderr, "ds4: Ling-3.1 KDA output projection failed (rows=%u)\n", rows); }
        return ok;
    }
    // MTP verify: journal slot r receives this layer's state after row r
    // (the kernel snapshots every row but the last; slots mirror the pool).
    ds4_gpu_tensor *snap = NULL;
    if (g->mtp_capture) {
        const uint64_t offset = (uint64_t)((const uint8_t *)ds4_gpu_tensor_ptr(g->recurrent[il]) -
            (const uint8_t *)ds4_gpu_tensor_ptr(g->state_pool));
        snap = ds4_gpu_tensor_view(g->mtp_journal, offset, ds4_gpu_tensor_bytes(g->mtp_journal) - offset);
        if (!snap) { return false; }
    }
    // The 128-wide gated norm runs a warp per row that loads before it
    // stores, so it normalizes the recurrence output in place.
    const bool recurred = ds4_gpu_gvq_kda(g->gvq, g->heads, g->recurrent[il], g->q_tail[il],
        g->k_tail[il], g->v_tail[il], g->q, g->k, g->v, g->f, g->beta, g->q_conv[il], g->k_conv[il],
        g->v_conv[il], g->a_log[il], g->dt_bias[il], rows, L31_HEADS, DS4_KDA_GATE_CLAMP_MIN,
        snap, g->state_bytes);
    ds4_gpu_tensor_free(snap);
    return recurred &&
        ds4_gpu_gvq_rms(g->gvq, g->heads, g->heads, g->g, ling31_index(m, l->kda_o_norm),
            rows * L31_HEADS, L31_KDA_HEAD, DS4_RMS_EPS, DS4_GVQ_GATED_RMS) &&
        l31_mm(g, m, g->attn_out, l->kda_output, g->heads, rows, DS4_GVQ_BF16);
}

// Range attention of the rows over one expanded segment into heads/lse. The
// pipelined kernel merges in place; Ling-3.0's writes a partial to merge.
static bool l31_range_attn(ds4_ling31_graph *g, const ds4_gpu_tensor *pe, uint32_t rows, uint32_t pos, uint32_t len,
        uint32_t seg0, float scale, ds4_l31_segment segment) {
    if (g->pipe) {
        return ds4_gpu_l31_expanded_attn(g->heads, g->lse, g->q, g->k_full, g->value, pe, rows, pos,
            len, seg0, scale, segment);
    }
    const bool first = segment == DS4_L31_SEGMENT_FIRST;
    return ds4_gpu_ling3vl_expanded_attn(first ? g->heads : g->attn_tmp, first ? g->lse : g->lse_tmp,
            g->q, g->k_full, g->value, rows, pos, len, seg0, L31_HEADS, L31_KEY, L31_VALUE, scale, 1) &&
        (first || ds4_gpu_motif3_merge_attention_states_tensor(g->heads, g->lse, g->attn_tmp, g->lse_tmp,
            rows, L31_HEADS, L31_VALUE));
}

/* Expanded MLA prefill (Ling-3.0's split): each key segment of the latent
 * cache becomes per-head BF16 K (128 or 192) / V (128), the range kernel attends
 * it and segments merge through their log-sum-exp. Prefix segments end at
 * pos so every segment starts at or before the first query. */
// Every admitted expanded segment fits both the V view and the FP8 dequant buffer.
_Static_assert(L31_NOPE == L31_VALUE, "compact K and V hold the same number of keys");
_Static_assert(L31_KV_LORA <= L31_VDIM, "KDA f holds at least one latent per expanded V row");
_Static_assert((uint64_t)L31_MLA_EXPAND_MIN * L31_LATENT * sizeof(float) >=
               (uint64_t)L31_PREFILL_MAX * L31_DENSE_FF * sizeof(float) / L31_QDIM * L31_KV_LORA,
               "q_abs holds the full-key FP8 segment");
static bool l31_mla_expanded(ds4_ling31_graph *g, uint32_t il, uint32_t rows, uint32_t pos, float scale) {
    const uint32_t keys = (uint32_t)(ds4_gpu_tensor_bytes(g->value) / (L31_VDIM * sizeof(uint16_t)));
    // The pipelined merge never needs the partial output in f. A wide segment can exceed q_abs.
    ds4_gpu_tensor *latent = g->split_rope ? g->f : g->q_abs;
    const uint32_t end = pos + rows;
    // The transpose pays for itself at 2K keys. Expanded MLA leaves latent_out idle.
    enum { FLAT_K_MIN = 2048 };
    _Static_assert(L31_MLA_EXPAND_MIN * sizeof(float) >= L31_NOPE * sizeof(uint16_t),
                   "latent_out holds the K transpose");
    ds4_gpu_tensor *flat_k = g->flat_k && end >= FLAT_K_MIN ? g->latent_out : NULL;
    ds4_l31_segment segment = DS4_L31_SEGMENT_FIRST;
    for (uint32_t seg0 = 0; seg0 < end;) {
        const uint32_t limit = seg0 < pos ? pos : end;
        const uint32_t len = limit - seg0 < keys ? limit - seg0 : keys;
        if (!ds4_gpu_l31_expand(g->k_full, g->value, g->latent[il], g->split_rope ? NULL : g->k_pe[il],
                g->k_b[il], g->v_b[il], seg0, len, l31_layout(g, il), g->latent_mode, latent, flat_k) ||
            !l31_range_attn(g, g->split_rope ? g->k_pe[il] : NULL, rows, pos, len, seg0, scale, segment)) {
            return false;
        }
        segment = DS4_L31_SEGMENT_MERGE;
        seg0 += len;
    }
    return true;
}

/* Absorbed MLA: k_b folded into Q so scores land on the stored latent row,
 * then v_b expands the latent-basis output (decode, verify, short appends). */
static bool l31_mla_absorbed(ds4_ling31_graph *g, uint32_t il, uint32_t rows, uint32_t pos, float scale) {
    if (!ds4_gpu_l31_absorb(g->q_abs, g->q, g->k_b[il], rows)) { return false; }
    // Decode and verify rows stream every latent key once on tensor cores:
    // 64K keys 1.7 ms -> 0.33 ms per layer against Motif's FP32 kernel.
    if (g->flash && ds4_gpu_l31_flash(g->gvq, g->latent_out, g->q, g->q_abs, g->latent[il], g->k_pe[il],
            rows, pos, scale, l31_layout(g, il), g->latent_mode)) {
        return ds4_gpu_l31_value(g->heads, g->latent_out, g->v_b[il], rows);
    }
    // FP8 rows take the tensor-core kernel at every width below 64.
    if (g->latent_mode == DS4_L31_LATENT_FP8) {
        fprintf(stderr, "ds4: Ling-3.1 FP8 latent attention failed (%u rows at %u): no FP32 fallback\n", rows, pos);
        return false;
    }
    // MTP verify widths below the tensor-core kernel's 8 rows would take
    // Motif's general kernel (1.4 ms per call against 80 us for the split
    // decode kernel): attend each row at its own position, as decode does.
    const uint32_t step = rows < L31_MLA_TC_MIN ? 1u : rows;
    const uint64_t qb = (uint64_t)L31_QDIM * sizeof(float), lb = (uint64_t)L31_LATENT * sizeof(float);
    bool ok = true;
    for (uint32_t r = 0; ok && r < rows; r += step) {
        ds4_gpu_tensor *q = ds4_gpu_tensor_view(g->q, r * qb, step * qb);
        ds4_gpu_tensor *q_abs = ds4_gpu_tensor_view(g->q_abs, r * lb, step * lb);
        ds4_gpu_tensor *out = ds4_gpu_tensor_view(g->latent_out, r * lb, step * lb);
        ok = q && q_abs && out && ds4_gpu_ling3vl_latent_attn(out, q, q_abs, g->latent[il], g->k_pe[il],
            step, pos + r, g->ctx_cap, 0u, L31_HEADS, L31_KV_LORA, L31_NOPE, L31_ROPE, scale);
        ds4_gpu_tensor_free(out);
        ds4_gpu_tensor_free(q_abs);
        ds4_gpu_tensor_free(q);
    }
    return ok && ds4_gpu_l31_value(g->heads, g->latent_out, g->v_b[il], rows);
}

#include "ds4_ling33_csa.inc"

// The chunk's latent and rotary rows into the cache, around the ring's seam.
static bool l31_store(ds4_ling31_graph *g, uint32_t il, uint32_t rows, uint32_t pos) {
    const uint32_t ring = g->kv.ring, at = ring ? pos & (ring - 1u) : pos, layout = l31_layout(g, il);
    const uint32_t head = ring && rows > ring - at ? ring - at : rows, tail = rows - head;
    if (!ds4_gpu_l31_store_latent(g->latent[il], g->k_pe[il], g->kv_norm, g->kv_raw, head, at, layout, g->latent_mode)) {
        return false;
    }
    if (!tail) { return true; }
    ds4_gpu_tensor *norm = ds4_gpu_tensor_view(g->kv_norm, (uint64_t)head * L31_KV_LORA * sizeof(float),
        (uint64_t)tail * L31_KV_LORA * sizeof(float));
    ds4_gpu_tensor *raw = ds4_gpu_tensor_view(g->kv_raw, (uint64_t)head * L31_KV_ROW * sizeof(float),
        (uint64_t)tail * L31_KV_ROW * sizeof(float));
    const bool ok = norm && raw &&
        ds4_gpu_l31_store_latent(g->latent[il], g->k_pe[il], norm, raw, tail, 0u, layout, g->latent_mode);
    ds4_gpu_tensor_free(raw);
    ds4_gpu_tensor_free(norm);
    return ok;
}

// `out_rows` as l31_kda's.
static bool l31_mla(ds4_ling31_graph *g, const ds4_model *m, const ds4_layer_weights *l,
        uint32_t il, uint32_t rows, uint32_t pos, ds4_gvq_rows in_rows, ds4_gvq_rows *out_rows) {
    const float scale = 1.0f / sqrtf((float)L31_KEY);
    const uint32_t q_b = ling31_index(m, l->attn_q_b), output = ling31_index(m, l->attn_output);
    const uint32_t dense = ling31_is_33() ? l33_dense_rows(pos, rows) : rows;
    // A chunk of sparse rows keeps its queries and heads in BF16 throughout.
    const bool compact = *out_rows == DS4_GVQ_ROWS_BF16 && !dense && rows >= L31_MLA_EXPAND_MIN &&
        ds4_gpu_l33_compact(g->latent_mode, rows) && ds4_gpu_gvq_bf16_input(g->gvq, q_b, rows) &&
        ds4_gpu_gvq_bf16_input(g->gvq, output, rows);
    const ds4_gvq_rows q_rows = compact ? DS4_GVQ_ROWS_BF16 : DS4_GVQ_ROWS_F32;
    *out_rows = q_rows;
    ds4_gpu_tensor *const lows[] = {g->q_rank, g->kv_raw};
    const ds4_tensor *const lows_w[] = {l->attn_q_a, l->attn_kv_a_mqa};
    const uint32_t lows_index[] = {ling31_index(m, l->attn_q_a), ling31_index(m, l->attn_kv_a_mqa)};
    const bool bf16_in = in_rows == DS4_GVQ_ROWS_BF16;
    const bool low = bf16_in
        ? ds4_gpu_gvq_linear_many_rows(g->gvq, lows, lows_index, 2u, g->norm, rows, DS4_GVQ_ROWS_F32) != 0
        : l31_mm_many(g, m, lows, lows_w, 2u, g->norm, rows);
    const bool gated = low && (bf16_in
        ? ds4_gpu_gvq_linear_rows(g->gvq, g->head_gate, ling31_index(m, l->attn_gate), g->norm, in_rows, rows) != 0
        : l31_mm(g, m, g->head_gate, l->attn_gate, g->norm, rows, DS4_GVQ_BF16));
    if (!gated ||
        !l31_norm(g, m, g->q_rank_norm, g->q_rank, l->attn_q_a_norm, rows, L31_Q_RANK) ||
        !(compact ? ds4_gpu_gvq_linear_rows_bf16(g->gvq, g->q, q_b, g->q_rank_norm, DS4_GVQ_ROWS_F32, rows) != 0
                  : l31_mm(g, m, g->q, l->attn_q_b, g->q_rank_norm, rows, DS4_GVQ_BF16)) ||
        /* Interleaved rope on every head's 64-dim tail and on the shared key
         * tail of the 576-wide latent row, before either is cached. */
        !(compact ? ds4_gpu_ling3vl_mrope_bf16 : ds4_gpu_ling3vl_mrope)(g->q, g->positions, g->inv_freq, rows, L31_HEADS,
            L31_KEY, L31_NOPE, L31_ROPE, L31_ROPE / 2u, 0u, L31_HW_PAIRS, g->rope_attn) ||
        !ds4_gpu_ling3vl_mrope(g->kv_raw, g->positions, g->inv_freq, rows, 1u, L31_KV_ROW,
            L31_KV_LORA, L31_ROPE, L31_ROPE / 2u, 0u, L31_HW_PAIRS, g->rope_attn) ||
        !ds4_gpu_l31_latent_norm(g->kv_norm, g->kv_raw, g->kv_norm_w[il], rows, DS4_RMS_EPS) ||
        !l31_store(g, il, rows, pos)) { return false; }
    if (ling31_is_33() && !l33_index(g, m, l, il, rows, pos, in_rows)) { return false; }
    const bool attended = (!dense || (dense >= L31_MLA_EXPAND_MIN
            ? l31_mla_expanded(g, il, dense, pos, scale) : l31_mla_absorbed(g, il, dense, pos, scale))) &&
        (dense == rows || l33_sparse(g, m, l, il, dense, rows - dense, pos, in_rows, q_rows, scale));
    // head_wise gate: one sigmoid per head on its 128 values, then dense.
    if (compact) {
        return attended && ds4_gpu_l33_gate(g->heads, g->head_gate, rows) &&
            ds4_gpu_gvq_linear_rows_bf16(g->gvq, g->attn_out, output, g->heads, DS4_GVQ_ROWS_BF16, rows) != 0;
    }
    return attended && ds4_gpu_step37_gate(g->heads, g->head_gate, L31_HEADS, rows) &&
        l31_mm(g, m, g->attn_out, l->attn_output, g->heads, rows, DS4_GVQ_BF16);
}

// SwiGLU MLP (dense FFN or shared expert): fused Q4_K gate/up at decode and
// verify widths, separate projections otherwise. `mid` follows `gate`.
// `out_rows` as l31_kda's.
static bool l31_mlp(ds4_ling31_graph *g, const ds4_model *m, ds4_gpu_tensor *out,
        const ds4_tensor *gate, const ds4_tensor *up, const ds4_tensor *down,
        uint32_t rows, float clamp, ds4_gvq_rows in_rows, ds4_gvq_rows *out_rows) {
    const uint32_t width = (uint32_t)gate->dim[1];
    const ds4_gvq_rows wanted = *out_rows;
    *out_rows = DS4_GVQ_ROWS_F32;
    if (in_rows == DS4_GVQ_ROWS_F32 &&
        ds4_gpu_l31_gate_up(g->gvq, g->f, ling31_index(m, gate), ling31_index(m, up), g->norm, rows, clamp)) {
        return l31_mm(g, m, out, down, g->f, rows, DS4_GVQ_BF16);
    }
    ds4_gpu_tensor *const outs[] = {g->k, g->v};
    const ds4_tensor *const ws[] = {gate, up};
    const uint32_t index[] = {ling31_index(m, gate), ling31_index(m, up)};
    const bool projected = in_rows == DS4_GVQ_ROWS_BF16
        ? ds4_gpu_gvq_linear_many_rows(g->gvq, outs, index, 2u, g->norm, rows, DS4_GVQ_ROWS_F32) != 0
        : l31_mm_many(g, m, outs, ws, 2u, g->norm, rows);
    if (!projected) { return false; }
    if (ds4_gpu_l31_mlp(g->gvq, out, wanted, ling31_index(m, down), g->k, g->v, rows, clamp)) {
        *out_rows = wanted;
        return true;
    }
    return ds4_gpu_l31_swiglu(g->f, g->k, g->v, rows, width, clamp, DS4_GVQ_ROWS_F32) &&
        l31_mm(g, m, out, down, g->f, rows, DS4_GVQ_BF16);
}

/* Prefill FFN input as BF16 rows (the norm's values are BF16 either way)
 * when every reader takes them: the router GEMM, the dense or shared
 * expert's q4p and the routed E4M3 quantization read half the bytes.
 * DS4_LING31_NORM_BF16=0 keeps F32 rows. */
static ds4_gvq_rows l31_ffn_rows(ds4_ling31_graph *g, const ds4_model *m, const ds4_layer_weights *l,
        uint32_t il, uint32_t rows) {
    const bool dense = il < LING31_DENSE;
    const uint32_t gate = ling31_index(m, dense ? l->ffn_gate : l->ffn_gate_shexp);
    const uint32_t up = ling31_index(m, dense ? l->ffn_up : l->ffn_up_shexp);
    return g->norm_bf16 && g->fused && ds4_gpu_gvq_bf16_input(g->gvq, gate, rows) &&
        ds4_gpu_gvq_bf16_input(g->gvq, up, rows) ? DS4_GVQ_ROWS_BF16 : DS4_GVQ_ROWS_F32;
}

/* FFN output rows in ffn_out as `out_rows` says, or, where a `sink` is given
 * and the chunk can take it, straight into the residual and the next norm. */
static bool l31_ffn(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        uint32_t il, uint32_t rows, ds4_gvq_rows in_rows, const ds4_l31_moe_sink *sink, ds4_gvq_rows *out_rows, bool *sunk) {
    const ds4_layer_weights *l = &w->layer[il];
    if (il < LING31_DENSE) {
        return l31_mlp(g, m, g->ffn_out, l->ffn_gate, l->ffn_up, l->ffn_down, rows, INFINITY, in_rows, out_rows);
    }
    *out_rows = DS4_GVQ_ROWS_F32;
    ds4_gvq_rows shared = sink && ds4_gpu_l31_moe_sinks(g->moe, rows) ? DS4_GVQ_ROWS_BF16 : DS4_GVQ_ROWS_F32;
    // FP32 router logits (BF16 weights widened), grouped sigmoid top-8; the
    // shared expert runs first so the routed reduce adds it in its pass.
    // norm rows are BF16 values, so prefill takes TF32 tensor cores (4096
    // rows: 1.43 -> 0.66 ms), or BF16 ones on BF16 rows (0.36 ms).
    // DS4_LING31_ROUTER_TF32=0 keeps F32 SIMT on F32 rows.
    const uint32_t router = ling31_index(m, l->ffn_gate_inp);
    const bool logits = in_rows == DS4_GVQ_ROWS_BF16
        ? ds4_gpu_gvq_linear_rows_f32(g->gvq, g->router, router, g->norm, rows) != 0
        : l31_mm(g, m, g->router, l->ffn_gate_inp, g->norm, rows, g->router_tf32 ? DS4_GVQ_TF32 : DS4_GVQ_F32);
    if (!logits ||
        !ds4_gpu_l31_router(g->selected, g->route_weights, g->router, m->map, m->size,
            l->ffn_exp_probs_b->abs_offset, rows, DS4_EXPERT_WEIGHT_SCALE, g->route_mode) ||
        !l31_mlp(g, m, g->attn_out, l->ffn_gate_shexp, l->ffn_up_shexp, l->ffn_down_shexp, rows,
            ling31_clamp(il, true), in_rows, &shared)) { return false; }
    *sunk = shared == DS4_GVQ_ROWS_BF16;
    return *sunk
        ? ds4_gpu_l31_moe_residual(g->moe, sink, g->norm, in_rows, g->selected, g->route_weights, g->matrices[il],
            rows, ling31_clamp(il, false), g->attn_out) != 0
        : ds4_gpu_l31_moe(g->moe, g->ffn_out, g->norm, in_rows, g->selected, g->route_weights, g->matrices[il],
            rows, ling31_clamp(il, false), g->attn_out) != 0;
}

/* Prefill attention input of layer il as BF16 rows when its projections
 * take them: KDA's joined q4p group and BF16 beta on the fused chunk path,
 * MLA's q_a/kv_a pair and BF16 head gate. Deterministic, so the writer (the
 * previous residual) and the reader agree. */
static ds4_gvq_rows l31_attn_rows(ds4_ling31_graph *g, const ds4_model *m, const ds4_layer_weights *l,
        uint32_t il, uint32_t rows) {
    if (!g->norm_bf16 || !g->fused) { return DS4_GVQ_ROWS_F32; }
    bool ok;
    if (ds4_ling31_layer_is_mla(il)) {
        ok = l->attn_gate->type == DS4_TENSOR_BF16 &&
            ds4_gpu_gvq_bf16_input(g->gvq, ling31_index(m, l->attn_q_a), rows) &&
            ds4_gpu_gvq_bf16_input(g->gvq, ling31_index(m, l->attn_kv_a_mqa), rows);
    } else {
        const ds4_tensor *const ws[] = {l->kda_q, l->kda_k, l->kda_v, l->kda_g_a, l->kda_f_a};
        ok = l->kda_g_a->type == DS4_TENSOR_Q4_K && l->kda_f_a->type == DS4_TENSOR_Q4_K && g->qkv_bf16 &&
            l->kda_beta->type == DS4_TENSOR_BF16 && !g->mtp_capture && ds4_gpu_gvq_kda_fused(g->gvq, rows);
        for (uint32_t i = 0; ok && i < 5u; i++) { ok = ds4_gpu_gvq_bf16_input(g->gvq, ling31_index(m, ws[i]), rows); }
    }
    return ok ? DS4_GVQ_ROWS_BF16 : DS4_GVQ_ROWS_F32;
}

/* Layer il over norm = attn_norm(cur) in `attn_rows`. Each residual also
 * writes the RMS norm its successor reads: ffn_norm, then `next` (the next
 * layer's attn_norm; NULL leaves the plain residual for the head). */
static bool l31_block(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        uint32_t il, uint32_t rows, uint32_t pos, const ds4_tensor *next, ds4_gvq_rows attn_rows,
        ds4_l31_residual residual) {
    const ds4_layer_weights *l = &w->layer[il];
    const ds4_gvq_rows ffn_rows = l31_ffn_rows(g, m, l, il, rows);
    const ds4_l31_residual after = residual == DS4_L31_RES_F32 ? DS4_L31_RES_F32 : DS4_L31_RES_BF16;
    const ds4_gvq_rows next_rows = next ? l31_attn_rows(g, m, &w->layer[il + 1u], il + 1u, rows) : DS4_GVQ_ROWS_F32;
    // Branch rows between a chunk's kernels are BF16 where both sides take
    // them, and a routed FFN joins its residual (DS4_LING33_FOLD=0: F32 rows).
    const bool fold = residual != DS4_L31_RES_F32 && next && g->fold;
    const ds4_l31_moe_sink sink = {g->cur, g->norm, next_rows, next ? ling31_index(m, next) : 0u, DS4_RMS_EPS};
    ds4_gvq_rows attn_out = fold ? DS4_GVQ_ROWS_BF16 : DS4_GVQ_ROWS_F32, ffn_out = attn_out;
    bool sunk = false;
    const bool ok = (ds4_ling31_layer_is_mla(il) ? l31_mla(g, m, l, il, rows, pos, attn_rows, &attn_out)
                                                 : l31_kda(g, m, l, il, rows, attn_rows, &attn_out)) &&
        l31_residual_norm(g, m, g->attn_out, attn_out, l->ffn_norm, rows, ffn_rows, residual) &&
        l31_ffn(g, m, w, il, rows, ffn_rows, fold ? &sink : NULL, &ffn_out, &sunk) &&
        (sunk || (next ? l31_residual_norm(g, m, g->ffn_out, ffn_out, next, rows, next_rows, after)
              : residual == DS4_L31_RES_F32 ? l31_residual(g->cur, g->ffn_out, rows)
              : ds4_gpu_l31_residual_unpack(g->cur, g->ffn_out, rows, L31_EMBD) != 0));
    if (!ok) { fprintf(stderr, "ds4: Ling-3.1 layer %u failed (rows=%u pos=%u)\n", il, rows, pos); }
    return ok;
}

static bool l31_layer(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        uint32_t il, uint32_t rows, uint32_t pos) {
    return l31_norm(g, m, g->norm, g->cur, w->layer[il].attn_norm, rows, L31_EMBD) &&
        l31_block(g, m, w, il, rows, pos, NULL, DS4_GVQ_ROWS_F32, DS4_L31_RES_F32);
}

// The 72 trunk layers over the embedded rows in cur.
static bool l31_trunk(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        uint32_t rows, uint32_t pos) {
    if (!l33_kv_begin(&g->kv, rows, pos)) { return false; }
    if (!l31_norm(g, m, g->norm, g->cur, w->layer[0].attn_norm, rows, L31_EMBD)) { return false; }
    ds4_gvq_rows attn = DS4_GVQ_ROWS_F32;
    const uint32_t compact_min_rows = 64u; // Decode and verify keep F32 rows.
    const bool compact = g->fused && g->residual_bf16 && rows >= compact_min_rows;
    for (uint32_t il = 0; il < LING31_LAYERS; il++) {
        const ds4_tensor *next = il + 1u < LING31_LAYERS ? w->layer[il + 1u].attn_norm : NULL;
        const ds4_l31_residual residual = !compact ? DS4_L31_RES_F32
            : il == 0u ? DS4_L31_RES_PACK : DS4_L31_RES_BF16;
        if (!l31_block(g, m, w, il, rows, pos, next, attn, residual) ||
            !l33_tap(g, il, rows, compact && next ? DS4_GVQ_ROWS_BF16 : DS4_GVQ_ROWS_F32)) { return false; }
        // The rows the block's last residual wrote for layer il + 1.
        attn = next ? l31_attn_rows(g, m, &w->layer[il + 1u], il + 1u, rows) : DS4_GVQ_ROWS_F32;
    }
    return true;
}

/* M-RoPE (t, h, w) of rows pos..pos+rows-1 into `out` (HF get_rope_index):
 *
 *   text        t = h = w = p, then p += 1
 *   media span  over its merged grid of gh x gw rows
 *     Ling-3.2  t = b, h = b + y, w = b + x, then p = b + max(gh, gw)
 *     Ling-3.3  t = b, h = b + y - (gh - 1) / 2, w = b + x - (gw - 1) / 2,
 *               then p = b + 1: ids of a tall span near the start go negative
 *
 * so a row's position is its index less the rows every earlier span saved. */
static void l31_positions(const ds4_ling31_graph *g, int32_t *out, uint32_t rows, uint32_t pos) {
    const bool centered = ling31_is_33();
    const ds4_l32_media *media = &g->media;
    uint32_t shift = 0u, s = 0u;
    for (uint32_t r = pos; r < pos + rows; r++) {
        while (s < media->count && r >= media->spans[s].position + media->spans[s].rows) {
            const ds4_ling3vl_image_span *done = &media->spans[s++];
            const uint32_t advance = centered ? 1u : (done->grid_h > done->grid_w ? done->grid_h : done->grid_w) / 2u;
            shift += done->rows - advance;
        }
        int32_t *p = out + 3u * (r - pos);
        if (s < media->count && r >= media->spans[s].position) {
            const ds4_ling3vl_image_span *span = &media->spans[s];
            const uint32_t k = r - span->position, gw = span->grid_w / 2u;
            const int32_t base = (int32_t)(span->position - shift);
            p[0] = base;
            p[1] = base + (int32_t)(k / gw) - (centered ? (int32_t)(span->grid_h / 2u - 1u) / 2 : 0);
            p[2] = base + (int32_t)(k % gw) - (centered ? (int32_t)(gw - 1u) / 2 : 0);
            continue;
        }
        p[0] = p[1] = p[2] = (int32_t)(r - shift);
    }
}

/* Projected rows over the placeholder embeddings this chunk just wrote. */
static bool l31_media_apply(ds4_ling31_graph *g, uint32_t rows, uint32_t pos) {
    const ds4_l32_media *media = &g->media;
    for (uint32_t i = 0; i < media->count; i++) {
        const ds4_ling3vl_image_span *s = &media->spans[i];
        const uint32_t start = pos > s->position ? pos : s->position;
        const uint32_t stop = pos + rows < s->position + s->rows ? pos + rows : s->position + s->rows;
        if (start >= stop) { continue; }
        // A span row without its features would prefill a placeholder embedding.
        const uint64_t count = (uint64_t)(stop - start) * L31_EMBD;
        ds4_gpu_tensor *to = ds4_gpu_tensor_view(g->cur, (uint64_t)(start - pos) * L31_EMBD * sizeof(float),
            count * sizeof(float));
        const bool ok = to && media->features &&
            ds4_gpu_l33_widen(to, media->features, (uint64_t)(s->feature + start - s->position) * L31_EMBD, count);
        ds4_gpu_tensor_free(to);
        if (!ok) { return false; }
    }
    return true;
}

static bool l31_embed(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        const int *tokens, uint32_t rows, uint32_t pos) {
    l31_positions(g, g->host_positions, rows, pos);
    if (pos % DS4_L33_POOL) { l31_positions(g, g->carried, 1u, pos - pos % DS4_L33_POOL); }
    if (!ds4_gpu_tensor_write(g->token, 0u, tokens, (uint64_t)rows * sizeof(int32_t)) ||
        !ds4_gpu_tensor_write(g->positions, 0u, g->host_positions, (uint64_t)rows * 3u * sizeof(int32_t))) {
        return false;
    }
    if (g->host_embed) {
        const uint16_t *table = (const uint16_t *)(m->map + w->token_embd->abs_offset);
        // SSD rows: a cold 2,048-row chunk waited 50-220 ms on single faults.
        if (g->embed_prefetch) { ds4_prefetch_rows(table, L31_EMBD * sizeof(uint16_t), DS4_N_VOCAB, tokens, rows); }
        for (uint32_t r = 0; r < rows; r++) {
            if (tokens[r] < 0 || (uint32_t)tokens[r] >= DS4_N_VOCAB) { return false; }
            const uint16_t *row = table + (uint64_t)tokens[r] * L31_EMBD;
            for (uint32_t c = 0; c < L31_EMBD; c++) {
                const uint32_t bits = (uint32_t)row[c] << 16;
                memcpy(&g->host_embed[(uint64_t)r * L31_EMBD + c], &bits, sizeof(bits));
            }
        }
        return ds4_gpu_tensor_write(g->cur, 0u, g->host_embed, (uint64_t)rows * L31_EMBD * sizeof(float));
    }
    return ds4_gpu_embed_tokens_quant_tensor(g->cur, g->token, m->map, m->size, w->token_embd->abs_offset,
            w->token_embd->type, (uint32_t)w->token_embd->dim[1], rows, L31_EMBD);
}

// Final norm and head of `row`; last_hidden keeps the post-norm row (the
// MTP predictor's input, vLLM bailing_moe_v3_mtp.py previous_hidden_states).
static bool l31_head(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w, uint32_t row,
        bool logits) {
    const uint64_t bytes = (uint64_t)L31_EMBD * sizeof(float);
    ds4_gpu_tensor *cur = ds4_gpu_tensor_view(g->cur, (uint64_t)row * bytes, bytes);
    ds4_gpu_tensor *norm = ds4_gpu_tensor_view(g->norm, 0u, bytes);
    const bool ok = cur && norm && l31_norm(g, m, norm, cur, w->output_norm, 1u, L31_EMBD) &&
        ds4_gpu_gvq_copy(g->last_hidden, 0u, norm, 0u, bytes, 1u) &&
        (!logits || l31_logits(g, m, w, g->logits, norm, 1u));
    ds4_gpu_tensor_free(norm);
    ds4_gpu_tensor_free(cur);
    return ok;
}

#include "ds4_ling31_mtp.inc"
#include "ds4_ling33_draft.inc"

static bool ling31_forward(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        const int *tokens, uint32_t rows, uint32_t pos, ling31_head_mode head) {
    if (g->failed || !g->ready || !rows || rows > g->row_cap || pos != g->position ||
        pos > g->ctx_cap || rows > g->ctx_cap - pos) { return false; }
    for (uint32_t i = 0; i < rows; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= DS4_N_VOCAB) { return false; }
    }
    /* A failed enqueue leaves partially written KV and recurrent state; the
     * session must reset before another forward. */
    g->failed = true;
    if (!l31_embed(g, m, w, tokens, rows, pos) || !l31_media_apply(g, rows, pos) ||
        !l31_trunk(g, m, w, rows, pos)) { return false; }
    const bool logits = head == LING31_HEAD_LAST;
    if (!(g->mtp_drafts && !g->dspark.gpu ? l31_mtp_head(g, m, w, tokens, rows, pos, logits)
            : l33_context(g, m, w, rows, pos) && l31_head(g, m, w, rows - 1u, logits))) { return false; }
    g->position = pos + rows;
    g->failed = false;
    return true;
}
#else
// Ling-3.1 is CUDA-only; Metal keeps linkage and refuses the graph.
static bool ling31_graph_alloc(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        uint32_t ctx, uint32_t cap, uint32_t drafts) {
    (void)g; (void)m; (void)w; (void)ctx; (void)cap; (void)drafts;
    return false;
}

static bool ling31_forward(ds4_ling31_graph *g, const ds4_model *m, const ds4_weights *w,
        const int *tokens, uint32_t rows, uint32_t pos, ling31_head_mode head) {
    (void)g; (void)m; (void)w; (void)tokens; (void)rows; (void)pos; (void)head;
    return false;
}

static bool ling31_graph_bank(ds4_ling31_graph *g, const ds4_ling31_graph *owner) {
    (void)g; (void)owner;
    return false;
}

static bool ling31_state_home(ds4_ling31_graph *g) { return g != NULL; }

static bool l33_kv_rewind(l33_kv *kv, uint32_t keep) {
    (void)keep;
    return !kv->ring;
}
#endif
