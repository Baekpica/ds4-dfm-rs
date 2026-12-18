#ifndef DS4_NEMOCHONK_H
#define DS4_NEMOCHONK_H
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>

/* mistralai/NemoChonk-Flash-422B-A24B-Preview @ 418b84aa. 92 sublayers over
 * three residual streams; `layers.N.` holds sublayer N's mixer or dense FFN
 * and, when sublayer N + 1 is a MoE, that MoE:
 *
 *   M  GDP mixer      *  DSA mixer      E  MoE      -  dense FFN            */
#define NEMO_PATTERN "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
enum {
    NEMO_VERIFY = 4, // first token and up to three recursive predictions
    NEMO_DRAFT_KV = 512 * 2,
    NEMO_SUBLAYERS = 92,
    NEMO_ALL = NEMO_SUBLAYERS + 1, // the MTP block binds as layer 92
    NEMO_H = 5632,
    NEMO_IMG = 10, NEMO_BREAK = 12, NEMO_END = 13,
    NEMO_VIT_LAYERS = 30, NEMO_GRID = 110, NEMO_PATCH = 588,
    NEMO_VOCAB = 262144,
    NEMO_CTX = 1048576,
    NEMO_HOT = 524288, // default newest K/V rows kept per DSA layer; older rows spill to SSD
    NEMO_EXPERTS = 512,
    NEMO_USED = 10,
    NEMO_GDP = 40,
    NEMO_DSA = 12,
    NEMO_TOPK = 2048,
    NEMO_KEY = 132,
    NEMO_KV = 528,
    NEMO_GDP_IN = 28160, // q 5120 | k 15360 | v 7680
    NEMO_GDP_FLOATS = 40 * 64 * 128 + 3 * NEMO_GDP_IN, // state and the conv's three-row tail
    NEMO_DEFAULT_CHUNK = 4096,
    NEMO_MAX_CHUNK = 4096,
    NEMO_Q8_0 = 8,
    NEMO_Q4_K = 12,
    NEMO_GVQ1 = 0x47565138,
    NEMO_GVR8 = 0x47565238
};

/* Workspace bytes per chunk row. `big` is reused by each sublayer: the GDP
 * projections, DSA's query, output and cache rows, a dense FFN's middle, or
 * the routed experts' BF16 w1 rows (10 x 7168). */
#define NEMO_ROW_BYTES(X) \
    X(st, 3 * NEMO_H * 2) X(x, NEMO_H * 4) X(xb, NEMO_H * 2) X(big, 10 * 7168 * 2) X(prep, NEMO_GDP_IN * 4) \
    X(o, 2560 * 4) X(update, NEMO_H * 4) X(gates, 160 * 4) X(logit, NEMO_EXPERTS * 4) X(latent, 1536 * 4) \
    X(latent8, 1536 + 12 * 4) X(mid8, 10 * 7168 + 10 * 56 * 4) X(down, 10 * 1536 * 2) X(ids, NEMO_USED * 4) \
    X(weights, NEMO_USED * 4) X(tokens, NEMO_USED * 4) X(inverse, NEMO_USED * 4) X(selected, NEMO_TOPK * 4) \
    X(icodes, 8 * 128) X(iwq, 8 * 4) X(q4p, 22528 * 2 + 256)
#define NEMO_COUNT(field, bytes) + (bytes)
enum { NEMO_ROW = 0 NEMO_ROW_BYTES(NEMO_COUNT) };
#undef NEMO_COUNT
#define NEMO_SIZE(field, bytes) NEMO_ROW_##field = (bytes),
enum { NEMO_ROW_BYTES(NEMO_SIZE) };
#undef NEMO_SIZE
enum {
    NEMO_ROW_FIELDS = 21,
    NEMO_ATT_ROWS = 64, // queries per attention tile
    NEMO_ATT_ROW = 2 * NEMO_TOPK * 256 * 2 + 32 * NEMO_TOPK * 6, // K and V tiles, scores, probabilities
    NEMO_SCORE_BYTES = 64 << 20,
    NEMO_PICK_ROWS = 128,   // appends this wide select through a sampled floor
    NEMO_PICK_KEYS = 32768, // once the context holds this many keys
    NEMO_ITEM = 48
};

/* DS4_NEMOCHONK_KV_RESIDENT_ROWS: newest K/V rows a DSA layer keeps in memory
 * (6,336 bytes a row over 12 layers). Index selection reaches the whole
 * history, so a spilled row costs a file read wherever it is chosen. */
static inline uint32_t nemo_hot_rows(uint32_t ctx) {
    const char *value = getenv("DS4_NEMOCHONK_KV_RESIDENT_ROWS");
    char *end = NULL;
    const unsigned long parsed = value ? strtoul(value, &end, 10) : 0;
    const bool valid = value && *value && !*end && parsed >= NEMO_MAX_CHUNK && parsed <= NEMO_CTX;
    const uint32_t rows = valid ? (uint32_t)parsed : NEMO_HOT;
    return ctx < rows ? ctx : rows;
}

static inline uint64_t nemo_att_bytes(uint32_t cap) {
    return (uint64_t)(cap < NEMO_ATT_ROWS ? cap : NEMO_ATT_ROWS) * NEMO_ATT_ROW;
}
static inline uint64_t nemo_score_bytes(uint32_t ctx) {
    const uint64_t row = (uint64_t)ctx * sizeof(float);
    return row > NEMO_SCORE_BYTES ? row : NEMO_SCORE_BYTES;
}
static inline uint64_t nemo_item_bytes(uint32_t cap) {
    return 2 * ((uint64_t)NEMO_EXPERTS + (uint64_t)cap * NEMO_USED / 64 + 1) * NEMO_ITEM + 64;
}
// Row fields start on 64-byte boundaries.
static inline uint64_t nemo_work_bytes(uint32_t cap) {
    return (uint64_t)cap * NEMO_ROW + NEMO_ROW_FIELDS * 64;
}
// A narrow call reads back the spilled rows its tile selected.
static inline uint64_t nemo_cold_tile(uint32_t cap) {
    return (uint64_t)(cap < NEMO_ATT_ROWS ? cap : NEMO_ATT_ROWS) * NEMO_TOPK * NEMO_KV;
}
// A wide append stages one layer's whole spill instead (see nemo_stage_cold).
static inline uint64_t nemo_cold_bytes(uint32_t ctx, uint32_t cap) {
    const uint64_t spill = (uint64_t)(ctx - nemo_hot_rows(ctx)) * NEMO_KV, tile = nemo_cold_tile(cap);
    return !spill ? 0 : spill > tile ? spill : tile;
}
static inline uint64_t nemo_scratch_bytes(uint32_t ctx, uint32_t cap) {
    return nemo_work_bytes(cap) + nemo_att_bytes(cap) + nemo_score_bytes(ctx) + nemo_item_bytes(cap) +
           nemo_cold_bytes(ctx, cap) + (uint64_t)cap * NEMO_H * 2 + NEMO_VOCAB * sizeof(float);
}
static inline uint64_t nemo_gdp_bytes(void) {
    return (uint64_t)NEMO_GDP * NEMO_GDP_FLOATS * sizeof(float);
}
// A draft-enabled GDP slab ends with the last normalized hidden row.
static inline uint64_t nemo_draft_state(void) {
    return nemo_gdp_bytes() + NEMO_H * sizeof(float);
}
static inline uint64_t nemo_draft_bytes(uint32_t ctx) {
    return (uint64_t)ctx * (NEMO_DRAFT_KV + NEMO_KEY) + NEMO_H * sizeof(float) +
           (NEMO_VERIFY - 1) * (nemo_draft_state() + NEMO_VOCAB * sizeof(float));
}
static inline uint64_t nemo_cache_bytes(uint32_t ctx) {
    return (uint64_t)NEMO_DSA * ((uint64_t)ctx * NEMO_KEY + (uint64_t)nemo_hot_rows(ctx) * NEMO_KV) + nemo_gdp_bytes();
}

#define NEMO_MIXER(X)                                                                                                  \
    X(an, "attention_norm.weight", 30u, 11264u)                                                                        \
    X(ar, "attention_connection.reader.read_logit", 30u, 6u)                                                           \
    X(aw, "attention_connection.writer.write_logit", 30u, 6u)                                                          \
    X(ak, "attention_connection.writer.discount.retention_logit", 30u, 6u)
#define NEMO_GDP_SPANS(X)                                                                                              \
    X(gq, "attention.wq.weight", 12u, 16220160u)                                                                       \
    X(gk, "attention.wk.weight", 12u, 48660480u)                                                                       \
    X(gv, "attention.wv.weight", 12u, 24330240u)                                                                       \
    X(gg, "attention.wo_gate.weight", 12u, 8110080u)                                                                   \
    X(go, "attention.wo.weight", 12u, 8110080u)                                                                        \
    X(gd, "attention.w_decay.weight", 30u, 450560u)                                                                    \
    X(gb, "attention.w_beta.weight", 30u, 1351680u)                                                                    \
    X(cq, "attention.q_conv1d.weight", 30u, 40960u)                                                                    \
    X(ck, "attention.k_conv1d.weight", 30u, 122880u)                                                                   \
    X(cv, "attention.v_conv1d.weight", 30u, 61440u)                                                                    \
    X(ga, "attention.decay.A_log", 30u, 80u)                                                                           \
    X(gt, "attention.decay.dt_bias", 30u, 80u)                                                                         \
    X(gn, "attention.o_norm.weight", 30u, 5120u)
#define NEMO_DSA_SPANS(X)                                                                                              \
    X(dq, "attention.wq.weight", 12u, 25952256u)                                                                       \
    X(dout, "attention.wo.weight", 12u, 25952256u)                                                                     \
    X(dk, "attention.wk.weight", 30u, 2883584u)                                                                        \
    X(dv, "attention.wv.weight", 30u, 2883584u)                                                                        \
    X(ik, "attention.indexer.wk.weight", 30u, 1441792u)                                                                \
    X(iw, "attention.indexer.weights_proj.weight", 30u, 90112u)                                                        \
    X(iq, "attention.indexer.wq_b.weight", 8u, 6127616u)                                                               \
    X(kw, "attention.indexer.k_norm.weight", 30u, 256u)                                                                \
    X(kb, "attention.indexer.k_norm.bias", 30u, 256u)                                                                  \
    X(qw, "attention.indexer.q_input_norm.weight", 30u, 11264u)                                                        \
    X(qb, "attention.indexer.q_input_norm.bias", 30u, 11264u)
#define NEMO_FFN(X)                                                                                                    \
    X(fn, "ffn_norm.weight", 30u, 11264u)                                                                              \
    X(fr, "ffn_connection.reader.read_logit", 30u, 6u)                                                                 \
    X(fw, "ffn_connection.writer.write_logit", 30u, 6u)                                                                \
    X(fk, "ffn_connection.writer.discount.retention_logit", 30u, 6u)
#define NEMO_DENSE(X)                                                                                                  \
    X(w1, "ffn.ffn.w1.weight", 12u, 71368704u)                                                                         \
    X(w2, "ffn.ffn.w2.weight", 12u, 71368704u)
#define NEMO_SHORTCUT(X)                                                                                               \
    X(sn, "shortcut_moe_pre_norm.weight", 30u, 11264u)                                                                 \
    X(sr, "shortcut_moe_reader.read_logit", 30u, 6u)
#define NEMO_MOE(X)                                                                                                    \
    X(gate, "gate.weight", 30u, 5767168u)                                                                              \
    X(bias, "router_biases", 0u, 2048u)                                                                                \
    X(down, "routed_expert_down_proj.weight", 12u, 4866048u)                                                           \
    X(up, "routed_expert_up_proj.weight", 12u, 4866048u)                                                               \
    X(rn, "routed_expert_norm.weight", 30u, 3072u)                                                                     \
    X(s1, "shared_experts.w1.weight", 12u, 22708224u)                                                                  \
    X(s2, "shared_experts.w2.weight", 12u, 22708224u)                                                                  \
    X(book, "vq_codebook", 0x47564342u, 65536u)
// The 12 R13+8 layers add the residual book and one GVR8 tensor per expert matrix.
#define NEMO_RESIDUAL(X) X(resbook, "vq_codebook_residual", 0x47564342u, 2048u)

typedef struct {
    uint64_t offset, bytes;
    uint32_t type;
} nemo_span;
typedef struct {
#define NEMO_SPAN(f, name, type, bytes) nemo_span f;
    NEMO_MIXER(NEMO_SPAN)
    NEMO_GDP_SPANS(NEMO_SPAN)
    NEMO_DSA_SPANS(NEMO_SPAN)
    NEMO_FFN(NEMO_SPAN)
    NEMO_DENSE(NEMO_SPAN)
    NEMO_SHORTCUT(NEMO_SPAN)
    NEMO_MOE(NEMO_SPAN)
    NEMO_RESIDUAL(NEMO_SPAN)
#undef NEMO_SPAN
    nemo_span expert[NEMO_EXPERTS][4]; // w1, w2 and their residuals
} nemo_layer;

typedef struct {
    const uint16_t *an, *q, *k, *v, *o, *fn, *w1, *w2, *w3;
} nemo_vit_layer;

typedef struct {
    const uint16_t *patch, *pre, *post, *merge, *in, *out;
    nemo_vit_layer layer[NEMO_VIT_LAYERS];
} nemo_vision;

typedef struct nemo_gpu_weights nemo_gpu_weights;
typedef struct ds4_gpu_tensor ds4_gpu_tensor;

typedef struct nemo_gpu_graph {
    ds4_gpu_tensor *keys, *pool, *gdp, *work, *att, *scores, *items, *embed, *logits, *cold;
    ds4_gpu_tensor *draft_keys, *draft_kv, *cuts;
    int trial[NEMO_VERIFY];
    unsigned trial_n;
    uint16_t *host_embed;
    uint8_t *host_cold;
    uint32_t *host_selected;
    uint32_t ctx, hot, cap, position;
    int fd;
    const uint16_t *pixels; // borrowed projected rows during image prefill
    uint32_t remaining;
    bool media, borrowed;
} nemo_gpu_graph;

typedef struct {
    nemo_layer layer[NEMO_ALL];
    nemo_span norm, output, readout, mtp_linear, mtp_norm, mtp_norm_e, mtp_norm_h;
    nemo_gpu_weights *device;
    bool valid, mtp;
} nemo_weights;

static inline char nemo_kind(unsigned sublayer) {
    return sublayer < NEMO_SUBLAYERS ? NEMO_PATTERN[sublayer] : '*';
}
static inline bool nemo_has_moe(unsigned layer) {
    return layer == NEMO_SUBLAYERS || (layer + 1 < NEMO_SUBLAYERS && NEMO_PATTERN[layer + 1] == 'E');
}

#ifdef __cplusplus
extern "C" {
#endif
bool ds4_gpu_nemo_vision(const nemo_vision *w, const float *patches, unsigned rows, unsigned cols, uint16_t *out);
nemo_gpu_weights *ds4_gpu_nemochonk_bind(const void *map, uint64_t size, const nemo_weights *host);
void ds4_gpu_nemochonk_unbind(nemo_gpu_weights *w);
nemo_gpu_graph *ds4_gpu_nemochonk_create(uint32_t ctx, uint32_t cap, const char *scratch_dir,
                                          const nemo_gpu_graph *owner, const nemo_weights *weights);
bool ds4_gpu_nemo_draft(nemo_gpu_graph *g, const nemo_gpu_weights *w, const uint16_t *embed,
                        int *tokens, unsigned n);
void ds4_gpu_nemochonk_free(nemo_gpu_graph *g);
// Appends `rows` positions at g->position; `logits` receives the last row's.
bool ds4_gpu_nemochonk_rows(nemo_gpu_graph *g, const nemo_gpu_weights *w, const int *ids, uint32_t rows,
                            const uint16_t *embedding, float *logits);
// Cuts the DSA caches back to `keep` rows; the caller restores the GDP state (g->gdp) of that row.
#ifdef __APPLE__
/* Metal rejects graph creation. Shared checkpoint code still links these hooks. */
static inline bool ds4_gpu_nemochonk_rewind(nemo_gpu_graph *g, uint32_t keep) {
    (void)g; (void)keep;
    return false;
}
static inline void ds4_gpu_nemochonk_reset(nemo_gpu_graph *g) { (void)g; }
#else
bool ds4_gpu_nemochonk_rewind(nemo_gpu_graph *g, uint32_t keep);
void ds4_gpu_nemochonk_reset(nemo_gpu_graph *g);
#endif
#ifdef __cplusplus
}
#endif
#endif
