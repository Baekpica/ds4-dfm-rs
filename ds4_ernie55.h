#ifndef DS4_ERNIE55_H
#define DS4_ERNIE55_H
#include <stdbool.h>
#include <stdint.h>
typedef struct ds4_gpu_tensor ds4_gpu_tensor;

// GGUF names are resolved once at open, before the GPU receives the pointer plan.
#define ERNIE55_LAYER_WEIGHTS(X)                                                                               \
    X(attn_norm, "input_layernorm.weight")                                                                     \
    X(ff_post, "mlp_hyper_connection.alpha_post")                                                              \
    X(ff_pre, "mlp_hyper_connection.alpha_pre")                                                                \
    X(ff_res, "mlp_hyper_connection.alpha_res")                                                                \
    X(ff_bias, "mlp_hyper_connection.bias")                                                                    \
    X(ff_mix, "mlp_hyper_connection.mapping_proj.weight")                                                      \
    X(ffn_norm, "post_attention_layernorm.weight")                                                             \
    X(att_post, "self_attention_hyper_connection.alpha_post")                                                  \
    X(att_pre, "self_attention_hyper_connection.alpha_pre")                                                    \
    X(att_res, "self_attention_hyper_connection.alpha_res")                                                    \
    X(att_bias, "self_attention_hyper_connection.bias")                                                        \
    X(att_mix, "self_attention_hyper_connection.mapping_proj.weight")                                          \
    X(vha_u, "self_attn.vha_postmix_U")                                                                        \
    X(vha_v, "self_attn.vha_postmix_V")                                                                        \
    X(sink, "self_attn.core_attention.attn_sink")                                                              \
    X(gate, "self_attn.gate_proj.weight")                                                                      \
    X(kv_norm, "self_attn.kv_layernorm.weight")                                                                \
    X(kv, "self_attn.linear_kv_proj.weight")                                                                   \
    X(wo_a, "self_attn.linear_o_group_proj")                                                                   \
    X(q_down, "self_attn.linear_q_down_proj.weight")                                                           \
    X(q_up, "self_attn.linear_q_up_proj.weight")                                                               \
    X(wo, "self_attn.o_proj.weight")                                                                           \
    X(q_norm, "self_attn.q_layernorm.weight")                                                                  \
    X(ape, "self_attn.core_attention.compressor.ape")                                                          \
    X(cmp_gate, "self_attn.core_attention.compressor.linear_wgate.weight")                                     \
    X(cmp_kv, "self_attn.core_attention.compressor.linear_wkv.weight")                                         \
    X(cmp_norm, "self_attn.core_attention.compressor.norm.weight")                                             \
    X(idx_bias, "self_attn.core_attention.indexer.flashindexer_bias")                                          \
    X(idx_norm_bias, "self_attn.core_attention.indexer.k_norm.bias")                                           \
    X(idx_norm, "self_attn.core_attention.indexer.k_norm.weight")                                              \
    X(idx_gate, "self_attn.core_attention.indexer.linear_gate.weight")                                         \
    X(idx_weights, "self_attn.core_attention.indexer.weights_proj.weight")                                     \
    X(idx_k, "self_attn.core_attention.indexer.wk.weight")                                                     \
    X(idx_q, "self_attn.core_attention.indexer.wq_b.weight")                                                   \
    X(mla_sink, "self_attn.core_attention.softmax_offset")                                                     \
    X(mla_kv_norm, "self_attn.kv_a_layernorm.weight")                                                          \
    X(mla_kv_a, "self_attn.kv_a_proj_with_mqa.weight")                                                         \
    X(mla_kv_b, "self_attn.kv_b_proj.weight")                                                                  \
    X(mla_q_norm, "self_attn.q_a_layernorm.weight")                                                            \
    X(mla_q_a, "self_attn.q_a_proj.weight")                                                                    \
    X(mla_q_b, "self_attn.q_b_proj.weight")                                                                    \
    X(dense_down, "mlp.down_proj.weight")                                                                      \
    X(dense_gate, "mlp.gate_proj.weight")                                                                      \
    X(dense_up, "mlp.up_proj.weight")                                                                          \
    X(bias, "block_sparse_moe.e_score_correction_bias")                                                        \
    X(fc1, "block_sparse_moe.fc1_latent_proj.weight")                                                          \
    X(fc2, "block_sparse_moe.fc2_latent_proj.weight")                                                          \
    X(scale, "block_sparse_moe.gate.routed_scaling_factor_param")                                              \
    X(router0, "block_sparse_moe.gate.weight")                                                                 \
    X(router1, "block_sparse_moe.gate.weight_1")                                                               \
    X(lat_norm, "block_sparse_moe.latent_norm.weight")                                                         \
    X(sh_gate, "block_sparse_moe.shared_experts.w1.weight")                                                    \
    X(sh_down, "block_sparse_moe.shared_experts.w2.weight")                                                    \
    X(sh_up, "block_sparse_moe.shared_experts.w3.weight")                                                      \
    X(book, "block_sparse_moe.vq_codebook")                                                                    \
    X(book8, "block_sparse_moe.vq_codebook_residual")
#define ERNIE55_HEAD_WEIGHTS(X)                                                                                \
    X(lm, "lm_head.weight")                                                                                    \
    X(mm_range, "model.lm_head.multimax_ranges")                                                               \
    X(mm_ts, "model.lm_head.multimax_ts")                                                                      \
    X(head_bias, "model.mhc_contract.hc_head_base")                                                            \
    X(head_mix, "model.mhc_contract.hc_head_fn")                                                               \
    X(head_scale, "model.mhc_contract.hc_head_scale")                                                          \
    X(final_norm, "model.norm.weight")                                                                         \
    X(confidence, "model.mtp.confidence_head.projection.weight")                                               \
    X(feature_norm, "model.mtp.feature_norm.weight")                                                           \
    X(feature, "model.mtp.feature_projection.weight")                                                          \
    X(markov1, "model.mtp.markov_head.markov_w1.weight")                                                       \
    X(markov2, "model.mtp.markov_head.markov_w2.weight")                                                       \
    X(draft_head_bias, "model.mtp.mhc_contract.hc_head_base")                                                  \
    X(draft_head_mix, "model.mtp.mhc_contract.hc_head_fn")                                                     \
    X(draft_head_scale, "model.mtp.mhc_contract.hc_head_scale")                                                \
    X(draft_norm, "model.mtp.norm.weight")

// Prefill streams each routed expert once per chunk: 2,048 rows read the
// 2.1 GB of a layer's experts once per 2,048 tokens instead of four times
// (cold 8K 633 -> 785 tok/s) for 1.5 GiB more row workspace.
enum {
    ERNIE_LAYERS = 43,
    ERNIE_BLOCKS = 46,
    ERNIE_EXPERTS = 512,
    ERNIE_USED = 10,
    ERNIE_CTX = 1048576,
    ERNIE_PREFILL = 2048,
    ERNIE_MAX_ROWS = 2048
};
typedef struct {
    uint64_t offset, bytes;
} ernie_span;
typedef struct {
#define ERNIE_SPAN(field, name) ernie_span field;
    ERNIE55_LAYER_WEIGHTS(ERNIE_SPAN)
    ernie_span experts[ERNIE_EXPERTS][6]; // gate, up, down; then their GVR8 residuals
} ernie_layer_spans;

typedef struct ernie_device_model ernie_device_model;
typedef struct {
    ernie_layer_spans layer[ERNIE_BLOCKS];
    ERNIE55_HEAD_WEIGHTS(ERNIE_SPAN)
    ernie_device_model *device;
    uint8_t *embed; // resident copy of the input embedding, or NULL: rows come from the mapped part
    bool draft;
} ds4_ernie55_weights;
#undef ERNIE_SPAN

// One scratch slab shared by banks. Names with two uses describe disjoint
// stages of the same row, e.g. the dense FFN and the routed expert output.
enum { ERNIE_MID_FLOATS = 20480 };
#define ERNIE55_ROWS(X)                                                                                        \
    X(hidden, 16384)                                                                                           \
    X(mixes, 24) X(input, 4096) X(branch, 4096) X(ql, 1024) X(query, 32768) X(kv, 576) X(gate, 16384)          \
        X(attended, 32768) X(mixed, 32768) X(grouped, 8192) X(cmp_k, 512) X(cmp_g, 512) X(idx_q, 8192)         \
            X(idx_k, 128) X(idx_w, 64) X(router0, 512) X(router1, 512) X(ids, 10) X(probs, 10) X(latent, 2048) \
                X(mid, ERNIE_MID_FLOATS) X(down, 20480) X(shared_gate, 14336) X(shared_up, 14336) X(selected, 2048) \
                    X(packed, 8192) X(aux, 12288)
#define ERNIE_COLS(field, count) +(count)
enum { ERNIE_ROW_FLOATS = 0 ERNIE55_ROWS(ERNIE_COLS) };
#undef ERNIE_COLS

// The ring holds a previous window plus the whole append. Compressor scores
// live in the same ring so rewinding to a partial block can finish it again.
static inline uint32_t ernie_ring(uint32_t ctx, uint32_t cap) {
    const uint32_t rows = 127u + (cap < 8 ? 8 : cap);
    return ctx < rows ? ctx : rows;
}
typedef enum { E_RAW, E_PARTIAL, E_COMP, E_MLA, E_INDEX, E_DRAFT_KV, E_CACHE_COUNT } ernie_cache_kind;
static inline uint64_t ernie_cache_stride(ernie_cache_kind k) {
    const uint32_t bytes[] = {1024, 4096, 1024, 656, 132, 1024};
    return bytes[k];
}
static inline uint32_t ernie_cache_layers(ernie_cache_kind k, bool draft) {
    const uint32_t layers[] = {37, 37, 37, 6, 6, draft ? 3u : 0u};
    return layers[k];
}
static inline uint32_t ernie_cache_rows(ernie_cache_kind k, uint32_t ctx, uint32_t cap) {
    if (k == E_COMP) {
        return ctx / 128;
    }
    if (k == E_INDEX || k == E_MLA) {
        return ctx;
    }
    return ernie_ring(ctx, cap);
}
static inline uint64_t ernie_score_elems(uint32_t ctx, uint32_t cap) {
    // Scores are reused over query slices; even at 1M a bank uses at most 32 MiB.
    const uint32_t rows = (8u << 20) / ctx;
    return (uint64_t)ctx * (cap < rows ? cap : rows);
}
// For GB10, keep the score tile near 18 MiB in its 24 MiB L2. When even
// twelve rows exceed L2, 32 queries share each streamed block of index keys.
static inline uint32_t ernie_gb10_score_tile(uint32_t candidates) {
    if (candidates > (24u << 20) / (12 * sizeof(float))) { return 32; }
    // Each width contains an integral number of four-query groups per 192-CTA grid.
    const uint32_t widths[] = {128, 96, 64, 48, 32, 24, 16};
    for (uint32_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++) {
        if (candidates <= (18u << 20) / (widths[i] * sizeof(float))) { return widths[i]; }
    }
    return 12;
}
// A short prefill cap can make the expert intermediate smaller than one score row.
static inline uint64_t ernie_mid_score_room(uint32_t cap, uint64_t scores) {
    const uint64_t mid = (uint64_t)cap * ERNIE_MID_FLOATS;
    return mid > scores ? mid : 0;
}
typedef struct {
    ds4_gpu_tensor *cache[E_CACHE_COUNT];
    ds4_gpu_tensor *scratch, *embedding, *logits, *scores;
    uint16_t *host_embed;
    uint32_t ctx_cap, row_cap, position, high, restored;
    int trial[8], trial_n;
    bool ready, borrowed, failed, draft;
} ds4_ernie55_graph;

#ifdef __cplusplus
extern "C" {
#endif
ernie_device_model *ds4_gpu_ernie55_bind(const void *map, uint64_t size, const ds4_ernie55_weights *w);
void ds4_gpu_ernie55_unbind(ernie_device_model *m);
int ds4_gpu_ernie55_propose(ds4_ernie55_graph *g, const ernie_device_model *w, uint32_t pos, int first,
                            int *tokens, uint32_t n);
int ds4_gpu_ernie55_targets(ds4_ernie55_graph *g, int *target, uint32_t n);
int ds4_gpu_ernie55_forward(ds4_ernie55_graph *g, const ernie_device_model *w, uint32_t pos, uint32_t rows,
                            uint32_t head_rows);
#ifdef __cplusplus
}
#endif
#endif
