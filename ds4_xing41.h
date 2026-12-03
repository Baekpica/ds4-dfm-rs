#ifndef DS4_XING41_H
#define DS4_XING41_H
#include <stdint.h>
#include <stdbool.h>

// XingChen-AGI/Xing4.1-Preview @ 0b056837. 45 target blocks and one optional MTP diagnostic block.
enum {
    XING_LAYERS = 45,
    XING_ALL_LAYERS = XING_LAYERS + 1,
    XING_EXPERTS = 256,
    XING_USED = 8,
    XING_H = 4096,
    XING_VOCAB = 131072,
    XING_CTX = 1048576,
    XING_HOT = 196608,
    XING_TOPK = 2048,
    XING_KEY = 132,
    XING_LATENT = 656,
    // GGUF types of the trunk matrices: the body is Q8_0 or Q4_K, the MTP part Q8_0.
    XING_Q8_0 = 8,
    XING_Q4_K = 12
};
/* Contiguous rows per operand let Q8_0 projections reuse weights across the chunk. */
#define XING_BATCH_FLOATS(X) \
    X(h, XING_H) X(q, 128 * 192) X(att, 128 * 512) X(values, 128 * 128) \
    X(x, XING_H) X(branch, XING_H) X(qa, 1536) X(kv, 576) X(iq, 64 * 128) X(ik, 128) X(iw, 64) \
    X(gate, 18432) X(router, XING_EXPERTS) X(phases, 64) X(up, 18432)
#define XING_COUNT(field, cols) + (cols)
enum { XING_ROW_FLOATS = 0 XING_BATCH_FLOATS(XING_COUNT), XING_DEFAULT_CHUNK = 4096, XING_MAX_CHUNK = 8192 };
#undef XING_COUNT
enum { XING_MLA_WEIGHTS = 128 * 256 * 512, XING_MLA_MIN_ROWS = 2 };
static inline uint64_t xing_batch_bytes(uint32_t cap) {
    const uint64_t up = (uint64_t)cap * 18432 * sizeof(float);
    const uint64_t weights = XING_MLA_WEIGHTS * sizeof(uint16_t);
    return (uint64_t)cap * XING_ROW_FLOATS * sizeof(float) +
           (cap >= XING_MLA_MIN_ROWS && weights > up ? weights - up : 0);
}

#define XING_BASE(X)                                                                                                   \
    X(an, "input_layernorm.weight", 30u, 8192u)                                                                        \
    X(fn, "post_attention_layernorm.weight", 30u, 8192u)                                                               \
    X(qa, "self_attn.q_a_proj.weight", 8u, 6684672u)                                                                   \
    X(qn, "self_attn.q_a_layernorm.weight", 30u, 3072u)                                                                \
    X(qb, "self_attn.q_b_proj.weight", 8u, 40108032u)                                                                  \
    X(ka, "self_attn.kv_a_proj_with_mqa.weight", 8u, 2506752u)                                                         \
    X(kn, "self_attn.kv_a_layernorm.weight", 30u, 1024u)                                                               \
    X(kb, "self_attn.kv_b_proj.weight", 8u, 17825792u)                                                                 \
    X(o, "self_attn.o_proj.weight", 8u, 71303168u)                                                                     \
    X(iq, "self_attn.indexer.wq_b.weight", 8u, 13369344u)                                                              \
    X(ik, "self_attn.indexer.wk.weight", 30u, 1048576u)                                                                \
    X(iw, "self_attn.indexer.weights_proj.weight", 30u, 524288u)                                                       \
    X(in, "self_attn.indexer.k_norm.weight", 0u, 512u)                                                                 \
    X(ib, "self_attn.indexer.k_norm.bias", 0u, 512u)
#define XING_DENSE(X)                                                                                                  \
    X(gate, "mlp.gate_proj.weight", 8u, 80216064u)                                                                     \
    X(up, "mlp.up_proj.weight", 8u, 80216064u)                                                                         \
    X(down, "mlp.down_proj.weight", 8u, 80216064u)
#define XING_MOE(X)                                                                                                    \
    X(shared_gate, "mlp.shared_experts.gate_proj.weight", 8u, 8912896u)                                                \
    X(shared_up, "mlp.shared_experts.up_proj.weight", 8u, 8912896u)                                                    \
    X(shared_down, "mlp.shared_experts.down_proj.weight", 8u, 8912896u)                                                \
    X(router, "mlp.gate.weight", 0u, 4194304u)                                                                         \
    X(bias, "mlp.gate.e_score_correction_bias", 0u, 1024u)                                                             \
    X(book, "mlp.vq_codebook", 0x47564342u, 65536u)                                                                    \
    X(resbook, "mlp.vq_codebook_residual", 0x47564342u, 2048u)
#define XING_MTP(X)                                                                                                    \
    X(enorm, "enorm.weight", 0u, 16384u)                                                                               \
    X(hnorm, "hnorm.weight", 0u, 16384u)                                                                               \
    X(eh, "eh_proj.weight", 8u, 35651584u)                                                                             \
    X(mtp_norm, "shared_head.norm.weight", 0u, 16384u)
typedef struct {
    uint64_t offset, bytes;
    uint32_t type;
} xing_span;
typedef struct {
#define XING_SPAN(f, name, type, bytes) xing_span f;
    XING_BASE(XING_SPAN)
    XING_DENSE(XING_SPAN)
    XING_MOE(XING_SPAN)
    XING_MTP(XING_SPAN)
#undef XING_SPAN
        xing_span expert[XING_EXPERTS][6]; // gate, up, down, residuals of the same three
} xing_layer;
typedef struct xing_gpu_weights xing_gpu_weights;
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
typedef struct {
    int tokens[2];
    bool pending;
    float rows[2][XING_VOCAB], predictor[XING_VOCAB], hidden[XING_H];
} xing_trial;
typedef struct xing_gpu_graph {
    xing_trial *trial;
    ds4_gpu_tensor *keys, *pool, *work, *scores, *mtp_work, *batch;
    uint16_t *host_embed;
    float *mtp_logits;
    uint32_t ctx, hot, cap, position, mtp_frontier;
    uint64_t cold_reads, cold_bytes, evicted_rows;
    int fd;
    bool trace, resume_mtp, batch_q8, borrowed_work, batch_moe, batch_mla, decode_mla, q4p;
    uint32_t selected[XING_TOPK];
    uint8_t packed[XING_TOPK * XING_LATENT];
} xing_gpu_graph;
typedef struct {
    xing_layer layer[XING_ALL_LAYERS];
    xing_span final_norm, lm;
    xing_gpu_weights *device;
    bool valid, mtp;
} xing_weights;
#ifdef __cplusplus
extern "C" {
#endif
xing_gpu_weights *ds4_gpu_xing41_bind(const void *map, uint64_t size, const xing_weights *host);
void ds4_gpu_xing41_unbind(xing_gpu_weights *w);
xing_gpu_graph *ds4_gpu_xing41_create(uint32_t ctx, uint32_t cap, const char *scratch_dir, bool mtp,
                                      xing_gpu_graph *owner);
bool ds4_gpu_xing41_prefill(xing_gpu_graph *g, const xing_gpu_weights *w, uint32_t pos, const int *ids,
                            uint32_t rows, const uint16_t *embedding, float *logits);
void ds4_gpu_xing41_free(xing_gpu_graph *g);
bool ds4_gpu_xing41_mtp_logits(const xing_gpu_graph *g, uint32_t frontier, float *out);
bool ds4_gpu_xing41_propose(xing_gpu_graph *g, const xing_gpu_weights *w, const uint16_t *embedding);
bool ds4_gpu_xing41_verify_pair(xing_gpu_graph *g, const xing_gpu_weights *w, const int *ids,
                                const uint16_t *embedding);
bool ds4_gpu_xing41_token(xing_gpu_graph *g, const xing_gpu_weights *w, uint32_t pos, const void *embedding_bf16,
                          float *logits);
#ifdef __cplusplus
}
#endif
#endif
