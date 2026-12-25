#ifndef DS4_GLM54_H
#define DS4_GLM54_H
#include <stdbool.h>
#include <stdint.h>

typedef struct ds4_gpu_tensor ds4_gpu_tensor;

/* GLM-5.4 (glm_loop). 78 physical trunk layers run as
 *
 *   0..25 | 26..53 (cycle 0) | 26..53 (cycle 1) | 54..77      106 evaluations
 *
 * and layer 78 is the predictor. After each cycle a learned gate mixes the
 * state that entered it back in. Cycle 1 attends cycle 0's rows at cycle 0's
 * selection plus its own last 128 rows. */
enum {
    GLM54_LAYERS = 78,
    GLM54_DRAFT = GLM54_LAYERS,
    GLM54_ALL_LAYERS,
    GLM54_LOOP_FIRST = 26,
    GLM54_LOOP_LAYERS = 28,
    GLM54_LOOP_END = GLM54_LOOP_FIRST + GLM54_LOOP_LAYERS,
    GLM54_CYCLES = 2,
    GLM54_WINDOW = 128,
    GLM54_FIRST_MOE = 3,
    GLM54_MOE_LAYERS = GLM54_ALL_LAYERS - GLM54_FIRST_MOE,
    GLM54_EXPERTS = 256,
    GLM54_USED = 8,
    GLM54_H = 6144,
    GLM54_FFN = 12288,
    GLM54_EXPERT_FFN = 2048,
    GLM54_VOCAB = 154880,
    GLM54_CTX = 1048576,
    GLM54_HEADS = 64,
    GLM54_QK = 256,
    GLM54_NOPE = 192,
    GLM54_VALUE = 256,
    GLM54_ROPE = 64,
    GLM54_Q = GLM54_HEADS * GLM54_QK,
    GLM54_V = GLM54_HEADS * GLM54_VALUE,
    GLM54_QA = 2048,
    GLM54_LATENT_D = 512,
    GLM54_KV = GLM54_LATENT_D + GLM54_ROPE,
    GLM54_KV_B = GLM54_NOPE + GLM54_VALUE, // rows of kv_b per head: K, then V
    GLM54_TOPK = 2048,
    GLM54_IDX_HEADS = 32,
    GLM54_IDX_D = 128,
    GLM54_IDX_Q = GLM54_IDX_HEADS * GLM54_IDX_D,
    GLM54_INDEXERS = 22, // layers that select keys, the predictor's last
    GLM54_LOOP_CHAINS = GLM54_LOOP_LAYERS / 4,
    GLM54_KEY = 132,    // index key: 128 E4M3 codes and their scale
    GLM54_LATENT = 656, // latent row: 512 E4M3 codes, four scales, 64 BF16 rope values
    GLM54_WINDOW_ROWS = 8192,
    GLM54_DRAFTS = 2,
    GLM54_VERIFY = GLM54_DRAFTS + 1,
    GLM54_IMAGE_START = 154830,
    GLM54_IMAGE_END = 154831,
    GLM54_IMAGE = 154854,
    GLM54_CARRY = GLM54_VERIFY + 1,
    GLM54_MARK_ROWS = 4096, // positions between two copies of the loop window
    // GGUF tensor types.
    GLM54_F32 = 0,
    GLM54_Q8_0 = 8,
    GLM54_Q4_K = 12,
    GLM54_BF16 = 30
};

#define GLM54_BASE(X)                                                                                                  \
    X(an, "input_layernorm.weight", GLM54_BF16, 12288u)                                                                \
    X(fn, "post_attention_layernorm.weight", GLM54_BF16, 12288u)                                                       \
    X(qa, "self_attn.q_a_proj.weight", GLM54_Q4_K, 7077888u)                                                           \
    X(qn, "self_attn.q_a_layernorm.weight", GLM54_BF16, 4096u)                                                         \
    X(qb, "self_attn.q_b_proj.weight", GLM54_Q4_K, 18874368u)                                                          \
    X(ka, "self_attn.kv_a_proj_with_mqa.weight", GLM54_Q8_0, 3760128u)                                                 \
    X(kn, "self_attn.kv_a_layernorm.weight", GLM54_BF16, 1024u)                                                        \
    X(kb, "self_attn.kv_b_proj.weight", GLM54_Q8_0, 15597568u)                                                         \
    X(o, "self_attn.o_proj.weight", GLM54_Q4_K, 56623104u)
#define GLM54_INDEX(X)                                                                                                 \
    X(iq, "self_attn.indexer.wq_b.weight", GLM54_Q8_0, 8912896u)                                                       \
    X(ik, "self_attn.indexer.wk.weight", GLM54_Q8_0, 835584u)                                                          \
    X(iw, "self_attn.indexer.weights_proj.weight", GLM54_BF16, 393216u)                                                \
    X(in, "self_attn.indexer.k_norm.weight", GLM54_BF16, 256u)                                                         \
    X(ib, "self_attn.indexer.k_norm.bias", GLM54_BF16, 256u)
#define GLM54_DENSE(X)                                                                                                 \
    X(gate, "mlp.gate_proj.weight", GLM54_Q4_K, 42467328u)                                                             \
    X(up, "mlp.up_proj.weight", GLM54_Q4_K, 42467328u)                                                                 \
    X(down, "mlp.down_proj.weight", GLM54_Q4_K, 42467328u)
#define GLM54_MOE(X)                                                                                                   \
    X(gate, "mlp.shared_experts.gate_proj.weight", GLM54_Q4_K, 7077888u)                                               \
    X(up, "mlp.shared_experts.up_proj.weight", GLM54_Q4_K, 7077888u)                                                   \
    X(down, "mlp.shared_experts.down_proj.weight", GLM54_Q4_K, 7077888u)                                               \
    X(router, "mlp.gate.weight", GLM54_BF16, 3145728u)                                                                 \
    X(bias, "mlp.gate.e_score_correction_bias", GLM54_F32, 1024u)
#define GLM54_MTP(X)                                                                                                   \
    X(enorm, "enorm.weight", GLM54_BF16, 12288u)                                                                       \
    X(hnorm, "hnorm.weight", GLM54_BF16, 12288u)                                                                       \
    X(eh, "eh_proj.weight", GLM54_Q8_0, 80216064u)                                                                     \
    X(mtp_norm, "shared_head.norm.weight", GLM54_BF16, 12288u)

typedef struct {
    uint64_t offset, bytes; // in the merged map
    uint32_t type;
} glm54_span;

typedef struct {
#define GLM54_SPAN(f, name, type, bytes) glm54_span f;
    GLM54_BASE(GLM54_SPAN)
    GLM54_INDEX(GLM54_SPAN)
    GLM54_DENSE(GLM54_SPAN)
    GLM54_MTP(GLM54_SPAN)
#undef GLM54_SPAN
    glm54_span router, bias, book;
    uint64_t expert[GLM54_EXPERTS]; // gate, up and down records, contiguous
} glm54_layer;

typedef struct glm54_gpu_weights glm54_gpu_weights;
typedef struct glm54_gpu_graph glm54_gpu_graph;

/* Image rows of a prompt: BF16 features in place of the embeddings, and
 * temporal, height and width rope positions. Text after them continues at
 * row + delta. */
typedef struct {
    const uint16_t *features;
    const int *feature;     // [rows] feature row, -1 for text
    const int *axes;        // [rows][3]
    uint32_t rows;
} glm54_media;

// An image's placeholder run in the live rows and a hash of its pixels.
enum { GLM54_IMAGES = 4 };
typedef struct {
    uint32_t start, count;
    uint64_t tag;
} glm54_image;

typedef struct {
    glm54_layer layer[GLM54_ALL_LAYERS];
    glm54_span norm, lm, embed, loop_gate[GLM54_CYCLES], loop_bias[GLM54_CYCLES];
    glm54_gpu_weights *device;
    uint64_t *usage;  // calibration routes per expert, [GLM54_MOE_LAYERS][GLM54_EXPERTS]; NULL: unknown
    uint64_t expert_bytes;
    bool valid, mtp;
} glm54_weights;

// One release part inside the merged map.
typedef struct {
    int fd;
    uint64_t base, bytes;
} glm54_part;

static inline uint32_t glm54_bits(uint32_t il) { return il >= GLM54_LOOP_FIRST && il < GLM54_LOOP_END ? 13 : 12; }

// GVQ1 matrix: 128-byte header, F16 row gains, 12-bit indices, then the thirteenth-bit plane.
enum { GLM54_GVQ_HEAD = 128, GLM54_RECORD_ALIGN = 4096 };
static inline uint64_t glm54_matrix_bytes(uint32_t bits, uint32_t rows) {
    return GLM54_GVQ_HEAD + 2ull * rows + (uint64_t)GLM54_H * GLM54_EXPERT_FFN / 64 * bits;
}
static inline uint64_t glm54_record_part(uint32_t bits, uint32_t rows) {
    return (glm54_matrix_bytes(bits, rows) + GLM54_RECORD_ALIGN - 1) / GLM54_RECORD_ALIGN * GLM54_RECORD_ALIGN;
}
// Gate, up and down, each on a page boundary: one aligned read.
static inline uint64_t glm54_expert_bytes(uint32_t bits) {
    return 2 * glm54_record_part(bits, GLM54_EXPERT_FFN) + glm54_record_part(bits, GLM54_H);
}

static inline bool glm54_full_indexer(uint32_t il) { return il == GLM54_DRAFT || il < 3 || il % 4 == 2; }
// Index-key table of a selecting layer: 0, 1, 2, 6, .., 74, then the predictor.
static inline uint32_t glm54_key_slot(uint32_t il) {
    return il == GLM54_DRAFT ? GLM54_INDEXERS - 1 : il < 3 ? il : 2 + (il - 2) / 4;
}
static inline uint64_t glm54_mark_bytes(void) { return (uint64_t)GLM54_LOOP_LAYERS * GLM54_WINDOW * GLM54_LATENT; }

// Memory the expert pool keeps whatever the contexts take.
#define GLM54_POOL_MIN (UINT64_C(16) << 30)

/* One context.
 *
 *   latents  [layer][row]       cycle 0 of every layer (and the predictor's)
 *   keys     [indexer][row]     index keys
 *   window   [loop layer][row % WINDOW_ROWS]   cycle 1's own rows
 *   marks    [row / MARK_ROWS]  the window as it stood there
 *
 * Latents and keys are positional, so they rewind to any row. The window
 * does while its ring holds the 128 rows below; past that, from a mark.
 *
 * The predictor's row i pairs trunk state i with token i + 1. Rows below
 * `drafted` are written; `carry` keeps the states of drafted .. position - 1. */
struct glm54_gpu_graph {
    struct glm54_scratch *s;
    glm54_gpu_weights *w;
    ds4_gpu_tensor *latents, *keys, *window, *marks, *carry;
    unsigned ctx, position, layers, mapped;
    unsigned low, high;                   // the ring holds rows [max(low, high - WINDOW_ROWS), high)
    unsigned drafted, held;               // held: rows in carry
    int carry_ids[GLM54_CARRY];
    int trial[GLM54_VERIFY];              // rows run but not committed
    unsigned trial_n;
    glm54_media image;                    // while an image prompt is read
    glm54_image seen[GLM54_IMAGES];       // images of the live rows, in order
    unsigned seen_n;
    int delta;
    unsigned misses;                      // experts the last call had to wait for
    bool mtp, owner;
};

#ifdef __cplusplus
extern "C" {
#endif
glm54_gpu_weights *ds4_gpu_glm54_bind(const void *map, uint64_t size, const glm54_weights *host, const glm54_part *parts,
                                      unsigned count);
void ds4_gpu_glm54_unbind(glm54_gpu_weights *w);
bool ds4_gpu_glm54_provision(glm54_gpu_weights *w, uint64_t budget, const uint64_t *usage);
uint64_t ds4_gpu_glm54_held(const glm54_gpu_weights *w);
uint64_t ds4_gpu_glm54_scratch_bytes(uint32_t cap);
glm54_gpu_graph *ds4_gpu_glm54_create(glm54_gpu_weights *w, uint32_t ctx, uint32_t cap, bool mtp, glm54_gpu_graph *owner);
void ds4_gpu_glm54_free(glm54_gpu_graph *g);
void ds4_gpu_glm54_reset(glm54_gpu_graph *g);
bool ds4_gpu_glm54_map(glm54_gpu_graph *g, uint32_t rows);
uint32_t ds4_gpu_glm54_keep(const glm54_gpu_graph *g, uint32_t want);
bool ds4_gpu_glm54_rewind(glm54_gpu_graph *g, uint32_t pos);
bool ds4_gpu_glm54_fork(glm54_gpu_graph *dst, const glm54_gpu_graph *src, uint32_t pos);
bool ds4_gpu_glm54_rows(glm54_gpu_graph *g, const int *ids, uint32_t n, float *logits, uint32_t want);
int ds4_gpu_glm54_draft(glm54_gpu_graph *g, int first, int *out, int count);
/* Encode `count` images with the tower in `fd` (a mapping of it at `map`)
 * into BF16 rows of GLM54_H, in memory the pool lends. */
typedef struct {
    const float *patches;
    uint32_t grid_h, grid_w;
} glm54_picture;
struct ds4_glm53_vision_weights;
bool ds4_gpu_glm54_vision(glm54_gpu_weights *w, const struct ds4_glm53_vision_weights *tower, const void *map, int fd,
                          uint64_t bytes, const glm54_picture *pictures, uint32_t count, uint16_t *out);
#ifdef __cplusplus
}
#endif
#endif
