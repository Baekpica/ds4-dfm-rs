/* Gemma-4-26B-A4B VQ graph (host side). Included by ds4.c after the weight
 * bind and after the CUDA entry points in ds4_gemma4_gpu.cuh.
 *
 * The forward pass is the reference's (transformers cc1451df), layer by
 * layer, with every rounding the reference makes: seven norms, the routed
 * experts with their float32 weights, the dense FFN, the tanh-30 vocabulary
 * cap and the block's layer_scalar. Fused and tensor-core kernels replace
 * the per-op ones where measured; each keeps a DS4_GEMMA4_* kill switch. */

#define G4_RMS_EPS 1e-6f
#define G4_ROUTER_ROOT (1.0f / 53.065996645686f)

/* Defined by ds4_gemma4_mtp.inc: the forward publishes the final-norm row the
 * drafter extrapolates from, and a rewrite drops it. */
struct ds4_gemma4_graph;
struct ds4_gemma4_mtp_runtime;
static bool gemma4_mtp_publish(struct ds4_gemma4_graph *g, uint32_t row);
static void gemma4_mtp_drop_hidden(struct ds4_gemma4_graph *g);
static void gemma4_mtp_runtime_free(struct ds4_gemma4_mtp_runtime *r);
/* ds4_gemma4_capture.inc, included after this file in ds4.c: the capture owns
 * the per-width instances, the pinned readback and the teardown. */
static void gemma4_capture_free(struct ds4_gemma4_graph *g);
/* The decode step, when this graph can replay one (ds4_gemma4_capture.inc).
 * 0 leaves the caller on the direct forward. `struct ds4_gemma4_graph` is
 * spelled out because the typedef above is not in scope yet. */
static int gemma4_capture_step(struct ds4_gemma4_graph *g, ds4_model *m, ds4_weights *w,
        int token, int *next);
/* The MTP verify block, recorded as one graph over the drafter's device token
 * rows (ds4_gemma4_capture.inc). 0 leaves the caller on the direct sequence. */
static int gemma4_capture_verify_step(struct ds4_gemma4_graph *g, ds4_model *m,
        ds4_weights *w, const ds4_gpu_tensor *tok_dev, ds4_gpu_tensor *verify,
        ds4_gpu_tensor *next, uint32_t n, uint32_t pos, int32_t *target);
static int gemma4_capture_argmax(const struct ds4_gemma4_graph *g, int32_t *next);
static void gemma4_capture_note_direct(struct ds4_gemma4_graph *g, uint32_t rows);
/* One captured drafter step (ds4_gemma4_capture.inc). Called from the draft
 * loop in ds4_gemma4_mtp.inc, which this file precedes in ds4.c, so the
 * declaration lives here. 0 leaves the caller on the direct step. */
static int gemma4_capture_draft_step(struct ds4_gemma4_mtp_runtime *r,
        struct ds4_gemma4_graph *g, const ds4_model *m, const ds4_weights *w,
        const ds4_gemma4_mtp *b, uint32_t step, int token, uint32_t pos,
        int *next);

/* The attention selectors, defined with the dispatch below; the graph-open
 * log names the kernels the full-layer lane will run. */
static bool g4_attn_mma(void);
static bool g4_attn_split(void);
static bool g4_attn_split_mma(void);

/* The drafter and trunk read the same packed full-layer rows at decode widths. */
static bool gemma4_fp8_decode(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *cache, const ds4_gpu_tensor *positions,
        uint32_t rows, uint32_t first, uint32_t heads, uint32_t keys,
        uint32_t counts_at) {
    /* The split kernel reads the live position on the device, which is what a
     * captured step needs. The scalar fallback keeps the host arithmetic; a
     * capture is only admitted on the split path. */
    if (g4_attn_split() && g4_attn_split_mma()) {
        return ds4_gpu_g4_attn_split_fp8(out, q, cache, positions, rows, counts_at,
            heads, G4_GLOBAL_KV_HEADS, G4_GLOBAL_HEAD_DIM, 0u, 0u, keys,
            ds4_gemma4_full_kv_row(), G4_POS_DEVICE);
    }
    return ds4_gpu_g4_attn_fp8(out, q, cache, positions, rows, first, heads,
        G4_GLOBAL_KV_HEADS, G4_GLOBAL_HEAD_DIM, 0u, 0u, keys,
        ds4_gemma4_full_kv_row());
}

/* cuda/gemma4_q8_down.cuh: the dense-down Q8_0 twin. */
int ds4_gpu_gemma4_q8_down_batch(ds4_gpu_tensor *out, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint64_t n_tok, uint32_t tok);

typedef struct ds4_gemma4_graph {
    ds4_gvq_model *model;
    ds4_gvq_ctx *gvq;
    ds4_g4_moe *moe;
    /* Engine-owned SSD expert cache; NULL unless --ssd-streaming is on. */
    ds4_gemma4_stream *stream;
    /* `cap` is the prefill chunk (and the KV ring's margin); `rows` is the
     * activation row count, the wider of the chunk and one draft round's
     * verify block (gemma4_token_rows). */
    uint32_t ctx, cap, rows, position;
    /* The highest position written since the last reset, and the position
     * a restore brought back: a resume is exact only where the sliding
     * ring still holds the window (gemma4_graph_keeps). */
    uint32_t high, restored;
    ds4_gpu_tensor *cur, *norm, *branch, *tmp, *exp_acc;   /* [rows][2816] */
    ds4_gpu_tensor *q, *k, *v, *attn;                      /* [rows][heads*dim] */
    ds4_gpu_tensor *dense_g, *dense_u, *dense_mid;         /* [rows][2112] */
    ds4_gpu_tensor *router_logits;                         /* [rows][128] */
    ds4_gpu_tensor *selected, *weights;                    /* [rows*8] */
    ds4_gpu_tensor *logits;                                /* [vocab] */
    ds4_gpu_tensor *next;                                  /* [1] i32 device argmax */
    ds4_gpu_tensor *tokens;                                /* [rows] i32 */
    ds4_gpu_tensor *positions;                             /* [rows] u32 */
    ds4_gpu_tensor *inv_sliding, *inv_full;                /* rope tables */
    ds4_gpu_tensor *kcache[G4_LAYERS], *vcache[G4_LAYERS];
    /* The five full layers' combined E4M3 rows (K | V | scales) when
     * DS4_GEMMA4_FULL_KV=fp8; kcache/vcache stay NULL for those layers. */
    ds4_gpu_tensor *fkcache[G4_LAYERS];
    bool full_fp8;
    float scalar[G4_LAYERS];
    uint64_t kv_bytes;
    /* Lazy frontier logits: greedy steps read only the 4-byte `next` id and
     * record where the 1 MiB device logits live (`logits` or `mtp->verify`),
     * materializing `s->logits` only when sampling, copy_logits or payload
     * save asks for the full distribution. */
    const ds4_gpu_tensor *logits_src;
    uint64_t logits_src_off;
    int32_t last_argmax;
    bool host_logits_valid;
    /* The drafter's device state, owned by graph 0 when `--mtp` armed it. */
    struct ds4_gemma4_mtp_runtime *mtp;
    bool ready;
    bool failed;
    /* The decode-step capture (ds4_gemma4_capture.inc). NULL until a step is
     * eligible; the state itself carries the per-width instances, the pinned
     * readback slots and the request-local failure latches. */
    struct ds4_gemma4_capture *capture;
    /* Counted by the caller, per row width: how many direct steps this graph
     * has walked at that width. A width's capture needs one, so every lazy
     * allocation and the persistent MoE bind are warm before a step is
     * recorded (ds41's n_direct1 / n_direct_n, ds4_ds41_graph.inc:146-159).
     * [0] unused. */
    uint32_t direct_rows[G4_HEAD_ROWS + 1];
    /* A bank graph owns its KV caches only; every other pointer, the GVQ
     * context and the expert scratch belong to graph 0. Bank forwards are
     * serialized under the engine generation lock, so sharing them is
     * exact (ds4_gemma4_batch.inc). */
    bool borrowed;
} ds4_gemma4_graph;

/* The K/V the drafter consumes is the trunk's own, never a projection of its
 * own: modeling_gemma4.py:1219-1239 takes `shared_kv_states[layer_type]` for
 * a shared layer. The producer of each type is the last non-consumer trunk
 * layer of that type (configuration_gemma4.py:236-251), which for this trunk
 * is layer 28 (sliding, the ring) and layer 29 (full, the whole context) -
 * see G4_SHARED_SLIDING/G4_SHARED_FULL. The rows are already stored by the
 * ordinary forward, post k/v norm and post rope, so publishing is a read. */
static const ds4_gpu_tensor *gemma4_shared_k(const ds4_gemma4_graph *g, bool full) {
    /* The full layer's FP8 cache is one combined row, published through
     * gemma4_shared_fp8; the split k/v views exist only for the bf16
     * layout. */
    if (full && g->full_fp8) { return NULL; }
    return g->kcache[gemma4_shared_layer(full)];
}

static const ds4_gpu_tensor *gemma4_shared_v(const ds4_gemma4_graph *g, bool full) {
    if (full && g->full_fp8) { return NULL; }
    return g->vcache[gemma4_shared_layer(full)];
}

/* The full shared layer's combined E4M3 rows when DS4_GEMMA4_FULL_KV=fp8;
 * the drafter reads them with the trunk's split FP8 attention. */
static const ds4_gpu_tensor *gemma4_shared_fp8(const ds4_gemma4_graph *g) {
    return g->full_fp8 ? g->fkcache[gemma4_shared_layer(true)] : NULL;
}

static uint32_t gemma4_index(const ds4_model *m, const ds4_tensor *t) {
    return t ? (uint32_t)(t - m->tensors) : DS4_GVQ_NO_LINK;
}

/* Materialized source pointers belong to the weight owner. Each expert
 * matrix links its layer's book, as the container records it. */
static bool gemma4_gpu_bind(ds4_weights *w, const ds4_model *m) {
    if (!w->gemma4 || !m->n_tensors || m->n_tensors > UINT32_MAX) { return false; }
    const uint32_t count = (uint32_t)m->n_tensors;
    ds4_gvq_record *records = xcalloc(count, sizeof(*records));
    for (uint32_t i = 0; i < count; i++) {
        const ds4_tensor *t = &m->tensors[i];
        const uint64_t cols = t->ndim ? t->dim[0] : 1u;
        const uint64_t rows = cols ? t->elements / cols : 0u;
        if (!cols || cols > UINT32_MAX || !rows || rows > UINT32_MAX) {
            free(records);
            return false;
        }
        records[i] = (ds4_gvq_record){t->abs_offset, t->bytes, t->type,
            (uint32_t)rows, (uint32_t)cols, gemma4_index(m, t->source_scale),
            DS4_GVQ_NO_LINK, DS4_GVQ_NO_LINK};
    }
    for (uint32_t il = 0; il < G4_LAYERS; il++) {
        const ds4_gemma4_layer *l = &w->gemma4[il];
        const uint32_t down = gemma4_index(m, l->book_down);
        const uint32_t gate_up = gemma4_index(m, l->book_gate_up);
        /* R13+8: each expert matrix points at its GVR8 plane and that plane's
         * record at the 256-entry residual book, the link gvq_link_res
         * validates at bind time. */
        const uint32_t res_down = gemma4_index(m, l->res_book_down);
        const uint32_t res_gate_up = gemma4_index(m, l->res_book_gate_up);
        for (uint32_t e = 0; e < G4_EXPERTS; e++) {
            records[gemma4_index(m, l->gate[e])].book = gate_up;
            records[gemma4_index(m, l->up[e])].book = gate_up;
            records[gemma4_index(m, l->down[e])].book = down;
            if (res_down != DS4_GVQ_NO_LINK && res_gate_up != DS4_GVQ_NO_LINK) {
                records[gemma4_index(m, l->gate[e])].res = gemma4_index(m, l->gate_res[e]);
                records[gemma4_index(m, l->up[e])].res = gemma4_index(m, l->up_res[e]);
                records[gemma4_index(m, l->down[e])].res = gemma4_index(m, l->down_res[e]);
                records[gemma4_index(m, l->gate_res[e])].book = res_gate_up;
                records[gemma4_index(m, l->up_res[e])].book = res_gate_up;
                records[gemma4_index(m, l->down_res[e])].book = res_down;
            }
        }
    }
    /* Discrete SSD streaming (ds4_gemma4_map.inc): the binder gathers every
     * VQ/RES record's own GVQ header with a device kernel
     * (ds4_glmvq_gpu.cuh gvq_headers), and a discrete card cannot read a
     * pageable host pointer from a kernel. The cold expert records therefore
     * go in header-sized and plain -- their 128 bytes are a real device range
     * published by ds4_gpu_g4_stream_plan_cold -- and the truthful record is
     * put back right after the bind. ds4_gpu_g4_stream_rebind re-validates
     * each of them from the pread staging before its first routed read, so
     * nothing is lost: the same rows/cols/book/res checks run there. */
    const bool discrete_stream = ds4_gpu_g4_stream_discrete_plan() != 0 &&
                                 (w->gemma4_stream != NULL ||
                                  gemma4_moe_cpu_layers() > 0u);
    ds4_gvq_record *truth = NULL;
    uint32_t *cold = NULL;
    uint32_t cold_n = 0;
    if (discrete_stream) {
        truth = xmalloc((size_t)count * sizeof(*truth));
        memcpy(truth, records, (size_t)count * sizeof(*truth));
        cold = xmalloc((size_t)6u * G4_LAYERS * G4_EXPERTS * sizeof(*cold));
        /* The stream keeps every expert cold; the per-layer lane keeps the
         * first N layers cold and leaves the rest device-resident. */
        const uint32_t cold_layers = w->gemma4_stream
            ? (uint32_t)G4_LAYERS : gemma4_moe_cpu_layers();
        cold_n = gemma4_stream_cold_records(w, m, cold_layers, cold);
        uint64_t *offsets = xmalloc((size_t)cold_n * sizeof(*offsets));
        uint64_t *sizes = xmalloc((size_t)cold_n * sizeof(*sizes));
        uint8_t *headers = xmalloc((size_t)cold_n * G4_STREAM_HEADER);
        bool ok = cold_n != 0 && m->map != NULL;
        for (uint32_t k = 0; ok && k < cold_n; k++) {
            const ds4_gvq_record *r = &records[cold[k]];
            if (r->bytes < G4_STREAM_HEADER || r->offset > m->size ||
                G4_STREAM_HEADER > m->size - r->offset) {
                ok = false;
                break;
            }
            memcpy(headers + (size_t)k * G4_STREAM_HEADER,
                   (const uint8_t *)m->map + r->offset, G4_STREAM_HEADER);
            offsets[k] = r->offset;
            sizes[k] = G4_STREAM_HEADER;
        }
        if (ok) {
            ok = ds4_gpu_g4_stream_plan_cold(m->map, m->size, offsets, sizes,
                                             cold_n, headers,
                                             G4_STREAM_HEADER) != 0;
        }
        free(headers);
        free(offsets);
        free(sizes);
        if (!ok) {
            fprintf(stderr, "ds4: Gemma-4 SSD cold header plan failed\n");
            free(cold);
            free(truth);
            free(records);
            return false;
        }
        for (uint32_t k = 0; k < cold_n; k++) {
            records[cold[k]].type = DS4_TENSOR_BF16;
            records[cold[k]].bytes = G4_STREAM_HEADER;
        }
    }
    w->glmvq_gpu = ds4_gpu_gvq_bind(m->map, m->size, records, count);
    free(records);
    if (w->glmvq_gpu && discrete_stream) {
        if (!ds4_gpu_g4_stream_plan_restore(w->glmvq_gpu, truth, cold, cold_n)) {
            fprintf(stderr, "ds4: Gemma-4 SSD stream plan restore failed\n");
            ds4_gpu_gvq_unbind(w->glmvq_gpu);
            w->glmvq_gpu = NULL;
        }
    }
    free(cold);
    free(truth);
    return w->glmvq_gpu != NULL;
}

static bool gemma4_rope_table(uint32_t pairs, uint32_t dim, double theta, float *inv) {
    for (uint32_t i = 0; i < dim / 2u; i++) {
        inv[i] = i < pairs ? (float)(1.0 / pow(theta, (double)(2u * i) / dim)) : 0.0f;
    }
    return true;
}

static bool gemma4_scalars(ds4_gemma4_graph *g, const ds4_model *m, const ds4_weights *w) {
    for (uint32_t il = 0; il < G4_LAYERS; il++) {
        uint16_t bits = 0;
        const ds4_tensor *t = w->gemma4[il].layer_scalar;
        if (!t || t->bytes != sizeof(bits) ||
            m->map == NULL || t->abs_offset + t->bytes > m->size) {
            return false;
        }
        memcpy(&bits, (const uint8_t *)m->map + t->abs_offset, sizeof(bits));
        float value;
        /* bf16 -> f32 keeps the stored bits, which is the multiply's operand. */
        const uint32_t wide = (uint32_t)bits << 16;
        memcpy(&value, &wide, sizeof(value));
        g->scalar[il] = value;
    }
    return true;
}

static bool gemma4_graph_reset(ds4_gemma4_graph *g);

/* Frees what the graph owns. A borrowed bank graph owns only its KV rows;
 * the rest is graph 0's and outlives it. */
static void gemma4_graph_clear(ds4_gemma4_graph *g) {
    if (!g) { return; }
    for (uint32_t il = 0; il < G4_LAYERS; il++) {
        ds4_gpu_tensor_free(g->kcache[il]);
        ds4_gpu_tensor_free(g->vcache[il]);
        ds4_gpu_tensor_free(g->fkcache[il]);
    }
    if (g->borrowed) {
        memset(g, 0, sizeof(*g));
        return;
    }
    gemma4_capture_free(g);
    gemma4_mtp_runtime_free(g->mtp);
    g->mtp = NULL;
    ds4_gpu_g4_moe_free(g->moe);
    ds4_gpu_gvq_free(g->gvq);
    ds4_gpu_tensor_free(g->cur);
    ds4_gpu_tensor_free(g->norm);
    ds4_gpu_tensor_free(g->branch);
    ds4_gpu_tensor_free(g->tmp);
    ds4_gpu_tensor_free(g->exp_acc);
    ds4_gpu_tensor_free(g->q);
    ds4_gpu_tensor_free(g->k);
    ds4_gpu_tensor_free(g->v);
    ds4_gpu_tensor_free(g->attn);
    ds4_gpu_tensor_free(g->dense_g);
    ds4_gpu_tensor_free(g->dense_u);
    ds4_gpu_tensor_free(g->dense_mid);
    ds4_gpu_tensor_free(g->router_logits);
    ds4_gpu_tensor_free(g->selected);
    ds4_gpu_tensor_free(g->weights);
    ds4_gpu_tensor_free(g->logits);
    ds4_gpu_tensor_free(g->next);
    ds4_gpu_tensor_free(g->tokens);
    ds4_gpu_tensor_free(g->positions);
    ds4_gpu_tensor_free(g->inv_sliding);
    ds4_gpu_tensor_free(g->inv_full);
    memset(g, 0, sizeof(*g));
}

static void gemma4_graph_release(ds4_gemma4_graph *g) {
    if (!g) { return; }
    gemma4_graph_clear(g);
    free(g);
}

/* A bank graph: its own KV rows, everything else borrowed from graph 0. The
 * row count is the same function the allocator, the payload and the serving
 * quote use, so the ring is exactly as wide as the forward writes it. */
static bool gemma4_graph_bank(ds4_gemma4_graph *g, const ds4_gemma4_graph *owner) {
    if (!g || !owner || !owner->ready) { return false; }
    *g = *owner;
    g->borrowed = true;
    g->ready = false;
    g->failed = false;
    g->position = 0;
    g->high = g->restored = 0;
    g->kv_bytes = 0;
    /* The drafter belongs to graph 0: the serial lane drafts, the banked lane
     * does not, and a bank must not free the owner's runtime. */
    g->mtp = NULL;
    for (uint32_t il = 0; il < G4_LAYERS; il++) {
        g->kcache[il] = g->vcache[il] = NULL;
        g->fkcache[il] = NULL;
    }
    for (uint32_t il = 0; il < G4_LAYERS; il++) {
        const uint32_t rows = ds4_gemma4_kv_rows(il, g->ctx, g->cap);
        if (g->full_fp8 && gemma4_is_full(il)) {
            const uint64_t bytes = (uint64_t)rows * ds4_gemma4_full_kv_row();
            g->fkcache[il] = ds4_gpu_tensor_alloc(bytes);
            if (!g->fkcache[il]) {
                fprintf(stderr, "ds4: Gemma-4 bank FP8 KV allocation failed at layer %u\n", il);
                gemma4_graph_clear(g);
                return false;
            }
            g->kv_bytes += bytes;
            continue;
        }
        const uint64_t bytes = (uint64_t)rows * ds4_gemma4_kv_row(il);
        g->kcache[il] = ds4_gpu_tensor_alloc(bytes);
        g->vcache[il] = ds4_gpu_tensor_alloc(bytes);
        if (!g->kcache[il] || !g->vcache[il]) {
            fprintf(stderr, "ds4: Gemma-4 bank KV allocation failed at layer %u\n", il);
            gemma4_graph_clear(g);
            return false;
        }
        g->kv_bytes += 2u * bytes;
    }
    g->ready = true;
    return gemma4_graph_reset(g);
}

static ds4_gemma4_graph *gemma4_graph_create(ds4_model *m, ds4_weights *w,
        uint32_t ctx, uint32_t cap, uint32_t drafts) {
    if (!w->gemma4 || !w->glmvq_gpu || !ctx || !cap || cap > ctx ||
        ctx > G4_CONTEXT || cap > G4_PREFILL_MAX) {
        return NULL;
    }
    ds4_gemma4_graph *g = xcalloc(1, sizeof(*g));
    g->ctx = ctx;
    g->cap = cap;
    g->full_fp8 = gemma4_full_kv_fp8();
    /* The activation rows cover one draft round's verify block as well as a
     * prefill chunk (gemma4_token_rows); the KV ring margin stays `cap`. */
    g->rows = gemma4_token_rows(cap);
    const uint32_t rows = g->rows;
    g->model = w->glmvq_gpu;
    g->stream = w->gemma4_stream;
    g->gvq = ds4_gpu_gvq_create_linear(g->model, ds4_gpu_gvq_workspace_linear(rows), rows);
    if (!g->gvq) {
        fprintf(stderr, "ds4: Gemma-4 GVQ context creation failed\n");
        gemma4_graph_release(g);
        return NULL;
    }
    const uint64_t act = (uint64_t)rows * G4_EMBED * sizeof(float);
    const uint64_t wide = (uint64_t)rows * G4_HEADS * G4_GLOBAL_HEAD_DIM * sizeof(float);
    const uint64_t kvwidest = (uint64_t)rows * G4_KV_HEADS * G4_HEAD_DIM * sizeof(float);
#define G4_ALLOC(field, bytes) do { \
        g->field = ds4_gpu_tensor_alloc(bytes); \
        if (!g->field) { \
            fprintf(stderr, "ds4: Gemma-4 graph allocation failed: %s\n", #field); \
            gemma4_graph_release(g); \
            return NULL; \
        } \
    } while (0);
    G4_ALLOC(cur, act);
    G4_ALLOC(norm, act);
    G4_ALLOC(branch, act);
    G4_ALLOC(tmp, act);
    G4_ALLOC(exp_acc, act);
    G4_ALLOC(q, wide);
    G4_ALLOC(k, kvwidest);
    G4_ALLOC(v, kvwidest);
    G4_ALLOC(attn, wide);
    G4_ALLOC(dense_g, (uint64_t)rows * G4_DENSE * sizeof(float));
    G4_ALLOC(dense_u, (uint64_t)rows * G4_DENSE * sizeof(float));
    G4_ALLOC(dense_mid, (uint64_t)rows * G4_DENSE * sizeof(float));
    G4_ALLOC(router_logits, (uint64_t)rows * G4_EXPERTS * sizeof(float));
    G4_ALLOC(selected, (uint64_t)rows * G4_USED * sizeof(uint32_t));
    G4_ALLOC(weights, (uint64_t)rows * G4_USED * sizeof(float));
    G4_ALLOC(logits, (uint64_t)G4_VOCAB * sizeof(float));
    G4_ALLOC(next, sizeof(int32_t));
    G4_ALLOC(tokens, (uint64_t)rows * sizeof(int32_t));
    G4_ALLOC(positions, (uint64_t)rows * sizeof(uint32_t));
    G4_ALLOC(inv_sliding, G4_HEAD_DIM / 2u * sizeof(float));
    G4_ALLOC(inv_full, G4_GLOBAL_HEAD_DIM / 2u * sizeof(float));
#undef G4_ALLOC
    float inv[G4_GLOBAL_HEAD_DIM / 2u];
    if (!gemma4_rope_table(G4_ROT, G4_HEAD_DIM, 10000.0, inv) ||
        !ds4_gpu_tensor_write(g->inv_sliding, 0, inv, G4_HEAD_DIM / 2u * sizeof(float))) {
        gemma4_graph_release(g);
        return NULL;
    }
    if (!gemma4_rope_table(G4_GLOBAL_ROT, G4_GLOBAL_HEAD_DIM, 1000000.0, inv) ||
        !ds4_gpu_tensor_write(g->inv_full, 0, inv, G4_GLOBAL_HEAD_DIM / 2u * sizeof(float))) {
        gemma4_graph_release(g);
        return NULL;
    }
    for (uint32_t il = 0; il < G4_LAYERS; il++) {
        const uint32_t rows = ds4_gemma4_kv_rows(il, ctx, cap);
        if (g->full_fp8 && gemma4_is_full(il)) {
            const uint64_t bytes = (uint64_t)rows * ds4_gemma4_full_kv_row();
            g->fkcache[il] = ds4_gpu_tensor_alloc(bytes);
            if (!g->fkcache[il]) {
                fprintf(stderr, "ds4: Gemma-4 FP8 KV allocation failed at layer %u\n", il);
                gemma4_graph_release(g);
                return NULL;
            }
            g->kv_bytes += bytes;
            continue;
        }
        const uint64_t bytes = (uint64_t)rows * ds4_gemma4_kv_row(il);
        g->kcache[il] = ds4_gpu_tensor_alloc(bytes);
        g->vcache[il] = ds4_gpu_tensor_alloc(bytes);
        if (!g->kcache[il] || !g->vcache[il]) {
            fprintf(stderr, "ds4: Gemma-4 KV allocation failed at layer %u\n", il);
            gemma4_graph_release(g);
            return NULL;
        }
        g->kv_bytes += 2u * bytes;
    }
    g->moe = ds4_gpu_g4_moe_create(g->gvq, rows);
    const uint64_t split = gemma4_split_peak(ctx, cap, drafts);
    if (!g->moe || !gemma4_scalars(g, m, w) || !gemma4_graph_reset(g) ||
        !ds4_gpu_g4_split_reserve(split)) {
        gemma4_graph_release(g);
        return NULL;
    }
    g->ready = true;
    if (getenv("DS4_GEMMA4_DEBUG")) {
        /* The norm weight the graph will read, straight from the map, so a bad
         * pointer or a bad type cannot masquerade as a kernel fault: a BF16
         * table read as float32 once turned 1.70..30.6 into NaN. */
        const ds4_tensor *t = w->gemma4[0].norm[0];
        if (t && m->map && t->abs_offset + t->bytes <= m->size && t->bytes >= 2u * G4_EMBED) {
            const uint16_t *bits = (const uint16_t *)((const uint8_t *)m->map + t->abs_offset);
            float low = INFINITY, high = -INFINITY, peak = 0.0f;
            uint32_t peak_at = 0, bad = 0;
            for (uint32_t d = 0; d < G4_EMBED; d++) {
                const uint32_t wide = (uint32_t)bits[d] << 16;
                float value;
                memcpy(&value, &wide, sizeof(value));
                if (!isfinite(value)) { bad++; continue; }
                if (value < low) { low = value; }
                if (value > high) { high = value; }
                if (fabsf(value) > fabsf(peak)) { peak = value; peak_at = d; }
            }
            fprintf(stderr, "ds4: G4 norm0 abs=%llu type=%u bytes=%llu "
                "range=[%.6g, %.6g] peak=%u:%.6g bad=%u\n",
                (unsigned long long)t->abs_offset, t->type, (unsigned long long)t->bytes,
                (double)low, (double)high, peak_at, (double)peak, bad);
        }
    }
    /* The session's own numbers, term for term what this function allocates:
     * the KV rows, the activation set, the linear (GVQ) workspace and the
     * routed-expert scratch. gemma4_session_memory (ds4_gemma4_bind.inc)
     * prices these plus any growth of the process split buffer. The
     * crash this line answers was a configuration that passed the quote and
     * then missed by 65 KiB in the first forward. */
    const uint64_t ws_act = gemma4_activation_bytes(cap);
    const uint64_t ws_lin = ds4_gpu_gvq_workspace_linear(rows);
    const uint64_t ws_moe = ds4_gpu_g4_moe_bytes(rows);
    fprintf(stderr,
        "ds4: Gemma-4 graph ctx=%u chunk=%u rows=%u KV=%.2f GiB "
        "workspace=%.1f MiB (activation %.1f + linear %.1f + moe %.1f) "
        "session=%.2f GiB process-split=%.1f MiB\n",
        ctx, cap, rows, (double)g->kv_bytes / 1073741824.0,
        (double)(ws_act + ws_lin + ws_moe) / 1048576.0,
        (double)ws_act / 1048576.0, (double)ws_lin / 1048576.0,
        (double)ws_moe / 1048576.0,
        (double)(g->kv_bytes + ws_act + ws_lin + ws_moe) / 1073741824.0,
        (double)split / 1048576.0);
    /* The row format selects the kernel, so the cost is not just bytes:
     * bf16 rows take the tensor-core MMA kernel, E4M3 rows take the scalar
     * g4_attn_fp8_kernel unless the tensor-core E4M3 paths are on
     * (docs/models/gemma4-vq.md, "The full-layer KV lane"). Measured on the GB10 at
     * 32,768 tokens: the scalar E4M3 lane is 9.6x slower at prefill and 61x
     * at decode than the bf16 lane. Say it at boot so the choice is loud. */
    if (g->full_fp8) {
        const bool mma = g4_attn_mma();
        const bool split = g4_attn_split() && g4_attn_split_mma();
        ds4_log(stderr, DS4_LOG_TIMING, "ds4: Gemma-4 full-layer KV: %s\n",
            mma && split
                ? "E4M3 rows (tensor-core prefill and split-K decode)"
                : mma
                    ? "E4M3 rows (tensor-core prefill; scalar decode: 61x slower than bf16 at 32K)"
                    : split
                        ? "E4M3 rows (scalar prefill: 9.6x slower than bf16 at 32K; split-K decode)"
                        : "E4M3 rows (scalar attention: 9.6x slower prefill, 61x slower decode at 32K than bf16)");
    } else {
        ds4_log(stderr, DS4_LOG_TIMING,
            "ds4: Gemma-4 full-layer KV: bf16 rows (tensor-core attention)\n");
    }
    return g;
}

static bool gemma4_graph_reset(ds4_gemma4_graph *g) {
    g->position = 0;
    g->high = g->restored = 0;
    g->failed = false;
    g->logits_src = NULL;
    g->logits_src_off = 0;
    g->last_argmax = -1;
    g->host_logits_valid = false;
    /* The published hidden belongs to a forward this reset discards. */
    gemma4_mtp_drop_hidden(g);
    return true;
}

static bool gemma4_read_logits_into(ds4_gemma4_graph *g, const ds4_gpu_tensor *src,
        uint64_t offset, float *dst) {
    if (!g || !src || !dst ||
        !ds4_gpu_tensor_read(src, offset, dst, (uint64_t)DS4_N_VOCAB * sizeof(float))) {
        return false;
    }
    uint32_t bad = 0;
    for (uint32_t i = 0; i < DS4_N_VOCAB; i++) {
        if (!isfinite(dst[i])) { bad++; }
    }
    if (bad) {
        fprintf(stderr, "ds4: Gemma-4 logits hold %u non-finite values of %u\n",
            bad, (uint32_t)DS4_N_VOCAB);
        return false;
    }
    g->host_logits_valid = true;
    g->last_argmax = sample_argmax(dst, DS4_N_VOCAB);
    return true;
}

static bool gemma4_ensure_logits_buf(ds4_gemma4_graph *g, float *dst) {
    if (!g || g->failed || !dst) { return false; }
    if (g->host_logits_valid) { return true; }
    if (!g->logits_src) { return false; }
    return gemma4_read_logits_into(g, g->logits_src, g->logits_src_off, dst);
}

/* Whether `g` can resume at position k: the full layers keep every
 * position, the sliding ring (layer 0 slides) must still hold the window
 * under k. */
static bool gemma4_graph_keeps(const ds4_gemma4_graph *g, uint32_t k) {
    return gemma4_ring_keeps(ds4_gemma4_kv_rows(0u, g->ctx, g->cap),
                             g->high, g->restored, k);
}

/* Development probe: with DS4_GEMMA4_DEBUG=1, print the leading values of a
 * stage so a numeric break names its stage. Silent in normal runs. */
static void gemma4_probe_at(const ds4_gpu_tensor *t, uint32_t il, const char *stage) {
    if (!getenv("DS4_GEMMA4_DEBUG") || !t) { return; }
    float host[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!ds4_gpu_tensor_read(t, 0, host, sizeof(host))) {
        fprintf(stderr, "ds4: G4 L%u %s: readback failed\n", il, stage);
        return;
    }
    fprintf(stderr, "ds4: G4 L%u %s: %.6g %.6g %.6g %.6g\n", il, stage,
        (double)host[0], (double)host[1], (double)host[2], (double)host[3]);
}

/* Whole-buffer companion to gemma4_probe_at: counts non-finite values and
 * names the first, so a bad row cannot hide behind a good first float. */
static void gemma4_scan(const ds4_gpu_tensor *t, uint64_t count, uint32_t il, const char *stage) {
    if (!getenv("DS4_GEMMA4_DEBUG") || !t || !count || count > 268435456u) { return; }
    float *host = (float *)malloc(count * sizeof(float));
    if (!host) { return; }
    if (!ds4_gpu_tensor_read(t, 0, host, count * sizeof(float))) {
        fprintf(stderr, "ds4: G4 L%u %s: scan readback failed\n", il, stage);
        free(host);
        return;
    }
    uint64_t bad = 0, first = 0;
    uint64_t where[4] = {0, 0, 0, 0};
    float there[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float low = INFINITY, high = -INFINITY;
    for (uint64_t i = 0; i < count; i++) {
        const float v = host[i];
        if (!isfinite(v)) {
            if (!bad) { first = i; }
            if (bad < 4u) { where[bad] = i; there[bad] = v; }
            bad++;
            continue;
        }
        if (v < low) { low = v; }
        if (v > high) { high = v; }
    }
    fprintf(stderr, "ds4: G4 L%u %s: %llu/%llu non-finite first=%llu range=[%.6g, %.6g]\n",
        il, stage, (unsigned long long)bad, (unsigned long long)count,
        (unsigned long long)first, (double)low, (double)high);
    for (uint32_t i = 0; i < 4u; i++) {
        if (i >= bad) { break; }
        fprintf(stderr, "ds4: G4 L%u %s: bad[%u]=[%llu] %.6g\n", il, stage, i,
            (unsigned long long)where[i], (double)there[i]);
    }
    free(host);
}

/* Same probe at one row of a row-major buffer, so a multi-row launch can be
 * compared against the same token computed alone. */
static void gemma4_probe_row(const ds4_gpu_tensor *t, uint32_t il, const char *stage,
        uint32_t row, uint32_t width) {
    if (!getenv("DS4_GEMMA4_DEBUG") || !t || !width) { return; }
    float host[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!ds4_gpu_tensor_read(t, (uint64_t)row * width * sizeof(float), host, sizeof(host))) {
        fprintf(stderr, "ds4: G4 L%u %s row %u: readback failed\n", il, stage, row);
        return;
    }
    fprintf(stderr, "ds4: G4 L%u %s row %u: %.6g %.6g %.6g %.6g\n", il, stage, row,
        (double)host[0], (double)host[1], (double)host[2], (double)host[3]);
}

/* Full-row fingerprint: a 32-bit FNV-1a over the row's bytes, so a whole row
 * can be compared between two launch shapes without printing 2816 values. */
static void gemma4_row_hash(const ds4_gpu_tensor *t, uint32_t il, const char *stage,
        uint32_t row, uint32_t width) {
    if (!getenv("DS4_GEMMA4_DEBUG") || !t || !width || width > 65536u) { return; }
    float *host = (float *)malloc((size_t)width * sizeof(float));
    if (!host) { return; }
    if (!ds4_gpu_tensor_read(t, (uint64_t)row * width * sizeof(float), host,
            (uint64_t)width * sizeof(float))) {
        fprintf(stderr, "ds4: G4 L%u %s row %u: hash readback failed\n", il, stage, row);
        free(host);
        return;
    }
    const uint8_t *bytes = (const uint8_t *)host;
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < (size_t)width * sizeof(float); i++) {
        hash ^= bytes[i];
        hash *= 16777619u;
    }
    fprintf(stderr, "ds4: G4 L%u %s row %u hash=%08x\n", il, stage, row, hash);
    free(host);
}

/* Stage hashes are on at layer 0. DS4_GEMMA4_HASH_LAYER=N adds the same
 * stage set at layer N (localizing a row-count divergence to one block), and
 * DS4_GEMMA4_HASH_LAYERS=all hashes every layer's block output (finding the
 * first layer a row count changes). Both are silent without the variable. */
static uint32_t gemma4_hash_layer(void) {
    const char *value = getenv("DS4_GEMMA4_HASH_LAYER");
    if (!value || !*value) { return G4_LAYERS; }
    char *end = NULL;
    const unsigned long parsed = strtoul(value, &end, 10);
    return end != value && !*end && parsed < G4_LAYERS ? (uint32_t)parsed : G4_LAYERS;
}

static bool gemma4_hash_layers(void) {
    const char *value = getenv("DS4_GEMMA4_HASH_LAYERS");
    return value && !strcmp(value, "all");
}

/* A grouped prefill bit-identical to the one-row path repeats the one-row
 * call per row. That makes prefill read every weight once per
 * token. The sibling VQ families batch instead (Ling-3.1's l31_mm_many,
 * A.X-K2's axk2_mm_many: one ds4_gpu_gvq_linear_many over all rows), so the
 * weight is restored once per chunk and the GEMM amortizes it. The grouped
 * Q4 kernel has its own FMA order from two rows up (cuda/glm_vq_q4m.cuh),
 * which is the price of the batch. DS4_GEMMA4_EXACT_PREFILL=1 restores the
 * one-row calls for the chunk-size exactness gate. */
static bool gemma4_exact_prefill(void) {
    return ds4_gemma4_knob_bool("DS4_GEMMA4_EXACT_PREFILL");
}

/* Gemma's own Q4_K decode (cuda/gemma4_q4_decode.cuh), opt-in
 * (DS4_GEMMA4_Q4_DECODE=1). Covers 1..8 verify/decode rows without falling
 * back to glmvq_q4_small under 4 MiB; the default stays on the shared
 * dispatcher because the kernel's arithmetic moves the 8K MTP acceptance
 * down (2.72 -> 2.42 kept tokens per round, 108.8 -> 93.1 tok/s on the
 * 4070 SUPER). */
static bool g4_q4_decode(void) {
    static int on = -1;
    if (on < 0) {
        on = ds4_gemma4_knob_bool("DS4_GEMMA4_Q4_DECODE");
    }
    return on != 0;
}

/* Q4_K projections of one input: the batched prefill path, or the one-row
 * path the exactness gate measures. Decode and small verify widths (1..8) take
 * the Gemma Q4_K multi-row kernel when enabled and all matrices are Q4_K;
 * wider prefill falls through to the shared dispatcher. */
static bool gemma4_projection_rows(ds4_gemma4_graph *g, ds4_gpu_tensor *const *outs,
        const uint32_t *weights, const uint32_t *widths, uint32_t count,
        const ds4_gpu_tensor *in, uint32_t rows, uint32_t cols) {
    if ((rows == 1u || (rows <= (uint32_t)G4_HEAD_ROWS && !gemma4_exact_prefill())) &&
        g4_q4_decode() &&
        ds4_gpu_g4_q4_many(g->gvq, outs, weights, count, in, rows) != 0) {
        return true;
    }
    if (rows == 1 || !gemma4_exact_prefill()) {
        return ds4_gpu_gvq_linear_many(g->gvq, outs, weights, count, in, rows, DS4_GVQ_BF16) != 0;
    }
    for (uint32_t r = 0; r < rows; r++) {
        ds4_gpu_tensor *in_row = ds4_gpu_tensor_view(in, (uint64_t)r * cols * sizeof(float),
            (uint64_t)cols * sizeof(float));
        if (!in_row) { return false; }
        for (uint32_t c = 0; c < count; c++) {
            ds4_gpu_tensor *out_row = ds4_gpu_tensor_view(outs[c],
                (uint64_t)r * widths[c] * sizeof(float), (uint64_t)widths[c] * sizeof(float));
            const bool ok = out_row && ds4_gpu_gvq_linear(g->gvq, out_row, weights[c], in_row,
                1u, DS4_GVQ_BF16) != 0;
            ds4_gpu_tensor_free(out_row);
            if (!ok) {
                ds4_gpu_tensor_free(in_row);
                return false;
            }
        }
        ds4_gpu_tensor_free(in_row);
    }
    return true;
}

/* Decode-only grouped-KV attention; DS4_GEMMA4_ATTN_FAST=0 restores the
 * oracle kernel. */
static bool g4_attn_fast(void) {
    static int fast = -1;
    if (fast < 0) {
        fast = !ds4_gemma4_knob_off("DS4_GEMMA4_ATTN_FAST");
    }
    return fast != 0;
}

/* Prefill (rows > 1) grouped-KV attention with the shared K/V tile;
 * DS4_GEMMA4_ATTN_PREFILL=0 restores the oracle. Separate from
 * DS4_GEMMA4_ATTN_FAST so the two can be measured apart. */
static bool g4_attn_prefill(void) {
    static int on = -1;
    if (on < 0) {
        on = !ds4_gemma4_knob_off("DS4_GEMMA4_ATTN_PREFILL");
    }
    return on != 0;
}

/* Tensor-core prefill attention (cuda/gemma4_attn_mma.cuh);
 * DS4_GEMMA4_ATTN_MMA=0 restores the tile kernel. It is the parity-gated
 * path, not the bit-exact one: the MTP verify widths stay on the tile. */
static bool g4_attn_mma(void) {
    static int on = -1;
    if (on < 0) {
        on = !ds4_gemma4_knob_off("DS4_GEMMA4_ATTN_MMA");
    }
    return on != 0;
}

/* Tensor-core split-K decode for the full layers
 * (cuda/gemma4_attn_split_mma.cuh); DS4_GEMMA4_ATTN_SPLIT_MMA=0 keeps the
 * scalar split kernel. */
static bool g4_attn_split_mma(void) {
    static int on = -1;
    if (on < 0) {
        on = !ds4_gemma4_knob_off("DS4_GEMMA4_ATTN_SPLIT_MMA");
    }
    return on != 0;
}

/* Split-K decode attention (cuda/gemma4_attn_split.cuh);
 * DS4_GEMMA4_ATTN_SPLIT=0 keeps one CTA per KV head. The per-key arithmetic
 * is the fast kernel's; the combine order differs. */
static bool g4_attn_split(void) {
    static int on = -1;
    if (on < 0) {
        on = !ds4_gemma4_knob_off("DS4_GEMMA4_ATTN_SPLIT");
    }
    return on != 0;
}

/* Fused RMSNorm + RoPE; DS4_GEMMA4_FUSE_ROPE=0 restores the two kernels,
 * whose arithmetic it keeps. */
static bool g4_fuse_rope(void) {
    static int on = -1;
    if (on < 0) {
        on = !ds4_gemma4_knob_off("DS4_GEMMA4_FUSE_ROPE");
    }
    return on != 0;
}

/* The family's own BF16 vocabulary head; DS4_GEMMA4_HEAD_GEMV=0 restores
 * the shared linear. */
static bool g4_head_gemv(void) {
    static int on = -1;
    if (on < 0) {
        on = !ds4_gemma4_knob_off("DS4_GEMMA4_HEAD_GEMV");
    }
    return on != 0;
}

/* The family's own router projection; DS4_GEMMA4_ROUTER_DOT=0 restores the
 * shared linear. */
static bool g4_router_dot(void) {
    static int on = -1;
    if (on < 0) {
        on = !ds4_gemma4_knob_off("DS4_GEMMA4_ROUTER_DOT");
    }
    return on != 0;
}

/* Dense down through the batch warp8 Q8_0 kernel; DS4_GEMMA4_Q8_BATCH=0
 * restores the shared dispatcher. */
static bool gemma4_q8_batch(void) {
    static int on = -1;
    if (on < 0) {
        on = !ds4_gemma4_knob_off("DS4_GEMMA4_Q8_BATCH");
    }
    return on != 0;
}

/* Gemma's dense-down Q8_0 twin (cuda/gemma4_q8_down.cuh): the fixed 32-wide
 * dot, bit-identical at tile 4. DS4_GEMMA4_Q8_DOWN=0 restores the shared
 * entry. */
static bool gemma4_q8_down_twin(void) {
    return !ds4_gemma4_knob_off("DS4_GEMMA4_Q8_DOWN");
}

/* Token tile for the twin. 4 keeps the production sum; 8, 16 and 32 trade a
 * ~1e-7 relative fp32 reassociation for fewer weight passes and need the
 * family's token and NLL gate before they become a default. */
static uint32_t gemma4_q8_down_tok(void) {
    const char *v = getenv("DS4_GEMMA4_Q8_DOWN_TOK");
    if (!v || !*v) { return 4; }
    const unsigned long t = strtoul(v, NULL, 10);
    return (t == 8ul || t == 16ul || t == 32ul) ? (uint32_t)t : 4u;
}

/* Persistent layer-book MoE decode (cuda/gemma4_moe_persist.cuh), one token
 * only; DS4_GEMMA4_MOE_PERSIST=0 restores the per-expert loop. */
static bool g4_moe_persist(void) {
    static int on = -1;
    if (on < 0) {
        on = !ds4_gemma4_knob_off("DS4_GEMMA4_MOE_PERSIST");
    }
    return on != 0;
}

/* One layer, reference order (semantics 3.6). Returns false on the first
 * failed launch, naming the step: the wrappers report the CUDA error, this
 * names which stage of the block produced it. */
#define G4_STEP(call, step) do { \
    if (!(call)) { \
        fprintf(stderr, "ds4: Gemma-4 layer %u %s failed\n", il, step); \
        return false; \
    } \
} while (0)

/* Cache-miss fallback (DS4_GEMMA4_MOE_MISS=cpu): a route whose expert is
 * absent while the slot pool is full is computed on the host instead of
 * evicting a resident one. Only selected resident or newly staged experts
 * enter the GPU sum. Host contributions retain the ordered rounded add. */
static bool gemma4_moe_miss_cpu(void) {
    static int on = -1;
    if (on < 0) { on = ds4_gemma4_knob_miss_cpu(); }
    return on != 0;
}

static bool gemma4_moe_run_mix(ds4_gemma4_graph *g, const ds4_model *m,
        const ds4_weights *w, uint32_t il, const uint32_t *experts) {
    int32_t ids[G4_USED], gids[G4_USED];
    float ws[G4_USED], hx[G4_EMBED], hd[G4_EMBED];
    uint32_t cpu[G4_USED], ncpu = 0;
    if (!g->stream ||
        !ds4_gpu_tensor_read(g->selected, 0, ids, sizeof(ids)) ||
        !ds4_gpu_tensor_read(g->weights, 0, ws, sizeof(ws))) {
        return false;
    }
    uint32_t free_slots = g->stream->free_slots;
    int32_t first_gpu = -1;
    for (uint32_t i = 0; i < G4_USED; i++) {
        if (ids[i] < 0 || (uint32_t)ids[i] >= G4_EXPERTS) { return false; }
        if (gemma4_stream_find(g->stream, il, (uint32_t)ids[i]) < 0) {
            if (!free_slots) { cpu[ncpu++] = i; continue; }
            free_slots--; /* Each top-k expert occurs once in this row. */
        }
        gids[i] = ids[i];
        first_gpu = ids[i];
    }
    ds4_gpu_g4_moe_note_routes(il, ids, G4_USED);
    if (!ncpu) {
        return gemma4_stream_stage(g->stream, m, w, il, NULL, 0, 1, ids) &&
            ds4_gpu_g4_moe_run_ids_sel(g->moe, g->exp_acc, g->norm, g->selected,
                g->weights, experts, g->stream->ids, 1u, il);
    }
    if (first_gpu < 0) {
        if (!ds4_gpu_tensor_fill_f32(g->exp_acc, 0.0f, G4_EMBED)) { return false; }
    } else {
        /* Stage a whole row with repeats, then omit CPU lanes from the
         * per-expert gather/scatter. A repeat is never a second GPU route. */
        for (uint32_t k = 0; k < ncpu; k++) { gids[cpu[k]] = first_gpu; }
        if (!gemma4_stream_stage(g->stream, m, w, il, NULL, 0, 1, gids)) { return false; }
        for (uint32_t k = 0; k < ncpu; k++) { gids[cpu[k]] = -1; }
        if (!ds4_gpu_g4_moe_run_ids(g->moe, g->exp_acc, g->norm, g->weights,
                experts, gids, 1u, il)) { return false; }
    }
    if (!ds4_gpu_tensor_read(g->norm, 0, hx, (uint64_t)G4_EMBED * sizeof(float))) {
        return false;
    }
    /* The attention output has already been projected into the residual. */
    for (uint32_t k = 0; k < ncpu; k++) {
        const uint32_t i = cpu[k];
        if (!ds4_gpu_g4_cpu_moe_expert(g->gvq, experts, (uint32_t)ids[i], hx, hd) ||
            !ds4_gpu_tensor_write(g->attn, 0, hd, sizeof(hd)) ||
            !ds4_gpu_g4_moe_add_one(g->exp_acc, g->attn, ws[i], G4_EMBED)) {
            return false;
        }
    }
    return true;
}

/* The MoE over one layer's routes. Without the stream this is the single
 * grouped call. With it, the stage admits the largest row prefix whose
 * expert union fits the cache and the same grouped kernel runs over that
 * prefix with the host-side route ids the stage already read. */
static bool gemma4_moe_run(ds4_gemma4_graph *g, const ds4_model *m,
        const ds4_weights *w, uint32_t il, const uint32_t *experts, uint32_t rows) {
    if (!g->stream) {
        /* Per-layer host placement (DS4_GEMMA4_MOE_CPU_LAYERS=N): layers
         * below N keep their experts host-cold in the mmap and run their
         * top-8 on the CPU, exactly as DS4_GEMMA4_CPU_MOE=1 does for every
         * layer; layers at or above N keep theirs device-resident and take
         * the path below unchanged. The choice is made here, per layer, so a
         * mixed model needs no route split and no order change: a CPU
         * layer's accumulation stays one ascending host walk
         * (cpu_moe.cuh:373-379) and a GPU layer's stays the device
         * scatter's. N = 0 leaves this branch cold, so the default keeps the
         * persistent and grouped kernels exactly as measured. */
        if (il < gemma4_moe_cpu_layers()) {
            return ds4_gpu_g4_moe_run_cpu(g->moe, g->exp_acc, g->norm,
                g->selected, g->weights, experts, rows, il) != 0;
        }
        if ((rows == 1u || (rows <= (uint32_t)G4_HEAD_ROWS && !gemma4_exact_prefill())) &&
            g4_moe_persist() &&
            ds4_gpu_g4_moe_run_persist_rows(g->moe, g->exp_acc, g->norm, g->selected,
                g->weights, experts, rows, il) != 0) {
            return true;
        }
        return ds4_gpu_g4_moe_run(g->moe, g->exp_acc, g->norm, g->selected,
            g->weights, experts, rows, il) != 0;
    }
    if (rows == 1u && gemma4_moe_miss_cpu()) {
        return gemma4_moe_run_mix(g, m, w, il, experts);
    }
    if (g->stream->count >= (uint32_t)(G4_LAYERS * G4_EXPERTS) &&
        g->stream->free_slots == 0u && !gemma4_moe_miss_cpu() &&
        (rows == 1u || (rows <= (uint32_t)G4_HEAD_ROWS && !gemma4_exact_prefill())) &&
        g4_moe_persist() &&
        ds4_gpu_g4_moe_run_persist_rows(g->moe, g->exp_acc, g->norm, g->selected,
            g->weights, experts, rows, il) != 0) {
        return true;
    }
    for (uint32_t done = 0; done < rows;) {
        const uint32_t chunk = gemma4_stream_stage(g->stream, m, w, il,
            g->selected, done, rows - done, NULL);
        if (!chunk) { return false; }
        ds4_gpu_tensor *out = ds4_gpu_tensor_view(g->exp_acc,
            (uint64_t)done * G4_EMBED * sizeof(float),
            (uint64_t)chunk * G4_EMBED * sizeof(float));
        ds4_gpu_tensor *in = ds4_gpu_tensor_view(g->norm,
            (uint64_t)done * G4_EMBED * sizeof(float),
            (uint64_t)chunk * G4_EMBED * sizeof(float));
        /* Slot pressure can split a wide prefill into single rows. Keep the
         * decode and verify kernels tied to the original forward width. */
        ds4_gpu_tensor *sel = NULL;
        if (rows <= (uint32_t)G4_HEAD_ROWS) {
            sel = ds4_gpu_tensor_view(g->selected,
                (uint64_t)done * G4_USED * sizeof(uint32_t),
                (uint64_t)chunk * G4_USED * sizeof(uint32_t));
        }
        ds4_gpu_tensor *wt = ds4_gpu_tensor_view(g->weights,
            (uint64_t)done * G4_USED * sizeof(float),
            (uint64_t)chunk * G4_USED * sizeof(float));
        const bool ok = out && in && wt &&
            ds4_gpu_g4_moe_run_ids_sel(g->moe, out, in, sel, wt, experts,
                g->stream->ids, chunk, il) != 0;
        ds4_gpu_tensor_free(wt);
        ds4_gpu_tensor_free(sel);
        ds4_gpu_tensor_free(in);
        ds4_gpu_tensor_free(out);
        if (!ok) { return false; }
        done += chunk;
    }
    return true;
}

static bool gemma4_layer(ds4_gemma4_graph *g, ds4_model *m, ds4_weights *w,
        uint32_t il, uint32_t rows, uint32_t first, uint32_t counts_at) {
    const ds4_gemma4_layer *l = &w->gemma4[il];
    const uint32_t hash_layer = gemma4_hash_layer();
    const bool hash_stages = il == 0 || il == hash_layer;
    const uint32_t dim = gemma4_head_dim(il);
    const uint32_t kv = gemma4_kv_heads(il);
    const bool full = gemma4_is_full(il);
    const uint32_t heads_width = G4_HEADS * dim;
    const uint32_t kv_width = kv * dim;
    const uint32_t ring = full ? 0u : ds4_gemma4_kv_rows(il, g->ctx, g->cap);
    const uint32_t capacity = ds4_gemma4_kv_rows(il, g->ctx, g->cap);
    const ds4_gpu_tensor *inv = full ? g->inv_full : g->inv_sliding;
    const uint32_t pairs = full ? G4_GLOBAL_ROT : G4_ROT;

    gemma4_probe_at(g->cur, il, "cur in");
    G4_STEP(ds4_gpu_g4_rms(g->gvq, g->norm, g->cur, gemma4_index(m, l->norm[0]),
        rows, G4_EMBED, G4_RMS_EPS), "input norm");
    gemma4_probe_at(g->norm, il, "norm in");
    if (hash_stages) { gemma4_scan(g->norm, (uint64_t)rows * G4_EMBED, il, "norm in scan"); }
    uint32_t proj[3] = {gemma4_index(m, l->q), gemma4_index(m, l->k),
                        gemma4_index(m, l->v)};
    ds4_gpu_tensor *outs[3] = {g->q, g->k, g->v};
    const uint32_t count = full ? 2u : 3u;
    const uint32_t widths[3] = {heads_width, kv_width, kv_width};
    if (!gemma4_projection_rows(g, outs, proj, widths, count, g->norm, rows, G4_EMBED)) {
        fprintf(stderr, "ds4: Gemma-4 q/k/v projection failed at layer %u\n", il);
        return false;
    }
    if (hash_stages) {
        gemma4_scan(g->q, (uint64_t)rows * heads_width, il, "q scan");
        gemma4_scan(g->cur, (uint64_t)rows * G4_EMBED, il, "cur in scan");
    }
    gemma4_probe_at(g->q, il, "q proj");
    gemma4_probe_at(g->k, il, "k proj");
    if (hash_stages) { for (uint32_t r = 0; r < rows; r++) { gemma4_row_hash(g->q, il, "q proj", r, heads_width); } }
    if (hash_stages && rows > 1) {
        gemma4_probe_row(g->q, il, "q proj", rows - 1u, heads_width);
        gemma4_probe_row(g->k, il, "k proj", rows - 1u, kv_width);
    }
    if (full) {
        G4_STEP(ds4_gpu_tensor_copy(g->v, 0, g->k, 0,
            (uint64_t)rows * kv_width * sizeof(float)), "attention_k_eq_v copy");
    }
    if (g4_fuse_rope()) {
        G4_STEP(ds4_gpu_g4_rms_rope(g->gvq, g->q, g->q, gemma4_index(m, l->attn_norm[0]),
            g->positions, inv, rows, G4_HEADS, dim, pairs, G4_RMS_EPS), "query norm + rope");
        G4_STEP(ds4_gpu_g4_rms_rope(g->gvq, g->k, g->k, gemma4_index(m, l->attn_norm[1]),
            g->positions, inv, rows, kv, dim, pairs, G4_RMS_EPS), "key norm + rope");
        G4_STEP(ds4_gpu_g4_rms(g->gvq, g->v, g->v, DS4_GVQ_NO_LINK,
            rows * kv, dim, G4_RMS_EPS), "value norm");
    } else {
        G4_STEP(ds4_gpu_g4_rms(g->gvq, g->q, g->q, gemma4_index(m, l->attn_norm[0]),
            rows * G4_HEADS, dim, G4_RMS_EPS), "query norm");
        G4_STEP(ds4_gpu_g4_rms(g->gvq, g->k, g->k, gemma4_index(m, l->attn_norm[1]),
            rows * kv, dim, G4_RMS_EPS), "key norm");
        G4_STEP(ds4_gpu_g4_rms(g->gvq, g->v, g->v, DS4_GVQ_NO_LINK,
            rows * kv, dim, G4_RMS_EPS), "value norm");
        G4_STEP(ds4_gpu_g4_rope(g->q, g->positions, inv, rows, G4_HEADS, dim, pairs),
            "query rope");
        G4_STEP(ds4_gpu_g4_rope(g->k, g->positions, inv, rows, kv, dim, pairs),
            "key rope");
    }
    gemma4_probe_at(g->q, il, "q normed roped");
    gemma4_probe_at(g->k, il, "k normed roped");
    gemma4_probe_at(g->v, il, "v normed");
    if (full && g->full_fp8) {
        G4_STEP(ds4_gpu_g4_kv_store_fp8(g->fkcache[il], g->k, g->v, g->positions, rows,
            kv_width, kv, dim, ring, capacity), "key/value FP8 cache store");
        /* Until this unit every call here went to the scalar kernel
         * (cuda/gemma4_attn_fp8.cuh), whatever the row count, so a decode row
         * ran 16 warps over the whole cache. The two tensor-core paths take
         * the same knobs as their bf16 counterparts and fall back to the
         * scalar kernel otherwise. */
        const uint64_t row_bytes = ds4_gemma4_full_kv_row();
        if ((rows == 1u || (rows <= (uint32_t)G4_HEAD_ROWS && !gemma4_exact_prefill())) &&
            kv == G4_GLOBAL_KV_HEADS && dim == G4_GLOBAL_HEAD_DIM) {
            G4_STEP(gemma4_fp8_decode(g->attn, g->q, g->fkcache[il],
                g->positions, rows, first, G4_HEADS, 0u, counts_at),
                "attention");
        } else if (rows >= 16u && kv == 2u && dim == 512u && g4_attn_mma()) {
            G4_STEP(ds4_gpu_g4_attn_mma_fp8(g->attn, g->q, g->fkcache[il],
                g->positions, rows, first, G4_HEADS, kv, dim, 0u, ring, 0u, row_bytes),
                "attention");
        } else {
            G4_STEP(ds4_gpu_g4_attn_fp8(g->attn, g->q, g->fkcache[il], g->positions, rows,
                first, G4_HEADS, kv, dim, 0u, ring, 0u, row_bytes), "attention");
        }
        if (getenv("DS4_GEMMA4_ATTN_CMP") && rows >= 16u && (il == 0u || il == 5u) &&
            g4_attn_mma()) {
            /* One-layer probe for the E4M3 lane, the bf16 block's counterpart:
             * run the scalar FP8 kernel on the same Q and cache and report the
             * distance, so a frontier drift can be attributed to the kernel or
             * to its propagation through 30 layers of routing. */
            const uint64_t bytes = (uint64_t)rows * heads_width * sizeof(float);
            ds4_gpu_tensor *cmp = ds4_gpu_tensor_alloc(bytes);
            if (cmp && ds4_gpu_g4_attn_fp8(cmp, g->q, g->fkcache[il], g->positions,
                    rows, first, G4_HEADS, kv, dim, 0u, ring, 0u, row_bytes)) {
                float *a = (float *)malloc((size_t)bytes);
                float *b = (float *)malloc((size_t)bytes);
                if (a && b && ds4_gpu_tensor_read(g->attn, 0, a, bytes) &&
                    ds4_gpu_tensor_read(cmp, 0, b, bytes)) {
                    double num = 0.0, den = 0.0, mx = 0.0;
                    for (uint64_t i = 0; i < (uint64_t)rows * heads_width; i++) {
                        const double d = (double)a[i] - (double)b[i];
                        num += d * d;
                        den += (double)b[i] * b[i];
                        if (fabs(d) > mx) { mx = fabs(d); }
                    }
                    fprintf(stderr, "ds4: G4 L%u fp8 attn mma-vs-scalar relL2 %.6g max %.6g\n",
                        il, sqrt(num / (den > 0.0 ? den : 1.0)), mx);
                }
                free(a);
                free(b);
            }
            if (cmp) { ds4_gpu_tensor_free(cmp); }
        }
    } else {
        G4_STEP(ds4_gpu_g4_kv_store(g->kcache[il], g->k, g->positions, rows, kv_width,
            ring, capacity), "key cache store");
        G4_STEP(ds4_gpu_g4_kv_store(g->vcache[il], g->v, g->positions, rows, kv_width,
            ring, capacity), "value cache store");
        if ((rows == 1u || (rows <= (uint32_t)G4_HEAD_ROWS && !gemma4_exact_prefill())) &&
            g4_attn_split()) {
            G4_STEP(ds4_gpu_g4_attn_split(g->attn, g->q, g->kcache[il], g->vcache[il],
                g->positions, rows, counts_at, G4_HEADS, kv, dim, full ? 0u : G4_WINDOW,
                ring, 0u, G4_POS_DEVICE), "attention");
        } else if (rows == 1u && g4_attn_fast()) {
            G4_STEP(ds4_gpu_g4_attn_fast(g->attn, g->q, g->kcache[il], g->vcache[il],
                g->positions, rows, first, G4_HEADS, kv, dim, full ? 0u : G4_WINDOW,
                ring, 0u), "attention");
        } else if (rows >= 16u && g4_attn_mma()) {
            G4_STEP(ds4_gpu_g4_attn_mma(g->attn, g->q, g->kcache[il], g->vcache[il],
                g->positions, rows, first, G4_HEADS, kv, dim, full ? 0u : G4_WINDOW,
                ring, 0u), "attention");
            if (getenv("DS4_GEMMA4_ATTN_CMP") && (il == 0u || il == 5u)) {
                /* One-layer parity probe: run the tile kernel on the same Q/K/V
                 * and report the attention output's distance. The model gate
                 * (frontier logits) cannot say whether a drift is the kernel
                 * or its propagation through 30 layers. */
                const uint64_t bytes = (uint64_t)rows * heads_width * sizeof(float);
                ds4_gpu_tensor *cmp = ds4_gpu_tensor_alloc(bytes);
                if (cmp && ds4_gpu_g4_attn_tile(cmp, g->q, g->kcache[il], g->vcache[il],
                        g->positions, rows, first, G4_HEADS, kv, dim,
                        full ? 0u : G4_WINDOW, ring, 0u)) {
                    float *a = (float *)malloc((size_t)bytes);
                    float *b = (float *)malloc((size_t)bytes);
                    if (a && b && ds4_gpu_tensor_read(g->attn, 0, a, bytes) &&
                        ds4_gpu_tensor_read(cmp, 0, b, bytes)) {
                        double num = 0.0, den = 0.0, mx = 0.0;
                        for (uint64_t i = 0; i < (uint64_t)rows * heads_width; i++) {
                            const double d = (double)a[i] - (double)b[i];
                            num += d * d;
                            den += (double)b[i] * b[i];
                            if (fabs(d) > mx) { mx = fabs(d); }
                        }
                        fprintf(stderr, "ds4: G4 L%u attn mma-vs-tile relL2 %.6g max %.6g\n",
                            il, sqrt(num / (den > 0.0 ? den : 1.0)), mx);
                    }
                    free(a);
                    free(b);
                }
                if (cmp) { ds4_gpu_tensor_free(cmp); }
            }
        } else if (rows > 1u && g4_attn_prefill()) {
            G4_STEP(ds4_gpu_g4_attn_tile(g->attn, g->q, g->kcache[il], g->vcache[il],
                g->positions, rows, first, G4_HEADS, kv, dim, full ? 0u : G4_WINDOW,
                ring, 0u), "attention");
        } else {
            G4_STEP(ds4_gpu_g4_attn(g->attn, g->q, g->kcache[il], g->vcache[il], g->positions,
                rows, first, G4_HEADS, kv, dim, full ? 0u : G4_WINDOW, ring, 0u), "attention");
        }
    }
    gemma4_probe_at(g->attn, il, "attn out");
    if (hash_stages) { for (uint32_t r = 0; r < rows; r++) { gemma4_row_hash(g->attn, il, "attn out", r, heads_width); } }
    if (hash_stages && rows > 1) { gemma4_probe_row(g->attn, il, "attn out", rows - 1u, heads_width); }
    uint32_t o_proj[1] = {gemma4_index(m, l->o)};
    const uint32_t o_width[1] = {G4_EMBED};
    G4_STEP(gemma4_projection_rows(g, &g->branch, o_proj, o_width, 1u, g->attn, rows,
        heads_width), "o projection");
    G4_STEP(ds4_gpu_g4_rms(g->gvq, g->branch, g->branch, gemma4_index(m, l->norm[1]),
        rows, G4_EMBED, G4_RMS_EPS), "post-attention norm");
    G4_STEP(ds4_gpu_add_tensor(g->cur, g->cur, g->branch,
        (uint32_t)((uint64_t)rows * G4_EMBED)), "attention residual");
    G4_STEP(ds4_gpu_gvq_round(g->cur, (uint64_t)rows * G4_EMBED), "attention round");
    gemma4_probe_at(g->cur, il, "cur after attn");
    if (hash_stages) { for (uint32_t r = 0; r < rows; r++) { gemma4_row_hash(g->cur, il, "cur after attn", r, G4_EMBED); } }

    /* Dense branch: pre-FFN norm, GELU(product), down (Q8_0 from the map),
     * then post_feedforward_layernorm_1 (list index 5). */
    G4_STEP(ds4_gpu_g4_rms(g->gvq, g->norm, g->cur, gemma4_index(m, l->norm[2]),
        rows, G4_EMBED, G4_RMS_EPS), "pre-FFN norm");
    uint32_t dense[2] = {gemma4_index(m, l->dense_gate), gemma4_index(m, l->dense_up)};
    const uint32_t dense_width[2] = {G4_DENSE, G4_DENSE};
    ds4_gpu_tensor *dense_out[2] = {g->dense_g, g->dense_u};
    bool dense_ok;
    if ((rows == 1u || (rows <= (uint32_t)G4_HEAD_ROWS && !gemma4_exact_prefill())) &&
        g4_q4_decode() &&
        ds4_gpu_g4_q4_glu(g->gvq, g->dense_mid, dense[0], dense[1], g->norm, rows) != 0) {
        dense_ok = true;
    } else {
        dense_ok = gemma4_projection_rows(g, dense_out, dense, dense_width, 2u, g->norm, rows,
                G4_EMBED) &&
            ds4_gpu_g4_gelu(g->dense_mid, g->dense_g, g->dense_u, (uint64_t)rows * G4_DENSE);
    }
    if (dense_ok && gemma4_q8_batch() && !gemma4_exact_prefill()) {
        /* Gemma's dense down is K = 8*256 + 64; the shared dispatcher's
         * tile path refuses it and falls to the per-element preq kernel.
         * The batch warp8 entry keeps every thread busy (see ds4_cuda.cu). */
        dense_ok = gemma4_q8_down_twin()
            ? ds4_gpu_gemma4_q8_down_batch(g->branch, m->map, m->size,
                l->dense_down->abs_offset, G4_DENSE, G4_EMBED, g->dense_mid, rows,
                gemma4_q8_down_tok()) != 0
            : ds4_gpu_matmul_q8_0_dense_batch(g->branch, m->map, m->size,
                l->dense_down->abs_offset, G4_DENSE, G4_EMBED, g->dense_mid, rows) != 0;
    } else if (dense_ok && (rows == 1 || !gemma4_exact_prefill())) {
        /* The Q8_0 dense kernel takes the token count directly; one call
         * over the chunk restores the matrix once, like the Q4 projections
         * above. */
        dense_ok = ds4_gpu_matmul_q8_0_tensor(g->branch, m->map, m->size,
            l->dense_down->abs_offset, G4_DENSE, G4_EMBED, g->dense_mid, rows) != 0;
    } else if (dense_ok) {
        /* Exactness gate: the one-row call per row. */
        for (uint32_t r = 0; r < rows; r++) {
            ds4_gpu_tensor *in_row = ds4_gpu_tensor_view(g->dense_mid,
                (uint64_t)r * G4_DENSE * sizeof(float), (uint64_t)G4_DENSE * sizeof(float));
            ds4_gpu_tensor *out_row = ds4_gpu_tensor_view(g->branch,
                (uint64_t)r * G4_EMBED * sizeof(float), (uint64_t)G4_EMBED * sizeof(float));
            dense_ok = in_row && out_row && ds4_gpu_matmul_q8_0_tensor(out_row, m->map, m->size,
                l->dense_down->abs_offset, G4_DENSE, G4_EMBED, in_row, 1u) != 0;
            ds4_gpu_tensor_free(in_row);
            ds4_gpu_tensor_free(out_row);
            if (!dense_ok) { break; }
        }
    }
    if (!dense_ok ||
        !ds4_gpu_g4_rms(g->gvq, g->branch, g->branch, gemma4_index(m, l->norm[5]), rows, G4_EMBED, G4_RMS_EPS)) {
        fprintf(stderr, "ds4: Gemma-4 dense FFN failed at layer %u\n", il);
        return false;
    }
    gemma4_probe_at(g->dense_mid, il, "dense mid");
    gemma4_probe_at(g->branch, il, "dense down normed");
    if (hash_stages) { for (uint32_t r = 0; r < rows; r++) { gemma4_row_hash(g->branch, il, "dense down normed", r, G4_EMBED); } }

    /* Router reads the post-attention residual, not the FFN input. */
    uint32_t router[1] = {gemma4_index(m, l->router)};
    const uint32_t router_width[1] = {G4_EXPERTS};
    bool router_ok = ds4_gpu_g4_router_input(g->gvq, g->tmp, g->cur,
        gemma4_index(m, l->router_scale), rows, G4_EMBED, G4_RMS_EPS, G4_ROUTER_ROOT);
    if (router_ok) {
        const bool own_dot = g4_router_dot() &&
            (rows == 1u || (rows <= (uint32_t)G4_HEAD_ROWS && !gemma4_exact_prefill()));
        router_ok = own_dot
            ? ds4_gpu_g4_router_logits(g->gvq, g->router_logits,
                gemma4_index(m, l->router), g->tmp, rows) != 0
            : gemma4_projection_rows(g, &g->router_logits, router, router_width,
                1u, g->tmp, rows, G4_EMBED);
        if (!router_ok && own_dot) {
            router_ok = gemma4_projection_rows(g, &g->router_logits, router,
                router_width, 1u, g->tmp, rows, G4_EMBED);
        }
    }
    if (!router_ok ||
        !ds4_gpu_g4_router(g->gvq, g->selected, g->weights, g->router_logits,
            gemma4_index(m, l->router_per_expert), rows)) {
        fprintf(stderr, "ds4: Gemma-4 router failed at layer %u\n", il);
        return false;
    }
    gemma4_probe_at(g->tmp, il, "router input");
    if (hash_stages) { for (uint32_t r = 0; r < rows; r++) { gemma4_row_hash(g->tmp, il, "router input", r, G4_EMBED); } }
    gemma4_probe_at(g->router_logits, il, "router logits");
    if (hash_stages && getenv("DS4_GEMMA4_DEBUG")) {
        /* The route is discontinuous: a 1-ULP input change can swap an expert,
         * so the selection is printed beside the logits. */
        uint32_t sel[G4_USED] = {0};
        float w[G4_USED] = {0.0f};
        const uint64_t at = (uint64_t)(rows - 1u) * G4_USED * sizeof(uint32_t);
        if (ds4_gpu_tensor_read(g->selected, at, sel, sizeof(sel)) &&
            ds4_gpu_tensor_read(g->weights, at, w, sizeof(w))) {
            fprintf(stderr, "ds4: G4 L%u route row %u:", il, rows - 1u);
            for (uint32_t i = 0; i < G4_USED; i++) {
                fprintf(stderr, " %u/%.4g", sel[i], (double)w[i]);
            }
            fprintf(stderr, "\n");
        }
    }
    uint32_t experts[3u * G4_EXPERTS];
    for (uint32_t e = 0; e < G4_EXPERTS; e++) {
        experts[e] = gemma4_index(m, l->gate[e]);
        experts[G4_EXPERTS + e] = gemma4_index(m, l->up[e]);
        experts[2u * G4_EXPERTS + e] = gemma4_index(m, l->down[e]);
    }
    if (!ds4_gpu_g4_rms(g->gvq, g->norm, g->cur, gemma4_index(m, l->norm[4]), rows, G4_EMBED, G4_RMS_EPS) ||
        !gemma4_moe_run(g, m, w, il, experts, rows)) {
        fprintf(stderr, "ds4: Gemma-4 experts failed at layer %u\n", il);
        return false;
    }
    gemma4_probe_at(g->exp_acc, il, "expert acc raw");
    if (!ds4_gpu_g4_rms(g->gvq, g->exp_acc, g->exp_acc, gemma4_index(m, l->norm[6]), rows, G4_EMBED, G4_RMS_EPS)) {
        fprintf(stderr, "ds4: Gemma-4 experts failed at layer %u\n", il);
        return false;
    }
    gemma4_probe_at(g->norm, il, "expert input");
    gemma4_probe_at(g->exp_acc, il, "expert acc normed");
    if (hash_stages) { for (uint32_t r = 0; r < rows; r++) { gemma4_row_hash(g->exp_acc, il, "expert acc normed", r, G4_EMBED); } }
    if (!ds4_gpu_add_tensor(g->branch, g->branch, g->exp_acc,
            (uint32_t)((uint64_t)rows * G4_EMBED)) ||
        !ds4_gpu_g4_rms(g->gvq, g->branch, g->branch, gemma4_index(m, l->norm[3]), rows, G4_EMBED, G4_RMS_EPS) ||
        !ds4_gpu_add_tensor(g->cur, g->cur, g->branch, (uint32_t)((uint64_t)rows * G4_EMBED)) ||
        !ds4_gpu_gvq_round(g->cur, (uint64_t)rows * G4_EMBED) ||
        !ds4_gpu_g4_layer_scale(g->cur, (uint64_t)rows * G4_EMBED, g->scalar[il])) {
        fprintf(stderr, "ds4: Gemma-4 block scaling failed at layer %u\n", il);
        return false;
    }
    (void)heads_width;
    return true;
}


/* The forward body: every kernel from the embedding gather to the argmax.
 * The caller has already uploaded this row's tokens (unless it holds them on
 * the device already) and positions into g->tokens and g->positions.
 *
 * Split from gemma4_forward because that upload is a blocking H2D memcpy,
 * which a capture cannot record: a captured step uploads through the pinned
 * zero-copy kernel instead and enters here directly.
 *
 * `counts_at` is the position a capture must size every position-dependent
 * grid and shared-memory bound for: the bucket's ceiling (the last position
 * the graph can replay), not this row's. Only a captured call passes a
 * ceiling, and only the split-K attention launch reads quantities from it;
 * every kernel that writes an output takes its position from g->positions on
 * the device (G4_POS_DEVICE), so the two agree at the row's own position and
 * a wider grid is bit-identical. */
static bool gemma4_forward_body(ds4_gemma4_graph *g, ds4_model *m, ds4_weights *w,
        uint32_t rows, uint32_t first, bool want_logits, uint32_t counts_at) {
    if (!ds4_gpu_embed_tokens_quant_tensor(g->cur, g->tokens, m->map, m->size,
            w->token_embd->abs_offset, w->token_embd->type, G4_VOCAB, rows, G4_EMBED)) {
        fprintf(stderr, "ds4: Gemma-4 embedding gather failed (type %d) at row %u\n",
            (int)w->token_embd->type, first);
        return false;
    }
    gemma4_probe_at(g->cur, G4_LAYERS, "embed");
    if (!ds4_gpu_g4_embed_scale(g->cur, (uint64_t)rows * G4_EMBED)) {
        fprintf(stderr, "ds4: Gemma-4 embedding scale failed at row %u\n", first);
        return false;
    }
    const bool hash_layers = gemma4_hash_layers();
    /* DS4_GEMMA4_GRAPH_TRACE=1 names the layer whose step voided a capture:
     * cudaStreamCaptureStatusInvalidated means an unsupported call ran while
     * recording, and the layer index is the only way to find it without a
     * debugger. Diagnostic only; nothing is printed without the variable. */
    const int cap_trace = ds4_gpu_capture_active() && getenv("DS4_GEMMA4_GRAPH_TRACE") != NULL;
    if (cap_trace && ds4_gpu_g4_graph_capture_status() != 1) {
        fprintf(stderr, "ds4: [gemma4-graph] capture invalidated before layer 0 (status %d)\n",
            ds4_gpu_g4_graph_capture_status());
        return false;
    }
    for (uint32_t il = 0; il < G4_LAYERS; il++) {
        if (!gemma4_layer(g, m, w, il, rows, first, counts_at)) { return false; }
        if (cap_trace && ds4_gpu_g4_graph_capture_status() != 1) {
            fprintf(stderr, "ds4: [gemma4-graph] capture invalidated at layer %u (status %d)\n",
                il, ds4_gpu_g4_graph_capture_status());
            return false;
        }
        gemma4_probe_at(g->cur, il, "layer out");
    if (il == 0 && rows > 1) { gemma4_probe_row(g->cur, il, "layer out", rows - 1u, G4_EMBED); }
    if (il == 0) { for (uint32_t r = 0; r < rows; r++) { gemma4_row_hash(g->cur, il, "layer out", r, G4_EMBED); } }
    if (hash_layers && il) { for (uint32_t r = 0; r < rows; r++) { gemma4_row_hash(g->cur, il, "layer out", r, G4_EMBED); } }
    }
    if (!ds4_gpu_g4_rms(g->gvq, g->norm, g->cur, gemma4_index(m, w->output_norm),
            rows, G4_EMBED, G4_RMS_EPS)) {
        fprintf(stderr, "ds4: Gemma-4 final norm failed\n");
        return false;
    }
    gemma4_probe_at(g->norm, G4_LAYERS, "final norm");
    g->position = first + rows;
    /* The drafter's hidden half is this forward's last final-norm row
     * (candidate_generator.py:1321-1324, and modeling_gemma4_assistant.py:176
     * consumes it as `last_hidden_state`); when want_logits is false (MTP
     * verify), commit publishes the kept row instead. */
    if (want_logits && g->mtp && !gemma4_mtp_publish(g, rows - 1u)) { return false; }
    /* A logits-free forward (MTP verify) leaves `logits` untouched, so the
     * cached frontier must not keep describing the previous forward's row:
     * commit republishes `logits_src` when the trial is spent. */
    if (!want_logits) {
        g->logits_src = NULL;
        g->logits_src_off = 0;
        g->last_argmax = -1;
        g->host_logits_valid = false;
        return true;
    }
    ds4_gpu_tensor *last = ds4_gpu_tensor_view(g->norm,
        (uint64_t)(rows - 1u) * G4_EMBED * sizeof(float), (uint64_t)G4_EMBED * sizeof(float));
    if (!last) {
        fprintf(stderr, "ds4: Gemma-4 logits view failed\n");
        return false;
    }
    bool ok = false;
    if (g4_head_gemv()) {
        ok = ds4_gpu_g4_head(g->gvq, g->logits, gemma4_index(m, w->token_embd),
            last, G4_SOFTCAP) != 0;
    }
    if (!ok) {
        ok = ds4_gpu_gvq_linear(g->gvq, g->logits,
            gemma4_index(m, w->token_embd), last, 1u, DS4_GVQ_BF16) &&
            ds4_gpu_g4_softcap(g->logits, G4_VOCAB);
    }
    ds4_gpu_tensor_free(last);
    if (!ok) {
        fprintf(stderr, "ds4: Gemma-4 vocabulary head failed\n");
        return false;
    }
    if (g->next && !ds4_gpu_argmax_rows_tensor(g->next, g->logits, G4_VOCAB, 1u)) {
        fprintf(stderr, "ds4: Gemma-4 vocabulary argmax failed\n");
        return false;
    }
    g->logits_src = g->logits;
    g->logits_src_off = 0;
    g->host_logits_valid = false;
    g->last_argmax = -1;
    gemma4_probe_at(g->logits, G4_LAYERS, "logits");
    return true;
}

/* tokens at absolute positions first..first+rows-1; logits for the last row.
 * The strict entry point: uploads the row with the blocking H2D copy and
 * enters the body. A captured step calls gemma4_forward_body directly after
 * its zero-copy upload. */
static bool gemma4_forward(ds4_gemma4_graph *g, ds4_model *m, ds4_weights *w,
        const uint32_t *tokens, uint32_t rows, uint32_t first, bool want_logits,
        uint32_t counts_at) {
    if (!g->ready || !rows || first + rows > g->ctx || rows > g->rows || rows > G4_PREFILL_MAX) {
        return false;
    }
    /* Counted before any layer writes: a failed forward's rows count too. */
    if (first + rows > g->high) { g->high = first + rows; }
    int32_t ids[G4_PREFILL_MAX];
    uint32_t pos[G4_PREFILL_MAX];
    for (uint32_t r = 0; r < rows; r++) {
        if (tokens) { ids[r] = (int32_t)tokens[r]; }
        pos[r] = first + r;
    }
    if ((tokens && !ds4_gpu_tensor_write(g->tokens, 0, ids, (uint64_t)rows * sizeof(int32_t))) ||
        !ds4_gpu_tensor_write(g->positions, 0, pos, (uint64_t)rows * sizeof(uint32_t))) {
        fprintf(stderr, "ds4: Gemma-4 token/position upload failed at row %u\n", first);
        return false;
    }
    return gemma4_forward_body(g, m, w, rows, first, want_logits, counts_at);
}
