/* Ling-3.0-flash-VL image spans: M-RoPE coordinates and projected rows.
 *
 * Rust owns bounds and placeholder markup; this file still decodes the image
 * (stb_image). This boundary independently re-checks the span geometry
 * before any device write, because a wrong span silently corrupts both the
 * embedding rows and every later position. */

#include "ds4_ling3vl_rope.h"

enum { L3V_HIDDEN = 2560, L3V_HEADS = 32, L3V_KDA_HEAD = 128,
       L3V_KDA_DIM = L3V_HEADS * L3V_KDA_HEAD,
       L3V_CONV = 4, L3V_KV_LORA = 512,
       L3V_KEY_MLA = 192, L3V_NOPE = L3V_KEY_MLA - L3V_ROPE,
       L3V_VALUE_MLA = 128, L3V_KV_ROW = L3V_KV_LORA + L3V_ROPE,
       L3V_QDIM = L3V_HEADS * L3V_KEY_MLA,
       L3V_LATENT = L3V_HEADS * L3V_KV_LORA,
       L3V_VDIM = L3V_HEADS * L3V_VALUE_MLA,
       L3V_DENSE = 6144, L3V_EXPERT_FF = 768, L3V_EXPERTS = 512,
       L3V_USED = 8,
       /* BF16 K/V segments: 3 x cap x (6144 + 4096) x 2 B fits the
        * cap x 32 x 512 x 4 B q_absorbed buffer they alias (94%). */
       L3V_MLA_SEG_CHUNKS = 3,
       L3V_SECTION_T = 8, L3V_SECTION_H = 12 };

/* Contiguous [T, H, W] split of the 32 rotary pairs, adjacent-pair rotation.
 * Text rows set all three axes to the same index, so text is 1-D RoPE. */
enum { L3V_MROPE_PAIRS = L3V_ROPE / 2 };

/* The span the vision bridge fills is a fixed id triple in this vocabulary:
 * <|vision_start|> <|image_pad|> ... <|vision_end|>. */
enum { LING3VL_IMAGE_TOKEN = 157157u, LING3VL_VISION_START_TOKEN = 157158u,
       LING3VL_VISION_END_TOKEN = 157159u };
enum { LING3VL_MEDIA_INPUTS = 4u, LING3VL_MEDIA_ROWS = 16384u };

typedef struct {
    unsigned position;   /* first prompt row of the span */
    unsigned rows;       /* merged vision tokens in the span */
    unsigned feature;    /* first row inside the projected plane */
    unsigned grid_h;     /* pre-merge patch grid, always even */
    unsigned grid_w;
} ds4_ling3vl_image_span;

typedef struct {
    ds4_gpu_tensor *features;
    ds4_ling3vl_image_span spans[LING3VL_MEDIA_INPUTS];
    /* `capacity` is the session's feature plane in rows: a prompt whose image
     * spans exceed it has nowhere to put the projected rows. */
    unsigned rows, count, capacity;
} ds4_ling3vl_media;

/* Interleaved M-RoPE coordinates.
 *
 *   text          t = h = w = cursor, then cursor += 1
 *   image span    t = base, h = base + y, w = base + x over the merged
 *                 (grid_h/2) x (grid_w/2) grid, then cursor = base + max(H, W)
 *
 * Text therefore reduces to ordinary 1-D RoPE, and a span costs the larger of
 * its two axes rather than its token count. */
static bool ling3vl_media_positions(const ds4_ling3vl_media *media,
                                    const int *tokens, unsigned n,
                                    unsigned pos, int32_t *out) {
    if (!tokens || !n || !out) { return false; }
    if (!media || !media->count) {
        for (unsigned i = 0; i < n; i++) {
            const int32_t p = (int32_t)(pos + i);
            out[3u * i] = p;
            out[3u * i + 1u] = p;
            out[3u * i + 2u] = p;
        }
        return true;
    }
    /* Replay the plan from row zero so a chunked prefill keeps one cursor. */
    const unsigned end = pos + n;
    unsigned cursor = 0u, row = 0u, image = 0u;
    while (row < end) {
        if (image < media->count && row == media->spans[image].position) {
            const ds4_ling3vl_image_span *s = &media->spans[image];
            const unsigned gh = s->grid_h / 2u, gw = s->grid_w / 2u;
            if (!gh || !gw || gh * gw != s->rows) { return false; }
            for (unsigned y = 0; y < gh; y++) {
                for (unsigned x = 0; x < gw; x++) {
                    const unsigned r = row + y * gw + x;
                    if (r < pos || r >= end) { continue; }
                    int32_t *p = out + 3u * (r - pos);
                    p[0] = (int32_t)cursor;
                    p[1] = (int32_t)(cursor + y);
                    p[2] = (int32_t)(cursor + x);
                }
            }
            row += s->rows;
            cursor += gh > gw ? gh : gw;
            image++;
            continue;
        }
        if (row >= pos) {
            int32_t *p = out + 3u * (row - pos);
            p[0] = p[1] = p[2] = (int32_t)cursor;
        }
        row++;
        cursor++;
    }
    return cursor <= INT32_MAX;
}

/* Copy the projected image rows over the placeholder embeddings that the
 * token path just wrote, for the slice of the span this chunk covers. */
static bool ling3vl_media_apply(const ds4_ling3vl_media *media,
                                ds4_gpu_tensor *out, unsigned position,
                                unsigned rows) {
    if (!media || !media->count) { return true; }
    if (!out || !media->features || !rows || media->count > LING3VL_MEDIA_INPUTS ||
        !media->rows || media->rows > media->capacity ||
        media->capacity > LING3VL_MEDIA_ROWS ||
        position > L3V_CONTEXT || rows > L3V_CONTEXT - position) { return false; }
    unsigned previous_end = 0u;
    for (unsigned i = 0; i < media->count; i++) {
        const ds4_ling3vl_image_span *s = &media->spans[i];
        if (!s->rows || s->position < previous_end || s->position > L3V_CONTEXT ||
            s->rows > L3V_CONTEXT - s->position || s->feature > media->rows ||
            s->rows > media->rows - s->feature) { return false; }
        previous_end = s->position + s->rows;
    }
    const uint64_t row_bytes = (uint64_t)L3V_HIDDEN * sizeof(float);
    for (unsigned i = 0; i < media->count; i++) {
        const ds4_ling3vl_image_span *s = &media->spans[i];
        const unsigned start = position > s->position ? position : s->position;
        const unsigned stop = position + rows < s->position + s->rows
            ? position + rows : s->position + s->rows;
        if (start >= stop) { continue; }
        if (!ds4_gpu_tensor_copy(out, (uint64_t)(start - position) * row_bytes,
                                 media->features,
                                 (uint64_t)(s->feature + start - s->position) * row_bytes,
                                 (uint64_t)(stop - start) * row_bytes)) {
            return false;
        }
    }
    return true;
}

/* Qwen3-VL ViT with this checkpoint's own precision and projector.
 *
 * The encoder is structurally the Qwen4Exp tower already in this engine --
 * 27 blocks of 1152 with fused QKV, LayerNorm and a 2-D rotary over the patch
 * grid -- so it reuses those operators directly. Three things differ and are
 * why this has its own binder and forward:
 *
 *   - the weights are BF16/F32 here, not Q8_0;
 *   - the Conv3D patch embedding is split along the temporal axis into two
 *     tensors, and a still image feeds both halves the same pixels;
 *   - `disable_merger_proj` moves the projection out of the merger, so the
 *     merger is a norm plus the top-level linear_proj pair (mm.0, mm.2).
 */
enum { L3V_VIT_LAYERS = 27, L3V_VIT_HIDDEN = 1152, L3V_VIT_FF = 4304,
       L3V_VIT_HEADS = 16, L3V_VIT_HEAD = L3V_VIT_HIDDEN / L3V_VIT_HEADS,
       L3V_VIT_PATCH = 16, L3V_VIT_PATCH_DIM = 3 * L3V_VIT_PATCH * L3V_VIT_PATCH,
       L3V_VIT_MERGE = 2, L3V_VIT_MERGED = 4 * L3V_VIT_HIDDEN,
       L3V_VIT_POSITIONS = 2304, L3V_VIT_POS_SIDE = 48,
       L3V_VIT_MAX_PATCHES = 4 * LING3VL_MEDIA_ROWS / LING3VL_MEDIA_INPUTS,
       /* Ling-3.2's largest temporal patch: a one-frame clip doubled at
        * 2304 x 4096 pixels, 9216 merged rows. */
       L3V_VIT_PATCH_LIMIT = 36864,
       /* A frame pair runs the per-row MLP in chunks of this many patches:
        * the largest pair would need a 634 MB ff buffer. */
       L3V_VIT_FF_ROWS = 4096 };

#define L3V_VIT_LN_EPS 1e-6f
#define L3V_VIT_ROPE_BASE 10000.0f
/* OpenAI CLIP normalization, not the [-1, 1] scaling Qwen's processor uses. */
static const float L3V_IMAGE_MEAN[3] = {0.48145466f, 0.4578275f, 0.40821073f};
static const float L3V_IMAGE_STD[3] = {0.26862954f, 0.26130258f, 0.27577711f};

/* Where a step's tensors lie in the file: the writer keeps a block's together. */
typedef struct { uint64_t first, end; } ds4_ling3vl_vision_range;

typedef struct {
    uint64_t ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b;
    uint64_t ln2_w, ln2_b, up_w, up_b, down_w, down_b;
    ds4_ling3vl_vision_range range;
} ds4_ling3vl_vision_layer;

typedef struct {
    const ds4_tensor *patch0, *patch1;
    uint64_t patch_bias, position, post_ln_w, post_ln_b;
    const ds4_tensor *mm0, *mm2;
    uint64_t mm0_bias, mm2_bias;
    ds4_ling3vl_vision_layer layer[L3V_VIT_LAYERS];
    ds4_ling3vl_vision_range patch, merger;
    uint32_t width; /* projector output: Ling-3.0 2560, Ling-3.2 4096 */
    bool bound;
} ds4_ling3vl_vision_weights;

/* Ling-3.0 uploads normalized patch rows, and a still image's doubled frame
 * feeds both Conv3D halves from `patches`. Ling-3.2 and 3.3 upload a frame
 * pair's bytes and look their values up in `table`; their buffers are views
 * of the caller's memory and, past what it holds, of `slab`. */
typedef struct {
    ds4_gpu_tensor *patches, *bytes_in, *table, *slab, *hidden, *norm, *qkv, *ff, *layer_out, *projected;
    ds4_gpu_tensor *pos_indices, *pos_weights, *height, *width;
    ds4_gpu_tensor *seg_start, *seg_end;
    uint32_t capacity, ff_rows;
    uint64_t bytes;
    bool read_ahead; // Ling-3.2 on: the CPU reads each block's pages in before the GPU does.
    bool fused; // Ling-3.2 on: products take the BF16 rows the pass before them wrote.
} ds4_ling3vl_vision;

static const ds4_tensor *ling3vl_vision_tensor(const ds4_model *m,
                                               const char *name, uint32_t type,
                                               uint32_t ndim,
                                               const uint64_t *dims) {
    const ds4_tensor *t = required_tensor(m, name);
    if (t->type != type || t->ndim != ndim) {
        fprintf(stderr, "ds4: vision tensor %s has type %s/rank %u\n", name,
                tensor_type_name(t->type), t->ndim);
        exit(1);
    }
    for (uint32_t d = 0; d < ndim; d++) {
        if (t->dim[d] == dims[d]) { continue; }
        fprintf(stderr, "ds4: vision tensor %s dim[%u]=%" PRIu64 ", expected %"
                PRIu64 "\n", name, d, t->dim[d], dims[d]);
        exit(1);
    }
    return t;
}

static uint64_t ling3vl_vision_offset(const ds4_model *m, const char *name,
                                      uint32_t type, uint32_t ndim,
                                      const uint64_t *dims) {
    return ling3vl_vision_tensor(m, name, type, ndim, dims)->abs_offset;
}

static ds4_ling3vl_vision_range ling3vl_vision_span(const ds4_model *m, const char *prefix) {
    ds4_ling3vl_vision_range range = {UINT64_MAX, 0};
    const size_t n = strlen(prefix);
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const ds4_tensor *t = &m->tensors[i];
        if (t->name.len < n || memcmp(t->name.ptr, prefix, n)) { continue; }
        range.first = t->abs_offset < range.first ? t->abs_offset : range.first;
        range.end = t->abs_offset + t->bytes > range.end ? t->abs_offset + t->bytes : range.end;
    }
    return range;
}

static void ling3vl_vision_bind_width(ds4_ling3vl_vision_weights *w,
                                      const ds4_model *m, uint32_t width) {
    ds4_str arch = {0};
    memset(w, 0, sizeof(*w));
    if (!model_get_string(m, "general.architecture", &arch) ||
        !ds4_streq(arch, "clip")) {
        ds4_die("--vision file is not a Ling-3.0-flash-VL mmproj GGUF");
    }
    if (m->n_tensors != 334u) {
        fprintf(stderr, "ds4: mmproj has %" PRIu64 " tensors, expected 334\n",
                m->n_tensors);
        exit(1);
    }
    const uint64_t patch[4] = {L3V_VIT_PATCH, L3V_VIT_PATCH, 3, L3V_VIT_HIDDEN};
    const uint64_t vec[1] = {L3V_VIT_HIDDEN};
    const uint64_t embd[1] = {width};
    const uint64_t pos[2] = {L3V_VIT_HIDDEN, L3V_VIT_POSITIONS};
    const uint64_t mm0[2] = {L3V_VIT_MERGED, width};
    const uint64_t mm2[2] = {width, width};
    w->patch0 = ling3vl_vision_tensor(m, "v.patch_embd.weight", DS4_TENSOR_F32, 4, patch);
    w->patch1 = ling3vl_vision_tensor(m, "v.patch_embd.weight.1", DS4_TENSOR_F32, 4, patch);
    w->patch_bias = ling3vl_vision_offset(m, "v.patch_embd.bias", DS4_TENSOR_F32, 1, vec);
    w->position = ling3vl_vision_offset(m, "v.position_embd.weight", DS4_TENSOR_F32, 2, pos);
    w->post_ln_w = ling3vl_vision_offset(m, "v.post_ln.weight", DS4_TENSOR_F32, 1, vec);
    w->post_ln_b = ling3vl_vision_offset(m, "v.post_ln.bias", DS4_TENSOR_F32, 1, vec);
    w->mm0 = ling3vl_vision_tensor(m, "mm.0.weight", DS4_TENSOR_BF16, 2, mm0);
    w->mm2 = ling3vl_vision_tensor(m, "mm.2.weight", DS4_TENSOR_BF16, 2, mm2);
    w->mm0_bias = ling3vl_vision_offset(m, "mm.0.bias", DS4_TENSOR_F32, 1, embd);
    w->mm2_bias = ling3vl_vision_offset(m, "mm.2.bias", DS4_TENSOR_F32, 1, embd);
    for (uint32_t il = 0; il < L3V_VIT_LAYERS; il++) {
        char name[64];
        ds4_ling3vl_vision_layer *l = &w->layer[il];
        const uint64_t qkv_w[2] = {L3V_VIT_HIDDEN, 3 * L3V_VIT_HIDDEN};
        const uint64_t qkv_b[1] = {3 * L3V_VIT_HIDDEN};
        const uint64_t square[2] = {L3V_VIT_HIDDEN, L3V_VIT_HIDDEN};
        const uint64_t up_w[2] = {L3V_VIT_HIDDEN, L3V_VIT_FF};
        const uint64_t up_b[1] = {L3V_VIT_FF};
        const uint64_t down_w[2] = {L3V_VIT_FF, L3V_VIT_HIDDEN};
#define L3V_VIT_BIND(field, suffix, type, ndim, dims)                          \
        do {                                                                   \
            snprintf(name, sizeof(name), "v.blk.%u." suffix, il);              \
            l->field = ling3vl_vision_offset(m, name, type, ndim, dims);       \
        } while (0)
        L3V_VIT_BIND(ln1_w, "ln1.weight", DS4_TENSOR_F32, 1, vec);
        L3V_VIT_BIND(ln1_b, "ln1.bias", DS4_TENSOR_F32, 1, vec);
        L3V_VIT_BIND(qkv_w, "attn_qkv.weight", DS4_TENSOR_BF16, 2, qkv_w);
        L3V_VIT_BIND(qkv_b, "attn_qkv.bias", DS4_TENSOR_F32, 1, qkv_b);
        L3V_VIT_BIND(out_w, "attn_out.weight", DS4_TENSOR_BF16, 2, square);
        L3V_VIT_BIND(out_b, "attn_out.bias", DS4_TENSOR_F32, 1, vec);
        L3V_VIT_BIND(ln2_w, "ln2.weight", DS4_TENSOR_F32, 1, vec);
        L3V_VIT_BIND(ln2_b, "ln2.bias", DS4_TENSOR_F32, 1, vec);
        L3V_VIT_BIND(up_w, "ffn_up.weight", DS4_TENSOR_BF16, 2, up_w);
        L3V_VIT_BIND(up_b, "ffn_up.bias", DS4_TENSOR_F32, 1, up_b);
        L3V_VIT_BIND(down_w, "ffn_down.weight", DS4_TENSOR_BF16, 2, down_w);
        L3V_VIT_BIND(down_b, "ffn_down.bias", DS4_TENSOR_F32, 1, vec);
#undef L3V_VIT_BIND
        snprintf(name, sizeof(name), "v.blk.%u.", il);
        l->range = ling3vl_vision_span(m, name);
    }
    w->patch = ling3vl_vision_span(m, "v.p"); // patch, position and post_ln
    w->merger = ling3vl_vision_span(m, "mm.");
    w->width = width;
    w->bound = true;
}

static void ling3vl_vision_bind(ds4_ling3vl_vision_weights *w,
                                const ds4_model *m) {
    ling3vl_vision_bind_width(w, m, L3V_HIDDEN);
}

static void ling3vl_vision_free(ds4_ling3vl_vision *v) {
    if (!v) { return; }
    ds4_gpu_tensor *all[] = {v->patches, v->bytes_in, v->table, v->hidden, v->norm, v->qkv, v->ff,
                             v->layer_out, v->projected, v->pos_indices,
                             v->pos_weights, v->height, v->width,
                             v->seg_start, v->seg_end, v->slab};
    for (unsigned i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        ds4_gpu_tensor_free(all[i]);
    }
    memset(v, 0, sizeof(*v));
}

static bool ling3vl_vision_alloc(ds4_ling3vl_vision *v, uint32_t patches) {
    memset(v, 0, sizeof(*v));
    if (!patches || patches % 4u || patches > L3V_VIT_PATCH_LIMIT) { return false; }
    v->capacity = v->ff_rows = patches;
    const uint64_t p = patches;
#define L3V_VIT_ALLOC(field, elems) do {                                       \
    const uint64_t nbytes = (uint64_t)(elems) * sizeof(float);                 \
    v->field = ds4_gpu_tensor_alloc(nbytes);                                   \
    if (!v->field) { ling3vl_vision_free(v); return false; }                   \
    v->bytes += nbytes;                                                        \
} while (0)
    L3V_VIT_ALLOC(patches, p * L3V_VIT_PATCH_DIM);
    L3V_VIT_ALLOC(hidden, p * L3V_VIT_HIDDEN);
    L3V_VIT_ALLOC(norm, p * L3V_VIT_HIDDEN);
    L3V_VIT_ALLOC(qkv, p * 3ull * L3V_VIT_HIDDEN);
    L3V_VIT_ALLOC(ff, p * L3V_VIT_FF);
    L3V_VIT_ALLOC(layer_out, p * L3V_VIT_HIDDEN);
    L3V_VIT_ALLOC(projected, p / 4ull * L3V_HIDDEN);
    L3V_VIT_ALLOC(pos_indices, p * 4ull);
    L3V_VIT_ALLOC(pos_weights, p * 4ull);
    L3V_VIT_ALLOC(height, p);
    L3V_VIT_ALLOC(width, p);
    /* One image per encode, so every patch shares one attention segment. */
    L3V_VIT_ALLOC(seg_start, p);
    L3V_VIT_ALLOC(seg_end, p);
#undef L3V_VIT_ALLOC
    return true;
}

/* One pass per step, or one between products (ling32_vision_blocks). */
typedef enum { L3V_TOWER_STEPS, L3V_TOWER_FUSED } ds4_l3v_tower;

/* A frame pair of P patches: field and bytes, one schema for the views and
 * their sum. The MLP and the patch embedding run FF rows at a time, and so
 * do the fused tower's QKV rows (Q), which hold N bytes a normed value. */
#define L3V_PAIR_BUFFERS(X, P, FF, Q, N, W) \
    X(bytes_in, 2u * (P) * L3V_VIT_PATCH_DIM) \
    X(table, 3u * 256u * sizeof(float)) \
    X(hidden, (P) * L3V_VIT_HIDDEN * sizeof(float)) \
    X(norm, (P) * L3V_VIT_HIDDEN * (N)) \
    X(qkv, (Q) * 3u * L3V_VIT_HIDDEN * sizeof(float)) \
    X(ff, (FF) * L3V_VIT_FF * sizeof(float)) \
    X(layer_out, (P) * L3V_VIT_HIDDEN * sizeof(float)) \
    X(projected, (P) / 4u * (W) * sizeof(float)) \
    X(pos_indices, (P) * 4u * sizeof(int32_t)) \
    X(pos_weights, (P) * 4u * sizeof(float)) \
    X(height, (P) * sizeof(int32_t)) \
    X(width, (P) * sizeof(int32_t)) \
    X(seg_start, (P) * sizeof(int32_t)) \
    X(seg_end, (P) * sizeof(int32_t))
enum { L3V_PAIR_ALIGN = 256 };

// A buffer of `n` bytes lies in the borrowed slab while it still fits, else in the tower's own memory.
typedef struct { uint64_t room, at, past; } l3v_place;

static bool l3v_put(l3v_place *place, uint64_t n, uint64_t *offset) {
    const uint64_t bytes = (n + L3V_PAIR_ALIGN - 1u) / L3V_PAIR_ALIGN * L3V_PAIR_ALIGN;
    const bool borrowed = bytes <= place->room - place->at;
    uint64_t *cursor = borrowed ? &place->at : &place->past;
    *offset = *cursor;
    *cursor += bytes;
    return borrowed;
}

// What a pair takes beside a slab of `room` bytes.
static uint64_t ling3vl_pair_extra(uint32_t patches, uint32_t width, ds4_l3v_tower tower, uint64_t room) {
    const uint64_t p = patches, ff = p > L3V_VIT_FF_ROWS ? L3V_VIT_FF_ROWS : p;
    const bool fused = tower == L3V_TOWER_FUSED;
    l3v_place place = {.room = room};
    uint64_t offset;
#define L3V_PAIR_PUT(field, n) (void)l3v_put(&place, (n), &offset);
    L3V_PAIR_BUFFERS(L3V_PAIR_PUT, p, ff, fused ? ff : p, fused ? sizeof(uint16_t) : sizeof(float), width)
#undef L3V_PAIR_PUT
    return place.past;
}

/* The tower for frame pairs up to `patches`. Its buffers borrow `scratch` as
 * far as they fit: nothing in it survives an encode. */
static bool ling3vl_vision_pair(ds4_ling3vl_vision *v, uint32_t patches, uint32_t width, ds4_gpu_tensor *scratch,
                                ds4_l3v_tower tower) {
    memset(v, 0, sizeof(*v));
    v->fused = tower == L3V_TOWER_FUSED;
    if (!patches || patches % 4u || patches > L3V_VIT_PATCH_LIMIT || !width) { return false; }
    l3v_place place = {.room = scratch ? ds4_gpu_tensor_bytes(scratch) : 0u};
    const uint64_t p = patches, extra = ling3vl_pair_extra(patches, width, tower, place.room);
    v->capacity = patches;
    v->ff_rows = patches > L3V_VIT_FF_ROWS ? L3V_VIT_FF_ROWS : patches;
    v->slab = extra ? ds4_gpu_tensor_alloc(extra) : NULL;
    bool ok = !extra || v->slab;
    uint64_t at = 0;
#define L3V_PAIR_VIEW(field, n) \
    if (ok) { \
        ds4_gpu_tensor *from = l3v_put(&place, (n), &at) ? scratch : v->slab; \
        ok = (v->field = ds4_gpu_tensor_view(from, at, (n))) != NULL; \
    }
    L3V_PAIR_BUFFERS(L3V_PAIR_VIEW, p, (uint64_t)v->ff_rows, v->fused ? (uint64_t)v->ff_rows : p,
                     v->fused ? sizeof(uint16_t) : sizeof(float), width)
#undef L3V_PAIR_VIEW
    if (!ok) { ling3vl_vision_free(v); }
    return ok;
}

/* Pack one resized image into 2x2 block-major patches, in the (c, py, px)
 * order this checkpoint's patch tensors expect, and precompute the bilinear
 * taps into the 48x48 learned position grid. */
static bool ling3vl_vision_pack(const uint8_t *rgb, uint32_t width,
                                uint32_t grid_h, uint32_t grid_w, float *patches,
                                int32_t *indices, float *weights,
                                int32_t *height, int32_t *pos_width) {
    /* rgb NULL: a Rust host already packed the patches; positions only. */
    if ((rgb && !patches) || !indices || !weights || !height || !pos_width ||
        !grid_h || !grid_w || (grid_h & 1u) || (grid_w & 1u)) { return false; }
    uint32_t row = 0u;
    for (uint32_t bh = 0; bh < grid_h / 2u; bh++) {
        for (uint32_t bw = 0; bw < grid_w / 2u; bw++) {
            for (uint32_t ih = 0; ih < 2u; ih++) {
                for (uint32_t iw = 0; iw < 2u; iw++) {
                    const uint32_t ph = 2u * bh + ih, pw = 2u * bw + iw;
                    float *dst = rgb ? patches + (size_t)row * L3V_VIT_PATCH_DIM : NULL;
                    for (uint32_t c = 0; rgb && c < 3u; c++) {
                        for (uint32_t py = 0; py < L3V_VIT_PATCH; py++) {
                            const uint32_t y = ph * L3V_VIT_PATCH + py;
                            for (uint32_t px = 0; px < L3V_VIT_PATCH; px++) {
                                const uint32_t x = pw * L3V_VIT_PATCH + px;
                                const uint8_t v =
                                    rgb[((size_t)y * width + x) * 3u + c];
                                *dst++ = ((float)v / 255.0f - L3V_IMAGE_MEAN[c]) /
                                         L3V_IMAGE_STD[c];
                            }
                        }
                    }
                    const double span = L3V_VIT_POS_SIDE - 1;
                    const double sy = grid_h > 1u ? (double)ph * span / (grid_h - 1u) : 0.0;
                    const double sx = grid_w > 1u ? (double)pw * span / (grid_w - 1u) : 0.0;
                    const int y0 = (int)floor(sy), x0 = (int)floor(sx);
                    const int y1 = y0 < (int)span ? y0 + 1 : (int)span;
                    const int x1 = x0 < (int)span ? x0 + 1 : (int)span;
                    const float fy = (float)(sy - y0), fx = (float)(sx - x0);
                    indices[4u * row + 0u] = L3V_VIT_POS_SIDE * y0 + x0;
                    indices[4u * row + 1u] = L3V_VIT_POS_SIDE * y0 + x1;
                    indices[4u * row + 2u] = L3V_VIT_POS_SIDE * y1 + x0;
                    indices[4u * row + 3u] = L3V_VIT_POS_SIDE * y1 + x1;
                    weights[4u * row + 0u] = (1.0f - fy) * (1.0f - fx);
                    weights[4u * row + 1u] = (1.0f - fy) * fx;
                    weights[4u * row + 2u] = fy * (1.0f - fx);
                    weights[4u * row + 3u] = fy * fx;
                    height[row] = (int32_t)ph;
                    pos_width[row] = (int32_t)pw;
                    row++;
                }
            }
        }
    }
    return row == grid_h * grid_w;
}

/* The MLP is per row: it runs over norm -> layer_out in ff_rows chunks. */
/* Reads a byte of every page of a range the GPU is about to use in place. The
 * kernel maps file pages ahead, and ages them where memory is short, with
 * their access flag clear, and the GPU's first read of such a page is a fault
 * (0.55 s over the tower, against 3-24 ms). Block by block, so a host that
 * cannot keep the whole tower in its page cache still streams it. */
static void ling3vl_vision_read(const ds4_ling3vl_vision *v, const ds4_model *m, ds4_ling3vl_vision_range range) {
#ifndef __APPLE__
    if (!v->read_ahead) { return; }
    const uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE), first = range.first / page * page;
    ds4_gpu_l32_prefetch(m->map + first, range.end - first);
    for (uint64_t at = first; at < range.end; at += page) { (void)*(volatile const uint8_t *)(m->map + at); }
#else
    (void)v; (void)m; (void)range;
#endif
}

static bool ling3vl_vision_mlp(ds4_ling3vl_vision *v, const ds4_model *m,
                               const ds4_ling3vl_vision_layer *l, uint32_t p) {
    const uint64_t row = (uint64_t)L3V_VIT_HIDDEN * sizeof(float);
    for (uint32_t r = 0; r < p; r += v->ff_rows) {
        const uint32_t n = p - r < v->ff_rows ? p - r : v->ff_rows;
        ds4_gpu_tensor *in = ds4_gpu_tensor_view(v->norm, r * row, n * row);
        ds4_gpu_tensor *out = ds4_gpu_tensor_view(v->layer_out, r * row, n * row);
        const bool ok = in && out &&
            ds4_gpu_matmul_bf16_tensor(v->ff, m->map, m->size, l->up_w,
                                       L3V_VIT_HIDDEN, L3V_VIT_FF, in, n) &&
            ds4_gpu_qwen4exp_vision_bias_gelu_tensor(
                v->ff, m->map, m->size, l->up_b, n, L3V_VIT_FF, 1) &&
            ds4_gpu_matmul_bf16_tensor(out, m->map, m->size, l->down_w,
                                       L3V_VIT_FF, L3V_VIT_HIDDEN, v->ff, n);
        ds4_gpu_tensor_free(in);
        ds4_gpu_tensor_free(out);
        if (!ok) { return false; }
    }
    return true;
}

static bool ling3vl_vit_attn(ds4_ling3vl_vision *v, uint32_t rows) {
#ifndef __APPLE__
    // A frame pair. The projector and output buffers are idle here.
    if (v->bytes_in) {
        return ds4_gpu_l32_vit_attn(v->norm, v->qkv, v->projected, v->layer_out, v->seg_start, v->seg_end, rows);
    }
#endif
    return ds4_gpu_qwen4exp_vision_attention_tensor(v->norm, v->qkv, v->seg_start, v->seg_end, rows,
                                                  L3V_VIT_HEADS, L3V_VIT_HEAD);
}

/* Where the patch embedding's second half waits for the sum: the fused
 * tower's norm rows are BF16. */
static ds4_gpu_tensor *ling3vl_second_half(const ds4_ling3vl_vision *v) { return v->fused ? v->layer_out : v->norm; }

/* The two Conv3D halves of a frame pair, each frame's bytes normalized a
 * chunk of rows at a time in the MLP's buffer. */
static bool ling3vl_pair_embed(ds4_ling3vl_vision *v, const ds4_model *m,
                               const ds4_ling3vl_vision_weights *w, uint32_t p) {
#ifndef __APPLE__
    const uint64_t row = (uint64_t)L3V_VIT_HIDDEN * sizeof(float);
    for (uint32_t frame = 0; frame < 2u; frame++) {
        for (uint32_t r = 0; r < p; r += v->ff_rows) {
            const uint32_t n = p - r < v->ff_rows ? p - r : v->ff_rows;
            ds4_gpu_tensor *out = ds4_gpu_tensor_view(frame ? ling3vl_second_half(v) : v->hidden, r * row, n * row);
            const bool ok = out &&
                ds4_gpu_l32_patches(v->ff, v->bytes_in, v->table, ((uint64_t)frame * p + r) * L3V_VIT_PATCH_DIM, n) &&
                plain_graph_matmul_tensor(out, m, frame ? w->patch1 : w->patch0, L3V_VIT_PATCH_DIM, L3V_VIT_HIDDEN,
                                          v->ff, n);
            ds4_gpu_tensor_free(out);
            if (!ok) { return false; }
        }
    }
    return true;
#else
    (void)v; (void)m; (void)w; (void)p;
    return false;
#endif
}

static bool ling3vl_vision_embed(ds4_ling3vl_vision *v, const ds4_model *m,
                                 const ds4_ling3vl_vision_weights *w, uint32_t p) {
    if (v->bytes_in) { return ling3vl_pair_embed(v, m, w, p); }
    return plain_graph_matmul_tensor(v->hidden, m, w->patch0, L3V_VIT_PATCH_DIM,
                                     L3V_VIT_HIDDEN, v->patches, p) &&
        plain_graph_matmul_tensor(v->norm, m, w->patch1, L3V_VIT_PATCH_DIM,
                                  L3V_VIT_HIDDEN, v->patches, p);
}

#ifndef __APPLE__
static int ling32_vision_matmul(ds4_gpu_tensor *out, const ds4_model *m, uint64_t weight, uint64_t in, uint64_t width,
                                const ds4_gpu_tensor *rows16, uint64_t rows) {
    return ds4_gpu_matmul_bf16_input_tensor(out, m->map, m->size, weight, in, width, rows16, rows);
}

/* A block's attention inputs, ff_rows at a time: q into `projected`, k and v
 * into `layer_out`. */
static bool ling32_vision_planes(ds4_ling3vl_vision *v, const ds4_model *m, const ds4_ling3vl_vision_layer *l,
                                 uint32_t p) {
    const uint64_t in16 = (uint64_t)L3V_VIT_HIDDEN * sizeof(uint16_t);
    for (uint32_t r = 0; r < p; r += v->ff_rows) {
        const uint32_t n = p - r < v->ff_rows ? p - r : v->ff_rows;
        ds4_gpu_tensor *in = ds4_gpu_tensor_view(v->norm, r * in16, n * in16);
        const bool ok = in &&
            ling32_vision_matmul(v->qkv, m, l->qkv_w, L3V_VIT_HIDDEN, 3u * L3V_VIT_HIDDEN, in, n) &&
            ds4_gpu_l32_vit_qkv(v->projected, v->layer_out, v->qkv, m->map, m->size, l->qkv_b, v->height, v->width,
                                r, n, p, L3V_VIT_ROPE_BASE);
        ds4_gpu_tensor_free(in);
        if (!ok) { return false; }
    }
    return true;
}

/* The blocks and the merger with one pass between products. `norm` holds the
 * next product's BF16 rows, and `qkv`, idle in the MLP, its activations. */
static bool ling32_vision_blocks(ds4_ling3vl_vision *v, const ds4_model *m, const ds4_ling3vl_vision_weights *w,
                                 uint32_t p) {
    const uint32_t merged = p / 4u, width = w->width;
    const uint64_t in16 = (uint64_t)L3V_VIT_HIDDEN * sizeof(uint16_t), out32 = (uint64_t)L3V_VIT_HIDDEN * sizeof(float);
    bool ok = ds4_gpu_l32_vit_norm(v->norm, v->hidden, NULL, m->map, m->size, w->layer[0].out_b, w->layer[0].ln1_w,
                                   w->layer[0].ln1_b, p, L3V_VIT_LN_EPS);
    for (uint32_t il = 0; ok && il < L3V_VIT_LAYERS; il++) {
        const ds4_ling3vl_vision_layer *l = &w->layer[il], *next = il + 1u < L3V_VIT_LAYERS ? l + 1 : NULL;
        ling3vl_vision_read(v, m, l->range);
        ok = ling32_vision_planes(v, m, l, p) &&
            ds4_gpu_l32_vit_planes(v->norm, v->projected, v->layer_out, p) &&
            ling32_vision_matmul(v->layer_out, m, l->out_w, L3V_VIT_HIDDEN, L3V_VIT_HIDDEN, v->norm, p) &&
            ds4_gpu_l32_vit_norm(v->norm, v->hidden, v->layer_out, m->map, m->size, l->out_b, l->ln2_w, l->ln2_b, p,
                                 L3V_VIT_LN_EPS);
        for (uint32_t r = 0; ok && r < p; r += v->ff_rows) {
            const uint32_t n = p - r < v->ff_rows ? p - r : v->ff_rows;
            ds4_gpu_tensor *in = ds4_gpu_tensor_view(v->norm, r * in16, n * in16);
            ds4_gpu_tensor *out = ds4_gpu_tensor_view(v->layer_out, r * out32, n * out32);
            ok = in && out && ling32_vision_matmul(v->ff, m, l->up_w, L3V_VIT_HIDDEN, L3V_VIT_FF, in, n) &&
                ds4_gpu_l32_vit_gelu(v->qkv, v->ff, m->map, m->size, l->up_b, n, L3V_VIT_FF, DS4_L32_GELU_TANH) &&
                ling32_vision_matmul(out, m, l->down_w, L3V_VIT_FF, L3V_VIT_HIDDEN, v->qkv, n);
            ds4_gpu_tensor_free(in);
            ds4_gpu_tensor_free(out);
        }
        // The next block's first norm, or the merger's.
        ok = ok && ds4_gpu_l32_vit_norm(v->norm, v->hidden, v->layer_out, m->map, m->size, l->down_b,
                                        next ? next->ln1_w : w->post_ln_w, next ? next->ln1_b : w->post_ln_b, p,
                                        L3V_VIT_LN_EPS);
        if (!ok) { fprintf(stderr, "ds4: Ling vision failed at block %u\n", il); }
    }
    ling3vl_vision_read(v, m, w->merger);
    return ok &&
        ling32_vision_matmul(v->hidden, m, w->mm0->abs_offset, L3V_VIT_MERGED, width, v->norm, merged) &&
        ds4_gpu_l32_vit_gelu(v->norm, v->hidden, m->map, m->size, w->mm0_bias, merged, width, DS4_L32_GELU_EXACT) &&
        ling32_vision_matmul(v->projected, m, w->mm2->abs_offset, width, width, v->norm, merged) &&
        ds4_gpu_qwen4exp_vision_bias_tensor(v->projected, m->map, m->size, w->mm2_bias, merged, width);
}
#endif

static bool ling3vl_vision_forward(ds4_ling3vl_vision *v, const ds4_model *m,
                                   const ds4_ling3vl_vision_weights *w,
                                   uint32_t patches) {
    if (!v || !m || !w || !w->bound || !patches || patches > v->capacity ||
        patches % 4u) { return false; }
    const uint32_t p = patches, merged = patches / 4u, width = w->width;
    ling3vl_vision_read(v, m, w->patch);
    if (!ling3vl_vision_embed(v, m, w, p) ||
        /* A still image duplicates the frame across the temporal axis, so the
         * two Conv3D halves see the same pixels; a video pair feeds each half
         * its own frame. The outputs add. */
        !ds4_gpu_exaone_add_tensor(v->hidden, ling3vl_second_half(v),
                                   (uint64_t)p * L3V_VIT_HIDDEN) ||
        !ds4_gpu_ling3vl_vision_patch_position(
            v->hidden, m->map, m->size, w->patch_bias, w->position,
            v->pos_indices, v->pos_weights, p, L3V_VIT_HIDDEN,
            L3V_VIT_POSITIONS)) {
        return false;
    }
#ifndef __APPLE__
    if (v->fused) { return ling32_vision_blocks(v, m, w, p); }
#endif
    for (uint32_t il = 0; il < L3V_VIT_LAYERS; il++) {
        const ds4_ling3vl_vision_layer *l = &w->layer[il];
        ling3vl_vision_read(v, m, l->range);
        const bool ok =
            ds4_gpu_qwen4exp_vision_layernorm_tensor(
                v->norm, v->hidden, m->map, m->size, l->ln1_w, l->ln1_b, p,
                L3V_VIT_HIDDEN, L3V_VIT_LN_EPS) &&
            ds4_gpu_matmul_bf16_tensor(v->qkv, m->map, m->size, l->qkv_w,
                                       L3V_VIT_HIDDEN, 3u * L3V_VIT_HIDDEN,
                                       v->norm, p) &&
            ds4_gpu_qwen4exp_vision_qkv_rope_tensor(
                v->qkv, m->map, m->size, l->qkv_b, v->height, v->width, p,
                L3V_VIT_HEADS, L3V_VIT_HEAD, L3V_VIT_ROPE_BASE) &&
            ling3vl_vit_attn(v, p) &&
            ds4_gpu_matmul_bf16_tensor(v->layer_out, m->map, m->size, l->out_w,
                                       L3V_VIT_HIDDEN, L3V_VIT_HIDDEN, v->norm, p) &&
            ds4_gpu_qwen4exp_vision_bias_residual_tensor(
                v->hidden, v->layer_out, m->map, m->size, l->out_b, p,
                L3V_VIT_HIDDEN) &&
            ds4_gpu_qwen4exp_vision_layernorm_tensor(
                v->norm, v->hidden, m->map, m->size, l->ln2_w, l->ln2_b, p,
                L3V_VIT_HIDDEN, L3V_VIT_LN_EPS) &&
            ling3vl_vision_mlp(v, m, l, p) &&
            ds4_gpu_qwen4exp_vision_bias_residual_tensor(
                v->hidden, v->layer_out, m->map, m->size, l->down_b, p,
                L3V_VIT_HIDDEN);
        if (!ok) {
            fprintf(stderr, "ds4: Ling vision failed at block %u\n", il);
            return false;
        }
    }
    /* The merger norm is per patch; the projection then reads each 2x2 block
     * as one 4608-wide row.  mm.0 already lands in the language width, so the
     * second projection is square. */
    ling3vl_vision_read(v, m, w->merger);
    return ds4_gpu_qwen4exp_vision_layernorm_tensor(
               v->norm, v->hidden, m->map, m->size, w->post_ln_w, w->post_ln_b,
               p, L3V_VIT_HIDDEN, L3V_VIT_LN_EPS) &&
        ds4_gpu_matmul_bf16_tensor(v->hidden, m->map, m->size,
                                   w->mm0->abs_offset, L3V_VIT_MERGED,
                                   width, v->norm, merged) &&
        ds4_gpu_qwen4exp_vision_bias_gelu_tensor(
            v->hidden, m->map, m->size, w->mm0_bias, merged, width, 0) &&
        ds4_gpu_matmul_bf16_tensor(v->projected, m->map, m->size,
                                   w->mm2->abs_offset, width, width,
                                   v->hidden, merged) &&
        ds4_gpu_qwen4exp_vision_bias_tensor(
            v->projected, m->map, m->size, w->mm2_bias, merged, width);
}

// Projected rows as the BF16 values the reference hands its language model.
static bool ling32_vision_keep(ds4_gpu_tensor *features, uint64_t skip, const ds4_gpu_tensor *projected, uint64_t count) {
#ifndef __APPLE__
    return ds4_gpu_l32_narrow(features, skip, projected, count) != 0;
#else
    (void)features; (void)skip; (void)projected; (void)count;
    return false;
#endif
}

/* Ling-3.2 and 3.3: one host-packed frame pair (a still repeats its frame)
 * through the tower into the BF16 `features` from `row`. Each span is its own
 * attention segment (HF cu_seqlens per temporal patch). */
static bool ling32_vision_encode(ds4_ling3vl_vision *v, const ds4_model *m,
                                 const ds4_ling3vl_vision_weights *w,
                                 const ds4_ling32_span *span,
                                 ds4_gpu_tensor *features, unsigned row) {
    const uint32_t patches = span->grid_h * span->grid_w;
    if (!v->bytes_in || patches > v->capacity) { return false; }
    int32_t *indices = xmalloc((size_t)patches * 4u * sizeof(int32_t));
    float *weights = xmalloc((size_t)patches * 4u * sizeof(float));
    int32_t *rows = xmalloc((size_t)patches * sizeof(int32_t));
    int32_t *cols = xmalloc((size_t)patches * sizeof(int32_t));
    int32_t *zero = xcalloc(patches, sizeof(int32_t));
    int32_t *end = xmalloc((size_t)patches * sizeof(int32_t));
    for (uint32_t i = 0; i < patches; i++) { end[i] = (int32_t)patches; }
    const uint64_t frame = (uint64_t)patches * L3V_VIT_PATCH_DIM;
    const uint64_t tap = (uint64_t)patches * sizeof(int32_t);
    const bool ok =
        ling3vl_vision_pack(NULL, 0u, span->grid_h, span->grid_w, NULL, indices, weights,
                            rows, cols) &&
        ds4_gpu_tensor_write(v->bytes_in, 0, span->first, frame) &&
        ds4_gpu_tensor_write(v->bytes_in, frame, span->second ? span->second : span->first, frame) &&
        ds4_gpu_tensor_write(v->table, 0, span->norm, ds4_gpu_tensor_bytes(v->table)) &&
        ds4_gpu_tensor_write(v->pos_indices, 0, indices, 4u * tap) &&
        ds4_gpu_tensor_write(v->pos_weights, 0, weights, (uint64_t)patches * 4u * sizeof(float)) &&
        ds4_gpu_tensor_write(v->height, 0, rows, tap) &&
        ds4_gpu_tensor_write(v->width, 0, cols, tap) &&
        ds4_gpu_tensor_write(v->seg_start, 0, zero, tap) &&
        ds4_gpu_tensor_write(v->seg_end, 0, end, tap) &&
        ling3vl_vision_forward(v, m, w, patches) &&
        ling32_vision_keep(features, (uint64_t)row * w->width, v->projected, (uint64_t)patches / 4u * w->width);
    free(indices);
    free(weights);
    free(rows);
    free(cols);
    free(zero);
    free(end);
    return ok;
}

/* Re-check the placeholder coverage the host claims, then plan the spans.
 * The prompt must hold exactly token_count image ids at each offset and no
 * image id anywhere else, or the projected rows would land on text. */
static bool ling3vl_media_check(const ds4_tokens *prompt,
                                const ds4_ling3vl_image_input *images,
                                uint32_t count,
                                const ds4_ling3vl_image_info *info,
                                uint32_t capacity,
                                ds4_ling3vl_media *out) {
    if (!prompt || !prompt->v || prompt->len <= 0 || prompt->len > (int)L3V_CONTEXT ||
        !images || !count || count > LING3VL_MEDIA_INPUTS || !info || !out ||
        !capacity || capacity > LING3VL_MEDIA_ROWS) {
        return false;
    }
    ds4_ling3vl_media media = {0};
    media.capacity = capacity;
    unsigned previous = 0u;
    for (unsigned i = 0; i < count; i++) {
        const unsigned start = images[i].token_offset;
        const unsigned n = info[i].token_count;
        if (!n || n != info[i].grid_h * info[i].grid_w / 4u || start < previous ||
            start >= (unsigned)prompt->len || n > (unsigned)prompt->len - start ||
            n > capacity - media.rows) { return false; }
        for (unsigned pos = previous; pos < start + n; pos++) {
            const int token = prompt->v[pos];
            if (token < 0 || (unsigned)token >= DS4_N_VOCAB ||
                (pos >= start ? (unsigned)token != LING3VL_IMAGE_TOKEN
                              : (unsigned)token == LING3VL_IMAGE_TOKEN)) {
                return false;
            }
        }
        media.spans[i] = (ds4_ling3vl_image_span){
            .position = start, .rows = n, .feature = media.rows,
            .grid_h = info[i].grid_h, .grid_w = info[i].grid_w};
        media.rows += n;
        previous = start + n;
    }
    for (unsigned pos = previous; pos < (unsigned)prompt->len; pos++) {
        const int token = prompt->v[pos];
        if (token < 0 || (unsigned)token >= DS4_N_VOCAB ||
            (unsigned)token == LING3VL_IMAGE_TOKEN) { return false; }
    }
    media.count = count;
    *out = media;
    return true;
}

/* Decode, resize and encode one image into the shared feature plane. */
static bool ling3vl_vision_encode_one(ds4_ling3vl_vision *v, const ds4_model *m,
                                      const ds4_ling3vl_vision_weights *w,
                                      const ds4_ling3vl_image_input *image,
                                      const ds4_ling3vl_image_info *info,
                                      ds4_gpu_tensor *features,
                                      unsigned feature_row) {
    const uint32_t patches = info->grid_h * info->grid_w;
    if (patches > v->capacity) { return false; }
    uint8_t *resized = NULL;
    if (!image->patches) {
        int width = 0, height = 0, channels = 0;
        uint8_t *decoded = stbi_load_from_memory(image->data, (int)image->data_len,
                                                 &width, &height, &channels, 3);
        if (!decoded || width != (int)info->source_width ||
            height != (int)info->source_height) {
            stbi_image_free(decoded);
            return false;
        }
        resized = qwen4exp_resize_rgb_pillow(
            decoded, info->source_width, info->source_height, info->resized_width,
            info->resized_height);
        stbi_image_free(decoded);
        if (!resized) { return false; }
    }

    /* Host-packed rows upload as they are; only positions are built here. */
    float *host_patches = image->patches ? NULL
        : xmalloc((size_t)patches * L3V_VIT_PATCH_DIM * sizeof(float));
    int32_t *indices = xmalloc((size_t)patches * 4u * sizeof(int32_t));
    float *weights = xmalloc((size_t)patches * 4u * sizeof(float));
    int32_t *rows = xmalloc((size_t)patches * sizeof(int32_t));
    int32_t *cols = xmalloc((size_t)patches * sizeof(int32_t));
    int32_t *zero = xcalloc(patches, sizeof(int32_t));
    int32_t *end = xmalloc((size_t)patches * sizeof(int32_t));
    for (uint32_t i = 0; i < patches; i++) { end[i] = (int32_t)patches; }
    bool ok = ling3vl_vision_pack(resized, info->resized_width, info->grid_h,
                                  info->grid_w, host_patches, indices, weights,
                                  rows, cols);
    const float *upload = image->patches ? image->patches : host_patches;
    free(resized);
    ok = ok &&
        ds4_gpu_tensor_write(v->patches, 0, upload,
                             (uint64_t)patches * L3V_VIT_PATCH_DIM * sizeof(float)) &&
        ds4_gpu_tensor_write(v->pos_indices, 0, indices,
                             (uint64_t)patches * 4u * sizeof(int32_t)) &&
        ds4_gpu_tensor_write(v->pos_weights, 0, weights,
                             (uint64_t)patches * 4u * sizeof(float)) &&
        ds4_gpu_tensor_write(v->height, 0, rows, (uint64_t)patches * sizeof(int32_t)) &&
        ds4_gpu_tensor_write(v->width, 0, cols, (uint64_t)patches * sizeof(int32_t)) &&
        ds4_gpu_tensor_write(v->seg_start, 0, zero, (uint64_t)patches * sizeof(int32_t)) &&
        ds4_gpu_tensor_write(v->seg_end, 0, end, (uint64_t)patches * sizeof(int32_t)) &&
        ling3vl_vision_forward(v, m, w, patches) &&
        ds4_gpu_tensor_copy(features, (uint64_t)feature_row * L3V_HIDDEN * sizeof(float),
                            v->projected, 0,
                            (uint64_t)info->token_count * L3V_HIDDEN * sizeof(float));
    free(host_patches);
    free(indices);
    free(weights);
    free(rows);
    free(cols);
    free(zero);
    free(end);
    return ok;
}
