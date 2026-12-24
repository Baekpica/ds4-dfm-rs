/* Model-free check of where a DeepSeek V4 state resumes (v4_cut_base):
 *
 *   live  [ common prefix ............ | old branch )
 *   keep  [ base )  a 128-row group boundary, one shared ratio-4 group before
 *                   the prefix ends, with its raw window still in the ring
 *
 * and that a replay writes back the kept row of every layer.
 */
#include "../ds4.c"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "V4 rewind FAIL %d: %s\n", __LINE__, #x); exit(1); } } while (0)

enum { RING = 4352, WINDOW = 128, N = 20000, CUT_ROW = 5120 / 4 };

/* Stand-ins for the GPU entries of ms_emit_keep_restore over F32 caches. */
static uint32_t rows_back;

int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t dst_offset, const ds4_gpu_tensor *src,
                        uint64_t src_offset, uint64_t bytes) {
    (void)dst; (void)src; (void)src_offset;
    CHECK(dst_offset == CUT_ROW * bytes);
    rows_back++;
    return 1;
}
ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes) {
    (void)base; (void)offset; (void)bytes;
    return NULL;
}
void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor) { (void)tensor; }
int ds4_gpu_dsv4_fp8_kv_quantize_tensor(ds4_gpu_tensor *x, uint32_t n_tok, uint32_t head_dim, uint32_t n_rot,
                                        ds4_gpu_tensor *codes, ds4_gpu_tensor *scale) {
    (void)x; (void)n_tok; (void)head_dim; (void)n_rot; (void)codes; (void)scale;
    return 0;
}

/* A nine-token replay emits rows 1280 and 1281 one by one, layer after layer:
 * each ratio-4 layer gets its own K/V and key row 1280 back, then the rule ends. */
static void check_replay(ds4_gpu_graph *g) {
    static char cache;
    ds4_gpu_tensor *t = (ds4_gpu_tensor *)&cache;
    uint32_t layers = 0;
    g->emit_stash_comp = g->emit_stash_index = t;
    g->ms_emit_keep[0] = CUT_ROW + 1;

    for (uint32_t il = 0; il < DS4_N_LAYER; il++) {
        const uint32_t ratio = ds4_layer_compress_ratio(il);
        g->layer_attn_comp_cache[il] = g->layer_index_comp_cache[il] = t;
        layers += ratio == 4;
        for (int keys = 0; keys < 2; keys++) {
            for (uint32_t row = CUT_ROW; row < CUT_ROW + 2; row++) {
                CHECK(ms_emit_keep_restore(g, il, 0, ratio, row, 1, keys));
            }
        }
    }
    CHECK(rows_back == 2 * layers);
    CHECK(g->ms_emit_keep[0] == 0);
}

int main(void) {
    static int live[N], edited[N];
    for (int i = 0; i < N; i++) { live[i] = edited[i] = i; }
    g_ds4_shape = DS4_SHAPE_FLASH;
    for (uint32_t il = 2; il < DS4_N_LAYER; il++) { g_ds4_compress_ratios[il] = il % 2 ? 128 : 4; }
    ds4_engine engine = {.backend = DS4_BACKEND_CUDA};
    static ds4_session session;
    session.engine = &engine;
    session.checkpoint_valid = true;
    session.checkpoint = (ds4_tokens){.v = live, .len = 5141, .cap = N};
    ds4_gpu_graph *g = &session.graph;
    g->raw_cap = RING;
    g->raw_window = WINDOW;
    ds4_tokens prompt = {.v = edited, .len = 5200, .cap = N};

    /* An extension keeps every row; a resend replays the last group. */
    edited[5150] = -1;
    CHECK(v4_sync_keep(&session, &prompt) == 5141);
    prompt.len = 5125;
    CHECK(v4_sync_keep(&session, &prompt) == 5120);
    prompt.len = 5123;
    CHECK(v4_sync_keep(&session, &prompt) == 4992);
    prompt.len = 131;
    CHECK(v4_sync_keep(&session, &prompt) == 0);

    /* The wrapped ring holds the window under a base at most 4,224 rows down. */
    CHECK(v4_cut_base(g, 0, 15876, N) == 15872);
    CHECK(v4_cut_base(g, 0, 15875, N) == 0);

    /* A cut leaves the old branch's rows in the ring: the longest frontier
     * bounds the next cut, not the live one. */
    CHECK(v4_cut_base(g, 0, 14000, 15900) == 13952);
    g->raw_high[0] = N;
    CHECK(v4_cut_base(g, 0, 14000, 15900) == 0);
    CHECK(v4_cut_base(g, 1, 14000, 15900) == 13952);

    /* A payload brings back only the window under its frontier. */
    g->raw_restored[1] = 5000;
    CHECK(v4_cut_base(g, 1, 5200, 5300) == 5120);
    CHECK(v4_cut_base(g, 1, 5100, 5300) == 0);

    /* A drafter's cache cannot be cut. */
    prompt.len = 5125;
    g->raw_high[0] = 0;
    engine.mtp_ready = true;
    CHECK(v4_sync_keep(&session, &prompt) == 0);

    check_replay(g);
    puts("V4 rewind: group base, ring high-water, restore floor, drafter and kept rows PASS");
    return 0;
}
