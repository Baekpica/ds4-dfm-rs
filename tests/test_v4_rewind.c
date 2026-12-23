/* Model-free check of where a DeepSeek V4 state resumes (v4_cut_base):
 *
 *   live  [ common prefix ............ | old branch )
 *   keep  [ base )  a 128-row group boundary, one shared ratio-4 group before
 *                   the prefix ends, with its raw window still in the ring
 */
#include "../ds4.c"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "V4 rewind FAIL %d: %s\n", __LINE__, #x); exit(1); } } while (0)

enum { RING = 4352, WINDOW = 128, N = 20000 };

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
    puts("V4 rewind: group base, ring high-water, restore floor and drafter PASS");
    return 0;
}
