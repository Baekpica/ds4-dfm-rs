/* hVQ calibration capture: the MoE inputs of every layer, streamed to disk.
 *
 * Set DS4_GEMMA4_HVQ_STATS=DIR and every Gemma-4 MoE layer appends its chunk to
 *
 *   DIR/layer-LL/x.f32        [tokens][embed]     the FFN norm output, once
 *                                                 per token: every expert of a
 *                                                 token reads the same x
 *   DIR/layer-LL/a.f32        [tokens*top_k][ff]  act(gate) * up, once per
 *                                                 routed slot, in the slot
 *                                                 order routes.u32 uses:
 *                                                 slot (t, k) leaves its row at
 *                                                 t * top_k + k
 *   DIR/layer-LL/routes.u32   [tokens][top_k]     the expert each slot chose
 *
 * The pairing is the point. `x` is a property of the token, so one row serves
 * all of its experts; `a` is a property of the (token, expert) pair, because
 * each expert owns its gate/up matrices, so a token routed eight ways has
 * eight different down inputs. A single a-row per token would silently build
 * seven experts' down Gram from another expert's activation.
 *
 * Nothing changes in the forward pass: the hook reads the tensors the expert
 * GEMM already produced. `m->in` is the gathered gate/up input and `m->mid` the
 * gathered down input, both in expert-major order, and `m->grouped` is the pair
 * each gathered row came from, so `a` is written back in pair order.
 *
 * The statistics are not formed here. One layer's Gram is 128 * 2816^2 * 4 =
 * 4.06 GB in f32 and thirty layers is 122 GB against 31 GB of RAM, so the
 * forward pass streams rows once and the calibration fold processes one layer
 * at a time. See docs/gemma4-vq.md for the switches and the file layout.
 *
 * DS4_GEMMA4_HVQ_STATS_LAYERS=0,1,2 limits the layers; unset means all.
 */

#ifndef DS4_GEMMA4_HVQ_STATS_CUH
#define DS4_GEMMA4_HVQ_STATS_CUH

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
    int on;
    char dir[3584];
    uint32_t layers_mask[(G4_LAYERS + 31u) / 32u]; /* 1 = capture this layer */
    float *xbuf;      /* host, rows * G4_EMBED */
    float *abuf;      /* host, pairs * G4_FF, the gathered order */
    float *abuf2;     /* host, pairs * G4_FF, slot order */
    uint32_t *rts;    /* host, rows * G4_USED */
    uint32_t row_cap;
    uint32_t pair_cap;
    uint64_t rows_written[G4_LAYERS];
    int meta_done;
} ds4_g4_hvq;

static ds4_g4_hvq g_hvq;

/* Cheap predicate for callers that only warn; it does not create the
 * directory or read the layer list. */
static int ds4_hvq_enabled(void) {
    const char *dir = getenv("DS4_GEMMA4_HVQ_STATS");
    return dir && *dir;
}

static void ds4_hvq_report(void);

static int ds4_hvq_layer_on(uint32_t layer) {
    if (!g_hvq.on) { return 0; }
    return (g_hvq.layers_mask[layer / 32u] >> (layer % 32u)) & 1u;
}

/* "0,1,2" -> the mask; absent or empty means every layer. */
static int ds4_hvq_parse_layers(const char *list) {
    if (!list || !*list) {
        /* Every layer. The mask starts zeroed, so returning here without
         * setting the bits captured nothing at all. */
        for (uint32_t l = 0; l < G4_LAYERS; l++) {
            g_hvq.layers_mask[l / 32u] |= 1u << (l % 32u);
        }
        return 1;
    }
    const char *p = list;
    while (*p) {
        char *end = NULL;
        const long v = strtol(p, &end, 10);
        if (end == p) { return 0; }
        if (v >= 0 && v < (long)G4_LAYERS) {
            g_hvq.layers_mask[v / 32] |= 1u << (uint32_t)(v % 32);
        }
        p = (*end == ',') ? end + 1 : end;
    }
    return 1;
}

static int ds4_hvq_meta(void) {
    if (g_hvq.meta_done) { return 1; }
    char path[4096];
    snprintf(path, sizeof(path), "%s/meta.json", g_hvq.dir);
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "ds4: hVQ capture cannot write %s: %s\n", path, strerror(errno));
        return 0;
    }
    fprintf(f,
        "{\n"
        "  \"schema\": \"vq-hvq-capture/1\",\n"
        "  \"dtype\": \"f32\",\n"
        "  \"embed\": %u,\n"
        "  \"ff\": %u,\n"
        "  \"experts\": %u,\n"
        "  \"top_k\": %u,\n"
        "  \"layers\": %u,\n"
        "  \"x\": \"layer-LL/x.f32, [tokens][embed], the FFN norm output; one row serves every expert of the token\",\n"
        "  \"a\": \"layer-LL/a.f32, [tokens*top_k][ff], act(gate)*up in slot order: slot (t,k) is row t*top_k+k\",\n"
        "  \"routes\": \"layer-LL/routes.u32, [tokens][top_k], the expert of each slot\",\n"
        "  \"producer\": \"ds4 DS4_GEMMA4_HVQ_STATS\"\n"
        "}\n",
        (unsigned)G4_EMBED, (unsigned)G4_FF, (unsigned)G4_EXPERTS, (unsigned)G4_USED,
        (unsigned)G4_LAYERS);
    const int ok = fclose(f) == 0;
    g_hvq.meta_done = ok;
    return ok;
}

/* Opens the capture on first use. Returns 1 when off or ready, 0 on error. */
static int ds4_hvq_open(void) {
    if (g_hvq.on || g_hvq.meta_done == -1) { return g_hvq.on; }
    const char *dir = getenv("DS4_GEMMA4_HVQ_STATS");
    if (!dir || !*dir) { g_hvq.meta_done = -1; return 1; }
    const size_t n = strlen(dir);
    if (n + 32 >= sizeof(g_hvq.dir)) {
        fprintf(stderr, "ds4: DS4_GEMMA4_HVQ_STATS is too long\n");
        g_hvq.meta_done = -1;
        return 0;
    }
    memcpy(g_hvq.dir, dir, n + 1);
    if (mkdir(g_hvq.dir, 0775) != 0 && errno != EEXIST) {
        fprintf(stderr, "ds4: cannot create %s: %s\n", g_hvq.dir, strerror(errno));
        g_hvq.meta_done = -1;
        return 0;
    }
    if (!ds4_hvq_parse_layers(getenv("DS4_GEMMA4_HVQ_STATS_LAYERS"))) {
        fprintf(stderr, "ds4: DS4_GEMMA4_HVQ_STATS_LAYERS is not a layer list\n");
        g_hvq.meta_done = -1;
        return 0;
    }
    g_hvq.on = 1;
    atexit(ds4_hvq_report);
    return ds4_hvq_meta() ? 1 : 0;
}

static int ds4_hvq_reserve(uint32_t rows, uint32_t pairs) {
    if (rows > g_hvq.row_cap) {
        const uint32_t cap = rows > 1024u ? rows : 1024u;
        free(g_hvq.xbuf);
        free(g_hvq.rts);
        g_hvq.xbuf = (float *)malloc((size_t)cap * G4_EMBED * sizeof(float));
        g_hvq.rts = (uint32_t *)malloc((size_t)cap * G4_USED * sizeof(uint32_t));
        if (!g_hvq.xbuf || !g_hvq.rts) {
            fprintf(stderr, "ds4: hVQ capture is out of memory\n");
            g_hvq.row_cap = 0;
            return 0;
        }
        g_hvq.row_cap = cap;
    }
    if (pairs > g_hvq.pair_cap) {
        const uint32_t cap = pairs > 8192u ? pairs : 8192u;
        free(g_hvq.abuf);
        free(g_hvq.abuf2);
        g_hvq.abuf = (float *)malloc((size_t)cap * G4_FF * sizeof(float));
        g_hvq.abuf2 = (float *)malloc((size_t)cap * G4_FF * sizeof(float));
        if (!g_hvq.abuf || !g_hvq.abuf2) {
            fprintf(stderr, "ds4: hVQ capture is out of memory\n");
            g_hvq.pair_cap = 0;
            return 0;
        }
        g_hvq.pair_cap = cap;
    }
    return 1;
}

static int ds4_hvq_append(const char *layer, const char *name, const void *data, size_t bytes) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s/%s", g_hvq.dir, layer, name);
    FILE *f = fopen(path, "ab");
    if (!f) {
        fprintf(stderr, "ds4: %s: %s\n", path, strerror(errno));
        return 0;
    }
    if (fwrite(data, 1, bytes, f) != bytes || fclose(f) != 0) {
        fprintf(stderr, "ds4: %s: short write\n", path);
        return 0;
    }
    return 1;
}

/* Appends one chunk: `rows` tokens, `pairs` routed slots. `input` is the MoE's
 * own input (the FFN norm output, [rows][G4_EMBED]); `mid` is [pairs][G4_FF] in
 * the expert-major order the down launch consumed, and `grouped[s]` is the pair
 * that row s came from. */
static int ds4_hvq_capture(uint32_t layer, uint32_t rows, uint32_t pairs,
        const ds4_gpu_tensor *input, const ds4_gpu_tensor *mid,
        const uint32_t *grouped, const int32_t *routes) {
    if (!ds4_hvq_open() || !ds4_hvq_layer_on(layer) || !rows || !pairs) { return 1; }
    if (!ds4_hvq_reserve(rows, pairs)) { return 0; }
    /* x is the router-independent input, so it comes from `input`, not from
       the gathered copy: one row per token, no duplication. */
    if (!ds4_gpu_tensor_read(input, 0, g_hvq.xbuf, (uint64_t)rows * G4_EMBED * sizeof(float))) {
        fprintf(stderr, "ds4: hVQ capture cannot read x at layer %u\n", layer);
        return 0;
    }
    if (!ds4_gpu_tensor_read(mid, 0, g_hvq.abuf, (uint64_t)pairs * G4_FF * sizeof(float))) {
        fprintf(stderr, "ds4: hVQ capture cannot read a at layer %u\n", layer);
        return 0;
    }
    /* a is gathered expert-major; scatter it to the slot order the routes use,
       which is the order the statistics contract reads. */
    for (uint32_t s = 0; s < pairs; s++) {
        const uint32_t p = grouped[s];
        if (p >= pairs) {
            fprintf(stderr, "ds4: hVQ capture: row %u came from pair %u of %u\n", s, p, pairs);
            return 0;
        }
        memcpy(g_hvq.abuf2 + (size_t)p * G4_FF, g_hvq.abuf + (size_t)s * G4_FF,
               (size_t)G4_FF * sizeof(float));
    }
    for (uint32_t i = 0; i < rows * G4_USED; i++) {
        /* A negative route means the slot was never assigned an expert. Keep
         * the sentinel: the fold refuses an expert id it cannot place, which
         * is the loud failure. Writing 0 would attribute the slot to expert 0
         * and poison its down Gram silently. */
        g_hvq.rts[i] = (uint32_t)routes[i];
    }
    char layer_dir[64];
    snprintf(layer_dir, sizeof(layer_dir), "layer-%02u", layer);
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", g_hvq.dir, layer_dir);
    if (mkdir(path, 0775) != 0 && errno != EEXIST) {
        fprintf(stderr, "ds4: cannot create %s: %s\n", path, strerror(errno));
        return 0;
    }
    if (!ds4_hvq_append(layer_dir, "x.f32", g_hvq.xbuf,
                        (size_t)rows * G4_EMBED * sizeof(float)) ||
        !ds4_hvq_append(layer_dir, "a.f32", g_hvq.abuf2,
                        (size_t)pairs * G4_FF * sizeof(float)) ||
        !ds4_hvq_append(layer_dir, "routes.u32", g_hvq.rts,
                        (size_t)rows * G4_USED * sizeof(uint32_t))) {
        return 0;
    }
    g_hvq.rows_written[layer] += rows;
    return 1;
}

/* One line per captured layer at exit, so a run states what it wrote. */
static void ds4_hvq_report(void) {
    if (!g_hvq.on) { return; }
    for (uint32_t l = 0; l < G4_LAYERS; l++) {
        if (!g_hvq.rows_written[l]) { continue; }
        fprintf(stderr, "ds4: hVQ capture layer %02u: %llu tokens\n", l,
            (unsigned long long)g_hvq.rows_written[l]);
    }
}

#endif /* DS4_GEMMA4_HVQ_STATS_CUH */
