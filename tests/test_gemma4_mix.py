#!/usr/bin/env python3
"""Run the mixed and staged graph dispatch with a counting expert pool."""
from pathlib import Path
import subprocess
import tempfile

repo = Path(__file__).resolve().parents[1]
graph = (repo / "ds4_gemma4_graph.inc").read_text()
start = graph.index("static bool gemma4_moe_run_mix(")
mix = graph[start:graph.index("\n}\n", start) + 3]
start = graph.index("    for (uint32_t done = 0; done < rows;)",
                    graph.index("static bool gemma4_moe_run("))
stages = graph[start:graph.index("\n}\n", start)]
code = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ds4_gemma4_plan.h"

typedef struct { char data[G4_EMBED * sizeof(float)]; } ds4_gpu_tensor;
typedef struct { int32_t ids[G4_USED], slot_map[G4_EXPERTS]; uint32_t free_slots, stage_rows; } stream;
typedef struct { stream *stream; ds4_gpu_tensor *selected, *weights, *norm, *exp_acc, *attn;
                 void *moe, *gvq; } ds4_gemma4_graph;
typedef int ds4_model;
typedef int ds4_weights;
static int staged, computed, persist, per_expert, gpu_empty, valid;
static float result;
static bool ds4_gpu_tensor_read(const ds4_gpu_tensor *t, int off, void *dst, size_t n) {
    memcpy(dst, t->data + off, n);
    return true;
}
static bool ds4_gpu_tensor_write(ds4_gpu_tensor *t, int off, const void *src, size_t n) {
    memcpy(t->data + off, src, n);
    return true;
}
static int gemma4_stream_find(stream *s, unsigned l, unsigned e) { (void)l; return s->slot_map[e]; }
static unsigned gemma4_stream_stage(stream *s, const void *m, const void *w, unsigned l,
        const ds4_gpu_tensor *t, unsigned first, unsigned rows, const int32_t *host) {
    if (s->stage_rows) { return rows < s->stage_rows ? rows : s->stage_rows; }
    (void)m; (void)w; (void)l; assert(first == 0 && rows == 1);
    memcpy(s->ids, host ? (const void *)host : (const void *)t->data, sizeof(s->ids)); ++staged;
    for (int i = 0; i < G4_USED; ++i) {
        int e = s->ids[i];
        if (e < 0 || e >= G4_EXPERTS) { return 0; }
        if (s->slot_map[e] >= 0) { continue; }
        if (!s->free_slots) { return 0; }
        --s->free_slots; s->slot_map[e] = 1;
    }
    return 1;
}
static void ds4_gpu_g4_moe_note_routes(unsigned l, int32_t *ids, unsigned n) {
    (void)l; (void)ids; (void)n;
}
static void gpu(const ds4_gpu_tensor *weights, const int32_t *ids) {
    result = 0;
    bool seen[G4_EXPERTS] = {0};
    for (int i = 0; i < G4_USED; ++i) {
        if (ids[i] < 0) { continue; }
        if (seen[ids[i]]) { valid = 0; }
        seen[ids[i]] = true;
        float w; memcpy(&w, weights->data + i * sizeof(w), sizeof(w));
        result += w * (1 + ids[i]);
    }
}
static int ds4_gpu_g4_moe_run_ids(void *moe, void *out, void *in, const ds4_gpu_tensor *w,
        const uint32_t *experts, const int32_t *ids, unsigned rows, unsigned l) {
    (void)moe; (void)out; (void)in; (void)experts; (void)l; assert(rows == 1);
    ++per_expert;
    gpu(w, ids);
    return 1;
}
static int ds4_gpu_g4_moe_run_ids_sel(void *moe, void *out, void *in, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *w, const uint32_t *experts, const int32_t *ids,
        unsigned rows, unsigned l) {
    (void)out; (void)in; (void)experts; (void)l; assert(rows == 1);
    if (moe) {
        if (selected) { ++persist; } else { ++per_expert; }
        return 1;
    }
    if (memcmp(selected->data, ids, sizeof(int32_t) * G4_USED)) { valid = 0; }
    ++persist;
    gpu(w, ids);
    return 1;
}
static int ds4_gpu_tensor_fill_f32(void *t, float x, unsigned count) {
    (void)t; assert(count == G4_EMBED); ++gpu_empty; result = x; return 1;
}
static int ds4_gpu_g4_cpu_moe_expert(void *ctx, const uint32_t *experts, unsigned e,
        const float *x, float *out) {
    (void)ctx; (void)experts; (void)x; ++computed; out[0] = 1 + e; return 1;
}
static int ds4_gpu_g4_moe_add_one(void *out, const ds4_gpu_tensor *d, float w, unsigned n) {
    (void)out; (void)n; float f; memcpy(&f, d->data, sizeof(f)); result += f * w; return 1;
}
MIX
static ds4_gpu_tensor *ds4_gpu_tensor_view(ds4_gpu_tensor *t, uint64_t off, uint64_t bytes) {
    (void)off; (void)bytes; return t;
}
static void ds4_gpu_tensor_free(ds4_gpu_tensor *t) { (void)t; }
static bool run_stages(ds4_gemma4_graph *g, unsigned rows) {
    const ds4_model *m = NULL;
    const ds4_weights *w = NULL;
    const uint32_t *experts = NULL;
    const unsigned il = 0;
STAGES
}
static int check_stage(unsigned rows, unsigned expected) {
    stream s = {.stage_rows = 1};
    ds4_gpu_tensor t = {0};
    ds4_gemma4_graph g = {.stream = &s, .moe = &s, .selected = &t, .weights = &t,
                          .norm = &t, .exp_acc = &t};
    persist = per_expert = 0;
    if (run_stages(&g, rows) && persist == (int)expected && per_expert == (int)(rows - expected)) {
        return 0;
    }
    fprintf(stderr, "rows=%u, one-row stages used persistent %d times, expected %u\n",
            rows, persist, expected);
    return 1;
}
static int check(unsigned resident, unsigned free_slots) {
    stream s = {.free_slots = free_slots};
    memset(s.slot_map, -1, sizeof(s.slot_map));
    for (unsigned i = 0; i < resident; ++i) { s.slot_map[i] = i; }
    ds4_gpu_tensor ids = {0}, weights = {0}, norm = {0}, acc = {0}, attn = {0};
    ds4_gemma4_graph g = {.stream = &s, .selected = &ids, .weights = &weights,
                          .norm = &norm, .exp_acc = &acc, .attn = &attn};
    float expected = 0;
    for (int i = 0; i < G4_USED; ++i) {
        int32_t id = i; float w = 2 + i;
        memcpy(ids.data + i * sizeof(id), &id, sizeof(id));
        memcpy(weights.data + i * sizeof(w), &w, sizeof(w)); expected += w * (1 + id);
    }
    staged = computed = persist = per_expert = gpu_empty = 0; valid = 1; result = -1;
    unsigned hits = resident + free_slots;
    if (hits > G4_USED) { hits = G4_USED; }
    bool ok = gemma4_moe_run_mix(&g, NULL, NULL, 0, NULL);
    if (!ok || !valid || result != expected || computed != (int)(G4_USED - hits)
        || staged != (hits != 0) || gpu_empty != (hits == 0)
        || persist != (hits == G4_USED) || per_expert != (hits != 0 && hits < G4_USED)) {
        fprintf(stderr, "resident=%u free=%u ok=%d unique=%d computed=%d fast=%d fallback=%d sum=%g/%g\n",
                resident, free_slots, ok, valid, computed, persist, per_expert, result, expected);
        return 1;
    }
    return 0;
}
int main(void) {
    int fail = check(1, 0) | check(0, 1) | check(2, 1) | check(0, 0) | check(8, 0);
    fail |= check_stage(G4_HEAD_ROWS, G4_HEAD_ROWS) | check_stage(G4_HEAD_ROWS + 1u, 0);
    if (!fail) { puts("Gemma-4 mixed routes: ok"); }
    return fail;
}
'''.replace("MIX", mix).replace("STAGES", stages)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path / "mix.c").write_text(code)
    subprocess.run(["cc", "-std=c99", "-I", str(repo), str(path / "mix.c"),
                    "-o", str(path / "mix")], check=True)
    raise SystemExit(subprocess.run([str(path / "mix")]).returncode)
