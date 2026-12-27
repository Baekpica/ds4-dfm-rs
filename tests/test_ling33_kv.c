/* Ling-3.3's row tier (ds4_ling33_kv.inc) on plain memory against the rows
 * last written: appends of any width, verifies cut short and rewinds to any
 * row. Every row a forward can read must be the newest one. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/aio_abi.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

// The tier's file is unbuffered in the engine; any directory serves here.
#undef O_DIRECT
#define O_DIRECT 0

enum { L31_KV_LORA = 512, L31_ROPE = 64, LING31_MLA_LAYERS = 2, L33_FILE_ROWS = 256, DS4_L33_POOL = 4, DS4_L33_TOP = 512 };
enum { RING = 2048, CONTEXT = 12288, STEPS = 6000 };

typedef struct { uint8_t *ptr; void *owned; uint64_t bytes; } ds4_gpu_tensor;

static uint32_t ling33_ring_rows(uint32_t ctx) { return ctx > RING ? RING : 0u; }
static int minimax_kv_dir(char *dir, size_t n) { return snprintf(dir, n, "%s", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") <= 0; }
static uint64_t ds4_gpu_vmm_demand_page(void) { return 4096u; }
static ds4_gpu_tensor *ds4_gpu_tensor_reserve(uint64_t bytes) {
    ds4_gpu_tensor *t = calloc(1, sizeof(*t));
    t->owned = calloc(1, bytes + 4096u);
    t->ptr = (uint8_t *)(((uintptr_t)t->owned + 4095u) / 4096u * 4096u);
    t->bytes = bytes;
    return t;
}
static int ds4_gpu_tensor_ensure(ds4_gpu_tensor *t, uint64_t at, uint64_t n) { return at + n <= t->bytes; }
static int ds4_gpu_tensor_ensure_host(ds4_gpu_tensor *t, uint64_t at, uint64_t n) { return at + n <= t->bytes; }
static void *ds4_gpu_tensor_ptr(const ds4_gpu_tensor *t) { return t->ptr; }
static ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *t, uint64_t at, uint64_t n) {
    ds4_gpu_tensor *v = calloc(1, sizeof(*v));
    *v = (ds4_gpu_tensor){.ptr = t->ptr + at, .bytes = n};
    return v;
}
static void ds4_gpu_tensor_free(ds4_gpu_tensor *t) { if (t) { free(t->owned); free(t); } }
static int ds4_gpu_tensor_copy(ds4_gpu_tensor *to, uint64_t at, const ds4_gpu_tensor *from, uint64_t src, uint64_t n) {
    memmove(to->ptr + at, from->ptr + src, n);
    return at + n <= to->bytes && src + n <= from->bytes;
}
static int ds4_gpu_tensor_read(const ds4_gpu_tensor *t, uint64_t at, void *out, uint64_t n) { memcpy(out, t->ptr + at, n); return 1; }
static int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *t, float v, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) { ((float *)t->ptr)[i] = v; }
    return 1;
}
static int ds4_gpu_synchronize(void) { return 1; }
static int ds4_gpu_minimax_mark_wait(void) { return 1; }
static double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static void *ds4_gpu_minimax_host_alloc(uint64_t bytes, ds4_gpu_tensor **gpu) {
    *gpu = ds4_gpu_tensor_reserve(bytes);
    return (*gpu)->ptr;
}
static void ds4_gpu_minimax_host_free(void *host, ds4_gpu_tensor *gpu) { (void)host; ds4_gpu_tensor_free(gpu); }

#include "ds4_ling33_kv.h"
#include "ds4_ling33_kv.inc"

static uint32_t stamp[LING31_MLA_LAYERS][CONTEXT];

// What a row's plane holds: its layer, row and write, in both ends of the plane.
static uint32_t mark(uint32_t a, uint32_t row, uint32_t p) { return (stamp[a][row] * 31u + row * 7u + a) * 5u + p + 1u; }

static void put(uint8_t *at, uint32_t a, uint32_t row, uint32_t p) {
    const uint32_t v = mark(a, row, p);
    if (p == L33_EXPONENTS) { *at = (uint8_t)v; return; }
    memcpy(at, &v, sizeof(v));
    memcpy(at + l33_row_bytes[p] - sizeof(v), &v, sizeof(v));
}

static bool holds(const uint8_t *at, uint32_t a, uint32_t row, uint32_t p) {
    const uint32_t v = mark(a, row, p);
    if (p == L33_EXPONENTS) { return *at == (uint8_t)v; }
    return !memcmp(at, &v, sizeof(v)) && !memcmp(at + l33_row_bytes[p] - sizeof(v), &v, sizeof(v));
}

static uint8_t *ring_row(const l33_kv *kv, uint32_t a, uint32_t row, uint32_t p) {
    return kv->range->ptr + l33_at(kv, p, (uint64_t)a * kv->ring + (row & (kv->ring - 1u)));
}

// A kernel's rule: rows from `cold` on lie in the ring, the others in the stage at `at`.
static bool reads(const l33_kv *kv, uint32_t a, uint32_t row, uint32_t at, uint32_t step) {
    for (uint32_t p = 0; p < L33_PLANES; p++) {
        const uint8_t *from = row >= kv->cold ? ring_row(kv, a, row, p) : kv->stage[p] + (uint64_t)at * l33_row_bytes[p];
        if (!holds(from, a, row, p)) {
            printf("step %u: layer %u row %u plane %u is stale (%s, cold %u, high %u)\n", step, a, row, p,
                row >= kv->cold ? "ring" : "stage", kv->cold, kv->high);
            return false;
        }
    }
    return true;
}

static bool forward(l33_kv *kv, uint32_t pos, uint32_t n, uint32_t step) {
    if (!l33_kv_begin(kv, n, pos)) { printf("step %u: rows %u at %u refused\n", step, n, pos); return false; }
    for (uint32_t a = 0; a < LING31_MLA_LAYERS; a++) {
        for (uint32_t r = pos; r < pos + n; r++) {
            stamp[a][r] = step;
            for (uint32_t p = 0; p < L33_PLANES; p++) { put(ring_row(kv, a, r, p), a, r, p); }
        }
        if (n >= L33_STREAM_ROWS || !kv->cold) {
            if (kv->cold && !l33_stage_rows(kv, a)) { return false; }
            for (uint32_t r = 0; r < pos + n; r++) { if (!reads(kv, a, r, r, step)) { return false; } }
            continue;
        }
        // One row's picks: complete blocks, the newest among them.
        const uint32_t blocks = pos / DS4_L33_POOL;
        ds4_gpu_tensor *picked = ds4_gpu_tensor_reserve(DS4_L33_TOP * sizeof(int32_t));
        int32_t *picks = (int32_t *)picked->ptr;
        for (uint32_t i = 0; i < DS4_L33_TOP; i++) { picks[i] = (int32_t)(i < 8u ? blocks - 1u - i : (uint32_t)rand() % blocks); }
        bool ok = l33_stage_blocks(kv, a, picked, 1u);
        for (uint32_t i = 0; ok && i < DS4_L33_TOP * DS4_L33_POOL; i++) {
            const uint32_t block = (uint32_t)picks[i / DS4_L33_POOL], row = block * DS4_L33_POOL + i % DS4_L33_POOL;
            const int32_t s = kv->slot[a * (kv->rows / DS4_L33_POOL) + block];
            ok = reads(kv, a, row, (uint32_t)s * DS4_L33_POOL + i % DS4_L33_POOL, step);
        }
        // The unfinished block is always read.
        for (uint32_t r = blocks * DS4_L33_POOL; ok && r < pos + n; r++) { ok = reads(kv, a, r, 0u, step); }
        ds4_gpu_tensor_free(picked);
        if (!ok) { return false; }
    }
    return true;
}

int main(void) {
    l33_kv kv;
    if (!l33_kv_open(&kv, CONTEXT)) { puts("LING33_KV_FAIL open"); return 1; }
    l33_kv_reset(&kv);
    // Exponents of a layer lie `layout` latent rows after its first ring row.
    if (l33_at(&kv, L33_LATENTS, RING + (uint64_t)l33_layout(&kv, 1u)) != l33_at(&kv, L33_EXPONENTS, RING)) { puts("LING33_KV_FAIL layout"); return 1; }
    srand(33);
    uint32_t pos = 0u, rewinds = 0u;
    for (uint32_t step = 1; step <= STEPS; step++) {
        const uint32_t dice = (uint32_t)rand() % 10u;
        uint32_t n = dice < 3u ? L33_STREAM_ROWS + (uint32_t)rand() % 700u : 1u + (uint32_t)rand() % 6u;
        if (pos < 2u * DS4_L33_TOP * DS4_L33_POOL && n < L33_STREAM_ROWS) { n = 700u; }
        if (dice == 9u || pos + n > CONTEXT) {
            // A re-rendered answer: a few rows back, or far.
            const uint32_t back = rand() % 2 ? (uint32_t)rand() % 40u : (uint32_t)rand() % (pos + 1u);
            pos = back < pos ? pos - back : 0u;
            if (!l33_kv_rewind(&kv, pos)) { puts("LING33_KV_FAIL rewind"); return 1; }
            rewinds++;
            continue;
        }
        if (!forward(&kv, pos, n, step)) { puts("LING33_KV_FAIL"); return 1; }
        // A verify keeps a prefix of its rows.
        pos += n <= 6u ? 1u + (uint32_t)rand() % n : n;
    }
    l33_kv_close(&kv);
    printf("LING33_KV_PASS %u steps, %u rewinds\n", STEPS, rewinds);
    return 0;
}
