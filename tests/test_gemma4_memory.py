#!/usr/bin/env python3
"""Compare the Gemma activation and MTP quotes with allocations without a GPU.

Compile the native allocation blocks over a counting allocator, so adding or
resizing a tensor must also update the admission estimate.
"""
import re
import subprocess
import tempfile
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
source = (repo / "ds4_gemma4_graph.inc").read_text()
start = source.index("    const uint64_t act =", source.index("gemma4_graph_create("))
end = source.index("    float inv[", start)
allocations = source[start:end]
fields = re.findall(r"^    G4_ALLOC\((\w+),", allocations, re.MULTILINE)
assert fields, "graph allocation block missing"
mtp = (repo / "ds4_gemma4_mtp.inc").read_text()
start = mtp.index("    const uint32_t rows = drafts + 1u;")
mtp_allocations = mtp[start:mtp.index("    r->host =", start)]
mtp_fields = re.findall(r"r->(\w+) = ds4_gpu_tensor_alloc", mtp_allocations)
engine = (repo / "ds4.c").read_text()
start = engine.index("static uint64_t gemma4_session_bytes(const ds4_engine *e, uint32_t ctx, uint32_t cap) {")
session_bytes = engine[start:engine.index("\n}\n", start) + 3]
def function(source, start):
    i = source.index(start)
    return source[i:source.index("\n}\n", i) + 3]

gpu = (repo / "ds4_gemma4_gpu.cuh").read_text()
cuda = (repo / "ds4_cuda.cu").read_text()
bind = (repo / "ds4_gemma4_bind.inc").read_text()
growth = function(gpu, "uint64_t ds4_gpu_g4_split_growth(")
reserve = function(gpu, "int ds4_gpu_g4_split_reserve(")
shared_alloc = function(cuda, "static void *cuda_tmp_alloc(uint64_t bytes, const char *what) {")
session_memory = function(bind, "static ds4_context_memory gemma4_session_memory(")
promote = mtp[mtp.index("    const uint64_t device_bytes"):mtp.index("    if (!r->model ||")]
code = r'''
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include "ds4_gemma4.h"

typedef struct { FIELDS } graph;
static uint64_t allocated;
static void *ds4_gpu_tensor_alloc(uint64_t bytes) {
    allocated += bytes;
    return &allocated;
}
static void gemma4_graph_release(graph *g) { (void)g; }
static graph *allocate(unsigned cap) {
    static graph storage;
    graph *g = &storage;
    const uint32_t rows = gemma4_token_rows(cap);
ALLOCATIONS
    return g;
}
typedef struct { MTP_FIELDS } mtp_runtime;
static void allocate_mtp(unsigned drafts) {
    mtp_runtime storage;
    mtp_runtime *r = &storage;
MTP_ALLOCATIONS
}
typedef struct {
    struct { void *gemma4_mtp; } mtp_weights;
    struct { uint64_t size; } mtp_model;
    int mtp_draft_tokens;
} ds4_engine;
static int ds4_engine_mtp_draft_tokens(ds4_engine *e) {
    return e->mtp_weights.gemma4_mtp ? e->mtp_draft_tokens : 0;
}
typedef struct { uint64_t total_bytes, scratch_bytes, raw_bytes, raw_cap, prefill_cap; } ds4_context_memory;

/* Exercise the production sticky allocator with an injected CUDA allocation failure. */
static uint64_t g_cuda_tmp_bytes;
static void *g_cuda_tmp;
static int force_failure;
typedef int cudaError_t;
enum { cudaSuccess, DS4_MEMC_SCRATCH_STICKY, DS4_MEMD_UNIFIED_DEVICE };
static int cudaMalloc(void **ptr, size_t size) {
    (void)size; *ptr = force_failure ? NULL : &allocated; return *ptr == NULL;
}
#define cudaFree(p) ((void)(p))
#define cudaGetLastError() 0
#define cudaGetErrorString(e) ((void)(e), "injected allocation failure")
#define cudaDeviceSynchronize() 0
#define cudaMemset(p,v,n) ((void)(p), (void)(v), (void)(n))
#define ds4_capture_active() 0
#define ds4_cuda_invalidate_captured_graphs(why) ((void)(why))
#define cuda_mem_note_alloc(c,d,b,v) ((void)0)
#define cuda_mem_note_free(c,d,b,v) ((void)0)
SHARED_ALLOC
GROWTH
RESERVE
uint64_t ds4_gpu_g4_moe_bytes(uint32_t rows) { (void)rows; return 0; }
uint64_t ds4_gpu_gvq_workspace_linear(uint32_t rows) {
    return 32ull * 1024 * 1024 + (uint64_t)rows * 8u * sizeof(uint32_t);
}
SESSION_MEMORY
SESSION_BYTES
typedef struct { void *weights, *model; } promotion;
typedef struct { uint64_t size; void *map; } part;
#define gemma4_mtp_runtime_free(r) ((void)(r))
#define ds4_gpu_tensor_write(dst,off,src,len) ((void)(dst),(void)(off),(void)(src),(void)(len),1)
#define ds4_gemma4_hvq_promote_linear(model,dst,len) ((void)(model),(void)(dst),(void)(len),1)
static void *allocate_promotion(uint64_t bytes) {
    promotion runtime = {.model = &allocated}, *r = &runtime;
    part mapping = {.size = bytes}, *m = &mapping;
PROMOTE
    return r->model;
}
int main(void) {
    const unsigned caps[] = {1u, 7u, 512u, 4096u, G4_PREFILL_MAX};
    int failed = 0;
    for (size_t i = 0; i < sizeof(caps) / sizeof(*caps); i++) {
        allocated = 0;
        if (!allocate(caps[i])) { return 1; }
        const uint64_t quoted = gemma4_activation_bytes(caps[i]);
        if (quoted != allocated) {
            fprintf(stderr, "chunk %u: quoted %" PRIu64 ", allocated %" PRIu64 "\n",
                    caps[i], quoted, allocated);
            failed = 1;
        }
    }
    allocated = 0;
    allocate_mtp(G4_MTP_DRAFTS);
    if (gemma4_mtp_scratch_bytes() != allocated) {
        fprintf(stderr, "MTP tensors: quoted %" PRIu64 ", allocated %" PRIu64 "\n",
                gemma4_mtp_scratch_bytes(), allocated);
        failed = 1;
    }
    setenv("DS4_GEMMA4_ATTN_SPLIT", "1", 1);
    setenv("DS4_GEMMA4_ATTN_SPLIT_SPAN", "64", 1);
    unsetenv("DS4_CUDA_TMP_PREALLOC_MB");
    unsetenv("DS4_GEMMA4_EXACT_PREFILL");
    unsetenv("DS4_GEMMA4_FULL_KV");
    const uint64_t per_row = 4096ull * 16 * (512 + 2) * sizeof(float);
    assert(gemma4_split_peak(G4_CONTEXT, 1, 0) == per_row);
    assert(gemma4_split_peak(G4_CONTEXT, 1, 2) == 3 * per_row);
    assert(gemma4_split_peak(G4_CONTEXT, 1, 6) == 7 * per_row);
    assert(gemma4_split_peak(G4_CONTEXT, 512, 0) == 8 * per_row);
    assert(gemma4_split_peak(3, 3, 6) == 3ull * 16 * (512 + 2) * sizeof(float));
    uint64_t before = gemma4_session_memory(G4_CONTEXT, 1, 0).scratch_bytes;
    assert(ds4_gpu_g4_split_reserve(per_row));
    assert(gemma4_session_memory(G4_CONTEXT, 1, 0).scratch_bytes == before - per_row);
    assert(ds4_gpu_g4_split_growth(3 * per_row) == 2 * per_row);
    force_failure = 1;
    assert(!ds4_gpu_g4_split_reserve(3 * per_row));
    force_failure = 0;
    assert(ds4_gpu_g4_split_growth(per_row) == per_row);
    assert(ds4_gpu_g4_split_reserve(per_row));
    assert(ds4_gpu_g4_split_growth(per_row) == 0);
    setenv("DS4_GEMMA4_ATTN_SPLIT", "off", 1);
    assert(gemma4_split_peak(G4_CONTEXT, 512, 0) == 0);
    allocated += ds4_gpu_gvq_workspace_linear(1u);
    const ds4_engine e = {.mtp_weights.gemma4_mtp = &allocated, .mtp_model.size = 621995136,
                          .mtp_draft_tokens = G4_MTP_DRAFTS};
    const uint64_t trunk = gemma4_session_bytes(NULL, 1024u, 512u);
    unsetenv("DS4_GEMMA4_DRAFTER_DEVICE");
    assert(allocate_promotion(e.mtp_model.size));
    const uint64_t mapped = allocated;
    if (gemma4_session_bytes(&e, 1024u, 512u) != trunk + mapped) {
        fprintf(stderr, "mapped drafter quote differs from allocations\n");
        failed = 1;
    }
    setenv("DS4_GEMMA4_DRAFTER_DEVICE", "1", 1);
    assert(allocate_promotion(e.mtp_model.size));
    if (allocated != mapped + e.mtp_model.size ||
        gemma4_session_bytes(&e, 1024u, 512u) != trunk + allocated) {
        fprintf(stderr, "promoted sidecar: missing %" PRIu64 " bytes\n", e.mtp_model.size);
        failed = 1;
    }
    const ds4_engine off = {.mtp_model.size = e.mtp_model.size};
    assert(gemma4_session_bytes(&off, 1024u, 512u) == trunk);
    if (!failed) { puts("gemma4 memory: ok"); }
    return failed;
}
'''.replace("MTP_FIELDS", " ".join(f"void *{field};" for field in mtp_fields))
code = code.replace("FIELDS", " ".join(f"void *{field};" for field in fields))
code = code.replace("MTP_ALLOCATIONS", mtp_allocations).replace("ALLOCATIONS", allocations)
code = code.replace("SESSION_BYTES", session_bytes).replace("SESSION_MEMORY", session_memory)
code = code.replace("SHARED_ALLOC", shared_alloc).replace("GROWTH", growth).replace("RESERVE", reserve)
code = code.replace("PROMOTE", promote)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path / "memory.c").write_text(code)
    subprocess.run([
        "cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(repo),
        str(path / "memory.c"), "-o", str(path / "memory"),
    ], check=True)
    raise SystemExit(subprocess.run([str(path / "memory")]).returncode)
