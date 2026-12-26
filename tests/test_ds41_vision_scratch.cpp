// Exercise the shared CUDA release policy without a device.
#include <cassert>

struct v41_scratch { void *p; unsigned cap; };
static v41_scratch g_vis_qkv16, g_vis_s, g_vis_p, g_v41_dense_xbf;
static unsigned g_v41_scratch_gen, syncs;
static bool capturing, synced;
static void *busy;
static bool ds4_capture_active() { return capturing; }
static bool cudaDeviceSynchronize() { ++syncs; return synced; }
static bool cudaFree(void *p) { return p != busy; }
static bool cuda_ok(bool ok, const char *) { return ok; }
#include "scratch.inc"

int main() {
    g_v41_dense_xbf = {&g_v41_dense_xbf, 1};
    assert(!ds4_v41_trim_vision() && !syncs);
    g_vis_qkv16 = {&g_vis_qkv16, 2};
    g_vis_s = {&g_vis_s, 3};
    g_vis_p = {&g_vis_p, 4};
    capturing = true;
    assert(!ds4_v41_trim_vision() && !syncs);
    capturing = false;
    assert(!ds4_v41_trim_vision() && syncs == 1 && !g_v41_scratch_gen);
    synced = true;
    busy = g_vis_s.p;
    assert(!ds4_v41_trim_vision() && g_v41_scratch_gen == 1);
    assert(!g_vis_qkv16.p && !g_vis_qkv16.cap && !g_vis_p.p && !g_vis_p.cap);
    assert(g_vis_s.p == busy && g_vis_s.cap == 3);
    busy = nullptr;
    assert(ds4_v41_trim_vision() && !g_vis_s.p && !g_vis_s.cap);
    assert(g_v41_dense_xbf.p && g_v41_scratch_gen == 2);
    assert(ds4_gpu_minimax_vit_clear() && !g_v41_dense_xbf.p && g_v41_scratch_gen == 3);
    assert(ds4_gpu_minimax_vit_clear() && g_v41_scratch_gen == 3);
}
