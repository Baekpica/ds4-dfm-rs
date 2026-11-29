#include "cuda/axk2_flash.cuh"
#include "cuda/axk2_index.cuh"
#include "cuda/glm_vq_decode.cuh"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_attn.cuh"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>

template <class T> static T *managed(size_t count) {
    T *p;
    if (cudaMallocManaged(&p, count * sizeof(T)) != cudaSuccess) { std::abort(); }
    return p;
}

static float value(uint32_t i) {
    return float(int((i * 2654435761u) >> 19) - 4096) / 4096.f;
}

static void check(uint32_t pos) {
    constexpr uint32_t rows = 5;
    const uint32_t cap = pos + rows;
    uint8_t *index = managed<uint8_t>(size_t(cap) * 132), *kv = managed<uint8_t>(size_t(cap) * 656);
    float *q = managed<float>(rows * 32768), *pe = managed<float>(rows * 16384), *w = managed<float>(rows * 64);
    uint32_t *selected = managed<uint32_t>(rows * 2048);
    ernie_bf *sinks = managed<ernie_bf>(64);
    float *want = managed<float>(rows * 32768), *got = managed<float>(rows * 32768);
    for (uint32_t r = 0; r < cap; r++) {
        uint8_t *key = index + size_t(r) * 132, *latent = kv + size_t(r) * 656;
        for (uint32_t d = 0; d < 512; d++) {
            latent[d] = __nv_fp8_e4m3(16.f * value(r * 541 + d)).__x;
            if (d < 128) { key[d] = __nv_fp8_e4m3(16.f * value(r * 137 + d)).__x; }
            if (d < 64) { ((ernie_bf *)(latent + 528))[d] = __float2bfloat16(value(r * 69 + d)); }
        }
        *(float *)(key + 128) = ldexpf(1.f, int(r % 3) - 5);
        for (uint32_t g = 0; g < 4; g++) { ((float *)(latent + 512))[g] = ldexpf(1.f, int((r + g) % 4) - 5); }
    }
    for (uint32_t i = 0; i < rows * 32768; i++) {
        q[i] = float(__nv_fp8_e4m3(16.f * value(i))) / 16.f;
        if (i < rows * 16384) { pe[i] = value(i * 11); }
        if (i < rows * 64) { w[i] = value(i * 3); }
        if (i < 64) { sinks[i] = __float2bfloat16((i % 2 ? 12.f : -10.f) + value(i)); }
        if (i < rows * 2048) {
            const uint32_t position = pos + i / 2048;
            selected[i] = position >= 2176 ? position - 128 - i % 2048 : 0;
        }
    }
    if (pos >= 2176) {
        const uint32_t count = cap - 128;
        ernie_index_scores<<<dim3((count + 7) / 8, rows), 256>>>(want, q, w, index, pos, count, cap);
        assert((ax_score_launch<4, true>(got, q, w, index, rows, pos - 128, count, cap, cap, false, 48, nullptr)
                == cudaSuccess));
        assert(cudaDeviceSynchronize() == cudaSuccess);
        for (uint32_t t = 0; t < rows; t++) {
            for (uint32_t k = 0; k < count; k++) {
                const size_t i = size_t(t) * cap + k;
                if (k > pos + t - 128) { assert(want[i] == -INFINITY && got[i] == -INFINITY); }
                else { assert(fabsf(want[i] - got[i]) < 2e-5f); }
            }
        }
    }
    ernie_attention<ERNIE_MLA><<<dim3(64, rows), 256>>>(want, q, pe, sinks, kv, nullptr, selected, nullptr, pos, rows, 1);
    assert(cudaFuncSetAttribute(ax_fa_kernel<float, ax_fa_keys::ernie>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                ERNIE_FA_SMEM) == cudaSuccess);
    ax_fa_kernel<float, ax_fa_keys::ernie><<<rows, GLMVQ_FA_THREADS, ERNIE_FA_SMEM>>>(
        got, nullptr, nullptr, pe, q, ernie_fa_cache{kv, sinks}, nullptr, nullptr, selected, pos, UINT32_MAX, .0625f);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    double error = 0, norm = 0;
    for (size_t i = 0; i < rows * 32768; i++) {
        const double d = got[i] - want[i];
        error += d * d;
        norm += double(want[i]) * want[i];
    }
    assert(norm > 0 && error < norm * 2.5e-5);
    for (void *p : std::array<void *, 9>{kv, index, q, pe, w, sinks, selected, want, got}) {
        assert(cudaFree(p) == cudaSuccess);
    }
}

int main() {
    check(0);
    check(2174);
    check(2281);
    std::puts("ERNIE DSA causal mask, dense-to-selected transition, sink and inline scales agree");
}
