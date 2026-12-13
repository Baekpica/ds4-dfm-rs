#include "cuda/axk2_flash.cuh"
#include "cuda/axk2_index.cuh"
#include "cuda/glm_vq_decode.cuh"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_attn.cuh"
#include "cuda/ernie55_hca.cuh"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

template <class T> static T *managed(size_t count) {
    T *p;
    if (cudaMallocManaged(&p, count * sizeof(T)) != cudaSuccess) { std::abort(); }
    return p;
}

static float value(uint32_t i) {
    return float(int((i * 2654435761u) >> 19) - 4096) / 4096.f;
}

static void check_dsa(uint32_t pos, uint32_t row_cap = ERNIE_PREFILL) {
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
        // FP8 scores take the query codes and weights folded with their 2^-4 scale.
        uint8_t *codes = managed<uint8_t>(rows * 8192);
        float *wq = managed<float>(rows * 64), *fp8 = managed<float>(rows * 32768);
        for (uint32_t i = 0; i < rows * 8192; i++) { codes[i] = __nv_fp8_e4m3(16.f * value(i)).__x; }
        for (uint32_t i = 0; i < rows * 64; i++) { wq[i] = w[i] / 16.f * .011048543456039806f; }
        assert(cudaFuncSetAttribute(ernie_score_fp8<4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    ernie_score_smem<4>()) == cudaSuccess);
        assert(ernie_score_launch<4>(fp8, codes, wq, index, rows, pos - 128, count, cap, 48, nullptr) == cudaSuccess);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        for (uint32_t t = 0; t < rows; t++) {
            for (uint32_t k = 0; k < count; k++) {
                const size_t i = size_t(t) * cap + k;
                if (k > pos + t - 128) {
                    assert(want[i] == -INFINITY && got[i] == -INFINITY && fp8[i] == -INFINITY);
                } else {
                    assert(fabsf(want[i] - got[i]) < 2e-5f && fabsf(want[i] - fp8[i]) < 2e-5f);
                }
            }
        }
        for (void *p : std::array<void *, 3>{codes, wq, fp8}) {
            assert(cudaFree(p) == cudaSuccess);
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
    if (pos >= ERNIE_FA_FULL) {
        // All 68 tiles are live. Compare every latent after multiple ID-buffer wraps.
        auto *full = managed<float>(rows * 32768);
        assert(cudaFuncSetAttribute(ax_fa_kernel<float, ax_fa_keys::ernie_full>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, ERNIE_FA_SMEM) == cudaSuccess);
        ax_fa_kernel<float, ax_fa_keys::ernie_full><<<rows, GLMVQ_FA_THREADS, ERNIE_FA_SMEM>>>(
            full, nullptr, nullptr, pe, q, ernie_fa_cache{kv, sinks}, nullptr, nullptr, selected, pos, UINT32_MAX, .0625f);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(!memcmp(got, full, rows * 32768 * sizeof(float)));
        cudaFree(full);
    }
    // Decode-width splits and their combine against the scalar rows.
    uint32_t per;
    const uint32_t splits = ernie_fa_splits(pos, rows, row_cap, &per);
    float *partial = managed<float>(size_t(rows) * splits * (32768 + 128));
    ax_fa_kernel<float, ax_fa_keys::ernie><<<dim3(rows, splits), GLMVQ_FA_THREADS, ERNIE_FA_SMEM>>>(
        got, splits > 1 ? partial : nullptr, partial + size_t(rows) * splits * 32768, pe, q, ernie_fa_cache{kv, sinks},
        nullptr, nullptr, selected, pos, splits > 1 ? per : UINT32_MAX, .0625f);
    if (splits > 1) {
        l31_fa_combine<<<dim3(rows, 64), 256>>>(got, partial, partial + size_t(rows) * splits * 32768, splits);
    }
    assert(cudaDeviceSynchronize() == cudaSuccess);
    error = 0;
    for (size_t i = 0; i < rows * 32768; i++) {
        const double d = got[i] - want[i];
        error += d * d;
    }
    assert(error < norm * 2.5e-5);
    for (void *p : std::array<void *, 10>{kv, index, q, pe, w, sinks, selected, want, got, partial}) {
        assert(cudaFree(p) == cudaSuccess);
    }
}

static void check_hca(uint32_t pos, uint32_t row_cap = ERNIE_PREFILL) {
    constexpr uint32_t rows = 5, width = 512, heads = 64, ring = 132;
    const size_t count = rows * heads * width;
    const uint32_t blocks = (pos + rows) / 128;
    auto *raw = managed<ernie_bf>(ring * width), *compressed = managed<ernie_bf>((blocks + 1) * width);
    float *q = managed<float>(count), *want = managed<float>(count), *got = managed<float>(count);
    float *sinks = managed<float>(heads);
    for (uint32_t i = 0; i < count; i++) {
        q[i] = float(__float2bfloat16(value(i * 3)));
        if (i < ring * width) { raw[i] = __float2bfloat16(value(i * 11)); }
        if (i < heads) { sinks[i] = i % 2 ? 8.f : -8.f; }
    }
    for (size_t i = 0; i < (blocks + 1) * width; i++) { compressed[i] = __float2bfloat16(value(i * 17)); }
    ernie_attention<ERNIE_HCA><<<dim3(heads, rows), 256>>>(
        want, q, nullptr, sinks, (const uint8_t *)raw, compressed, nullptr, nullptr, pos, rows, ring);
    auto *packed = managed<ernie_bf>(count);
    assert(cudaFuncSetAttribute(ernie_hca_flash<float>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                ERNIE_HCA_SMEM) == cudaSuccess);
    assert(cudaFuncSetAttribute(ernie_hca_flash<ernie_bf>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                ERNIE_HCA_SMEM) == cudaSuccess);
    ernie_hca_flash<<<rows, GLMVQ_FA_THREADS, ERNIE_HCA_SMEM>>>(
        got, q, raw, {pos, ring, compressed, sinks});
    ernie_hca_flash<<<rows, GLMVQ_FA_THREADS, ERNIE_HCA_SMEM>>>(
        packed, q, raw, {pos, ring, compressed, sinks});
    // BF16 queries are the A fragments the F32 ones round to: same output.
    auto *q16 = managed<ernie_bf>(count);
    auto *got16 = managed<float>(count);
    for (uint32_t i = 0; i < count; i++) { q16[i] = __float2bfloat16(q[i]); }
    assert(cudaFuncSetAttribute(ernie_hca_flash<float, ernie_bf>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                ERNIE_HCA_SMEM) == cudaSuccess);
    ernie_hca_flash<<<rows, GLMVQ_FA_THREADS, ERNIE_HCA_SMEM>>>(got16, q16, raw, {pos, ring, compressed, sinks});
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(std::equal(got, got + count, got16));
    double error = 0, norm = 0;
    for (size_t i = 0; i < count; i++) {
        const double d = got[i] - want[i];
        error += d * d;
        norm += double(want[i]) * want[i];
        // BF16 rows hold the F32 rows' rounding.
        assert(__bfloat162float(packed[i]) == got[i]);
    }
    assert(norm > 0 && error < norm * 1e-4);
    if (pos >= ernie_hca_span::min_pos) {
        assert(cudaFuncSetAttribute(ernie_hca_prefill, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    ERNIE_HCA_SMEM) == cudaSuccess);
        assert(cudaMemset(packed, 0xff, count * sizeof(ernie_bf)) == cudaSuccess);
        ernie_hca_prefill<<<rows, GLMVQ_FA_THREADS, ERNIE_HCA_SMEM>>>(
            packed, q16, raw, {pos, ring, compressed, sinks});
        assert(cudaDeviceSynchronize() == cudaSuccess);
        for (size_t i = 0; i < count; i++) { assert(__bfloat162float(packed[i]) == got16[i]); }
    }
    assert(cudaFree(q16) == cudaSuccess);
    assert(cudaFree(got16) == cudaSuccess);
    // Decode-width splits and their combine against the scalar rows.
    uint32_t per;
    const uint32_t splits = ernie_hca_splits(pos, rows, row_cap, &per);
    float *partial = managed<float>(size_t(rows) * splits * heads * (width + 2));
    float *stats = partial + size_t(rows) * splits * heads * width;
    ernie_hca_flash<<<dim3(rows, splits), GLMVQ_FA_THREADS, ERNIE_HCA_SMEM>>>(
        got, q, raw, {pos, ring, compressed, sinks}, splits > 1 ? partial : nullptr, stats,
        splits > 1 ? per : UINT32_MAX);
    if (splits > 1) {
        l31_fa_combine<<<dim3(rows, heads), width / 2>>>(got, partial, stats, splits);
    }
    assert(cudaDeviceSynchronize() == cudaSuccess);
    error = 0;
    for (size_t i = 0; i < count; i++) {
        const double d = got[i] - want[i];
        error += d * d;
    }
    assert(error < norm * 1e-4);
    for (void *p : std::array<void *, 8>{raw, compressed, q, sinks, want, got, packed, partial}) {
        assert(cudaFree(p) == cudaSuccess);
    }
}

static void check_split_capacity() {
    uint32_t per;
    assert(ernie_fa_splits(64, 1, 1, &per) == 1 && per == 3);
    assert(ernie_fa_splits(64, 1, 4, &per) == 2 && per == 2);
    for (auto plan : {ernie_fa_splits, ernie_hca_splits}) {
        for (uint32_t cap = 1; cap <= ERNIE_MAX_ROWS; ++cap) {
            for (uint32_t rows : {1u, 2u, 8u, cap}) {
                if (rows > cap) { continue; }
                const uint32_t splits = plan(ERNIE_CTX - rows, rows, cap, &per);
                const uint64_t used = uint64_t(rows) * splits * GLMVQ_FA_HEADS * (GLMVQ_FA_LATENT + 2);
                assert(splits >= 1 && per >= 1);
                assert(splits == 1 || used <= uint64_t(cap) * ERNIE_MID_FLOATS);
            }
        }
        assert(plan(ERNIE_CTX - 1, 1, ERNIE_PREFILL, &per) == L31_FA_SPLITS);
    }
}

int main() {
    check_split_capacity();
    assert(ernie_gb10_score_tile(135040) == 32);
    assert(ernie_gb10_score_tile(270208) == 16);
    assert(ernie_gb10_score_tile(524288) == 12);
    assert(ernie_gb10_score_tile(1048448) == 32);
    // At native context a nine-row prefill cap cannot fit one late score row in mid.
    assert(ernie_mid_score_room(9, ernie_score_elems(ERNIE_CTX, 9)) == 0);
    assert(ernie_mid_score_room(2048, ernie_score_elems(ERNIE_CTX, 2048)) == 2048ull * ERNIE_MID_FLOATS);
    check_dsa(0);
    check_dsa(2174);
    check_dsa(ERNIE_FA_FULL);
    check_dsa(2281);
    check_dsa(2281, 17); // two splits per row fit
    check_hca(0);
    check_hca(125);
    check_hca(131);
    check_hca(1278);
    check_hca(ernie_hca_span::min_pos);
    check_hca(131067);
    check_hca(131067, 50); // six splits per row fit
    std::puts("ERNIE HCA ring and compressor boundaries agree");
    std::puts("ERNIE DSA causal mask, dense-to-selected transition, sink and inline scales agree");
}
