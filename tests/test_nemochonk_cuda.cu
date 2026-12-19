// Model-free recurrence, branch cuts and sparse attention at release widths.
#include "ds4_nemochonk.h"
#include "cuda/axk2_flash.cuh"
#include "cuda/axk2_index.cuh"
#include "cuda/glm_vq_decode.cuh"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_attn.cuh"
#include "cuda/glm_vq_linear.cuh"
#include "cuda/minimax_mma8w.cuh"
#include "cuda/nemochonk_kernels.cuh"
#include "cuda/nemochonk_flash.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace nemo;

template <class T> static T *managed(size_t n) {
    T *p;
    if (cudaMallocManaged(&p, n * sizeof(T)) != cudaSuccess) { std::abort(); }
    return p;
}

static void sync_gpu() {
    if (cudaDeviceSynchronize() != cudaSuccess) { std::abort(); }
}

static void recurrence() {
    constexpr unsigned rows = 257, state = GDP_O * GDP_K;
    std::mt19937 rng(10);
    auto *x = managed<float>(rows * GDP_IN), *w = managed<float>(rows * GDP_GATES);
    auto *a = managed<float>(state), *b = managed<float>(state);
    auto *u = managed<float>(rows * GDP_O), *v = managed<float>(rows * GDP_O);
    for (unsigned i = 0; i < rows * GDP_IN; i++) { x[i] = (int(rng() % 1024) - 512) / 4096.f; }
    for (unsigned i = 0; i < rows * GDP_GATES; i++) { w[i] = i % GDP_GATES < GDP_HEADS ? .997f : .4f; }
    std::fill_n(a, state, 0.f);
    std::fill_n(b, state, 0.f);
    const dim3 grid(GDP_HEADS, GDP_V / GDP_ROWS_PER_BLOCK);
    gdp_step<false><<<grid, GDP_ROWS_PER_BLOCK * 32>>>(a, u, x, w, rows);
    gdp_pair<<<dim3(GDP_HEADS, GDP_V / (2 * GDP_PAIR_WARPS)), GDP_PAIR_WARPS * 32>>>(b, v, x, w, rows);
    sync_gpu();
    assert(std::equal(a, a + state, b));
    assert(std::equal(u, u + rows * GDP_O, v));

    // Each rejected suffix leaves the accepted state and three pre-convolution rows.
    constexpr size_t stride = NEMO_GDP * NEMO_GDP_FLOATS + H;
    auto *cuts = managed<float>(stride * (NEMO_VERIFY - 1));
    auto *tail = managed<float>(3 * GDP_IN);
    std::fill_n(tail, 3 * GDP_IN, -1.f);
    const float *const y[] = {x, x + NEMO_VERIFY * GDP_Q, x + NEMO_VERIFY * (GDP_Q + GDP_KD)};
    const gdp_in proj{{y[0], y[1], y[2]}, {}, PROJ_F32};
    gdp_step<true><<<grid, GDP_ROWS_PER_BLOCK * 32>>>(a, u, x, w, NEMO_VERIFY, cuts);
    gdp_tail<<<GDP_IN / 256, 256>>>(tail, proj, NEMO_VERIFY, cuts + state);
    sync_gpu();
    for (unsigned n = 1; n < NEMO_VERIFY; n++) {
        gdp_step<false><<<grid, GDP_ROWS_PER_BLOCK * 32>>>(b, v, x + (n - 1) * GDP_IN, w + (n - 1) * GDP_GATES, 1);
        sync_gpu();
        const float *cut = cuts + (n - 1) * stride;
        assert(std::equal(b, b + state, cut));
        for (unsigned r = 0; r < 3; r++) {
            for (unsigned c = 0; c < GDP_IN; c++) {
                const int t = int(n + r) - 3;
                const unsigned p = c < GDP_Q ? 0 : c < GDP_Q + GDP_KD ? 1 : 2;
                const unsigned width[] = {GDP_Q, GDP_KD, GDP_VD}, off[] = {0, GDP_Q, GDP_Q + GDP_KD};
                // The tail keeps the BF16 value the convolution reads.
                const float expected = t < 0 ? -1.f : __bfloat162float(__float2bfloat16_rn(y[p][t * width[p] + c - off[p]]));
                assert(cut[state + r * GDP_IN + c] == expected);
            }
        }
    }
    for (auto *p : {x, w, a, b, u, v, cuts, tail}) { cudaFree(p); }
}

// gdp_fused equals gdp_prep + gdp_pair bit for bit, from BF16 or F32 projections.
static void fused() {
    constexpr unsigned rows = 257, state = GDP_O * GDP_K;
    std::mt19937 rng(11);
    auto uni = [&](float a) { return (int(rng() % 2048) - 1024) / 1024.f * a; };
    auto *y32 = managed<float>(rows * GDP_IN), *tail = managed<float>(3 * GDP_IN);
    auto *y16 = managed<bf>(rows * GDP_IN), *tap = managed<bf>(GDP_IN * GDP_TAPS);
    auto *gates = managed<float>(rows * GDP_GATES), *prep = managed<float>(rows * GDP_IN), *init = managed<float>(state);
    auto *a = managed<float>(state), *b = managed<float>(state);
    auto *u = managed<float>(rows * GDP_O), *v = managed<float>(rows * GDP_O);
    for (unsigned i = 0; i < rows * GDP_IN; i++) {
        y32[i] = uni(2.f);
        y16[i] = __float2bfloat16(y32[i]);
    }
    for (unsigned i = 0; i < GDP_IN * GDP_TAPS; i++) { tap[i] = __float2bfloat16(uni(.6f)); }
    for (unsigned i = 0; i < 3 * GDP_IN; i++) { tail[i] = __bfloat162float(__float2bfloat16(uni(2.f))); }
    for (unsigned i = 0; i < rows * GDP_GATES; i++) { gates[i] = i % GDP_GATES < GDP_HEADS ? .9f + uni(.09f) : .5f + uni(.45f); }
    for (unsigned i = 0; i < state; i++) { init[i] = uni(.1f); }
    const size_t smem = 2 * sizeof(gdp_tile);
    if (cudaFuncSetAttribute(gdp_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) { std::abort(); }
    for (const proj_type type : {PROJ_BF16, PROJ_F32}) {
        const size_t e = type == PROJ_BF16 ? sizeof(bf) : sizeof(float);
        const char *y = type == PROJ_BF16 ? (const char *)y16 : (const char *)y32;
        const gdp_in in{{y, y + rows * GDP_Q * e, y + rows * (GDP_Q + GDP_KD) * e},
                        {tap, tap + GDP_Q * GDP_TAPS, tap + (GDP_Q + GDP_KD) * GDP_TAPS}, type};
        std::copy_n(init, state, a);
        std::copy_n(init, state, b);
        gdp_prep<<<(rows * GDP_BLOCKS * 32 + 255) / 256, 256>>>(prep, in, tail, rows);
        gdp_pair<<<dim3(GDP_HEADS, GDP_V / (2 * GDP_PAIR_WARPS)), GDP_PAIR_WARPS * 32>>>(a, u, prep, gates, rows);
        gdp_fused<<<GDP_HEADS, GDP_FUSED_THREADS, smem>>>(b, v, in, tail, gates, rows);
        sync_gpu();
        assert(std::equal(a, a + state, b));
        assert(std::equal(u, u + rows * GDP_O, v));
    }
    for (auto *p : {y32, tail, gates, prep, init, a, b, u, v}) { cudaFree(p); }
    cudaFree(y16);
    cudaFree(tap);
}

// write_read equals write_streams + read_norm bit for bit, their E4M3 rows
// equal glmvq_q4f8_prepare's of their F32 rows, and the formula holds in
// double to a BF16 step (the RMS sum's order is the kernels' own).
static void rows() {
    constexpr unsigned n = 33;
    constexpr size_t cols = (size_t)n * H;
    std::mt19937 rng(12);
    auto uni = [&](float a) { return (int(rng() % 2048) - 1024) / 1024.f * a; };
    auto *st = managed<bf>(STREAMS * cols), *ref = managed<bf>(STREAMS * cols), *wt = managed<bf>(2 * H);
    auto *xb = managed<bf>(2 * cols), *rb = managed<bf>(2 * cols);
    auto *update = managed<float>(cols), *add = managed<float>(cols), *sum = managed<float>(cols);
    auto *x = managed<float>(2 * cols), *rx = managed<float>(2 * cols);
    for (size_t i = 0; i < STREAMS * cols; i++) { st[i] = ref[i] = __float2bfloat16(uni(4.f)); }
    for (size_t i = 0; i < cols; i++) {
        update[i] = sum[i] = uni(3.f);
        add[i] = uni(1.f);
    }
    for (unsigned i = 0; i < 2 * H; i++) { wt[i] = __float2bfloat16(uni(2.f)); }
    const mix keep{{.9f, 1.f, .5f}}, gain{{1.f, -.5f, .25f}}, f[] = {{{.3f, .3f, .4f}}, {{1.f, 0.f, -.2f}}};
    uint8_t *e8[6];   // write_read's, read_norm's and prepare's, two reads each
    for (auto *&p : e8) { p = managed<uint8_t>(glmvq_q4f8_bytes(n, H)); }
    const auto in = [&](unsigned i) { return glmvq_q4f8_layout(e8[i], n, H); };
    const stream_reads<2> out{{{x, xb, f[0], wt, in(0)}, {x + cols, xb + cols, f[1], wt + H, in(1)}}};
    write_read<2><<<n, ROW_THREADS>>>(st, update, add, keep, gain, out);
    add_rows<<<(cols + 255) / 256, 256>>>(sum, add, cols);
    write_streams<<<n, 256>>>(ref, sum, keep, gain);
    for (unsigned i = 0; i < 2; i++) {
        read_norm<<<n, ROW_THREADS>>>(ref, {rx + i * cols, rb + i * cols, f[i], wt + i * H, in(2 + i)});
        if (glmvq_q4f8_prepare(in(4 + i), x + i * cols, n, H, nullptr) != cudaSuccess) { std::abort(); }
    }
    sync_gpu();
    assert(std::equal(x, x + 2 * cols, rx));
    for (unsigned i = 0; i < 4; i++) {
        const auto a = in(i), b = in(4 + i % 2);
        assert(!memcmp(a.xe, b.xe, cols) && !memcmp(a.xsum, b.xsum, cols / 32 * sizeof(__half)) &&
               !memcmp(a.xscale, b.xscale, n * sizeof(float)));
    }
    for (size_t i = 0; i < STREAMS * cols; i++) { assert(__bfloat162float(st[i]) == __bfloat162float(ref[i])); }
    for (size_t i = 0; i < 2 * cols; i++) { assert(__bfloat162float(xb[i]) == x[i] && __bfloat162float(rb[i]) == rx[i]); }
    for (unsigned i = 0; i < 2; i++) {
        for (unsigned t = 0; t < n; t++) {
            std::vector<double> a(H);
            double ss = 0;
            for (unsigned d = 0; d < H; d++) {
                for (unsigned s = 0; s < STREAMS; s++) { a[d] += (double)__bfloat162float(st[(t * STREAMS + s) * H + d]) * f[i].f[s]; }
                ss += a[d] * a[d];
            }
            const double inv = 1 / std::sqrt(ss / H + EPS);
            for (unsigned d = 0; d < H; d++) {
                const double y = a[d] * inv * __bfloat162float(wt[i * H + d]);
                assert(std::fabs(x[i * cols + t * H + d] - y) <= std::fabs(y) / 128 + 1e-6);
            }
        }
    }
    for (auto *p : {update, add, sum, x, rx}) { cudaFree(p); }
    for (auto *p : {st, ref, wt, xb, rb}) { cudaFree(p); }
    for (auto *p : e8) { cudaFree(p); }
}

// routed_norm's E4M3 rows equal glmvq_q4f8_prepare's of its F32 rows, with or without them.
static void routed() {
    constexpr unsigned n = 37, pairs = n * USED;
    std::mt19937 rng(13);
    auto *down = managed<bf>((size_t)pairs * LATENT), *norm = managed<bf>(LATENT);
    auto *inverse = managed<uint32_t>(pairs);
    auto *weights = managed<float>(pairs), *latent = managed<float>((size_t)n * LATENT);
    for (size_t i = 0; i < (size_t)pairs * LATENT; i++) { down[i] = __float2bfloat16((int(rng() % 2048) - 1024) / 256.f); }
    for (unsigned i = 0; i < LATENT; i++) { norm[i] = __float2bfloat16((int(rng() % 512) + 64) / 256.f); }
    std::iota(inverse, inverse + pairs, 0u);
    std::shuffle(inverse, inverse + pairs, rng);
    for (unsigned i = 0; i < pairs; i++) { weights[i] = (rng() % 1000 + 1) / 1000.f; }
    uint8_t *e8[3];
    for (auto *&p : e8) { p = managed<uint8_t>(glmvq_q4f8_bytes(n, LATENT)); }
    const auto in = [&](unsigned i) { return glmvq_q4f8_layout(e8[i], n, LATENT); };
    routed_norm<<<n, 256>>>(latent, in(0), down, inverse, weights, norm);
    routed_norm<<<n, 256>>>(nullptr, in(1), down, inverse, weights, norm);
    if (glmvq_q4f8_prepare(in(2), latent, n, LATENT, nullptr) != cudaSuccess) { std::abort(); }
    sync_gpu();
    for (unsigned i = 0; i < 2; i++) {
        const auto a = in(i), b = in(2);
        assert(!memcmp(a.xe, b.xe, (size_t)n * LATENT) && !memcmp(a.xscale, b.xscale, n * sizeof(float)) &&
               !memcmp(a.xsum, b.xsum, (size_t)n * LATENT / 32 * sizeof(__half)));
    }
    for (auto *p : e8) { cudaFree(p); }
    cudaFree(down);
    cudaFree(norm);
    cudaFree(inverse);
    cudaFree(weights);
    cudaFree(latent);
}

// gdp_out8 writes the E4M3 rows glmvq_q4f8_prepare makes from gdp_out's, for F32 and BF16 gates.
static void gated() {
    constexpr unsigned n = 23;
    std::mt19937 rng(15);
    auto *o = managed<float>((size_t)n * GDP_O), *ref = managed<float>((size_t)n * GDP_O);
    auto *g32 = managed<float>((size_t)n * GDP_O);
    auto *g16 = managed<bf>((size_t)n * GDP_O), *norm = managed<bf>(GDP_O);
    for (size_t i = 0; i < (size_t)n * GDP_O; i++) {
        o[i] = (int(rng() % 4096) - 2048) / 512.f;
        g32[i] = (int(rng() % 4096) - 2048) / 256.f;
        g16[i] = __float2bfloat16(g32[i]);
    }
    for (unsigned i = 0; i < GDP_O; i++) { norm[i] = __float2bfloat16((int(rng() % 512) + 64) / 256.f); }
    uint8_t *e8[2];
    for (auto *&p : e8) { p = managed<uint8_t>(glmvq_q4f8_bytes(n, GDP_O)); }
    const auto in = [&](unsigned i) { return glmvq_q4f8_layout(e8[i], n, GDP_O); };
    const void *gates[] = {g32, g16};
    for (unsigned k = 0; k < 2; k++) {
        const proj_type type = k ? PROJ_BF16 : PROJ_F32;
        memcpy(ref, o, (size_t)n * GDP_O * sizeof(float));
        gdp_out<<<(n * GDP_HEADS * 32 + 255) / 256, 256>>>(ref, gates[k], type, norm, n);
        if (glmvq_q4f8_prepare(in(1), ref, n, GDP_O, nullptr) != cudaSuccess) { std::abort(); }
        gdp_out8<<<n, ROW_THREADS>>>(in(0), o, gates[k], type, norm);
        sync_gpu();
        const auto a = in(0), b = in(1);
        assert(!memcmp(a.xe, b.xe, (size_t)n * GDP_O) && !memcmp(a.xscale, b.xscale, n * sizeof(float)) &&
               !memcmp(a.xsum, b.xsum, (size_t)n * GDP_O / 32 * sizeof(__half)));
    }
    for (auto *p : e8) { cudaFree(p); }
    cudaFree(o);
    cudaFree(ref);
    cudaFree(g32);
    cudaFree(g16);
    cudaFree(norm);
}

// Both wide preparations of act_row rows, and of the same rows as act_bf, equal those of act_rows' output.
static void activation() {
    constexpr unsigned n = 19, k = FFN;
    std::mt19937 rng(14);
    auto *mid = managed<float>((size_t)n * k), *ref = managed<float>((size_t)n * k);
    auto *m16 = managed<bf>((size_t)n * k);
    for (size_t i = 0; i < (size_t)n * k; i++) {
        mid[i] = ref[i] = (int(rng() % 4096) - 2048) / 256.f + (int(rng() % 64) - 32) / 65536.f;
        m16[i] = __float2bfloat16(mid[i]);
    }
    act_rows<<<(n * k + 255) / 256, 256>>>(ref, (size_t)n * k);
    uint8_t *buf[3];
    for (auto *&p : buf) { p = managed<uint8_t>(glmvq_q4p_bytes(n, k) + glmvq_q4f8_bytes(n, k)); }
    const auto *a = (const act_row *)mid;
    const auto *b = (const act_bf *)m16;
    for (unsigned i = 0; i < 3; i++) {
        const auto h = glmvq_q4p_layout(buf[i], n, k);
        const auto e = glmvq_q4f8_layout(buf[i] + glmvq_q4p_bytes(n, k), n, k);
        const cudaError_t rc = i == 0   ? glmvq_q4p_prepare(h, ref, n, k, nullptr)
                               : i == 1 ? glmvq_q4p_prepare(h, a, n, k, nullptr)
                                        : glmvq_q4p_prepare(h, b, n, k, nullptr);
        const cudaError_t rc8 = i == 0   ? glmvq_q4f8_prepare(e, ref, n, k, nullptr)
                                : i == 1 ? glmvq_q4f8_prepare(e, a, n, k, nullptr)
                                         : glmvq_q4f8_prepare(e, b, n, k, nullptr);
        if (rc != cudaSuccess || rc8 != cudaSuccess) { std::abort(); }
    }
    sync_gpu();
    for (unsigned i = 1; i < 3; i++) {
        const auto h0 = glmvq_q4p_layout(buf[0], n, k), h1 = glmvq_q4p_layout(buf[i], n, k);
        const auto e0 = glmvq_q4f8_layout(buf[0] + glmvq_q4p_bytes(n, k), n, k);
        const auto e1 = glmvq_q4f8_layout(buf[i] + glmvq_q4p_bytes(n, k), n, k);
        assert(!memcmp(h0.xh, h1.xh, (size_t)n * k * sizeof(__half)) && !memcmp(h0.xscale, h1.xscale, n * sizeof(float)));
        assert(!memcmp(e0.xe, e1.xe, (size_t)n * k) && !memcmp(e0.xsum, e1.xsum, (size_t)n * k / 32 * sizeof(__half)) &&
               !memcmp(e0.xscale, e1.xscale, n * sizeof(float)));
    }
    for (auto *p : buf) { cudaFree(p); }
    cudaFree(mid);
    cudaFree(ref);
    cudaFree(m16);
}

// write_read takes BF16 update rows as the F32 rows they round from.
static void rows16() {
    constexpr unsigned n = 9;
    constexpr size_t cols = (size_t)n * H;
    std::mt19937 rng(16);
    auto uni = [&](float a) { return (int(rng() % 2048) - 1024) / 1024.f * a; };
    auto *st = managed<bf>(2 * STREAMS * cols), *wt = managed<bf>(H), *xb = managed<bf>(2 * cols);
    auto *u16 = managed<bf>(cols);
    auto *u32 = managed<float>(cols), *x = managed<float>(2 * cols);
    for (size_t i = 0; i < STREAMS * cols; i++) { st[i] = st[STREAMS * cols + i] = __float2bfloat16(uni(4.f)); }
    for (size_t i = 0; i < cols; i++) {
        u32[i] = uni(3.f) + uni(1.f) / 4096;  // off the BF16 grid
        u16[i] = __float2bfloat16(u32[i]);
    }
    for (unsigned i = 0; i < H; i++) { wt[i] = __float2bfloat16(uni(2.f)); }
    const mix keep{{.9f, 1.f, .5f}}, gain{{1.f, -.5f, .25f}}, f{{.3f, .3f, .4f}};
    const stream_reads<1> a{{{x, xb, f, wt, {}}}}, b{{{x + cols, xb + cols, f, wt, {}}}};
    write_read<1><<<n, ROW_THREADS>>>(st, u32, nullptr, keep, gain, a);
    write_read<1><<<n, ROW_THREADS>>>(st + STREAMS * cols, u16, nullptr, keep, gain, b);
    sync_gpu();
    assert(!memcmp(st, st + STREAMS * cols, STREAMS * cols * sizeof(bf)) && !memcmp(x, x + cols, cols * sizeof(float)) &&
           !memcmp(xb, xb + cols, cols * sizeof(bf)));
    for (auto *p : {st, wt, xb, u16}) { cudaFree(p); }
    cudaFree(u32);
    cudaFree(x);
}

static void sparse() {
    constexpr unsigned keys = 2 * TOPK, splits = 4;
    auto *cache = managed<uint8_t>(keys * KV_ROW);
    auto *ids = managed<unsigned>(keys);
    auto *q = managed<bf>(DSA_Q), *k = managed<bf>(TOPK * DSA_D), *v = managed<bf>(TOPK * DSA_D);
    auto *tmp = managed<float>(DSA_HEADS * splits * (DSA_D + 2)), *o = managed<float>(DSA_Q);
    std::mt19937 rng(11);
    std::iota(ids, ids + keys, 0);
    std::shuffle(ids, ids + keys, rng);
    for (unsigned i = 0; i < DSA_Q; i++) { q[i] = __float2bfloat16_rn((int(rng() % 1024) - 512) / 256.f); }
    for (unsigned r = 0; r < keys; r++) {
        auto *p = cache + r * KV_ROW;
        for (unsigned j = 0; j < KV_CODES; j++) { p[j] = (rng() % 96 + 24) | (rng() & 128); }
        for (unsigned j = 0; j < 4; j++) { ((float *)(p + KV_CODES))[j] = ldexpf(1.f, -3 - int(rng() % 4)); }
    }
    kv_gather<<<TOPK / 2, 256>>>(k, v, cache, nullptr, ids, keys - 1, keys, 0, 1);
    flash<false><<<dim3(splits, 1), 128>>>(tmp, cache, ids, q, splits, nullptr, 0, 0);
    flash_merge<<<DSA_HEADS, DSA_D>>>(o, tmp, splits);
    sync_gpu();

    // The same rows split between a staged spill and a wrapped ring.
    constexpr unsigned hot = 1024, oldest = keys - hot;
    auto *ring = managed<uint8_t>(hot * KV_ROW);
    auto *ringed = managed<float>(DSA_Q);
    for (unsigned r = oldest; r < keys; r++) { std::copy_n(cache + r * KV_ROW, KV_ROW, ring + (r % hot) * KV_ROW); }
    flash<true><<<dim3(splits, 1), 128>>>(tmp, ring, ids, q, splits, cache, hot, oldest);
    flash_merge<<<DSA_HEADS, DSA_D>>>(ringed, tmp, splits);
    sync_gpu();
    assert(std::equal(o, o + DSA_Q, ringed));
    cudaFree(ring);
    cudaFree(ringed);

    // A few heads span both warp groups. Accumulate the reference in double.
    double err = 0., norm = 0.;
    for (unsigned h : {0, 15, 16, 31}) {
        std::vector<double> score(TOPK), expected(DSA_D);
        for (unsigned j = 0; j < TOPK; j++) {
            for (unsigned i = 0; i < DSA_D; i++) {
                score[j] += double(float(q[h * DSA_D + i])) * float(k[j * DSA_D + i]) / 16.;
            }
        }
        const double peak = *std::max_element(score.begin(), score.end());
        double sum = 0.;
        for (unsigned j = 0; j < TOPK; j++) {
            const double weight = std::exp(score[j] - peak);
            sum += weight;
            for (unsigned i = 0; i < DSA_D; i++) { expected[i] += weight * float(v[j * DSA_D + i]); }
        }
        for (unsigned i = 0; i < DSA_D; i++) {
            const double ref = expected[i] / sum, d = o[h * DSA_D + i] - ref;
            err += d * d;
            norm += ref * ref;
        }
    }
    printf("NemoChonk sparse relative RMS %.5g\n", std::sqrt(err / norm));
    assert(std::sqrt(err / norm) < .01);
    cudaFree(cache);
    cudaFree(ids);
    cudaFree(q);
    cudaFree(k);
    cudaFree(v);
    cudaFree(tmp);
    cudaFree(o);
}

// The sampled floor keeps a few thousand pairs. Their exact top-k must
// equal the radix select over every score, order included.
static void selection() {
    constexpr unsigned keys = 40000, rows = 6, period = 5000, columns = (keys + PICK_STEP - 1) / PICK_STEP;
    auto *cache = managed<uint8_t>(keys * KEY_ROW), *codes = managed<uint8_t>(rows * IDX_Q);
    auto *wq = managed<float>(rows * IDX_HEADS), *scores = managed<float>(rows * keys);
    auto *sample = managed<float>(rows * columns), *floor = managed<float>(rows);
    auto *full = managed<uint32_t>(rows * TOPK), *fast = managed<uint32_t>(rows * TOPK);
    auto *count = managed<uint32_t>(rows), *failed = managed<uint32_t>(1);
    auto *picked = managed<uint2>(rows * PICK_CAP);
    assert(cudaFuncSetAttribute(pick_select, cudaFuncAttributeMaxDynamicSharedMemorySize, pick_bytes()) == cudaSuccess);
    std::mt19937 rng(12);
    for (unsigned i = 0; i < rows * IDX_Q; i++) { codes[i] = (rng() % 96 + 24) | (rng() & 128); }
    for (unsigned i = 0; i < rows * IDX_HEADS; i++) { wq[i] = (int(rng() % 64) - 16) / 64.f; }
    const dim3 grid((rows + SCORE_ROWS - 1) / SCORE_ROWS, 48);

    // Distinct keys, then repeated ones whose equal scores straddle the k-th.
    for (unsigned distinct : {keys, period}) {
        for (unsigned r = 0; r < keys; r++) {
            auto *p = cache + r * KEY_ROW;
            if (r >= distinct) {
                std::copy_n(p - distinct * KEY_ROW, KEY_ROW, p);
                continue;
            }
            for (unsigned j = 0; j < IDX_D; j++) { p[j] = (rng() % 96 + 24) | (rng() & 128); }
            *(float *)(p + IDX_D) = ldexpf(1.f, -3 - int(rng() % 4));
        }
        const unsigned pos = keys - rows;
        std::fill_n(count, rows, 0u);
        *failed = 0;
        score_fp8<SCORE_STORE><<<grid, SCORE_WARPS * 32>>>({scores, keys, nullptr, nullptr, nullptr}, codes, wq, cache,
                                                         rows, pos, keys);
        axk2_topk_kernel<TOPK><<<rows, AXK2_TOPK_THREADS>>>(full, scores, keys, keys);
        score_fp8<SCORE_SAMPLE><<<grid, SCORE_WARPS * 32>>>({sample, columns, nullptr, nullptr, nullptr}, codes, wq,
                                                          cache, rows, pos, keys);
        pick_floor<<<rows, 256>>>(floor, sample, columns, columns);
        score_fp8<SCORE_PICK><<<grid, SCORE_WARPS * 32>>>({nullptr, 0, floor, count, picked}, codes, wq, cache, rows,
                                                        pos, keys);
        pick_select<<<rows, PICK_THREADS, pick_bytes()>>>(fast, failed, count, picked);
        sync_gpu();
        assert(!*failed);
        assert(std::equal(full, full + rows * TOPK, fast));
        printf("NemoChonk sampled selection kept %u..%u of %u keys\n", *std::min_element(count, count + rows),
               *std::max_element(count, count + rows), keys);
    }

    // A floor nothing reaches leaves the row to the full path.
    std::fill_n(count, rows, 0u);
    pick_select<<<rows, PICK_THREADS, pick_bytes()>>>(fast, failed, count, picked);
    sync_gpu();
    assert(*failed);
    cudaFree(cache);
    cudaFree(codes);
    cudaFree(wq);
    cudaFree(scores);
    cudaFree(sample);
    cudaFree(floor);
    cudaFree(full);
    cudaFree(fast);
    cudaFree(count);
    cudaFree(failed);
    cudaFree(picked);
}

int main() {
    recurrence();
    fused();
    rows();
    routed();
    activation();
    rows16();
    gated();
    sparse();
    selection();
    puts("NemoChonk CUDA checks passed");
}
