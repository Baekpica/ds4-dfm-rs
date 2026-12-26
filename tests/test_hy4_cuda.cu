// Group selection, learned sinks, causal DFly tail, the three rotary axes,
// verify-width BF16 rows against one-row decode, MQ-Q5-Q8's re-typed
// router and per-head projections, and Hy4.1's HSS4 experts, BF16 Engram
// rows and logit correction.
#include "../ds4_gpu.h"
#include "../ds4_hy4.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(bool ok, const char *why) {
    if (!ok) {
        std::fprintf(stderr, "Hy4: %s\n", why);
        std::exit(1);
    }
}
static ds4_gpu_tensor *tensor(size_t n) {
    auto *t = ds4_gpu_tensor_alloc(n);
    check(t, "allocate");
    return t;
}
template <class T> static void upload(ds4_gpu_tensor *t, const std::vector<T> &v) {
    check(ds4_gpu_tensor_write(t, 0, v.data(), v.size() * sizeof(T)), "upload");
}
// Prefill rows take one CTA each; fewer than 16 rows split their keys.
static void attention(bool fp8, unsigned heads, unsigned pos, bool draft, unsigned rows) {
    const unsigned cap = heads == 64 ? std::min(pos + rows, 511 + rows) : pos + rows;
    ds4_hy4_cache cache = {};
    cache.cap = cap;
    cache.fp8 = fp8;
    cache.latent = tensor(cap * (fp8 ? 513 : 1024));
    cache.rope = tensor(cap * 128);
    auto *out = tensor(rows * heads * 512 * 4), *pack = tensor(rows * heads * 512 * 2), *a = tensor(rows * heads * 512 * 4),
         *q = tensor(rows * heads * 256 * 4), *ids = tensor(rows * 512 * 4);
    std::vector<float> sinks(heads), qa(rows * heads * 512), qr(rows * heads * 256);
    for (unsigned h = 0; h < heads; h++) {
        sinks[h] = 3.f + h % 8;
        for (unsigned r = 0; r < rows; r++) {
            qa[(r * heads + h) * 512 + 259] = 1.f + h % 7;
            qr[(r * heads + h) * 256 + 249] = 0.5f + r % 5;
        }
    }
    float *sink = nullptr;
    check(cudaMalloc(&sink, heads * 4) == cudaSuccess &&
              cudaMemcpy(sink, sinks.data(), heads * 4, cudaMemcpyHostToDevice) == cudaSuccess,
          "sink");
    // The tiled kernel reads q_abs as BF16, the scalar one as F32.
    const bool tiled = ds4_gpu_hy4_flash(rows, draft);
    if (tiled) {
        std::vector<__nv_bfloat16> half(qa.size());
        std::transform(qa.begin(), qa.end(), half.begin(), [](float v) { return __float2bfloat16(v); });
        upload(a, half);
    } else {
        upload(a, qa);
    }
    upload(q, qr);
    std::vector<__nv_bfloat16> rot(cap * 64), bf(cap * 512);
    std::vector<unsigned char> bytes(cap * 513);
    const unsigned char codes[] = {0x38, 0x3a, 0x34, 0x30};
    const float mantissa[] = {1.f, 1.25f, .75f, .5f};
    auto value = [&](unsigned t) { return std::ldexp(mantissa[(t / 11) % 4], int(t % 3) - 1); };
    auto rope = [](unsigned t) { return (int(t % 17) - 8) * .25f; };
    for (unsigned t = pos + rows - cap; t < pos + rows; t++) {
        const unsigned slot = t % cap;
        std::fill_n(bytes.begin() + slot * 512, 512, codes[(t / 11) % 4]);
        std::fill_n(bf.begin() + slot * 512, 512, __float2bfloat16(value(t)));
        rot[slot * 64 + 57] = __float2bfloat16(rope(t));
        bytes[cap * 512 + slot] = static_cast<unsigned char>(int(t % 3) - 1);
    }
    upload(cache.rope, rot);
    if (fp8) {
        upload(cache.latent, bytes);
    } else {
        upload(cache.latent, bf);
    }
    std::vector<int> indices(rows * 512);
    for (unsigned r = 0; r < rows; r++) {
        const unsigned groups = (draft ? pos - 1 : pos + r) / 4;
        for (unsigned g = 0; g < 511 && groups; g++) {
            indices[r * 512 + g] = (groups - 1 - (g % groups) + r) % groups;
        }
    }
    upload(ids, indices);
    const int kind = ds4_gpu_hy4_attention(out, pack, a, q, &cache, ids, sink, pos, rows, heads, draft);
    check(kind == (tiled ? DS4_HY4_HEAD_PACKED : DS4_HY4_HEAD_F32), "MLA");
    std::vector<float> result(rows * heads * 512);
    if (kind == DS4_HY4_HEAD_PACKED) {
        std::vector<__nv_bfloat16> half(result.size());
        check(ds4_gpu_tensor_read(pack, 0, half.data(), half.size() * 2), "read");
        std::transform(half.begin(), half.end(), result.begin(), [](__nv_bfloat16 v) { return __bfloat162float(v); });
    } else {
        check(ds4_gpu_tensor_read(out, 0, result.data(), result.size() * 4), "read");
    }
    // BF16 softmax weights and rows: ~2^-8 relative.
    const double slack = kind == DS4_HY4_HEAD_PACKED ? 0.008 : 0.0;
    for (unsigned r = 0; r < rows; r++) {
        const unsigned frontier = draft ? pos - 1 : pos + r;
        std::vector<unsigned> tokens;
        if (heads == 32 && frontier >= 2048) {
            for (unsigned g = 0; g < 511; g++) {
                for (unsigned j = 0; j < 4; j++) {
                    tokens.push_back(indices[(draft ? 0 : r * 512) + g] * 4 + j);
                }
            }
            for (unsigned j = frontier / 4 * 4; j <= frontier; j++) {
                tokens.push_back(j);
            }
        } else {
            const unsigned count = heads == 64 ? std::min(512u, frontier + 1) : frontier + 1;
            for (unsigned j = frontier + 1 - count; j <= frontier; j++) {
                tokens.push_back(j);
            }
        }
        if (draft) {
            for (unsigned j = pos; j <= pos + r; j++) {
                tokens.push_back(j);
            }
        }
        for (unsigned h = 0; h < heads; h++) {
            double num = 0, den = std::exp(double(sinks[h]));
            for (unsigned t : tokens) {
                const double score = ((1.f + h % 7) * value(t) + (.5f + r % 5) * rope(t)) / 16.;
                const double w = std::exp(score);
                num += w * value(t);
                den += w;
            }
            for (unsigned k = 0; k < 512; k++) {
                check(std::fabs(result[(r * heads + h) * 512 + k] - num / den) < 0.003 + slack * num / den,
                      "causal MLA, learned sink and rotary cache");
            }
        }
    }
    cudaFree(sink);
    for (auto *t : {out, pack, a, q, ids, cache.latent, cache.rope}) {
        ds4_gpu_tensor_free(t);
    }
}
// The last slice adds tied winners one at a time, crossing the insertion limit.
static void index_top(unsigned n, unsigned pos, unsigned ties = 0) {
    const unsigned count = (pos + n - 1) / 4;
    const unsigned scratch = n <= 8 ? 512 : n;
    auto *q = tensor(n * 16 * 128 * 4), *w = tensor(n * 16 * 4), *tile = tensor(scratch * 1024 * 4);
    auto *ids = tensor(n * 512 * 4), *best = tensor(scratch * 512 * 4);
    ds4_hy4_cache cache = {};
    cache.groups = tensor(count * 128 * 2);
    std::vector<__nv_bfloat16> keys(count * 128);
    std::vector<float> queries(n * 16 * 128), weights(n * 16, 1.f);
    for (unsigned j = 0; j < count; ++j) {
        if (ties) {
            keys[j * 128] = __float2bfloat16(j >= ties ? 2 : 1);
            continue;
        }
        keys[j * 128] = __float2bfloat16(j / 128);
        keys[j * 128 + 1] = __float2bfloat16(j % 128);
    }
    for (unsigned i = 0; i < n; ++i) {
        queries[i * 16 * 128] = 128;
        queries[i * 16 * 128 + 128 + 1] = 1;
        queries[(i * 16 + 2) * 128] = -1;
    }
    upload(q, queries);
    upload(w, weights);
    upload(cache.groups, keys);
    check(ds4_gpu_hy4_index(ids, tile, best, q, w, &cache, pos, n, DS4_HY41_VQ), "pooled index");
    std::vector<int> selected(n * 512);
    check(ds4_gpu_tensor_read(ids, 0, selected.data(), selected.size() * 4), "read index");
    for (unsigned i = 0; i < n; ++i) {
        const unsigned visible = (pos + i) / 4;
        const unsigned winners = visible - ties;
        for (unsigned j = 0; j < 511; ++j) {
            const unsigned expected = ties ? (j < winners ? ties + j : j - winners) : visible - j - 1;
            check(selected[i * 512 + j] == int(expected), "top 511 complete groups");
        }
    }
    for (auto *t : {q, w, tile, ids, best, cache.groups}) { ds4_gpu_tensor_free(t); }
}

// Two to four verify rows of a BF16 projection equal their one-row decode
// results bit for bit, from F32 or BF16 input rows.
static void verify_rows() {
    constexpr unsigned in = 3072, outs = 1536;
    // The next map has the same size. Keep this address distinct for the CUDA map cache.
    static std::vector<__nv_bfloat16> w((size_t)in * outs);
    for (size_t i = 0; i < w.size(); i++) {
        w[i] = __float2bfloat16(float(int(i * 2654435761u % 2001) - 1000) / 1024.f);
    }
    check(ds4_gpu_set_model_map(w.data(), w.size() * 2), "weight map");
    for (unsigned n = 2; n <= 4; n++) {
        std::vector<float> x((size_t)n * in);
        std::vector<__nv_bfloat16> xb(x.size());
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = __bfloat162float(__float2bfloat16(float(int(i * 40503u % 997) - 498) / 256.f));
            xb[i] = __float2bfloat16(x[i]);
        }
        auto *xf = tensor(x.size() * 4), *xh = tensor(xb.size() * 2), *got = tensor(n * outs * 4),
             *one = tensor(outs * 4);
        upload(xf, x);
        upload(xh, xb);
        for (ds4_hy4_rows input : {DS4_HY4_ROWS_F32, DS4_HY4_ROWS_BF16}) {
            check(ds4_gpu_hy4_rows_bf16(got, w.data(), w.size() * 2, 0, in, outs,
                                        input == DS4_HY4_ROWS_F32 ? xf : xh, input, n) == 1,
                  "verify rows");
            std::vector<float> rows(n * outs), ref(outs);
            check(ds4_gpu_tensor_read(got, 0, rows.data(), rows.size() * 4), "read rows");
            for (unsigned t = 0; t < n; t++) {
                auto *xt = ds4_gpu_tensor_view(xf, (uint64_t)t * in * 4, in * 4);
                check(xt && ds4_gpu_matmul_bf16_stable_rows_tensor(one, w.data(), w.size() * 2, 0, in, outs, xt, 1) &&
                          ds4_gpu_tensor_read(one, 0, ref.data(), outs * 4),
                      "one-row reference");
                ds4_gpu_tensor_free(xt);
                check(std::equal(ref.begin(), ref.end(), rows.begin() + (size_t)t * outs), "verify row = decode row");
            }
        }
        for (auto *t : {xf, xh, got, one}) {
            ds4_gpu_tensor_free(t);
        }
    }
}

// MQ-Q5-Q8's BF16 router equals the F32 router bit for bit: one row on the
// F32 GEMV, prefill rows on its SGEMM, verify rows on one-row arithmetic.
static void bf16_router() {
    constexpr unsigned in = 3072, outs = 512;
    const size_t values = (size_t)in * outs;
    std::vector<uint8_t> map(values * 6);
    auto *wb = reinterpret_cast<__nv_bfloat16 *>(map.data());
    auto *wf = reinterpret_cast<float *>(map.data() + values * 2);
    for (size_t i = 0; i < values; i++) {
        wb[i] = __float2bfloat16(float(int(i * 2654435761u % 4001) - 2000) / 8192.f);
        wf[i] = __bfloat162float(wb[i]);
    }
    check(ds4_gpu_set_model_map(map.data(), map.size()), "router map");
    for (unsigned n : {1u, 3u, 9u}) {
        std::vector<float> x((size_t)n * in), got((size_t)n * outs), ref((size_t)n * outs);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = float(int(i * 40503u % 1999) - 999) / 777.f;
        }
        auto *xt = tensor(x.size() * 4), *a = tensor(got.size() * 4), *b = tensor(ref.size() * 4);
        upload(xt, x);
        check(ds4_gpu_hy4_router(a, map.data(), map.size(), 0, xt, n) &&
                  ds4_gpu_tensor_read(a, 0, got.data(), got.size() * 4),
              "BF16 router");
        for (unsigned r = 0; r < n; r++) {
            auto *row = ds4_gpu_tensor_view(xt, (uint64_t)r * in * 4, in * 4);
            const bool one = n != 9;
            check(row &&
                      (one ? ds4_gpu_ling3vl_matmul_f32(b, map.data(), map.size(), values * 2, in, outs, row, 1)
                           : r || ds4_gpu_matmul_f32_tensor(b, map.data(), map.size(), values * 2, in, outs, xt, n)) &&
                      ds4_gpu_tensor_read(b, 0, ref.data() + (one ? (size_t)r * outs : 0), (one ? outs : n * outs) * 4),
                  "F32 router reference");
            ds4_gpu_tensor_free(row);
        }
        check(std::equal(got.begin(), got.end(), ref.begin()), "BF16 router = F32 router");
        for (auto *t : {xt, a, b}) {
            ds4_gpu_tensor_free(t);
        }
    }
}

// MQ-Q5-Q8's Q8_0 k_b/v_b: staged decode rows and the widened prefill GEMM
// both match a host dot over BF16-rounded weights.
static void q8_heads() {
    constexpr unsigned h = 4, in = 192, width = 512, stride = 256;
    const size_t blocks = (size_t)h * width * in / 32;
    std::vector<uint8_t> codes(blocks * 34);
    std::vector<float> w(blocks * 32);
    for (size_t b = 0; b < blocks; b++) {
        const __half d = __float2half(float(1 + b % 13) / 512.f);
        memcpy(codes.data() + b * 34, &d, 2);
        for (unsigned k = 0; k < 32; k++) {
            const int8_t q = int8_t(int((b * 31 + k * 7) % 255) - 127);
            codes[b * 34 + 2 + k] = uint8_t(q);
            w[b * 32 + k] = __bfloat162float(__float2bfloat16(__half2float(d) * q));
        }
    }
    check(ds4_gpu_set_model_map(codes.data(), codes.size()), "Q8_0 head map");
    for (unsigned n : {1u, 3u, 4u, 16u}) {
        std::vector<__nv_bfloat16> x((size_t)n * h * stride);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = __float2bfloat16(float(int(i * 2246822519u % 1001) - 500) / 256.f);
        }
        auto *pack = tensor(x.size() * 2), *out = tensor((size_t)n * h * width * 4);
        upload(pack, x);
        check(ds4_gpu_hy4_head_mm(out, pack, pack, codes.data(), codes.size(), 0, n, h, in, stride, width,
                                  DS4_HY4_HEAD_PACKED, DS4_HY4_HEAD_OUT_F32, 8, DS4_HY41_VQ),
              "Q8_0 head projection");
        std::vector<float> got((size_t)n * h * width);
        check(ds4_gpu_tensor_read(out, 0, got.data(), got.size() * 4), "read Q8_0 heads");
        for (unsigned r = 0; r < n; r++) {
            for (unsigned head = 0; head < h; head++) {
                for (unsigned j = 0; j < width; j++) {
                    double ref = 0, mag = 0;
                    for (unsigned k = 0; k < in; k++) {
                        const double v = w[((size_t)head * width + j) * in + k] *
                                         __bfloat162float(x[((size_t)r * h + head) * stride + k]);
                        ref += v;
                        mag += std::fabs(v);
                    }
                    check(std::fabs(got[((size_t)r * h + head) * width + j] - ref) <= 1e-5 * mag + 1e-6,
                          "Q8_0 head projection = host dot");
                }
            }
        }
        ds4_gpu_tensor_free(pack);
        ds4_gpu_tensor_free(out);
    }
}

// The narrow norm must also work in place on verifier rows.
static void narrow_norm() {
    for (unsigned width : {1024u, 3072u}) {
        std::vector<float> w(width), x(width * 4), got(x.size()), ref(x.size());
        for (unsigned i = 0; i < width; i++) { w[i] = float(3 + i % 29) / 16; }
        for (unsigned i = 0; i < x.size(); i++) { x[i] = float(int(i * 997 % 601) - 300) / 101; }
        check(ds4_gpu_set_model_map(w.data(), w.size() * 4), "norm map");
        const float *weight = ds4_gpu_hy4_weight(w.data(), w.size() * 4, 0, w.size() * 4);
        auto *q = tensor(x.size() * 4), *out = tensor(x.size() * 4);
        for (unsigned rows : {1u, 3u, 4u}) {
            const size_t bytes = rows * width * 4;
            upload(q, x);
            check(ds4_gpu_motif3_rms_norm_round_bf16_rows_tensor(out, q, w.data(), w.size() * 4, 0, width, rows,
                                                                  1e-5f) &&
                  ds4_gpu_hy4_norm(q, q, weight, width, rows) &&
                  ds4_gpu_tensor_read(q, 0, got.data(), bytes) && ds4_gpu_tensor_read(out, 0, ref.data(), bytes) &&
                  !std::memcmp(ref.data(), got.data(), bytes), "in-place narrow norm");
        }
        ds4_gpu_tensor_free(q);
        ds4_gpu_tensor_free(out);
    }
}

// One decode row, both before and after a residual. Check all four streams.
static void hc_row() {
    constexpr unsigned width = 3072, size = 4 * width;
    std::vector<float> x(size), branch(width), post = {0.5f, 0.75f, 1.f, 1.25f}, fn(size * 8), got(8), state(size);
    for (unsigned i = 0; i < size; i++) { x[i] = float(int(i % 59) - 23) / 41; }
    for (unsigned i = 0; i < width; i++) { branch[i] = float(int(i % 23) - 9) / 32; }
    for (unsigned i = 0; i < fn.size(); i++) { fn[i] = float(int(i % 73) - 33) / 128; }
    check(ds4_gpu_set_model_map(fn.data(), fn.size() * 4), "iHC map");
    const float *w = ds4_gpu_hy4_weight(fn.data(), fn.size() * 4, 0, fn.size() * 4);
    auto *s = tensor(size * 4), *b = tensor(width * 4), *p = tensor(4 * 4), *y = tensor(8 * 4);
    upload(s, x);
    upload(b, branch);
    upload(p, post);
    for (const auto *prev : {static_cast<ds4_gpu_tensor *>(nullptr), b}) {
        check(ds4_gpu_hy4_mix(y, s, prev, p, w) && ds4_gpu_tensor_read(y, 0, got.data(), 8 * 4) &&
              ds4_gpu_tensor_read(s, 0, state.data(), size * 4), "decode iHC");
        for (unsigned i = 0; i < size; i++) {
            if (prev) { x[i] = __bfloat162float(__float2bfloat16(x[i] + post[i / width] * branch[i % width])); }
            check(state[i] == x[i], "decode residual");
        }
        for (unsigned r = 0; r < 8; r++) {
            double ref = 0, mag = 0;
            for (unsigned i = 0; i < size; i++) {
                const double v = double(fn[r * size + i]) * x[i];
                ref += v;
                mag += std::fabs(v);
            }
            check(std::fabs(got[r] - ref) <= 1e-5 * mag, "decode iHC dot");
        }
    }
    for (auto *t : {s, b, p, y}) { ds4_gpu_tensor_free(t); }
}

// The Q8-only gate must leave q intact for the two-pass fallback.
static void gate_output() {
    constexpr unsigned n = 65, in = 8192, out = 3072;
    std::vector<uint8_t> codes((size_t)in * out / 32 * 34);
    for (size_t i = 0; i < codes.size(); i += 34) {
        const __half d = __float2half(1.f / 512);
        memcpy(codes.data() + i, &d, 2);
        for (unsigned k = 0; k < 32; k++) { codes[i + 2 + k] = uint8_t(i * 7 + k * 31); }
    }
    check(ds4_gpu_set_model_map(codes.data(), codes.size()), "Hy4.1 output map");
    std::vector<float> x(n * in), ref(n * out), got(ref.size());
    for (size_t i = 0; i < x.size(); i++) { x[i] = float(int(i * 97 % 2039) - 1019) / 256.f; }
    auto *q = tensor(x.size() * 4), *gate = tensor(x.size() * 4), *y = tensor(ref.size() * 4);
    upload(q, x);
    upload(gate, x);
    const void *w = ds4_gpu_hy4_weight(codes.data(), codes.size(), 0, codes.size());
    check(ds4_gpu_hy4_gate_out(y, q, gate, w, n, in) == 1 &&
          ds4_gpu_tensor_read(y, 0, got.data(), got.size() * 4), "Hy4.1 direct gate");
    check(ds4_gpu_hy4_gate(q, gate, n, in) &&
          ds4_gpu_matmul_q8_0_tensor(y, codes.data(), codes.size(), 0, in, out, q, n) &&
          ds4_gpu_tensor_read(y, 0, ref.data(), ref.size() * 4), "Hy4.1 original gate");
    check(ref == got, "Hy4.1 gate projection");
    for (auto *t : {q, gate, y}) { ds4_gpu_tensor_free(t); }
}

// Prefill rows of MQ-Q5-Q8's Q8_0 dense matrices on widened BF16 weights,
// from F32 and from BF16 input rows, match a host dot.
static void q8_wide() {
    constexpr unsigned in = 512, outs = 96, n = 64;
    const size_t blocks = (size_t)in * outs / 32;
    std::vector<uint8_t> codes(blocks * 34);
    std::vector<float> w(blocks * 32);
    for (size_t b = 0; b < blocks; b++) {
        const __half d = __float2half(float(1 + b % 11) / 256.f);
        memcpy(codes.data() + b * 34, &d, 2);
        for (unsigned k = 0; k < 32; k++) {
            const int8_t q = int8_t(int((b * 17 + k * 29) % 255) - 127);
            codes[b * 34 + 2 + k] = uint8_t(q);
            w[b * 32 + k] = __bfloat162float(__float2bfloat16(__half2float(d) * q));
        }
    }
    check(ds4_gpu_set_model_map(codes.data(), codes.size()), "Q8_0 dense map");
    std::vector<float> x((size_t)n * in);
    std::vector<__nv_bfloat16> xb(x.size());
    for (size_t i = 0; i < x.size(); i++) {
        xb[i] = __float2bfloat16(float(int(i * 2654435761u % 2001) - 1000) / 512.f);
        x[i] = __bfloat162float(xb[i]);
    }
    auto *xf = tensor(x.size() * 4), *xh = tensor(xb.size() * 2), *out = tensor((size_t)n * outs * 4);
    upload(xf, x);
    upload(xh, xb);
    for (ds4_hy4_rows input : {DS4_HY4_ROWS_F32, DS4_HY4_ROWS_BF16}) {
        check(ds4_gpu_hy4_q8_wide(out, codes.data(), codes.size(), 0, in, outs, input == DS4_HY4_ROWS_F32 ? xf : xh,
                                  input, n) == 1,
              "widened Q8_0 dense");
        std::vector<float> got((size_t)n * outs);
        check(ds4_gpu_tensor_read(out, 0, got.data(), got.size() * 4), "read widened Q8_0 dense");
        for (unsigned r = 0; r < n; r++) {
            for (unsigned j = 0; j < outs; j++) {
                double ref = 0, mag = 0;
                for (unsigned k = 0; k < in; k++) {
                    ref += (double)w[(size_t)j * in + k] * x[(size_t)r * in + k];
                    mag += std::fabs((double)w[(size_t)j * in + k] * x[(size_t)r * in + k]);
                }
                check(std::fabs(got[(size_t)r * outs + j] - ref) <= 1e-5 * mag + 1e-6, "widened Q8_0 dense = host dot");
            }
        }
    }
    for (auto *t : {xf, xh, out}) {
        ds4_gpu_tensor_free(t);
    }
}

static double e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e ? std::ldexp(1. + m / 8., e - 7) : std::ldexp(m / 8., -6);
    return b & 0x80 ? -v : v;
}
/* Hy4.1's HSS4 experts against the format in FP64:
 *
 *   W[r][4j + d] = gain[r][j / 32] * ((s_d ? -C[i][d] : C[i][d]) + R[k][d])
 *   y = W_down (silu(min(W_gate x, 10)) * clamp(W_up x, -10, 10))
 *
 * at decode, verify and tile-spanning widths. Three experts stand for 512. */
static void hss_experts() {
    constexpr unsigned dim = 1536, experts = 3, used = 16, groups = dim / 128, head = 128, hss4 = 0x48535334;
    constexpr size_t words = head + (size_t)dim * groups * 2, nibbles = words + (size_t)dim * dim / 2,
                     matrix = (nibbles + (size_t)dim * dim / 8 + 4095) / 4096 * 4096;
    std::vector<uint8_t> span(experts * 3 * matrix), book(3 * 4096 * 4), residual(3 * 16 * 4);
    uint32_t seed = 41;
    auto rnd = [&] { return (seed = seed * 1664525u + 1013904223u) >> 8; };
    for (auto &b : book) {
        b = 0x20 + rnd() % 0x30;
    }
    for (auto &b : residual) {
        b = (0x08 + rnd() % 0x18) | (rnd() & 1 ? 0x80 : 0);
    }
    for (size_t m = 0; m < experts * 3; m++) {
        uint8_t *p = span.data() + m * matrix;
        for (size_t i = 0; i < (size_t)dim * groups; i++) {
            const __half gain = __float2half(0.01f + float(rnd() % 1000) / 40000.f);
            std::memcpy(p + head + 2 * i, &gain, 2);
        }
        for (size_t i = words; i < nibbles + (size_t)dim * dim / 8; i++) {
            p[i] = (uint8_t)rnd();
        }
    }
    const uint8_t *books[3], *residuals[3];
    for (unsigned k = 0; k < 3; k++) {
        books[k] = book.data() + k * 4096 * 4;
        residuals[k] = residual.data() + k * 16 * 4;
    }
    auto *tables = ds4_gpu_hy4_books(books, residuals);
    check(tables && ds4_gpu_set_model_map(span.data(), span.size()), "HSS4 map");
    // Row r of matrix `kind` (gate, up, down) of an expert times v.
    auto dot = [&](unsigned expert, unsigned kind, unsigned r, const std::vector<double> &v) {
        const uint8_t *p = span.data() + (expert * 3 + kind) * matrix;
        double acc = 0;
        for (unsigned j = 0; j < dim / 4; j++) {
            uint16_t word;
            __half gain;
            std::memcpy(&word, p + words + ((size_t)r * (dim / 4) + j) * 2, 2);
            std::memcpy(&gain, p + head + ((size_t)r * groups + j / 32) * 2, 2);
            const unsigned k = (p[nibbles + (size_t)r * (dim / 8) + j / 2] >> (4 * (j & 1))) & 15;
            for (unsigned d = 0; d < 4; d++) {
                const double c = e4m3(books[kind][(word & 4095) * 4 + d]);
                acc += __half2float(gain) * ((word >> (12 + d) & 1 ? -c : c) + e4m3(residuals[kind][k * 4 + d])) *
                       v[4 * j + d];
            }
        }
        return acc;
    };
    const uint32_t input_seed = seed;
    std::vector<__nv_bfloat16> first;
    for (unsigned n : {1u, 3u, 63u, 64u, 70u}) {
        seed = input_seed;
        const unsigned rows = n * used;
        std::vector<float> x((size_t)n * dim);
        std::vector<int> route(rows);
        for (auto &v : x) {
            v = float(int(rnd() % 4001) - 2000) / 1000.f;
        }
        for (unsigned i = 0; i < rows; i++) {
            route[i] = int((i / used + i) % experts);
        }
        auto *gate = tensor((size_t)rows * dim * 4), *up = tensor((size_t)rows * dim * 4),
             *mid = tensor((size_t)rows * dim * 4), *xt = tensor(x.size() * 4), *ids = tensor(rows * 4);
        upload(xt, x);
        upload(ids, route);
        const ds4_hy4_experts w = {{0}, {span.size()}, {hss4}, tables};
        check(ds4_gpu_hy4_experts(gate, up, mid, xt, ids, span.data(), span.size(), &w, n) == DS4_HY4_ROWS_BF16,
              "HSS4 experts");
        std::vector<__nv_bfloat16> got((size_t)rows * dim);
        check(ds4_gpu_tensor_read(gate, 0, got.data(), got.size() * 2), "read HSS4 rows");
        // Changing the number of tiles must not change the first token's 16 expert rows.
        if (n == 1) {
            first.assign(got.begin(), got.begin() + used * dim);
        } else {
            check(!std::memcmp(first.data(), got.data(), first.size() * sizeof(first[0])), "HSS4 tile boundaries");
        }
        // Every row of the narrow widths, a sample of the wide one.
        for (unsigned i = 0; i < rows; i += n > 3 ? 37 : 1) {
            const std::vector<double> in(x.begin() + (size_t)(i / used) * dim, x.begin() + (size_t)(i / used + 1) * dim);
            std::vector<double> act(dim);
            for (unsigned r = 0; r < dim; r++) {
                const double g = std::min(dot(route[i], 0, r, in), 10.), u = dot(route[i], 1, r, in);
                act[r] = g / (1. + std::exp(-g)) * std::max(-10., std::min(u, 10.));
            }
            double err = 0, norm = 0;
            for (unsigned r = 0; r < dim; r++) {
                const double ref = dot(route[i], 2, r, act);
                err += (__bfloat162float(got[(size_t)i * dim + r]) - ref) * (__bfloat162float(got[(size_t)i * dim + r]) - ref);
                norm += ref * ref;
            }
            // FP16 weights and operands, BF16 SwiGLU and output: 0.4 % on released experts.
            check(err <= 1e-4 * norm, "HSS4 expert = format formula");
        }
        for (auto *t : {gate, up, mid, xt, ids}) {
            ds4_gpu_tensor_free(t);
        }
    }
    ds4_gpu_tensor_free(tables);
}
// Hy4.1's BF16 Engram rows: one BF16 rounding of rms(row) * weight.
static void engram_bf16() {
    constexpr unsigned n = 2, values = n * 16 * 96;
    std::vector<__nv_bfloat16> rows(values);
    std::vector<float> norm(16 * 96), got(values);
    for (unsigned i = 0; i < values; i++) {
        rows[i] = __float2bfloat16(float(int(i * 2654435761u % 2001) - 1000) / 512.f);
    }
    for (unsigned i = 0; i < norm.size(); i++) {
        norm[i] = 0.5f + float(i % 7) / 8.f;
    }
    auto *records = tensor(values * 2), *out = tensor(values * 4);
    float *w = nullptr;
    upload(records, rows);
    check(cudaMalloc(&w, norm.size() * 4) == cudaSuccess &&
              cudaMemcpy(w, norm.data(), norm.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
              ds4_gpu_hy4_unpack(out, records, w, 0, n, 192) && ds4_gpu_tensor_read(out, 0, got.data(), values * 4),
          "BF16 Engram rows");
    for (unsigned r = 0; r < n * 16; r++) {
        double sum = 0;
        for (unsigned d = 0; d < 96; d++) {
            sum += std::pow(__bfloat162float(rows[r * 96 + d]), 2);
        }
        for (unsigned d = 0; d < 96; d++) {
            const double ref = __bfloat162float(rows[r * 96 + d]) / std::sqrt(sum / 96 + 0x1p-23) * norm[r % 16 * 96 + d];
            check(std::fabs(got[r * 96 + d] - ref) <= std::fabs(ref) / 128, "BF16 Engram row = rms(row) * weight");
        }
    }
    cudaFree(w);
    ds4_gpu_tensor_free(records);
    ds4_gpu_tensor_free(out);
}
// A non-tile-aligned frame, including the last head and query.
static void visual_attention() {
    constexpr unsigned n = 1040, width = 16 * 72, count = n * width;
    std::vector<float> x(3 * count), got(count), ref(count);
    for (unsigned i = 0; i < x.size(); i++) {
        x[i] = float(int((i * 2654435761u) % 401) - 200) / 128.f;
    }
    auto *qkv = tensor(x.size() * 4), *out = tensor(count * 4), *mid = tensor(3 * count * 2);
    upload(qkv, x);
    check(ds4_gpu_hy4_vision_attn(out, qkv, nullptr, n) &&
              ds4_gpu_tensor_read(out, 0, ref.data(), count * 4) &&
              ds4_gpu_hy4_vision_attn(out, qkv, mid, n) &&
              ds4_gpu_tensor_read(out, 0, got.data(), count * 4), "vision attention");
    double diff = 0, norm = 0;
    for (unsigned i = 0; i < count; i++) {
        diff += (got[i] - ref[i]) * (got[i] - ref[i]);
        norm += ref[i] * ref[i];
    }
    check(norm > 0 && std::sqrt(diff / norm) < 0.01, "vision QKV planes and tail");
    for (auto *p : {qkv, out, mid}) { ds4_gpu_tensor_free(p); }
}

// One readback must retain the ID and include both ends of the confidence head.
static void draft_confidence() {
    constexpr unsigned hidden = 3072, rank = 128;
    std::vector<__nv_bfloat16> w(hidden + rank, __float2bfloat16(0.25f));
    std::vector<float> x(hidden), y(rank), b = {-0.5f};
    x.front() = -1.f;
    x.back() = 2.f;
    y.back() = -3.f;
    auto *h = tensor(hidden * 4), *low = tensor(rank * 4), *weights = tensor(w.size() * 2);
    auto *bias = tensor(4), *out = tensor(sizeof(ds4_hy4_pick));
    upload(h, x);
    upload(low, y);
    upload(weights, w);
    upload(bias, b);
    ds4_hy4_pick pick = {120831, 0};
    check(ds4_gpu_tensor_write(out, 0, &pick, sizeof(pick)) &&
              ds4_gpu_hy4_confidence(out, h, low, ds4_gpu_tensor_ptr(weights),
                                     (const float *)ds4_gpu_tensor_ptr(bias)) &&
              ds4_gpu_tensor_read(out, 0, &pick, sizeof(pick)) && pick.token == 120831 &&
              std::fabs(pick.score - 1. / (1. + std::exp(1.))) < 1e-6, "DFly2.1 confidence");
    for (auto *p : {h, low, weights, bias, out}) { ds4_gpu_tensor_free(p); }
}

// DFly2.1's logit correction over a Q8_0 and a BF16 out_proj.
static void logit_correction() {
    constexpr unsigned vocab = 120832, rank = 128, q8 = 8, bf16 = 30;
    std::vector<float> low(rank), base(vocab), got(vocab), scales = {1.f, 0.5f, 1.25f};
    for (unsigned i = 0; i < rank; i++) {
        low[i] = float(int(i * 37 % 101) - 50) / 32.f;
    }
    for (unsigned v = 0; v < vocab; v++) {
        base[v] = float(v % 13);
    }
    auto *logits = tensor(vocab * 4), *lt = tensor(rank * 4);
    float *scale = nullptr;
    upload(lt, low);
    check(cudaMalloc(&scale, scales.size() * 4) == cudaSuccess &&
              cudaMemcpy(scale, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess,
          "slot scales");
    for (unsigned type : {q8, bf16}) {
        std::vector<uint8_t> map((size_t)vocab * (type == q8 ? rank / 32 * 34 : rank * 2));
        auto weight = [&](unsigned v, unsigned i) {
            if (type == q8) {
                const uint8_t *block = map.data() + ((size_t)v * (rank / 32) + i / 32) * 34;
                __half d;
                std::memcpy(&d, block, 2);
                return (double)__half2float(d) * (int8_t)block[2 + i % 32];
            }
            __nv_bfloat16 value;
            std::memcpy(&value, map.data() + ((size_t)v * rank + i) * 2, 2);
            return (double)__bfloat162float(value);
        };
        for (size_t i = 0; i < map.size(); i++) {
            map[i] = uint8_t(uint32_t(i * 2654435761u) >> 13);
        }
        // Q8_0: a valid F16 scale per 34-byte block. BF16: small finite values.
        for (size_t i = 0; i < map.size() / (type == q8 ? 34 : 2); i++) {
            if (type == q8) {
                const __half d = __float2half(0.001f + float(i % 5) / 4096.f);
                std::memcpy(map.data() + i * 34, &d, 2);
                continue;
            }
            const __nv_bfloat16 value = __float2bfloat16(float(int(i * 40503u % 2001) - 1000) / 8192.f);
            std::memcpy(map.data() + 2 * i, &value, 2);
        }
        upload(logits, base);
        check(ds4_gpu_set_model_map(map.data(), map.size()) &&
                  ds4_gpu_hy4_correct(logits, map.data(), map.size(), 0, type, lt, scale, 2) &&
                  ds4_gpu_tensor_read(logits, 0, got.data(), vocab * 4),
              "logit correction");
        for (unsigned v = 0; v < vocab; v += 997) {
            double ref = 0;
            for (unsigned i = 0; i < rank; i++) {
                ref += weight(v, i) * low[i];
            }
            ref = base[v] + scales[2] * ref;
            check(std::fabs(got[v] - ref) <= 1e-4 * std::fabs(ref) + 1e-4, "logits += out_proj (scale low)");
        }
    }
    cudaFree(scale);
    ds4_gpu_tensor_free(logits);
    ds4_gpu_tensor_free(lt);
}

int main() {
    // The rows check maps a host weight buffer; copy it like a resident model.
    setenv("DS4_CUDA_COPY_MODEL", "1", 1);
    check(ds4_gpu_init(), "CUDA initialization");
    index_top(19, 4087);
    index_top(1, 65539);
    index_top(3, 65539);
    index_top(8, 65539, 16384);
    index_top(1025, 8191);
    index_top(1025, 4 * 16384, 16384);
    verify_rows();
    bf16_router();
    q8_heads();
    q8_wide();
    gate_output();
    hc_row();
    narrow_norm();
    hss_experts();
    engram_bf16();
    logit_correction();
    draft_confidence();
    visual_attention();
    for (unsigned rows : {16u, 4u}) {
        attention(false, 64, 536, false, rows);
        for (bool fp8 : {false, true}) {
            attention(fp8, 32, 2039, false, rows);
            attention(fp8, 32, 2053, true, rows);
        }
    }
    auto *x = tensor(256 * 4), *p = tensor(3 * 4);
    std::vector<float> v(256);
    for (unsigned f = 0; f < 32; f++) {
        v[192 + 2 * f] = 1.f;
    }
    upload(x, v);
    upload(p, std::vector<int>{31, 47, 63});
    check(ds4_gpu_hy4_rope(x, p, 1, 1, 256, 192, 1e4f) && ds4_gpu_tensor_read(x, 0, v.data(), v.size() * 4),
          "RoPE");
    for (unsigned f = 0; f < 32; f++) {
        const int axes[3] = {31, 47, 63};
        const float angle = axes[f < 30 ? f % 3 : 0] * std::pow(1e4f, -2.f * f / 64.f);
        check(std::fabs(v[192 + 2 * f] - std::cos(angle)) < 0.006f &&
                  std::fabs(v[193 + 2 * f] - std::sin(angle)) < 0.006f,
              "M-RoPE");
    }
    ds4_gpu_tensor_free(p);
    ds4_gpu_tensor_free(x);
    ds4_gpu_cleanup();
    std::puts("Hy4 CUDA arithmetic passed");
}
