// Agnes-3.1-Pro's kernels: HSS4 version 3 experts and repacked Q8_0 matrices
// against their formats in FP64, hyper-connections, Gated DeltaNet and sparse
// attention against their formulas in FP64, Qwen's attention over FP8 K/V
// rows against the F32 rows they decode to, and the DFlash 2 drafter against
// its formulas.
#include "../ds4_agnes.h"
#include "../ds4_gpu.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(bool ok, const char *why) {
    if (!ok) {
        std::fprintf(stderr, "Agnes: %s\n", why);
        std::exit(1);
    }
}

static ds4_gpu_tensor *tensor(size_t n) {
    auto *t = ds4_gpu_tensor_alloc(n);
    check(t, "allocate");
    return t;
}

template <class T> static ds4_gpu_tensor *upload(const std::vector<T> &v) {
    auto *t = tensor(v.size() * sizeof(T));
    check(ds4_gpu_tensor_write(t, 0, v.data(), v.size() * sizeof(T)), "upload");
    return t;
}

static double e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e ? std::ldexp(1. + m / 8., e - 7) : std::ldexp(m / 8., -6);
    return b & 0x80 ? -v : v;
}

/*   W[r][4j + d] = gain[r][j / 32] * ((s_d ? -C[i][d] : C[i][d]) + R[k][d])
 *   y = route * W_down (silu(W_gate x) * W_up x)
 *
 * at decode, verify and tile-spanning widths. Three experts stand for 512. */
enum { HIDDEN = 2560, FF = 640, EXPERTS = 3, USED = 10, HEAD = 128, WORDS = 4096, RESIDUALS = 64 };
enum { HC = 4, WIDTH = HC * HIDDEN, LOW = 320 };
enum { KEYS = 128, COLS = 128, KEY_HEADS = 16, VALUE_HEADS = 48, QKV = 10240, OUT = VALUE_HEADS * COLS, TAPS = 4 };
struct Shape {
    size_t rows, cols;
};
static const Shape SHAPES[3] = {{FF, HIDDEN}, {FF, HIDDEN}, {HIDDEN, FF}};
static constexpr size_t WORD_POS = HEAD + FF * (HIDDEN / 128) * 2, RESIDUAL_POS = WORD_POS + FF * HIDDEN / 2,
                        PAYLOAD = RESIDUAL_POS + FF * (HIDDEN / 16 * 3), MATRIX = (PAYLOAD + 4095) / 4096 * 4096;

struct Release {
    std::vector<uint8_t> span, book, residual;
    size_t experts = EXPERTS * 3 * MATRIX;    // bytes of span; the matrices below follow
    struct { size_t norm, down, inject, up; } visit;
    size_t conv, head_norm, shared_gate;
    ds4_agnes_gates gates;
    ds4_agnes_norms norms;
    ds4_agnes_matrix dense = {0, 640, 384};
    std::vector<double> dense_values;
    ds4_agnes_drafter draft;
    uint32_t seed = 41;

    uint32_t rnd() { return (seed = seed * 1664525u + 1013904223u) >> 8; }

    float unit() { return float(int(rnd() % 4001) - 2000) / 2000.f; }

    // `n` values in [-peak, peak] behind the experts: F32 or BF16.
    template <class T> size_t matrix(size_t n, float peak) {
        const size_t at = span.size();
        span.resize(at + n * sizeof(T));
        for (size_t i = 0; i < n; i++) {
            const T v = T(peak * unit());
            std::memcpy(span.data() + at + i * sizeof(T), &v, sizeof(T));
        }
        return at;
    }
    template <class T> double value(size_t at, size_t i) const {
        T v;
        std::memcpy(&v, span.data() + at + i * sizeof(T), sizeof(T));
        return double(float(v));
    }

    Release() : span(EXPERTS * 3 * MATRIX), book(3 * WORDS * 4), residual(3 * RESIDUALS * 4) {
        // As in the release, a unit follows entries far above the rest. No weight here uses them: word 0.
        for (size_t i = 0; i < book.size(); i++) {
            book[i] = i % (WORDS * 4) < 4 ? 0x48 : 0x20 + rnd() % 0x20;
        }
        for (auto &b : residual) {
            b = (0x08 + rnd() % 0x18) | (rnd() & 1 ? 0x80 : 0);
        }
        for (size_t m = 0; m < EXPERTS * 3; m++) {
            uint8_t *p = span.data() + m * MATRIX;
            for (size_t at = HEAD; at < WORD_POS; at += 2) {
                const __half gain = __float2half(0.01f + float(rnd() % 1000) / 40000.f);
                std::memcpy(p + at, &gain, 2);
            }
            for (size_t i = WORD_POS; i < PAYLOAD; i++) {
                p[i] = (uint8_t)rnd() | (i % 2 == 0);
            }
        }
        visit.norm = matrix<float>(WIDTH, 0.3f);
        visit.down = matrix<__nv_bfloat16>((size_t)LOW * WIDTH, 0.05f);
        visit.inject = matrix<__nv_bfloat16>((size_t)HC * WIDTH, 0.05f);
        visit.up = matrix<__nv_bfloat16>((size_t)WIDTH * LOW, 0.3f);
        conv = matrix<__nv_bfloat16>(QKV * TAPS, 0.5f);
        head_norm = matrix<float>(COLS, 1.f);
        shared_gate = matrix<__nv_bfloat16>(HIDDEN, 0.05f);
        gates = {matrix<__nv_bfloat16>((size_t)VALUE_HEADS * HIDDEN, 0.05f), matrix<__nv_bfloat16>((size_t)VALUE_HEADS * HIDDEN, 0.05f),
                 matrix<float>(VALUE_HEADS, 2.f), matrix<float>(VALUE_HEADS, 2.f)};
        norms = {matrix<float>(128, 0.3f), matrix<float>(128, 0.3f), matrix<float>(256, 0.3f), matrix<float>(256, 0.3f)};

        dense = q8_0(dense.in, dense.out, 0.002f, &dense_values);

        // One set of matrices for every layer: two of those that read 2,560 values stand for the rest.
        const auto wide = q8_0(HIDDEN, 10240, 3e-4f), up = q8_0(HIDDEN, 7680, 3e-4f), down = q8_0(7680, HIDDEN, 4e-5f);
        const auto first = [](ds4_agnes_matrix w, uint32_t rows) { return ds4_agnes_matrix{w.offset, w.in, rows}; };
        draft.context = q8_0(DS4_AGNES_TAPS * HIDDEN, HIDDEN, 3e-4f);
        draft.kv = wide;
        draft.selector = first(wide, DS4_AGNES_DRAFT_RANK);
        draft.context_norm = matrix<float>(HIDDEN, 2.f);
        draft.norm = matrix<float>(HIDDEN, 2.f);
        const auto o = q8_0(4096, HIDDEN, 3e-4f);
        for (auto &l : draft.layer) {
            l = {first(wide, 4096), o, first(wide, 7680), up, down, {first(wide, 640), first(up, 640)}, matrix<float>(128, 2.f), matrix<float>(128, 2.f),
                 {matrix<float>(HIDDEN, 2.f), matrix<float>(HIDDEN, 2.f)}, {matrix<float>(4 * HIDDEN, 1.f), matrix<float>(4 * HIDDEN, 1.f)}};
        }
    }

    // Q8_0: an FP16 scale and 32 codes a block.
    ds4_agnes_matrix q8_0(uint32_t in, uint32_t out, float by, std::vector<double> *values = nullptr) {
        const ds4_agnes_matrix w = {span.size(), in, out};
        span.reserve(span.size() + (size_t)in * out / 32 * 34);
        for (size_t i = 0; i < (size_t)in * out / 32; i++) {
            const __half scale = __float2half(by + by / 2 * unit());
            const auto *at = (const uint8_t *)&scale;
            span.insert(span.end(), at, at + sizeof(scale));
            for (int j = 0; j < 32; j++) {
                const int8_t code = (int8_t)(127 * unit());
                span.push_back((uint8_t)code);
                if (values) { values->push_back(double(__half2float(scale)) * code); }
            }
        }
        return w;
    }

    // Rows `first` .. of a Q8_0 matrix times x.
    std::vector<double> times(const ds4_agnes_matrix &w, const double *x, uint32_t first = 0, uint32_t rows = 0) const {
        std::vector<double> y(rows ? rows : w.out);
        const uint8_t *p = span.data() + w.offset + (size_t)first * w.in / 32 * 34;
        for (auto &v : y) {
            for (size_t i = 0; i < w.in; i += 32, p += 34) {
                __half scale;
                float sum = 0;
                std::memcpy(&scale, p, 2);
                for (int j = 0; j < 32; j++) { sum += float((int8_t)p[2 + j]) * float(x[i + j]); }
                v += __half2float(scale) * sum;
            }
        }
        return y;
    }

    // Row r of an expert's matrix `kind` (gate, up, down) times v.
    double dot(unsigned expert, unsigned kind, size_t r, const std::vector<double> &v) const {
        const uint8_t *p = span.data() + (expert * 3 + kind) * MATRIX;
        const size_t cols = SHAPES[kind].cols;
        double acc = 0;
        for (size_t j = 0; j < cols / 4; j++) {
            uint16_t word;
            __half gain;
            std::memcpy(&word, p + WORD_POS + (r * (cols / 4) + j) * 2, 2);
            std::memcpy(&gain, p + HEAD + (r * (cols / 128) + j / 32) * 2, 2);
            const uint8_t *q = p + RESIDUAL_POS + r * (cols / 16 * 3) + j / 4 * 3;
            const unsigned k = ((q[0] | q[1] << 8 | q[2] << 16) >> (6 * (j % 4))) & 63;
            for (unsigned d = 0; d < 4; d++) {
                const double c = e4m3(book[(kind * WORDS + (word & 4095)) * 4 + d]);
                const double e = e4m3(residual[(kind * RESIDUALS + k) * 4 + d]);
                acc += __half2float(gain) * ((word >> (12 + d) & 1 ? -c : c) + e) * v[4 * j + d];
            }
        }
        return acc;
    }
};

template <class T> static std::vector<T> download(const ds4_gpu_tensor *t, size_t n) {
    std::vector<T> v(n);
    check(ds4_gpu_tensor_read(t, 0, v.data(), n * sizeof(T)), "read");
    return v;
}

static std::vector<float> noise(Release &rel, size_t n, float peak) {
    std::vector<float> v(n);
    for (auto &x : v) {
        x = peak * rel.unit();
    }
    return v;
}

// BF16 rows; `v` keeps the values they round to.
static ds4_gpu_tensor *upload_bf16(std::vector<float> &v) {
    std::vector<__nv_bfloat16> rows(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        rows[i] = __float2bfloat16(v[i]);
        v[i] = __bfloat162float(rows[i]);
    }
    return upload(rows);
}

static std::vector<float> download_bf16(const ds4_gpu_tensor *t, size_t n) {
    const auto rows = download<__nv_bfloat16>(t, n);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) {
        v[i] = __bfloat162float(rows[i]);
    }
    return v;
}

// Values of S8 input tiles: stages of 256 tokens by 64 columns, then a scale for the first or last 128 tokens of the group.
static std::vector<float> decode(const ds4_gpu_tensor *codes, size_t in, size_t rows) {
    enum { TOKENS = 256, STAGE = 64, STAGE_BYTES = TOKENS * STAGE + TOKENS / 2 * 4 };
    const auto bytes = download<uint8_t>(codes, ds4_agnes_codes_bytes(in, rows));
    std::vector<float> v(rows * in);
    for (size_t i = 0; i < v.size(); i++) {
        const size_t t = i / in % TOKENS, c = i % in, tile = i / in / TOKENS * (in / STAGE) * STAGE_BYTES;
        float scale;
        std::memcpy(&scale, &bytes[tile + (c / 128 * 2 + t / 128) * STAGE_BYTES + TOKENS * STAGE + t % 128 * 4], sizeof(scale));
        v[i] = scale * (int8_t)bytes[tile + c / STAGE * STAGE_BYTES + t * STAGE + c % STAGE];
    }
    return v;
}

static double apart(const std::vector<float> &got, const std::vector<double> &want) {
    double err = 0, norm = 0;
    for (size_t i = 0; i < want.size(); i++) {
        err += std::pow(got[i] - want[i], 2);
        norm += want[i] * want[i];
    }
    return std::sqrt(err / norm);
}

static std::vector<float> slice(const std::vector<float> &v, size_t row, size_t at, size_t rows = 1) {
    return {v.begin() + at * row, v.begin() + (at + rows) * row};
}

// y[t] = sum of ten experts' rows + sigmoid(w . x[t]) * shared[t], over S8 tiles and, for Qwen's loop, over F32 rows.
static void experts(Release &rel) {
    const uint8_t *books[3], *residuals[3];
    for (unsigned k = 0; k < 3; k++) {
        books[k] = rel.book.data() + k * WORDS * 4;
        residuals[k] = rel.residual.data() + k * RESIDUALS * 4;
    }
    auto *tables = ds4_gpu_agnes_books(books, residuals);
    check(tables && ds4_gpu_set_model_map(rel.span.data(), rel.span.size()), "map");
    // The second call finds packed records.
    for (int i = 0; i < 2; i++) {
        check(ds4_gpu_agnes_pack(rel.span.data(), rel.span.size(), 0, rel.experts), "pack");
    }
    const ds4_agnes_experts w = {0, rel.experts, tables};
    const void *map = rel.span.data();

    const uint32_t input_seed = rel.seed;
    std::vector<float> first;
    for (unsigned n : {1u, 2u, 8u, 9u, 64u, 300u}) {
        rel.seed = input_seed;
        const unsigned rows = n * USED;
        auto x = noise(rel, (size_t)n * HIDDEN, 2.f);
        std::vector<float> shared(x.size()), logit(n), weights(rows);
        for (size_t i = 0; i < shared.size(); i++) {
            shared[i] = float(int(i % 2001) - 1000) / 1000.f;
        }
        std::vector<int> route(rows);
        for (unsigned i = 0; i < rows; i++) {
            route[i] = int((i / USED + i) % EXPERTS);
            weights[i] = 0.02f + 0.01f * float(i % 17);
        }
        auto *x16 = upload_bf16(x), *s16 = upload_bf16(shared);
        for (size_t i = 0; i < x.size(); i++) {
            logit[i / HIDDEN] += float(rel.value<__nv_bfloat16>(rel.shared_gate, i % HIDDEN) * x[i]);
        }
        auto *x32 = upload(x), *s32 = upload(shared), *lt = upload(logit), *ids = upload(route), *wt = upload(weights);
        auto *codes = tensor(ds4_agnes_codes_bytes(HIDDEN, n)), *work = tensor((size_t)n * DS4_AGNES_ROWS_BYTES);
        auto *out32 = tensor(x.size() * 4), *out16 = tensor(x.size() * 2);
        check(ds4_gpu_agnes_moe(work, x32, ids, map, &w, n) && ds4_gpu_agnes_moe_sum(out32, work, wt, s32, lt, n), "experts of F32 rows");
        check(ds4_gpu_agnes_encode(codes, x16, DS4_AGNES_BF16, HIDDEN, n) && ds4_gpu_agnes_experts(work, codes, ids, map, &w, n) &&
                  ds4_gpu_agnes_sum(out16, work, wt, s16, x16, map, rel.shared_gate, n), "experts");
        const std::vector<float> got[2] = {download<float>(out32, x.size()), download_bf16(out16, x.size())};

        // The narrow and the wide kernels agree on the first token, whatever shares a batch with it.
        const auto token = slice(got[0], HIDDEN, 0);
        if (n == 1) { first = token; }
        check(apart(token, {first.begin(), first.end()}) < 1e-5, "widths");
        for (unsigned t = 0; t < n; t += n > 2 ? std::max(7u, n / 3) : 1) {
            const auto in = slice(x, HIDDEN, t);
            const std::vector<double> in64(in.begin(), in.end());
            std::vector<double> ref(HIDDEN);
            for (unsigned i = t * USED; i < (t + 1) * USED; i++) {
                std::vector<double> act(FF);
                for (size_t r = 0; r < FF; r++) {
                    const double g = rel.dot(route[i], 0, r, in64);
                    act[r] = g / (1. + std::exp(-g)) * rel.dot(route[i], 1, r, in64);
                }
                for (size_t r = 0; r < HIDDEN; r++) {
                    ref[r] += weights[i] * rel.dot(route[i], 2, r, act);
                }
            }
            for (const auto &y : got) {
                auto routed = slice(y, HIDDEN, t);
                for (size_t r = 0; r < HIDDEN; r++) {
                    routed[r] -= shared[t * HIDDEN + r] / (1.f + std::exp(-logit[t]));
                }
                // S8 weights, inputs and rows: 2.5-2.8 % here.
                check(apart(routed, ref) < 0.04, "experts = format formula");
            }
        }
        for (auto *t : {x16, s16, x32, s32, lt, ids, wt, codes, work, out32, out16}) {
            ds4_gpu_tensor_free(t);
        }
    }
    ds4_gpu_tensor_free(tables);
}

// y = W x after Q8_0 became S8 tiles: F32 and BF16 rows, and the gated input of a shared expert.
static void dense(Release &rel) {
    const ds4_agnes_matrix &w = rel.dense;
    for (int i = 0; i < 2; i++) {
        check(ds4_gpu_agnes_pack_dense(rel.span.data(), rel.span.size(), &w), "pack dense");
    }
    for (unsigned rows : {1u, 9u, 300u}) {
        const size_t values = (size_t)rows * w.in;
        auto x = noise(rel, values, 2.f), gate = noise(rel, values, 4.f);
        auto *xt = upload_bf16(x), *gt = upload_bf16(gate), *wide = upload(x);
        auto *codes = tensor(ds4_agnes_codes_bytes(w.in, rows)), *out = tensor((size_t)rows * w.out * 4);
        // A second matrix beside it: its own first tile.
        const ds4_agnes_matrix head = {w.offset, w.in, 128};
        auto *part = tensor((size_t)rows * head.out * 2);
        const ds4_agnes_product both[] = {{out, w}, {part, head}};
        const auto compare = [&](const std::vector<float> &got, const auto &input) {
            for (size_t t = 0; t < rows; t += rows > 9 ? 149 : 4) {
                std::vector<double> want(w.out);
                for (size_t i = 0; i < rel.dense_values.size(); i++) {
                    want[i / w.in] += rel.dense_values[i] * input(t * w.in + i % w.in);
                }
                check(apart({got.begin() + t * w.out, got.begin() + (t + 1) * w.out}, want) < 1.5e-2, "dense = Q8_0 formula");
            }
        };
        check(ds4_gpu_agnes_matmul(out, rel.span.data(), &w, wide, rows), "dense F32");
        compare(download<float>(out, (size_t)rows * w.out), [&](size_t i) { return double(x[i]); });
        check(ds4_gpu_agnes_encode_glu(codes, gt, xt, w.in, rows) &&
                  ds4_gpu_agnes_project(both, 2, DS4_AGNES_BF16, rel.span.data(), codes, rows), "dense BF16");
        compare(download_bf16(out, (size_t)rows * w.out), [&](size_t i) { return x[i] * double(gate[i]) / (1. + std::exp(-double(gate[i]))); });
        const auto all = download_bf16(out, (size_t)rows * w.out), few = download_bf16(part, (size_t)rows * head.out);
        for (size_t i = 0; i < few.size(); i++) {
            check(few[i] == all[i / head.out * w.out + i % head.out], "matrices of one launch");
        }
        for (auto *t : {xt, gt, wide, codes, out, part}) {
            ds4_gpu_tensor_free(t);
        }
    }
}

/* A visit from one row a token, one with a block's output, and the head's,
 * which takes the last rows alone. */
static void hyper_connections(Release &rel, unsigned rows) {
    constexpr float EPS = 1e-6f;
    constexpr unsigned LAST = 2;
    const auto x0 = noise(rel, (size_t)rows * HIDDEN, 3.f);
    auto y = noise(rel, x0.size(), 1.f);
    const auto at = [&](size_t offset) { return rel.span.data() + offset; };
    auto *visit = tensor(ds4_agnes_visit_bytes()), *row = upload(x0), *yt = upload_bf16(y), *inject = tensor(rows * HC * 4);
    auto *x = tensor(x0.size() * 2), *codes = tensor(ds4_agnes_codes_bytes(HIDDEN, rows)), *streams = tensor(ds4_agnes_streams_bytes(rows));
    auto *f32 = tensor((size_t)LAST * WIDTH * 4);
    check(ds4_gpu_agnes_pack_visit(visit, at(rel.visit.norm), at(rel.visit.down), at(rel.visit.inject), at(rel.visit.up)), "pack a visit");
    check(ds4_gpu_agnes_stow(streams, row, DS4_AGNES_ONE, 0, rows), "stow");

    struct token { unsigned t; std::vector<double> s, gate; };
    std::vector<token> tokens;
    for (const unsigned t : {0u, rows / 2, rows - 1}) {
        tokens.push_back({t, std::vector<double>(WIDTH), std::vector<double>(HC)});
        for (size_t i = 0; i < WIDTH; i++) { tokens.back().s[i] = x0[(size_t)t * HIDDEN + i % HIDDEN]; }
    }
    const auto add = [&](token &k) { for (size_t i = 0; i < WIDTH; i++) { k.s[i] += k.gate[i / HIDDEN] * y[(size_t)k.t * HIDDEN + i % HIDDEN]; } };
    for (int pass = 0; pass < 3; pass++) {
        const unsigned first = pass == 2 ? rows - std::min(rows, LAST) : 0;
        if (pass == 1) {                          // S' for a reader, which changes nothing
            check(ds4_gpu_agnes_unfold(f32, streams, yt, inject, rows - 1, 1), "unfold");
        }
        check(ds4_gpu_agnes_visit(streams, pass ? yt : nullptr, inject, x, codes, visit, first, rows - first, EPS), "hyper-connections");
        const auto bf16 = download_bf16(x, (size_t)(rows - first) * HIDDEN), s8 = decode(codes, HIDDEN, rows - first);
        const auto gates = download<float>(inject, rows * HC);
        for (token &k : tokens) {
            if (k.t < first) { continue; }
            if (pass) { add(k); }
            if (pass == 1 && k.t == rows - 1) { check(apart(download<float>(f32, WIDTH), k.s) < 4e-3, "streams"); }
            std::vector<double> n(WIDTH), low(LOW), mixed(HIDDEN);
            for (size_t h = 0; h < HC; h++) {
                double square = 0;
                for (size_t c = 0; c < HIDDEN; c++) { square += std::pow(k.s[h * HIDDEN + c], 2); }
                for (size_t i = h * HIDDEN; i < (h + 1) * HIDDEN; i++) {
                    n[i] = k.s[i] / std::sqrt(square / HIDDEN + EPS) * (1. + rel.value<float>(rel.visit.norm, i));
                }
            }
            const auto dot = [&](size_t matrix, size_t r, const std::vector<double> &v) {
                double sum = 0;
                for (size_t i = 0; i < v.size(); i++) { sum += rel.value<__nv_bfloat16>(matrix, r * v.size() + i) * v[i]; }
                return sum;
            };
            for (size_t r = 0; r < LOW; r++) {
                const double v = dot(rel.visit.down, r, n) / HC;
                low[r] = v / (1. + std::exp(-v));
            }
            for (size_t h = 0; h < HC; h++) { k.gate[h] = 2. / (1. + std::exp(-dot(rel.visit.inject, h, n) / HC)); }
            for (size_t i = 0; i < WIDTH; i++) { mixed[i % HIDDEN] += n[i] / (1. + std::exp(-dot(rel.visit.up, i, low))) / HC; }
            check(apart(slice(bf16, HIDDEN, k.t - first), mixed) < 1.5e-2, "block input");
            check(apart(slice(s8, HIDDEN, k.t - first), mixed) < 2e-2, "block input in S8");
            check(apart(slice(gates, HC, k.t), k.gate) < 1e-2, "injection");
        }
    }
    for (auto *t : {visit, row, yt, inject, x, codes, streams, f32}) {
        ds4_gpu_tensor_free(t);
    }
}

// b = sigmoid(in_b x), log decay = -exp(a_log) softplus(in_a x + bias).
static void gates(Release &rel) {
    enum { ROWS = 5 };
    auto x = noise(rel, (size_t)ROWS * HIDDEN, 2.f);
    auto *xt = upload_bf16(x), *b = tensor(ROWS * VALUE_HEADS * 4), *decay = tensor(ROWS * VALUE_HEADS * 4);
    check(ds4_gpu_agnes_controls(b, decay, xt, rel.span.data(), &rel.gates, ROWS), "gates");
    const auto open = download<float>(b, ROWS * VALUE_HEADS), log_decay = download<float>(decay, open.size());
    for (size_t i = 0; i < open.size(); i++) {
        const size_t head = i % VALUE_HEADS, row = i / VALUE_HEADS * HIDDEN;
        double in[2] = {};
        for (size_t c = 0; c < HIDDEN; c++) {
            in[0] += rel.value<__nv_bfloat16>(rel.gates.in_a, head * HIDDEN + c) * x[row + c];
            in[1] += rel.value<__nv_bfloat16>(rel.gates.in_b, head * HIDDEN + c) * x[row + c];
        }
        const double rate = -std::exp(rel.value<float>(rel.gates.a_log, head)) * std::log1p(std::exp(in[0] + rel.value<float>(rel.gates.dt_bias, head)));
        check(std::fabs(open[i] - 1. / (1. + std::exp(-in[1]))) < 1e-5 && std::fabs(log_decay[i] - rate) < 1e-5 * (1. - rate), "gates = formula");
    }
    for (auto *t : {xt, b, decay}) { ds4_gpu_tensor_free(t); }
}

// Two runs whose lengths do not fill their tiles, against one token at a time.
static void gated_deltanet(Release &rel) {
    enum { ROWS = 63, FIRST = 40, HEAD_AT = 29, KEY = HEAD_AT / (VALUE_HEADS / KEY_HEADS) };
    constexpr double EPS = 1e-6;
    auto qkv = noise(rel, (size_t)ROWS * QKV, 3.f), z = noise(rel, (size_t)ROWS * OUT, 3.f);
    const auto past = noise(rel, QKV * TAPS, 3.f), start = noise(rel, (size_t)VALUE_HEADS * KEYS * COLS, 1.f);
    std::vector<float> b(ROWS * VALUE_HEADS), log_decay(b.size());
    for (size_t i = 0; i < b.size(); i++) {
        b[i] = 0.5f + 0.5f * rel.unit();
        log_decay[i] = -0.1f * std::fabs(rel.unit());
    }

    auto *state = upload(start), *tail = upload(past), *qt = upload_bf16(qkv), *zt = upload_bf16(z), *bt = upload(b), *dt = upload(log_decay);
    auto *out = tensor(ds4_agnes_codes_bytes(OUT, ROWS));
    const auto run = [&](ds4_gpu_tensor *to, uint32_t first, uint32_t rows, ds4_agnes_state then) {
        const ds4_agnes_run part = {first, rows, first};
        check(ds4_gpu_agnes_gdn(to, state, tail, qt, zt, bt, dt, rel.span.data(), rel.conv, rel.head_norm, &part, EPS, then), "Gated DeltaNet");
    };
    run(out, 0, FIRST, DS4_AGNES_ADVANCE);
    // Rows that only look give the output, and the state advances without it.
    run(out, FIRST, ROWS - FIRST, DS4_AGNES_LOOK);
    const uint64_t behind = (uint64_t)FIRST * VALUE_HEADS * sizeof(float);
    auto *left = ds4_gpu_tensor_view(qt, (uint64_t)FIRST * QKV * sizeof(__nv_bfloat16), (uint64_t)(ROWS - FIRST) * QKV * sizeof(__nv_bfloat16));
    auto *gate = ds4_gpu_tensor_view(bt, behind, ds4_gpu_tensor_bytes(bt) - behind), *decays = ds4_gpu_tensor_view(dt, behind, ds4_gpu_tensor_bytes(dt) - behind);
    auto *other = upload(start), *other_tail = upload(past);
    const ds4_agnes_recurrence blocks[2] = {{other, other_tail, left, gate, decays, rel.conv}, {state, tail, left, gate, decays, rel.conv}};
    check(ds4_gpu_agnes_advance(blocks, 2, rel.span.data(), ROWS - FIRST), "states of two blocks");
    // The first of them, from another past, as on its own.
    auto *alone = upload(start), *alone_tail = upload(past), *spare = tensor(ds4_agnes_codes_bytes(OUT, ROWS));
    const ds4_agnes_run rest = {FIRST, ROWS - FIRST, FIRST};
    check(ds4_gpu_agnes_gdn(spare, alone, alone_tail, qt, zt, bt, dt, rel.span.data(), rel.conv, rel.head_norm, &rest, EPS, DS4_AGNES_ADVANCE) &&
          download<float>(alone, start.size()) == download<float>(other, start.size()) &&
          download<float>(alone_tail, past.size()) == download<float>(other_tail, past.size()), "a block among others");
    for (auto *t : {left, gate, decays, other, other_tail, alone, alone_tail, spare}) { ds4_gpu_tensor_free(t); }
    const auto got = decode(out, OUT, ROWS);

    std::vector<double> s(start.begin() + HEAD_AT * KEYS * COLS, start.begin() + (HEAD_AT + 1) * KEYS * COLS);
    const auto channel = [&](int t, size_t c) {
        double v = 0;
        for (int j = 0; j < TAPS; j++) {
            const int row = t - TAPS + 1 + j;
            v += rel.value<__nv_bfloat16>(rel.conv, c * TAPS + j) * (row < 0 ? past[c * TAPS + TAPS + row] : qkv[(size_t)row * QKV + c]);
        }
        return v / (1. + std::exp(-v));
    };
    for (int t = 0; t < ROWS; t++) {
        double q[KEYS], k[KEYS], qq = 0, kk = 0, square = 0;
        std::vector<double> o(COLS), want(COLS);
        for (size_t i = 0; i < KEYS; i++) {
            q[i] = channel(t, KEY * KEYS + i);
            k[i] = channel(t, KEY_HEADS * KEYS + KEY * KEYS + i);
            qq += q[i] * q[i];
            kk += k[i] * k[i];
        }
        const size_t gate = t * VALUE_HEADS + HEAD_AT;
        for (size_t c = 0; c < COLS; c++) {
            const double v = channel(t, 2 * KEY_HEADS * KEYS + HEAD_AT * COLS + c), decay = std::exp(log_decay[gate]);
            double seen = 0;
            for (size_t i = 0; i < KEYS; i++) {
                seen += decay * s[i * COLS + c] * k[i] / std::sqrt(kk + EPS);
            }
            for (size_t i = 0; i < KEYS; i++) {
                s[i * COLS + c] = decay * s[i * COLS + c] + k[i] / std::sqrt(kk + EPS) * b[gate] * (v - seen);
                o[c] += s[i * COLS + c] * q[i] / std::sqrt((qq + EPS) * KEYS);
            }
            square += o[c] * o[c];
        }
        const size_t at = (size_t)t * OUT + HEAD_AT * COLS;
        for (size_t c = 0; c < COLS; c++) {
            want[c] = o[c] / std::sqrt(square / COLS + EPS) * rel.value<float>(rel.head_norm, c) / (1. + std::exp(-z[at + c]));
        }
        check(apart({got.begin() + at, got.begin() + at + COLS}, want) < 2.5e-2, "recurrence = one token at a time");
    }
    const auto end = download<float>(state, start.size());
    check(apart({end.begin() + HEAD_AT * KEYS * COLS, end.begin() + (HEAD_AT + 1) * KEYS * COLS}, s) < 2e-3, "recurrent state");
    const auto kept = download<float>(tail, past.size());
    for (size_t i = 0; i < kept.size(); i++) {
        check(kept[i] == qkv[(ROWS - TAPS + i % TAPS) * QKV + i / TAPS], "convolution tail");
    }
    for (auto *t : {state, tail, qt, zt, bt, dt, out}) { ds4_gpu_tensor_free(t); }
}

// A first call of `most` rows, then some that leave blocks open, of more and fewer rows than split their slots.
static void sparse_attention(Release &rel, bool image, unsigned most) {
    enum { PICKS = 512, INDEX = 640, INDEX_DIM = 128, KV_DIM = 512, DIM = 256, PAIRS = 32, LONE = 1000 };
    constexpr double EPS = 1e-6, BASE = 1e4;
    const unsigned calls[] = {most, 1, 5, 4};
    const int CAP = int(most) + 10, BLOCKS = CAP / 4;

    // Every index query points one way, in channels no rotation moves, and so do 512 blocks; the others point away.
    std::vector<int> order(BLOCKS);
    for (int b = 0; b < BLOCKS; b++) { order[b] = b; }
    for (int b = 0; b < BLOCKS; b++) { std::swap(order[b], order[rel.rnd() % BLOCKS]); }
    std::vector<char> near(BLOCKS);
    for (int b = 0, n = 0; n < PICKS; b++) {
        if (order[b] < int(calls[0] / 4)) { near[order[b]] = 1, n++; }
    }
    auto index = noise(rel, (size_t)CAP * INDEX, 0.3f);
    const auto way = noise(rel, INDEX_DIM, 1.f);
    for (size_t i = 0; i < index.size(); i++) {
        const size_t d = i % INDEX_DIM, t = i / INDEX;
        const bool away = i % INDEX >= 4 * INDEX_DIM && !near[t / 4];
        if (d >= 2 * PAIRS) { index[i] += away ? -way[d] : way[d]; }
    }
    auto q = noise(rel, (size_t)CAP * 2 * OUT, 2.f), k = noise(rel, (size_t)CAP * KV_DIM, 2.f), v = noise(rel, (size_t)CAP * KV_DIM, 0.3f);
    std::vector<int32_t> axes(CAP * 3);
    for (int t = 0; t < CAP; t++) { axes[3 * t] = t, axes[3 * t + 1] = t / 3, axes[3 * t + 2] = t % 7; }

    const ds4_agnes_history h = {tensor(CAP * KV_DIM), tensor(CAP * KV_DIM), tensor(CAP * 4), tensor(BLOCKS * INDEX_DIM),
                                 tensor(BLOCKS * 4), tensor(4 * INDEX_DIM * 4), unsigned(CAP)};
    auto *places = upload(axes);
    const ds4_agnes_rope rope = {image ? places : nullptr, BASE, 1.f, unsigned(CAP)};
    const ds4_agnes_projections p = {upload_bf16(index), upload_bf16(q), upload_bf16(k), upload_bf16(v)};
    auto *out = tensor(ds4_agnes_codes_bytes(OUT, CAP)), *out_of = tensor(ds4_agnes_codes_bytes(OUT, 16));
    unsigned at = 0;
    for (const unsigned rows : calls) {
        const ds4_agnes_run run = {at, rows, at};
        if (at) {                                 // rows that are not kept: of other tokens
            const ds4_agnes_run gone = {0, std::min(rows + 2, unsigned(CAP) - at), at};
            check(ds4_gpu_agnes_attend(out_of, &h, &p, rel.span.data(), &rel.norms, &rope, &gone, EPS, DS4_AGNES_LOOK), "rejected rows");
        }
        const bool kept = rows == 5;              // a trial whose rows all are
        check(ds4_gpu_agnes_attend(out, &h, &p, rel.span.data(), &rel.norms, &rope, &run, EPS, kept ? DS4_AGNES_LOOK : DS4_AGNES_ADVANCE) &&
                  (!kept || ds4_gpu_agnes_open(&h, p.index, &run)), "sparse attention");
        at += rows;
    }
    const auto got = decode(out, OUT, CAP);

    // RMS norm, its weight, rotation of 32 pairs.
    const auto settled = [&](const std::vector<double> &x, size_t weight, int token) {
        std::vector<double> y(x);
        double square = 0;
        for (const double a : x) { square += a * a; }
        for (size_t i = 0; i < y.size(); i++) { y[i] *= (1 + rel.value<float>(weight, i)) / std::sqrt(square / x.size() + EPS); }
        for (size_t i = 0; i < PAIRS; i++) {
            const double angle = (image ? axes[token * 3 + i % 3] : token) * std::pow(BASE, -double(i) / PAIRS), a = y[i], b = y[i + PAIRS];
            y[i] = a * std::cos(angle) - b * std::sin(angle);
            y[i + PAIRS] = b * std::cos(angle) + a * std::sin(angle);
        }
        return y;
    };
    const auto codes = download<int8_t>(h.keys, BLOCKS * INDEX_DIM);
    const auto scales = download<float>(h.scales, BLOCKS);
    for (const int b : {0, int(calls[0] / 4), BLOCKS - 1}) {    // the second over two calls
        std::vector<double> mean(INDEX_DIM);
        std::vector<float> key(INDEX_DIM);
        for (size_t d = 0; d < INDEX_DIM; d++) {
            for (int j = 0; j < 4; j++) { mean[d] += index[(size_t)(b * 4 + j) * INDEX + 4 * INDEX_DIM + d] / 4.; }
            key[d] = codes[b * INDEX_DIM + d] * scales[b];
        }
        check(apart(key, settled(mean, rel.norms.index_k, b * 4)) < 1e-2, "index keys");
    }

    const auto exps = download<int8_t>(h.exps, CAP * 4);
    const auto kc = download<uint8_t>(h.k, CAP * KV_DIM), vc = download<uint8_t>(h.v, CAP * KV_DIM);
    const auto kept = [&](const std::vector<uint8_t> &c, int side, int token, int head, int d) {
        return std::ldexp(e4m3(c[((size_t)token * 2 + head) * DIM + d]), exps[token * 4 + side * 2 + head]);
    };
    for (const int token : {3, CAP - 1}) {
        const size_t row = (size_t)token * KV_DIM + DIM;
        std::vector<float> key(DIM);
        for (int d = 0; d < DIM; d++) { key[d] = float(kept(kc, 0, token, 1, d)); }
        check(apart(key, settled({k.begin() + row, k.begin() + row + DIM}, rel.norms.k, token)) < 4e-2, "K rows");
    }

    for (const int t : {int(LONE), int(calls[0]) - 1, int(calls[0]), int(calls[0]) + 3, CAP - 2}) {
        std::vector<int> tokens;
        for (int j = 0; j <= t; j++) {
            if (t == LONE || j / 4 == (t + 1) / 4 || near[j / 4]) { tokens.push_back(j); }
        }
        for (const int head : {0, 11, 12, 23}) {
            const size_t row = ((size_t)t * (OUT / DIM) + head) * 2 * DIM;    // a head's query, then its gate
            const auto ask = settled({q.begin() + row, q.begin() + row + DIM}, rel.norms.q, t);
            std::vector<double> score, o(DIM);
            double most = -INFINITY, sum = 0;
            for (const int j : tokens) {
                double dot = 0;
                for (int d = 0; d < DIM; d++) { dot += ask[d] * kept(kc, 0, j, head / 12, d); }
                score.push_back(dot / std::sqrt(double(DIM)));
                most = std::max(most, score.back());
            }
            for (size_t i = 0; i < tokens.size(); i++) {
                const double p = std::exp(score[i] - most);
                sum += p;
                for (int d = 0; d < DIM; d++) { o[d] += p * kept(vc, 1, tokens[i], head / 12, d); }
            }
            for (int d = 0; d < DIM; d++) { o[d] /= sum * (1 + std::exp(-double(q[row + DIM + d]))); }
            const size_t out = ((size_t)t * (OUT / DIM) + head) * DIM;
            check(apart({got.begin() + out, got.begin() + out + DIM}, o) < 2e-2, "attention over picked blocks");
        }
    }
    for (const auto *t : {p.index, p.q, p.k, p.v}) { ds4_gpu_tensor_free(const_cast<ds4_gpu_tensor *>(t)); }
    for (auto *t : {h.k, h.v, h.exps, h.keys, h.scales, h.open, places, out, out_of}) { ds4_gpu_tensor_free(t); }
}

// The sixteen largest of each row, in order.
static void candidates(Release &rel) {
    enum { VOCAB = 248320, ROWS = 3, TOP = DS4_AGNES_DRAFT_TOP };
    const auto logits = noise(rel, (size_t)ROWS * VOCAB, 20.f);
    auto *lt = upload(logits), *ids = tensor(ROWS * TOP * 4), *values = tensor(ROWS * TOP * 4);
    check(ds4_gpu_agnes_candidates(ids, values, lt, VOCAB, 1, ROWS - 1), "candidates");
    const auto got = download<int32_t>(ids, (ROWS - 1) * TOP);
    const auto of = download<float>(values, got.size());
    for (size_t r = 0; r + 1 < ROWS; r++) {
        const float *row = logits.data() + (r + 1) * VOCAB;
        std::vector<int32_t> order(VOCAB);
        for (int32_t i = 0; i < VOCAB; i++) { order[i] = i; }
        std::partial_sort(order.begin(), order.begin() + TOP, order.end(), [&](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        for (size_t k = 0; k < TOP; k++) { check(got[r * TOP + k] == order[k] && of[r * TOP + k] == row[order[k]], "candidates = sorted"); }
    }
    for (auto *t : {lt, ids, values}) { ds4_gpu_tensor_free(t); }
}

/* What a token leaves for the drafter, and a block of its rows over a full
 * window and over five tokens. */
static void drafter(Release &rel) {
    enum { LAYERS = DS4_AGNES_DRAFT_LAYERS, ROWS = DS4_AGNES_DRAFT_ROWS, TAPPED = 9, IN = DS4_AGNES_TAPS * HIDDEN, KV = 1024, HEADS = 32, SIZE = 128,
           POS = 2300, WINDOW = DS4_AGNES_DRAFT_WINDOW, CAP = DS4_AGNES_DRAFT_CAP, GATED = 7680, GROUPS = HIDDEN / 16, RANK = DS4_AGNES_DRAFT_RANK };
    using rows_of = std::vector<std::vector<double>>;
    constexpr double EPS = 1e-6;
    const ds4_agnes_drafter &w = rel.draft;
    ds4_agnes_drafter on = w;
    on.map = rel.span.data();
    for (const auto *m : {&w.context, &w.kv, &w.layer[0].o, &w.layer[0].up, &w.layer[0].down}) {
        check(ds4_gpu_agnes_pack_dense(rel.span.data(), rel.span.size(), m), "pack the drafter");
    }
    const auto norm = [&](std::vector<double> v, size_t weight) {
        double square = 0;
        for (const double a : v) { square += a * a; }
        for (size_t i = 0; i < v.size(); i++) { v[i] *= rel.value<float>(weight, i) / std::sqrt(square / v.size() + EPS); }
        return v;
    };
    const auto turn = [&](const std::vector<double> &row, size_t head, size_t weight, int token) {
        auto v = norm({row.begin() + head * SIZE, row.begin() + (head + 1) * SIZE}, weight);
        for (size_t i = 0; i < SIZE / 2; i++) {
            const double angle = token * std::pow(1e4, -double(i) / (SIZE / 2)), a = v[i], b = v[i + SIZE / 2];
            v[i] = a * std::cos(angle) - b * std::sin(angle);
            v[i + SIZE / 2] = b * std::cos(angle) + a * std::sin(angle);
        }
        return v;
    };

    // Streams with a block's output to come, five blocks apart.
    auto *streams = tensor(ds4_agnes_streams_bytes(TAPPED)), *taps = tensor(ds4_agnes_codes_bytes(IN, TAPPED));
    auto *projected = tensor(ds4_agnes_draft_kv_bytes(TAPPED)), *room = tensor(ds4_agnes_draft_rows_room(TAPPED));
    rows_of seen(TAPPED, std::vector<double>(IN));
    for (unsigned k = 0; k < DS4_AGNES_TAPS; k++) {
        const auto s = noise(rel, (size_t)TAPPED * WIDTH, 3.f), by = noise(rel, TAPPED * HC, 1.f);
        auto y = noise(rel, (size_t)TAPPED * HIDDEN, 2.f);
        auto *st = upload(s), *yt = upload_bf16(y), *it = upload(by);
        check(ds4_gpu_agnes_stow(streams, st, DS4_AGNES_FOUR, 0, TAPPED) && ds4_gpu_agnes_tap(taps, streams, yt, it, k, 1, TAPPED - 1), "tap");
        for (size_t t = 1; t < TAPPED; t++) {
            for (size_t i = 0; i < WIDTH; i++) { seen[t - 1][k * HIDDEN + i % HIDDEN] += (s[t * WIDTH + i] + by[t * HC + i / HIDDEN] * y[t * HIDDEN + i % HIDDEN]) / HC; }
        }
        for (auto *t : {st, yt, it}) { ds4_gpu_tensor_free(t); }
    }
    const auto codes = decode(taps, IN, TAPPED - 1);
    check(ds4_gpu_agnes_draft_kv(projected, room, taps, &on, TAPPED - 1), "drafter's keys and values");
    const auto kv = download_bf16(projected, (size_t)(TAPPED - 1) * LAYERS * 2 * KV);
    for (const size_t t : {0, TAPPED - 2}) {
        check(apart(slice(codes, IN, t), seen[t]) < 1e-2, "tap = mean of the streams");
        check(apart(slice(kv, LAYERS * 2 * KV, t), rel.times(w.kv, norm(rel.times(w.context, seen[t].data()), w.context_norm).data())) < 3e-2, "keys and values of a token");
    }

    // Values of two tokens outweigh the rest: the last one that no row sees, and the first that only row 0 does.
    enum { ROW = LAYERS * 2 * KV, CALL = 500 };
    auto past = noise(rel, (size_t)POS * ROW, 1.f);
    for (const int t : {POS - WINDOW, POS - WINDOW + 1}) {
        for (size_t i = 0; i < ROW; i++) { past[(size_t)t * ROW + i] *= i / KV % 2 ? 4000.f : 1.f; }
    }
    auto *past_at = upload_bf16(past), *ring = tensor(ds4_agnes_draft_kv_bytes(CAP));
    check(ds4_gpu_tensor_fill_f32(ring, 0.f, ds4_agnes_draft_kv_bytes(CAP) / 4), "clear the ring");
    for (uint32_t t = 0; t < POS; t += CALL) {
        const ds4_agnes_run run = {t, std::min<uint32_t>(CALL, POS - t), t};
        check(ds4_gpu_agnes_remember(ring, past_at, &on, &run), "ring");
    }
    auto pair = noise(rel, 2 * HIDDEN, 16.f);   // above what a layer adds, or errors of S8 would grow from layer to layer
    auto *pair_at = upload_bf16(pair), *out = tensor(ds4_agnes_codes_bytes(HIDDEN, ROWS)), *selector = tensor(ROWS * RANK * 4), *scratch = tensor(DS4_AGNES_DRAFT_ROOM);
    for (const int from : {0, POS - 5}) {
        check(ds4_gpu_agnes_draft(out, selector, scratch, ring, pair_at, &on, from, POS), "draft");
        rows_of h(ROWS), x(ROWS), dyn(ROWS), o(ROWS);
        const auto mixed = [&](const rows_of &v, size_t taps_at, size_t side) {
            rows_of y(ROWS, std::vector<double>(HIDDEN));
            for (size_t r = 0; r < ROWS; r++) {
                for (size_t i = 0; i < 2 * HIDDEN && i / HIDDEN <= r; i++) {
                    const size_t tap = i / HIDDEN, c = i % HIDDEN;
                    y[r][c] += (rel.value<float>(taps_at, (side * 2 + tap) * HIDDEN + c) + dyn[r][(side * 2 + tap) * GROUPS + c / 16]) * v[r - tap][c];
                }
            }
            return y;
        };
        for (size_t r = 0; r < ROWS; r++) { h[r].assign(pair.begin() + (r ? HIDDEN : 0), pair.begin() + (r ? 2 : 1) * HIDDEN); }
        for (size_t l = 0; l < LAYERS; l++) {
            const auto &layer = w.layer[l];
            for (size_t r = 0; r < ROWS; r++) { dyn[r] = rel.times(layer.mix[0], (x[r] = norm(h[r], layer.norm[0])).data()); }
            auto in = mixed(x, layer.taps[0], 0);
            rows_of own(ROWS);
            for (size_t r = 0; r < ROWS; r++) { own[r] = rel.times(w.kv, in[r].data(), l * 2 * KV, 2 * KV); }
            for (size_t r = 0; r < ROWS; r++) {
                const auto q = rel.times(layer.q, in[r].data());
                const int first = std::max<int>(from, POS + int(r) - (WINDOW - 1));
                std::vector<double> heads(HEADS * SIZE);
                for (size_t kh = 0; kh < KV / SIZE; kh++) {
                    rows_of keys, values;
                    for (int t = first; t < POS + ROWS; t++) {
                        const float *at = past.data() + (size_t)t * ROW + l * 2 * KV;
                        const auto pairs = t < POS ? std::vector<double>(at, at + 2 * KV) : own[t - POS];
                        keys.push_back(turn(pairs, kh, layer.k_norm, t));
                        values.push_back({pairs.begin() + KV + kh * SIZE, pairs.begin() + KV + (kh + 1) * SIZE});
                    }
                    for (size_t head = kh * 4; head < kh * 4 + 4; head++) {
                        const auto ask = turn(q, head, layer.q_norm, POS + int(r));
                        double sum = 0;
                        for (size_t t = 0; t < keys.size(); t++) {
                            double dot = 0;
                            for (size_t d = 0; d < SIZE; d++) { dot += ask[d] * keys[t][d]; }
                            const double p = std::exp(dot / std::sqrt(double(SIZE)));
                            sum += p;
                            for (size_t d = 0; d < SIZE; d++) { heads[head * SIZE + d] += p * values[t][d]; }
                        }
                        for (size_t d = 0; d < SIZE; d++) { heads[head * SIZE + d] /= sum; }
                    }
                }
                o[r] = rel.times(layer.o, heads.data());
            }
            in = mixed(o, layer.taps[0], 1);
            for (size_t r = 0; r < ROWS; r++) {
                for (size_t c = 0; c < HIDDEN; c++) { h[r][c] += in[r][c]; }
                dyn[r] = rel.times(layer.mix[1], (x[r] = norm(h[r], layer.norm[1])).data());
            }
            in = mixed(x, layer.taps[1], 0);
            for (size_t r = 0; r < ROWS; r++) {
                auto gate = rel.times(layer.gate, in[r].data());
                const auto up = rel.times(layer.up, in[r].data());
                for (size_t i = 0; i < GATED; i++) { gate[i] *= up[i] / (1. + std::exp(-gate[i])); }
                o[r] = rel.times(layer.down, gate.data());
            }
            in = mixed(o, layer.taps[1], 1);
            for (size_t r = 0; r < ROWS; r++) {
                for (size_t c = 0; c < HIDDEN; c++) { h[r][c] += in[r][c]; }
            }
        }
        const auto got = decode(out, HIDDEN, ROWS), chosen = download<float>(selector, ROWS * RANK);
        for (size_t r = 0; r < ROWS; r++) {
            const auto want = norm(h[r], w.norm);
            check(apart(slice(got, HIDDEN, r), want) < 4.5e-2, "a drafted row");
            check(apart(slice(chosen, RANK, r), rel.times(w.selector, want.data())) < 4.5e-2, "selector's row");
        }
    }
    for (auto *t : {streams, taps, projected, room, past_at, ring, pair_at, out, selector, scratch}) { ds4_gpu_tensor_free(t); }
}

static void kv_rows(uint32_t seed) {
    enum { CAP = 512, FIRST = 500, KV_DIM = 512, QUERY = 24 * 256, SELECTED = 300 };
    auto rnd = [&] { return (seed = seed * 1664525u + 1013904223u) >> 8; };
    auto unit = [&] { return float(int(rnd() % 4001) - 2000) / 2000.f; };

    // Key peaks of 2^-2..2^2 and value peaks of 2^-20..2^19, in two calls.
    const auto peak = [](size_t side, size_t i) { return side ? int(i / 256 % 40) - 20 : int(i / 256 % 5) - 2; };
    std::vector<float> source[2];
    for (size_t side = 0; side < 2; side++) {
        source[side].resize(CAP * KV_DIM);
        for (size_t i = 0; i < source[side].size(); i++) {
            source[side][i] = std::ldexp(unit(), peak(side, i));
        }
    }
    ds4_agnes_history kv = {};
    kv.k = tensor(CAP * KV_DIM);
    kv.v = tensor(CAP * KV_DIM);
    kv.exps = tensor(CAP * 4);
    kv.cap = CAP;
    for (size_t at : {0, int(FIRST)}) {
        const size_t rows = at ? CAP - FIRST : FIRST;
        ds4_gpu_tensor *part[2];
        for (int i = 0; i < 2; i++) {
            part[i] = upload(std::vector<float>(source[i].begin() + at * KV_DIM, source[i].begin() + (at + rows) * KV_DIM));
        }
        check(ds4_gpu_agnes_store_kv(&kv, part[0], part[1], rows, at), "store K/V");
        ds4_gpu_tensor_free(part[0]);
        ds4_gpu_tensor_free(part[1]);
    }

    const auto exps = download<int8_t>(kv.exps, CAP * 4);
    ds4_gpu_tensor *f32[2];
    for (size_t i = 0; i < 2; i++) {
        const auto codes = download<uint8_t>(i ? kv.v : kv.k, CAP * KV_DIM);
        std::vector<float> decoded(codes.size());
        for (size_t j = 0; j < codes.size(); j++) {
            const size_t row = j / KV_DIM, head = j / 256 % 2;
            decoded[j] = float(std::ldexp(e4m3(codes[j]), exps[row * 4 + i * 2 + head]));
            const double step = std::ldexp(1., peak(i, j) - 16);
            check(std::fabs(decoded[j] - source[i][j]) <= std::fabs(source[i][j]) / 16 + step, "E4M3 rounding");
        }
        f32[i] = upload(decoded);
    }

    for (unsigned rows : {1u, 8u, 64u}) {
        std::vector<float> q((size_t)rows * QUERY), gate(q.size());
        std::vector<int> selected((size_t)rows * SELECTED, -1);
        std::vector<uint32_t> counts(rows);
        for (size_t i = 0; i < q.size(); i++) {
            q[i] = unit();
            gate[i] = unit();
        }
        for (unsigned r = 0; r < rows; r++) {
            counts[r] = SELECTED - r * 4 - r % 3;
            for (unsigned s = 0; s < counts[r]; s++) {
                selected[r * SELECTED + s] = int((s * 7 + r) % CAP);
            }
        }
        auto *qt = upload(q), *gt = upload(gate), *st = upload(selected), *ct = upload(counts);
        auto *scores = tensor((size_t)rows * 24 * SELECTED * 4), *got = tensor(q.size() * 4), *want = tensor(q.size() * 4);
        check(ds4_gpu_agnes_attention(got, scores, qt, gt, &kv, st, ct, rows, SELECTED), "FP8 attention");
        check(ds4_gpu_qwen4exp_qsa_attention_tensor(want, scores, qt, gt, f32[0], f32[1], st, ct, rows, 24, 2, 256,
                                                    SELECTED, CAP),
              "F32 attention");
        const auto a = download<float>(got, q.size()), b = download<float>(want, q.size());
        for (size_t head = 0; head < q.size(); head += 256) {
            check(std::equal(a.begin() + head, a.begin() + head + 256, b.begin() + head), "FP8 rows = their F32 values");
        }
        for (auto *t : {qt, gt, st, ct, scores, got, want}) {
            ds4_gpu_tensor_free(t);
        }
    }
    for (auto *t : {kv.k, kv.v, kv.exps, f32[0], f32[1]}) {
        ds4_gpu_tensor_free(t);
    }
}

int main() {
    // The experts live in a host buffer; copy it like a resident model.
    setenv("DS4_CUDA_COPY_MODEL", "1", 1);
    check(ds4_gpu_init(), "CUDA init");
    Release rel;
    experts(rel);
    dense(rel);
    for (const unsigned rows : {1u, 8u, 600u}) { hyper_connections(rel, rows); }
    gates(rel);
    gated_deltanet(rel);
    sparse_attention(rel, false, 2590);
    sparse_attention(rel, true, 2590);
    sparse_attention(rel, false, 17990);          // more blocks than a row keeps scores of
    kv_rows(rel.seed);
    candidates(rel);
    drafter(rel);
    ds4_gpu_cleanup();
    std::puts("Agnes: ok");
    return 0;
}
