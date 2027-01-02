// Agnes-3.1-Pro's kernels: HSS4 version 3 experts and repacked Q8_0 matrices
// against their formats in FP64, hyper-connections and Gated DeltaNet against
// their formulas in FP64, and FP8 K/V rows against the F32 attention over the
// values they decode to.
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
    ds4_agnes_visit visit;
    size_t conv, head_norm;
    ds4_agnes_matrix dense = {0, 640, 384};
    std::vector<double> dense_values;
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

        // Q8_0: an FP16 scale and 32 codes a block.
        dense.offset = span.size();
        for (size_t i = 0; i < (size_t)dense.in * dense.out / 32; i++) {
            const __half scale = __float2half(0.002f + 0.001f * unit());
            const auto *at = (const uint8_t *)&scale;
            span.insert(span.end(), at, at + sizeof(scale));
            for (int j = 0; j < 32; j++) {
                const int8_t code = (int8_t)(127 * unit());
                span.push_back((uint8_t)code);
                dense_values.push_back(double(__half2float(scale)) * code);
            }
        }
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

// y[t] = sum of ten experts' rows + sigmoid(gate[t]) * shared[t].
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

    const uint32_t input_seed = rel.seed;
    std::vector<float> first;
    for (unsigned n : {1u, 2u, 63u, 64u, 70u}) {
        rel.seed = input_seed;
        const unsigned rows = n * USED;
        std::vector<float> x((size_t)n * HIDDEN), shared(x.size()), gate(n), weights(rows);
        std::vector<int> route(rows);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = float(int(rel.rnd() % 4001) - 2000) / 1000.f;
            shared[i] = float(int(i % 2001) - 1000) / 50.f;
        }
        for (unsigned t = 0; t < n; t++) {
            gate[t] = float(t % 7) - 3.f;
        }
        for (unsigned i = 0; i < rows; i++) {
            route[i] = int((i / USED + i) % EXPERTS);
            weights[i] = 0.02f + 0.01f * float(i % 17);
        }
        auto *xt = upload(x), *ids = upload(route), *wt = upload(weights), *st = upload(shared), *gt = upload(gate);
        auto *work = tensor((size_t)n * DS4_AGNES_ROWS_BYTES), *out = tensor(x.size() * 4);
        const ds4_agnes_experts w = {0, rel.experts, tables};
        check(ds4_gpu_agnes_experts(work, xt, ids, wt, rel.span.data(), &w, n), "experts");
        check(ds4_gpu_agnes_sum(out, work, st, gt, DS4_AGNES_F32, n), "sum");
        std::vector<float> got(x.size());
        check(ds4_gpu_tensor_read(out, 0, got.data(), got.size() * 4), "read");

        // More rows an expert must not change the first token's.
        if (n == 1) {
            first = got;
        } else {
            check(!std::memcmp(first.data(), got.data(), first.size() * 4), "batch boundaries");
        }
        for (unsigned t = 0; t < n; t += n > 2 ? 23 : 1) {
            const std::vector<double> in(x.begin() + t * HIDDEN, x.begin() + (t + 1) * HIDDEN);
            std::vector<double> ref(HIDDEN);
            for (unsigned i = t * USED; i < (t + 1) * USED; i++) {
                std::vector<double> act(FF);
                for (size_t r = 0; r < FF; r++) {
                    const double g = rel.dot(route[i], 0, r, in);
                    act[r] = g / (1. + std::exp(-g)) * rel.dot(route[i], 1, r, in);
                }
                for (size_t r = 0; r < HIDDEN; r++) {
                    ref[r] += weights[i] * rel.dot(route[i], 2, r, act);
                }
            }
            double err = 0, norm = 0;
            for (size_t r = 0; r < HIDDEN; r++) {
                const double always = shared[t * HIDDEN + r] / (1. + std::exp(-gate[t]));
                err += std::pow(got[t * HIDDEN + r] - always - ref[r], 2);
                norm += ref[r] * ref[r];
            }
            // S8 weights, inputs and rows: 2.5-2.8 % here.
            check(err <= 0.04 * 0.04 * norm, "experts = format formula");
        }
        for (auto *t : {xt, ids, wt, st, gt, work, out}) {
            ds4_gpu_tensor_free(t);
        }
    }
    ds4_gpu_tensor_free(tables);
}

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
                  ds4_gpu_agnes_project(out, DS4_AGNES_BF16, rel.span.data(), &w, codes, rows), "dense BF16");
        compare(download_bf16(out, (size_t)rows * w.out), [&](size_t i) { return x[i] * double(gate[i]) / (1. + std::exp(-double(gate[i]))); });
        for (auto *t : {xt, gt, wide, codes, out}) {
            ds4_gpu_tensor_free(t);
        }
    }
}

// A first visit from F32 rows, then one from the FP16 streams it left, with a block's output.
static void hyper_connections(Release &rel) {
    enum { ROWS = 70, FROM = 3, T = 69 };
    constexpr float EPS = 1e-6f;
    const auto x0 = noise(rel, (size_t)ROWS * HIDDEN, 3.f);
    auto y = noise(rel, x0.size(), 1.f);
    auto *row = upload(x0), *yt = upload_bf16(y), *inject = tensor(ROWS * HC * 4), *x = tensor(x0.size() * 4);
    auto *x16 = tensor(x0.size() * 2), *state = tensor((size_t)ROWS * WIDTH * 2), *f32 = tensor((size_t)ROWS * WIDTH * 4);
    std::vector<double> streams(WIDTH), gate(HC, 0.);
    for (size_t i = 0; i < WIDTH; i++) {
        streams[i] = x0[(size_t)T * HIDDEN + i % HIDDEN];
    }

    for (int pass = 0; pass < 2; pass++) {
        const unsigned first = pass ? FROM : 0;
        check(ds4_gpu_agnes_hc(state, row, pass ? DS4_AGNES_STATE : DS4_AGNES_F32_ROW, pass ? yt : nullptr, inject, x, x16,
                               rel.span.data(), &rel.visit, first, ROWS - first, EPS), "hyper-connections");
        std::vector<double> n(WIDTH), low(LOW), mixed(HIDDEN);
        for (size_t h = 0; h < HC; h++) {
            double square = 0;
            for (size_t c = 0; c < HIDDEN; c++) {
                double &v = streams[h * HIDDEN + c];
                v += pass ? gate[h] * y[(size_t)T * HIDDEN + c] : 0.;
                square += v * v;
            }
            for (size_t c = 0; c < HIDDEN; c++) {
                const size_t i = h * HIDDEN + c;
                n[i] = streams[i] / std::sqrt(square / HIDDEN + EPS) * (1. + rel.value<float>(rel.visit.norm, i));
            }
        }
        const auto dot = [&](size_t at, size_t r, const std::vector<double> &v) {
            double sum = 0;
            for (size_t i = 0; i < v.size(); i++) {
                sum += rel.value<__nv_bfloat16>(at, r * v.size() + i) * v[i];
            }
            return sum;
        };
        for (size_t r = 0; r < LOW; r++) {
            const double v = dot(rel.visit.down, r, n) / HC;
            low[r] = v / (1. + std::exp(-v));
        }
        for (size_t h = 0; h < HC; h++) {
            gate[h] = 2. / (1. + std::exp(-dot(rel.visit.inject, h, n) / HC));
        }
        for (size_t i = 0; i < WIDTH; i++) {
            mixed[i % HIDDEN] += n[i] / (1. + std::exp(-dot(rel.visit.up, i, low))) / HC;
        }

        const auto all = download<float>(x, (size_t)(ROWS - first) * HIDDEN), gates = download<float>(inject, ROWS * HC);
        const auto narrow = download<__nv_bfloat16>(x16, all.size());
        const size_t at = (size_t)(T - first) * HIDDEN;
        check(apart({all.begin() + at, all.begin() + at + HIDDEN}, mixed) < 4e-3, "block input");
        check(apart({gates.begin() + T * HC, gates.end()}, gate) < 4e-3, "injection");
        for (size_t i = at; i < at + HIDDEN; i++) {
            check(float(narrow[i]) == float(__float2bfloat16_rn(all[i])), "BF16 block input");
        }
    }
    check(ds4_gpu_agnes_unfold(f32, state, yt, inject, ROWS), "unfold");
    for (size_t i = 0; i < WIDTH; i++) {
        streams[i] += gate[i / HIDDEN] * y[(size_t)T * HIDDEN + i % HIDDEN];
    }
    const auto rows = download<float>(f32, (size_t)ROWS * WIDTH);
    check(apart({rows.end() - WIDTH, rows.end()}, streams) < 4e-3, "streams");
    for (auto *t : {row, yt, inject, x, x16, state, f32}) {
        ds4_gpu_tensor_free(t);
    }
}

// Two runs whose lengths do not fill their tiles, against one token at a time.
static void gated_deltanet(Release &rel) {
    enum { ROWS = 63, FIRST = 40, HEAD_AT = 29, KEY = HEAD_AT / (VALUE_HEADS / KEY_HEADS) };
    constexpr double EPS = 1e-6;
    auto qkv = noise(rel, (size_t)ROWS * QKV, 3.f), z = noise(rel, (size_t)ROWS * OUT, 3.f);
    const auto past = noise(rel, QKV * TAPS, 3.f), start = noise(rel, (size_t)VALUE_HEADS * KEYS * COLS, 1.f);
    std::vector<float> b(ROWS * VALUE_HEADS), log_decay(b.size()), got;
    for (size_t i = 0; i < b.size(); i++) {
        b[i] = 0.5f + 0.5f * rel.unit();
        log_decay[i] = -0.1f * std::fabs(rel.unit());
    }

    auto *state = upload(start), *tail = upload(past);
    for (unsigned at : {0u, (unsigned)FIRST}) {
        const unsigned n = at ? ROWS - FIRST : FIRST;
        const auto part = [&](const std::vector<float> &v, size_t row) {
            return std::vector<float>(v.begin() + at * row, v.begin() + (at + n) * row);
        };
        const auto narrow = [&](std::vector<float> &v, size_t row) {
            auto rows = part(v, row);
            auto *t = upload_bf16(rows);
            std::copy(rows.begin(), rows.end(), v.begin() + at * row);
            return t;
        };
        auto *qt = narrow(qkv, QKV), *zt = narrow(z, OUT), *bt = upload(part(b, VALUE_HEADS)), *dt = upload(part(log_decay, VALUE_HEADS));
        auto *out = tensor(ds4_agnes_codes_bytes(OUT, n));
        check(ds4_gpu_agnes_gdn(out, state, tail, qt, zt, bt, dt, rel.span.data(), rel.conv, rel.head_norm, n, EPS), "Gated DeltaNet");
        const auto rows = decode(out, OUT, n);
        got.insert(got.end(), rows.begin(), rows.end());
        for (auto *t : {qt, zt, bt, dt, out}) {
            ds4_gpu_tensor_free(t);
        }
    }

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
    ds4_gpu_tensor_free(state);
    ds4_gpu_tensor_free(tail);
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
    const ds4_agnes_kv kv = {tensor(CAP * KV_DIM), tensor(CAP * KV_DIM), tensor(CAP * 4), CAP};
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

    // 64 rows take the tensor cores, whose FP16 weights round.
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
            double err = 0, norm = 0;
            for (size_t i = head; i < head + 256; i++) {
                err += std::pow(double(a[i]) - b[i], 2);
                norm += std::pow(double(b[i]), 2);
            }
            check(rows < 9 ? err == 0 : err <= 1e-6 * norm, "FP8 rows = their F32 values");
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
    hyper_connections(rel);
    gated_deltanet(rel);
    kv_rows(rel.seed);
    ds4_gpu_cleanup();
    std::puts("Agnes: ok");
    return 0;
}
