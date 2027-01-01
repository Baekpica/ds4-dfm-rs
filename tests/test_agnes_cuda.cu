// Agnes-3.1-Pro's HSS4 version 3 experts against the format in FP64, and its
// FP8 K/V rows against the F32 attention over the values they decode to.
#include "../ds4_agnes.h"
#include "../ds4_gpu.h"
#include <cuda_fp16.h>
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
struct Shape {
    size_t rows, cols;
};
static const Shape SHAPES[3] = {{FF, HIDDEN}, {FF, HIDDEN}, {HIDDEN, FF}};
static constexpr size_t WORD_POS = HEAD + FF * (HIDDEN / 128) * 2, RESIDUAL_POS = WORD_POS + FF * HIDDEN / 2,
                        PAYLOAD = RESIDUAL_POS + FF * (HIDDEN / 16 * 3), MATRIX = (PAYLOAD + 4095) / 4096 * 4096;

struct Release {
    std::vector<uint8_t> span, book, residual;
    uint32_t seed = 41;

    uint32_t rnd() { return (seed = seed * 1664525u + 1013904223u) >> 8; }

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
        check(ds4_gpu_agnes_pack(rel.span.data(), rel.span.size(), 0, rel.span.size()), "pack");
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
        const ds4_agnes_experts w = {0, rel.span.size(), tables};
        check(ds4_gpu_agnes_experts(work, xt, ids, wt, rel.span.data(), &w, n), "experts");
        check(ds4_gpu_agnes_sum(out, work, st, gt, n), "sum");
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
    kv_rows(rel.seed);
    ds4_gpu_cleanup();
    std::puts("Agnes: ok");
    return 0;
}
