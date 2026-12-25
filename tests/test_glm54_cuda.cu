/* GLM-5.4's own kernels against plain evaluations, at full shape on random
 * tensors; no model.
 *
 *   experts     12- and 13-bit records through the S8 tiles
 *   enter       the sum, norm and S8 rows between attention and FFN
 *   one row     a decoded token's eight experts and their weighted sum
 *   attention   a decoded row, before and past 2,048 rows and with its window
 *   index       keys picked under a floor against ranked score rows
 *   phases      which axis turns each rotary pair of an image prompt */
#include "cuda/axk2_flash.cuh"
#include "cuda/axk2_index.cuh"
#include "cuda/glm54_kernels.cuh"
#include "cuda/glm_vq_decode.cuh"
#include "cuda/ernie55_math.cuh"
#include "cuda/ernie55_attn.cuh"
#include "cuda/index_floor.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace glm54;
static constexpr double EXPERT_ERROR = 0.05, ROW_ERROR = 0.005, ENCODE_ERROR = 0.03, ATTENTION_ERROR = 0.02, PHASE_ERROR = 1e-6;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

static std::mt19937 rng(54);
static int sms, failed;

template <typename T> static T *device(uint64_t count) {
    void *p = nullptr;
    CK(cudaMalloc(&p, count * sizeof(T)));
    return (T *)p;
}
template <typename T> static T *device(const std::vector<T> &v) {
    T *p = device<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <typename T> static std::vector<T> host(const T *p, size_t count) {
    std::vector<T> v(count);
    CK(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static std::vector<float> normal(size_t count, float scale) {
    std::normal_distribution<float> d(0.f, scale);
    std::vector<float> v(count);
    for (auto &x : v) { x = d(rng); }
    return v;
}
static std::vector<bf> rounded(const std::vector<float> &v) {
    std::vector<bf> out(v.size());
    std::transform(v.begin(), v.end(), out.begin(), [](float x) { return __float2bfloat16(x); });
    return out;
}
static float e4m3(byte b) {
    const int e = b >> 3 & 15, m = b & 7;
    const float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf((float)m, -9);
    return b & 0x80 ? -v : v;
}
static byte code() { return (byte)((rng() & 0x80u) | (0x20u + rng() % 0x40u)); }

static void check(const char *what, unsigned n, double error, double most) {
    const bool ok = error < most;   // false for NaN
    printf("%s %u: relative error %.5f%s\n", what, n, error, ok ? "" : "  FAILED");
    failed += !ok;
}
static double distance(const std::vector<float> &want, const bf *got) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < want.size(); i++) {
        const double d = (double)__bfloat162float(got[i]) - want[i];
        diff += d * d;
        norm += (double)want[i] * want[i];
    }
    return sqrt(diff / norm);
}

// A projection: gains, 12-bit indices, 13th bits.
struct matrix {
    unsigned rows, cols;
    std::vector<__half> gain;
    std::vector<byte> low, high;
    matrix(unsigned m, unsigned k, unsigned bits) : rows(m), cols(k), gain(m), low((size_t)m * k * 3 / 16), high((size_t)m * k / 64) {
        for (auto &g : gain) { g = __float2half(0.004f + 0.016f * (rng() % 1000) / 1000.f); }
        for (auto &b : low) { b = (byte)rng(); }
        for (auto &b : high) { b = bits == 13 ? (byte)rng() : 0; }
    }
    std::vector<float> operator()(const std::vector<float> &book, const float *x) const {
        std::vector<float> y(rows);
        const size_t words = cols / 8;
        for (size_t r = 0; r < rows; r++) {
            float sum = 0.f;
            for (size_t c = 0; c < words; c++) {
                const size_t v = r * words + c, at = v / 2 * 3;
                const uint32_t pair = low[at] | low[at + 1] << 8 | low[at + 2] << 16;
                const uint32_t i = (pair >> (v % 2 * 12) & 4095u) | (high[v / 8] >> v % 8 & 1u) << 12;
                for (size_t d = 0; d < 8; d++) { sum += book[i * 8 + d] * x[c * 8 + d]; }
            }
            y[r] = sum * __half2float(gain[r]);
        }
        return y;
    }
    mw_item item(uint32_t first, uint32_t pairs) const {
        return {first, pairs, device(gain), device(low), device(high), nullptr, 0};
    }
};

static void test_experts(unsigned bits) {
    // Item sizes that end in every tile count's range, and one full item.
    const std::vector<uint32_t> sizes{1, 17, 40, 70, 128, 100};
    std::vector<byte> codes(8192 * 8);
    for (auto &b : codes) { b = code(); }
    std::vector<float> book(codes.size());
    std::transform(codes.begin(), codes.end(), book.begin(), e4m3);
    const unsigned tokens = 160;
    const std::vector<float> x = normal((size_t)tokens * GLM54_H, 1.f);

    std::vector<mw_item> items[3], all;
    std::vector<matrix> w[3];
    std::vector<uint32_t> token;
    for (uint32_t n : sizes) {
        const unsigned shape[3][2] = {{GLM54_EXPERT_FFN, GLM54_H}, {GLM54_EXPERT_FFN, GLM54_H}, {GLM54_H, GLM54_EXPERT_FFN}};
        for (unsigned m = 0; m < 3; m++) {
            w[m].emplace_back(shape[m][0], shape[m][1], bits);
            items[m].push_back(w[m].back().item((uint32_t)token.size(), n));
        }
        for (uint32_t i = 0; i < n; i++) { token.push_back(rng() % tokens); }
    }
    const size_t pairs = token.size();
    for (const auto &v : items) { all.insert(all.end(), v.begin(), v.end()); }

    auto *act = device<byte>(x.size());
    auto *scales = device<float>(tokens);
    flash_tiles::encode<experts><<<tokens, flash_tiles::ENCODERS>>>(act, scales, device(x));
    bf *out = device<bf>(pairs * GLM54_H);
    CK(run_experts({device(all), (unsigned)sizes.size(), device(std::vector<uint32_t>{(uint32_t)sizes.size()}), (const uint32_t *)device(codes),
                    act, scales, device(token), device<byte>(pairs * GLM54_EXPERT_FFN), device<float>(pairs),
                    device<float>(pairs * flash_tiles::shape<flash_tiles::HIDDEN, experts>::UNITS), out}, sms, 0));
    CK(cudaDeviceSynchronize());

    const std::vector<bf> got = host(out, pairs * GLM54_H);
    double worst = 0;
    for (size_t e = 0; e < sizes.size(); e++) {
        for (uint32_t i : {0u, sizes[e] - 1}) {
            const uint32_t pair = items[0][e].offset + i;
            const float *row = &x[(size_t)token[pair] * GLM54_H];
            std::vector<float> gate = w[0][e](book, row);
            const std::vector<float> up = w[1][e](book, row);
            for (size_t k = 0; k < gate.size(); k++) { gate[k] = gate[k] / (1.f + expf(-gate[k])) * up[k]; }
            const double error = distance(w[2][e](book, gate.data()), &got[(size_t)pair * GLM54_H]);
            worst = error > worst || error != error ? error : worst;
        }
    }
    check("expert bits", bits, worst, EXPERT_ERROR);
}

static void test_enter() {
    const unsigned rows = 3;
    const std::vector<float> h = normal((size_t)rows * GLM54_H, 3.f), branch = normal(h.size(), 1.f), gain = normal(GLM54_H, 0.5f);
    const std::vector<bf> w = rounded(gain);
    auto *state = device(h);
    auto *x = device<bf>(h.size());
    auto *codes = device<byte>(h.size());
    auto *scales = device<float>(rows);
    enter<<<rows, 256>>>(state, device(branch), device(w), x, codes, scales);
    CK(cudaDeviceSynchronize());
    std::vector<float> want(h.size()), decoded(h.size());
    const std::vector<float> summed = host(state, h.size()), unit = host(scales, rows);
    const std::vector<byte> got = host(codes, h.size());
    const std::vector<bf> normed = host(x, h.size());
    double state_error = 0;
    for (size_t r = 0; r < rows; r++) {
        double sum = 0;
        for (size_t i = r * GLM54_H; i < (r + 1) * GLM54_H; i++) {
            state_error = std::max(state_error, (double)fabsf(summed[i] - (h[i] + branch[i])));
            sum += pow((double)h[i] + branch[i], 2);
        }
        for (size_t i = 0; i < GLM54_H; i++) {
            const size_t at = r * GLM54_H + i;
            want[at] = (float)((h[at] + branch[at]) / sqrt(sum / GLM54_H + 1e-5) * __bfloat162float(w[i]));
            decoded[at] = unit[r] * (int8_t)got[r * GLM54_H + beam_w_perm((uint32_t)i)];
        }
    }
    check("enter, state", rows, state_error, PHASE_ERROR);
    check("enter, BF16", rows, distance(want, normed.data()), ROW_ERROR);
    check("enter, S8", rows, distance(decoded, normed.data()), ENCODE_ERROR);
}

// A token's experts from whole records, as the pool holds them.
template <unsigned BITS>
static void test_one_row() {
    std::vector<byte> codes(8192 * 8);
    for (auto &b : codes) { b = code(); }
    std::vector<float> book(codes.size());
    std::transform(codes.begin(), codes.end(), book.begin(), e4m3);
    const std::vector<float> x = normal(GLM54_H, 1.f), shared = normal(GLM54_H, 0.5f), before = normal(GLM54_H, 1.f);
    std::vector<float> rounded_x(x.size()), weights, want(before);
    for (size_t i = 0; i < x.size(); i++) { rounded_x[i] = __bfloat162float(__float2bfloat16(x[i])); want[i] += shared[i]; }
    one_row::job job{{}, device(codes), device(x), device<bf>(GLM54_USED * GLM54_EXPERT_FFN), device(shared), nullptr, device(before)};
    for (unsigned k = 0; k < GLM54_USED; k++) {
        const matrix part[3] = {{GLM54_EXPERT_FFN, GLM54_H, BITS}, {GLM54_EXPERT_FFN, GLM54_H, BITS}, {GLM54_H, GLM54_EXPERT_FFN, BITS}};
        std::vector<byte> record(glm54_expert_bytes(BITS));
        for (unsigned m = 0; m < 3; m++) {
            byte *to = &record[m * glm54_record_part(BITS, GLM54_EXPERT_FFN) + GLM54_GVQ_HEAD];
            memcpy(to, part[m].gain.data(), part[m].rows * 2);
            memcpy(to += part[m].rows * 2, part[m].low.data(), part[m].low.size());
            if (BITS == 13) { memcpy(to + part[m].low.size(), part[m].high.data(), part[m].high.size()); }
        }
        job.record[k] = device(record);
        weights.push_back(0.1f + 0.1f * k);
        std::vector<float> gate = part[0](book, rounded_x.data());
        const std::vector<float> up = part[1](book, rounded_x.data());
        for (size_t i = 0; i < gate.size(); i++) { gate[i] = gate[i] / (1.f + expf(-gate[i])) * up[i]; }
        const std::vector<float> y = part[2](book, gate.data());
        for (size_t i = 0; i < y.size(); i++) { want[i] += weights[k] * y[i]; }
    }
    job.weights = device(weights);
    CK(one_row::run<BITS>(job, sms, 0));
    CK(cudaDeviceSynchronize());
    const std::vector<float> got = host(job.h, GLM54_H);
    double diff = 0, norm = 0;
    for (size_t i = 0; i < got.size(); i++) {
        diff += pow((double)got[i] - want[i], 2);
        norm += (double)want[i] * want[i];
    }
    check("one row, bits", BITS, sqrt(diff / norm), ROW_ERROR);
}

static void test_attention(cublasHandle_t blas, unsigned position, bool window) {
    const unsigned count = position + 1;
    const auto rows_of = [&](unsigned n, std::vector<float> *values) {
        std::vector<byte> packed((size_t)n * GLM54_LATENT);
        values->resize((size_t)n * MLA_WIDTH);
        for (unsigned r = 0; r < n; r++) {
            byte *row = &packed[(size_t)r * GLM54_LATENT];
            float *v = &(*values)[(size_t)r * MLA_WIDTH];
            for (unsigned g = 0; g < 4; g++) { ((float *)(row + GLM54_LATENT_D))[g] = 0.1f + 0.01f * (rng() % 32); }
            for (unsigned k = 0; k < GLM54_LATENT_D; k++) {
                row[k] = code();
                v[k] = e4m3(row[k]) * ((float *)(row + GLM54_LATENT_D))[k / 128];
            }
            const std::vector<bf> turned = rounded(normal(GLM54_ROPE, 1.f));
            memcpy(row + GLM54_LATENT_D + 16, turned.data(), turned.size() * sizeof(bf));
            for (unsigned k = 0; k < GLM54_ROPE; k++) { v[GLM54_LATENT_D + k] = __bfloat162float(turned[k]); }
        }
        return packed;
    };
    std::vector<float> shared, own;
    const std::vector<byte> latent = rows_of(count, &shared), ring = rows_of(GLM54_WINDOW_ROWS, &own);
    std::vector<uint32_t> selected(count);
    for (unsigned i = 0; i < count; i++) { selected[i] = i; }
    std::shuffle(selected.begin(), selected.end(), rng);
    selected.resize(std::min<unsigned>(count, GLM54_TOPK));
    if (count <= GLM54_TOPK) { std::sort(selected.begin(), selected.end()); }
    const unsigned seen = window ? std::min<unsigned>(count, GLM54_WINDOW) : 0;

    const std::vector<float> q = normal((size_t)GLM54_HEADS * GLM54_QK, 0.5f);
    const std::vector<bf> qabs = rounded(normal((size_t)GLM54_HEADS * GLM54_LATENT_D, 0.3f));
    auto *turns = device<float2>(GLM54_ROPE / 2);
    phases<<<1, 32>>>(turns, position, nullptr);
    const std::vector<float2> turn = host(turns, GLM54_ROPE / 2);
    bf *att = device<bf>((size_t)GLM54_HEADS * GLM54_LATENT_D);
    const mla_rows rows{device(latent), device(selected), device(ring), position, (unsigned)selected.size(), (unsigned)selected.size() + seen};
    const size_t work = (size_t)GLM54_HEADS * MLA_SLOTS * 2 + (size_t)(MLA_SLOTS + GLM54_HEADS) * MLA_WIDTH;
    if (attend_row(blas, rows, device(q), device(qabs), turns, device<float>(work), att, sms, 0) != CUBLAS_STATUS_SUCCESS) {
        printf("attention did not run\n");
        exit(2);
    }
    CK(cudaDeviceSynchronize());

    const std::vector<bf> got = host(att, (size_t)GLM54_HEADS * GLM54_LATENT_D);
    std::vector<const float *> keys;
    for (uint32_t i : selected) { keys.push_back(&shared[(size_t)i * MLA_WIDTH]); }
    for (unsigned i = 0; i < seen; i++) { keys.push_back(&own[(size_t)((position - i) % GLM54_WINDOW_ROWS) * MLA_WIDTH]); }
    double worst = 0;
    for (unsigned h : {0u, 31u, 63u}) {
        std::vector<float> query(MLA_WIDTH), want(GLM54_LATENT_D);
        for (unsigned k = 0; k < GLM54_LATENT_D; k++) { query[k] = __bfloat162float(qabs[h * GLM54_LATENT_D + k]); }
        for (unsigned j = 0; j < GLM54_ROPE / 2; j++) {
            const float *pair = &q[h * GLM54_QK + GLM54_NOPE + 2 * j];
            query[GLM54_LATENT_D + 2 * j] = pair[0] * turn[j].x - pair[1] * turn[j].y;
            query[GLM54_LATENT_D + 2 * j + 1] = pair[0] * turn[j].y + pair[1] * turn[j].x;
        }
        std::vector<double> score;
        for (const float *key : keys) {
            double sum = 0;
            for (unsigned k = 0; k < MLA_WIDTH; k++) { sum += (double)query[k] * key[k]; }
            score.push_back(sum * MLA_SCALE);
        }
        const double top = *std::max_element(score.begin(), score.end());
        double total = 0;
        for (double &s : score) { total += s = exp(s - top); }
        for (size_t i = 0; i < keys.size(); i++) {
            for (unsigned k = 0; k < GLM54_LATENT_D; k++) { want[k] += (float)(score[i] / total * keys[i][k]); }
        }
        const double error = distance(want, &got[(size_t)h * GLM54_LATENT_D]);
        worst = error > worst || error != error ? error : worst;
    }
    check(window ? "attention with a window, row" : "attention, row", position, worst, ATTENTION_ERROR);
}

// Alike keys all score the same: the lower key then goes first.
static void test_index(unsigned n, unsigned rows, bool alike) {
    constexpr unsigned heads = GLM54_IDX_HEADS, dim = GLM54_IDX_D, top = GLM54_TOPK;
    std::vector<byte> keys((size_t)n * GLM54_KEY), queries((size_t)rows * heads * dim);
    for (size_t i = 0; i < n; i++) {
        for (unsigned d = 0; d < dim; d++) { keys[i * GLM54_KEY + d] = alike ? 0x30 : code(); }
        const float scale = alike ? 1.f : (float)(1u << rng() % 2);
        memcpy(&keys[i * GLM54_KEY + dim], &scale, sizeof(scale));
    }
    for (auto &c : queries) { c = code(); }
    std::vector<float> weights((size_t)rows * heads);
    for (auto &w : weights) { w = (rng() % 1000) * 1e-4f; }

    auto *picks = device<uint32_t>((size_t)rows * top), *want = device<uint32_t>((size_t)rows * top);
    auto *scores = device<float>((size_t)rows * n);
    const index_floor::call call{device(queries), device(weights), device(keys), rows, n - rows, n};
    CK((ernie_score_launch<4, heads>(scores, call.codes, call.weights, call.keys, rows, call.pos, n, n, sms, 0)));
    axk2_topk_kernel<top><<<rows, AXK2_TOPK_THREADS>>>(want, scores, n, n);
    const auto got = index_floor::run<heads>(picks, device<byte>(rows * index_floor::row_bytes(n) + 256), call, sms, 0);

    const auto a = host(picks, (size_t)rows * top);
    auto b = host(want, (size_t)rows * top);
    size_t wrong = got == index_floor::result::PICKED ? 0 : rows;
    for (size_t r = 0; r < rows; r++) {
        std::sort(b.begin() + r * top, b.begin() + (r + 1) * top);
        wrong += !std::equal(b.begin() + r * top, b.begin() + (r + 1) * top, a.begin() + r * top);
    }
    check(alike ? "index, alike keys" : "index", n, (double)wrong, 1);
}

static void test_phases() {
    // compute_mrope_axes([8, 12, 12]) of Transformers' glm_loop.
    const std::vector<int> axes{3, 50, 700};
    const unsigned axis[GLM54_ROPE / 2] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2,
                                           1, 1, 2, 1, 1, 2, 2, 2};
    auto *out = device<float2>(GLM54_ROPE / 2);
    phases<<<1, 32>>>(out, 0, device(axes));
    const std::vector<float2> got = host(out, GLM54_ROPE / 2);
    double worst = 0;
    for (unsigned j = 0; j < GLM54_ROPE / 2; j++) {
        const double angle = axes[axis[j]] * pow(ROPE_THETA, -(double)j / 32);
        worst = std::max({worst, fabs(got[j].x - cos(angle)), fabs(got[j].y - sin(angle))});
    }
    check("image phases", GLM54_ROPE / 2, worst, PHASE_ERROR);
}

int main() {
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cublasHandle_t blas;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) { return 2; }
    test_experts(12);
    test_experts(13);
    test_enter();
    test_one_row<12>();
    test_one_row<13>();
    test_attention(blas, 5, false);
    test_attention(blas, 1500, true);
    test_attention(blas, 5000, false);
    test_attention(blas, 5000, true);
    test_index(40000, 130, false);
    test_index(200000, 64, false);
    test_index(70000, 64, true);
    test_phases();
    printf(failed ? "%d FAILED\n" : "GLM-5.4 kernels: ok\n", failed);
    return failed != 0;
}
