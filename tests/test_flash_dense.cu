/* DeepSeek V4 Flash's dense matrices in E4M3 (cuda/flash_dense.cuh): Q8_0
 * blocks of E4M3 values give nine codes in ten back, F16 values the nearest
 * code, one to eight tokens match F64, cuBLASLt's product matches F64 over the
 * same codes, also as codes, and an activation lands within half a code; no
 * model.
 * DS4_FD_ROWS sets the timed length. */
#include "cuda/flash_dense.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace flash_dense;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

static std::mt19937_64 rng(11);
static std::normal_distribution<float> normal;

template <typename T> static T *device(uint64_t count) {
    void *p = nullptr;
    CK(cudaMalloc(&p, count * sizeof(T)));
    return (T *)p;
}

template <typename T> static T *upload(const std::vector<T> &v) {
    T *p = device<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <typename T> static std::vector<T> fetch(const T *p, uint64_t count) {
    std::vector<T> v(count);
    CK(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

template <typename F> static float milliseconds(F run, int times = 10) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    run();
    CK(cudaEventRecord(a));
    for (int i = 0; i < times; i++) { run(); }
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms / times;
}

// ggml's Q8_0 of a rows x cols matrix.
static std::vector<uint8_t> q8_0(const std::vector<float> &v) {
    std::vector<uint8_t> out(v.size() / 32 * 34);
    for (size_t b = 0; b < v.size() / 32; b++) {
        float top = 0;
        for (int i = 0; i < 32; i++) { top = fmaxf(top, fabsf(v[b * 32 + i])); }
        const float d = top / 127;
        const __half h = __float2half(d);
        memcpy(&out[b * 34], &h, 2);
        for (int i = 0; i < 32; i++) { out[b * 34 + 2 + i] = (uint8_t)(int8_t)(d ? roundf(v[b * 32 + i] / d) : 0); }
    }
    return out;
}

static double relative(const std::vector<float> &have, const std::vector<double> &want) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < want.size(); i++) { diff += (have[i] - want[i]) * (have[i] - want[i]); norm += want[i] * want[i]; }
    return sqrt(diff / norm);
}

static bool report(const char *what, double have, double limit) {
    printf("%-44s %.6f%s\n", what, have, have <= limit ? "" : "  FAILED");
    return have > limit;
}

template <uint32_t T> static int check_few(const std::vector<float> &w, const std::vector<float> &w2, const uint8_t *code, const uint8_t *code2, uint32_t cols, uint32_t n, uint32_t n2) {
    std::vector<float> x((size_t)T * cols), was((size_t)T * 4 * n), mixes(T * 24), add((size_t)T * n);
    for (auto *v : {&x, &was, &mixes, &add}) { for (auto &e : *v) { e = normal(rng); } }
    auto *y = device<float>((size_t)T * n), *y2 = device<float>((size_t)T * n2), *state = device<float>(was.size());
    auto *x_d = upload(x);
    auto product_of = [&](const std::vector<float> &m, uint32_t rows) {
        std::vector<double> out((size_t)T * rows);
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t r = 0; r < rows; r++) {
                for (uint32_t c = 0; c < cols; c++) { out[(size_t)t * rows + r] += (double)m[(size_t)r * cols + c] * x[(size_t)t * cols + c]; }
            }
        }
        return out;
    };
    int failed = 0;
    char name[64];
    few(T, {code, y, n}, {code2, y2, n2}, x_d, cols, 1, {}, 0);
    CK(cudaGetLastError());
    const auto want = product_of(w, n);
    snprintf(name, sizeof name, "%u tokens, two matrices", T);
    failed += report(name, fmax(relative(fetch(y, (size_t)T * n), want), relative(fetch(y2, (size_t)T * n2), product_of(w2, n2))), 1e-5);
    few(T, {code, y, n}, {}, x_d, cols, 1, {state, upload(was), upload(mixes), upload(add)}, 0);
    CK(cudaGetLastError());
    std::vector<double> hc(was.size());
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t r = 0; r < n; r++) {
            for (uint32_t k = 0; k < 4; k++) {
                double v = (want[(size_t)t * n + r] + add[(size_t)t * n + r]) * mixes[t * 24 + 4 + k];
                for (uint32_t j = 0; j < 4; j++) { v += (double)mixes[t * 24 + 8 + j * 4 + k] * was[((size_t)t * 4 + j) * n + r]; }
                hc[((size_t)t * 4 + k) * n + r] = v;
            }
        }
    }
    snprintf(name, sizeof name, "%u tokens, placed in the state", T);
    failed += report(name, relative(fetch(state, was.size()), hc), 1e-5);
    return failed;
}

// Rows that four or eight warps share.
static int check_wide(uint32_t cols) {
    const size_t first = (size_t)96 * cols, second = (size_t)32 * cols;
    std::vector<uint8_t> codes(first + second);
    std::vector<float> w(codes.size());
    for (size_t i = 0; i < w.size(); i++) {
        const __nv_fp8_e4m3 e(normal(rng) * 0.05f * SCALE);
        codes[i] = e.__x;
        w[i] = (float)e / SCALE;
    }
    const auto *code = upload(codes);
    printf("%u columns:\n", cols);
    return check_few<1>({w.begin(), w.begin() + first}, {w.begin() + first, w.end()}, code, code + first, cols, 96, 32) +
        check_few<4>({w.begin(), w.begin() + first}, {w.begin() + first, w.end()}, code, code + first, cols, 96, 32);
}

// Every code within half a step of the clamped activation: 1/16 of it, or of the least normal value.
static int check_swiglu() {
    const uint32_t cells = 4096;
    const float clamp = 10.0f, scale = 4.0f;
    std::vector<__nv_bfloat16> gate(cells), up(cells);
    for (auto *v : {&gate, &up}) { for (auto &e : *v) { e = __float2bfloat16(normal(rng) * 6.0f); } }
    auto *codes = device<uint8_t>(cells);
    swiglu<<<(cells / 4 + THREADS - 1) / THREADS, THREADS>>>(codes, upload(gate), upload(up), cells / 4, clamp, scale);
    CK(cudaGetLastError());
    const auto got = fetch(codes, cells);
    uint32_t off = 0;
    for (uint32_t i = 0; i < cells; i++) {
        const double g = fmin(__bfloat162float(gate[i]), clamp), u = fmax(fmin(__bfloat162float(up[i]), clamp), -clamp);
        const double want = g / (1 + exp(-g)) * u * scale;
        __nv_fp8_e4m3 e;
        e.__x = got[i];
        off += fabs((float)e - want) > fmax(fabs(want), 1.0 / 64) * (1.0 / 16 + 1e-5);
    }
    return report("activation codes more than half a step off", off, 0);
}

static int check() {
    const uint32_t cols = 1024, n = 256, n2 = 128, tokens = 200;
    std::vector<float> w((size_t)n * cols), w2((size_t)n2 * cols), wide((size_t)n * cols);
    std::vector<uint8_t> codes(w.size());
    for (size_t i = 0; i < w.size(); i++) {
        const __nv_fp8_e4m3 e(normal(rng) * 0.05f * SCALE);
        codes[i] = e.__x;
        w[i] = (float)e / SCALE;
        wide[i] = normal(rng) * 0.05f;
    }
    for (auto &v : w2) { v = (float)__nv_fp8_e4m3(normal(rng) * 0.05f * SCALE) / SCALE; }
    auto *code = device<uint8_t>(w.size()), *code_2 = device<uint8_t>(w2.size());
    auto *seen = device<sums>(1);
    auto run = [&](uint8_t *to, const auto *from, size_t cells) {
        CK(cudaMemset(seen, 0, sizeof(sums)));
        recode<<<cells / SPAN, THREADS>>>(to, from, seen);
        CK(cudaGetLastError());
        return fetch(seen, 1)[0];
    };
    const auto distance = [](const sums &s) { return sqrt((double)s.far / s.all); };
    auto value = [](uint8_t b) { __nv_fp8_e4m3 e; e.__x = b; return (float)e / SCALE; };
    int failed = 0;
    failed += report("Q8_0 of other values, distance", 0.02 - distance(run(code, upload(q8_0(wide)), wide.size())), 0);
    std::vector<__half> half(wide.size());
    for (size_t i = 0; i < half.size(); i++) { half[i] = __float2half(wide[i]); }
    failed += report("F16 of other values, distance", distance(run(code, upload(half), half.size())), 0.03);
    const auto nearest = fetch(code, half.size());
    size_t other = 0;
    for (size_t i = 0; i < half.size(); i++) {
        other += value(nearest[i]) != (float)__nv_fp8_e4m3(__half2float(half[i]) * SCALE) / SCALE;
    }
    failed += report("F16 values not at their nearest code", other, 0);
    run(code_2, upload(q8_0(w2)), w2.size());
    const sums same = run(code, upload(q8_0(w)), w.size());
    failed += report("Q8_0 of E4M3 values, distance", distance(same), 0.01);
    double longest = 0;
    for (uint32_t r = 0; r < n; r++) {
        double own = 0;
        for (uint32_t c = 0; c < cols; c++) { own += (double)w[(size_t)r * cols + c] * w[(size_t)r * cols + c]; }
        longest = fmax(longest, own);
    }
    failed += report("longest row not seen", fabs(same.span / longest - 1), 1e-3);  // Q8_0's own error
    const auto got = fetch(code, w.size());
    size_t off = 0;
    for (size_t i = 0; i < w.size(); i++) { off += value(got[i]) != value(codes[i]); }
    failed += report("release codes not found again", (double)off / w.size(), 0.1);  // values under Q8_0's step
    std::vector<float> near(w.size()), near2(w2.size());
    const auto got2 = fetch(code_2, w2.size());
    for (size_t i = 0; i < w.size(); i++) { near[i] = value(got[i]); }
    for (size_t i = 0; i < w2.size(); i++) { near2[i] = value(got2[i]); }
    failed += check_few<1>(near, near2, code, code_2, cols, n, n2);
    failed += check_few<3>(near, near2, code, code_2, cols, n, n2);

    std::vector<float> x((size_t)tokens * cols);
    for (auto &v : x) { v = normal(rng); }
    const float x_scale = 16.0f;
    auto *x8 = device<uint8_t>(x.size());
    encode<<<(x.size() / 4 + THREADS - 1) / THREADS, THREADS>>>(x8, upload(x), x.size() / 4, x_scale);
    CK(cudaGetLastError());
    const auto xc = fetch(x8, x.size());
    std::vector<double> want((size_t)tokens * n);
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t r = 0; r < n; r++) {
            for (uint32_t c = 0; c < cols; c++) {
                __nv_fp8_e4m3 e;
                e.__x = xc[(size_t)t * cols + c];
                want[(size_t)t * n + r] += (double)near[(size_t)r * cols + c] * (float)e / x_scale;
            }
        }
    }
    static lt math;
    auto *y = device<float>(want.size());
    auto *y16 = device<__nv_bfloat16>(want.size());
    if (!math.mul(y, CUDA_R_32F, code, x8, x_scale, tokens, cols, n, 0) || !math.mul(y16, CUDA_R_16BF, code, x8, x_scale, tokens, cols, n, 0)) {
        printf("cuBLASLt refused the product  FAILED\n");
        return failed + 1;
    }
    failed += report("200 tokens, F32 out", relative(fetch(y, want.size()), want), 1e-5);
    const auto short_y = fetch(y16, want.size());
    std::vector<float> back(want.size());
    for (size_t i = 0; i < back.size(); i++) { back[i] = __bfloat162float(short_y[i]); }
    failed += report("200 tokens, BF16 out", relative(back, want), 3e-3);

    auto *y8 = device<uint8_t>(want.size());
    const float y_scale = 32.0f;
    if (!math.mul(y8, CUDA_R_8F_E4M3, code, x8, x_scale, tokens, cols, n, 0, y_scale)) {
        printf("cuBLASLt refused E4M3 out  FAILED\n");
        return failed + 1;
    }
    const auto codes_y = fetch(y8, want.size());
    size_t wrong = 0;
    for (size_t i = 0; i < want.size(); i++) {
        const double v = want[i] * y_scale;
        wrong += !(fabs(value(codes_y[i]) * SCALE - v) <= fmax(fabs(v), 1.0 / 64) * (1.0 / 16 + 1e-4));
    }
    failed += report("200 tokens, E4M3 out, codes wrong", wrong, 0);
    return failed + check_swiglu();
}

static void timing(uint32_t tokens) {
    struct { const char *name; uint32_t cols, rows; } shapes[] = {{"q_a", 4096, 1024}, {"kv", 4096, 512}, {"q_b", 1024, 32768}, {"out_b", 8192, 4096}, {"shared up", 4096, 2048}, {"shared down", 2048, 4096}};
    constexpr uint64_t SPREAD = 256ull << 20;  // copies of a matrix over ten times L2, so that none stays there
    static lt math;
    size_t before = 0, after = 0, total = 0;
    CK(cudaMemGetInfo(&before, &total));
    for (const auto &m : shapes) {
        const uint64_t bytes = (uint64_t)m.cols * m.rows;
        const uint32_t copies = (uint32_t)(SPREAD / bytes);
        auto *w = device<uint8_t>(bytes * copies), *x = device<uint8_t>((uint64_t)tokens * m.cols);
        auto *y = device<float>((uint64_t)tokens * m.rows);
        auto *one = device<float>(m.cols);
        CK(cudaMemset(w, 0x28, bytes * copies));
        CK(cudaMemset(x, 0x28, (uint64_t)tokens * m.cols));
        CK(cudaMemset(one, 0, m.cols * 4));
        uint32_t i = 0;
        const float a = milliseconds([&] { math.mul(y, CUDA_R_16BF, w + bytes * (i++ % copies), x, 1, tokens, m.cols, m.rows, 0); });
        const float b = milliseconds([&] { math.mul(y, CUDA_R_32F, w + bytes * (i++ % copies), x, 1, tokens, m.cols, m.rows, 0); });
        const float d = milliseconds([&] { few(1, {w + bytes * (i++ % copies), y, m.rows}, {}, one, m.cols, 1, {}, 0); }, 64);
        CK(cudaGetLastError());
        const double flop = 2e-9 * tokens * m.cols * m.rows;
        printf("%-12s %u tokens: BF16 %.3f ms (%.0f TFLOPS), F32 %.3f ms; one token %.1f us (%.0f GB/s)\n", m.name, tokens, a, flop / a, b, d * 1e3, bytes / d * 1e-6);
        for (void *p : {(void *)w, (void *)x, (void *)y, (void *)one}) { CK(cudaFree(p)); }
    }
    CK(cudaMemGetInfo(&after, &total));
    printf("cuBLASLt keeps %.0f MiB\n", ((double)before - after) / 1048576);
}

int main() {
    const char *v = getenv("DS4_FD_ROWS");
    const int failed = check() + check_wide(2048) + check_wide(8192);
    timing(v ? (uint32_t)atoi(v) : 1024);
    return failed != 0;
}
