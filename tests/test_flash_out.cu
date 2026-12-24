/* DeepSeek V4 Flash's output projection A in S8 (cuda/flash_out.cuh): weights
 * and heads round to the nearest code, a token's product matches F64, a run's
 * leaves as the nearest E4M3 code, also where a head is a multiple of a row
 * and the sum is as long as it gets; no model.
 * DS4_FO_ROWS sets the timed length. */
#include "cuda/flash_out.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace flash_out;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

static std::mt19937_64 rng(5);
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

static bool report(const char *what, double have, double limit) {
    printf("%-52s %.6f%s\n", what, have, have <= limit ? "" : "  FAILED");
    return !(have <= limit);
}

static float bf16(uint16_t bits) {
    const uint32_t wide = (uint32_t)bits << 16;
    float v;
    memcpy(&v, &wide, sizeof v);
    return v;
}

static int check(uint32_t tokens) {
    // Rows of any length, in ggml's Q8_0 blocks.
    std::vector<uint8_t> blocks((size_t)LOW * COLS / 32 * 34);
    std::vector<float> w((size_t)LOW * COLS);
    for (uint32_t r = 0; r < LOW; r++) {
        const float gain = exp2f(normal(rng));
        for (uint32_t b = 0; b < COLS / 32; b++) {
            uint8_t *to = &blocks[((size_t)r * COLS / 32 + b) * 34];
            const __half h = __float2half(gain / 32);
            memcpy(to, &h, 2);
            for (uint32_t i = 0; i < 32; i++) {
                const int8_t q = (int8_t)fmaxf(-127, fminf(127, roundf(normal(rng) * 32)));
                to[2 + i] = (uint8_t)q;
                w[((size_t)r * COLS / 32 + b) * 32 + i] = q * __half2float(h);
            }
        }
    }
    auto *codes = device<int8_t>(w.size());
    auto *scales = device<float>(LOW);
    const flash_dense::sums zero{};
    auto *seen = device<flash_dense::sums>(1);
    CK(cudaMemcpy(seen, &zero, sizeof zero, cudaMemcpyHostToDevice));
    flash_dense::recode_rows<<<LOW, flash_dense::THREADS>>>(codes, scales, upload(blocks), seen);
    CK(cudaGetLastError());
    const auto c = fetch(codes, w.size());
    const auto cs = fetch(scales, LOW);
    double off = 0, norm = 0, longest = 0;
    for (uint32_t r = 0; r < LOW; r++) {
        double squares = 0, own = 0;
        for (uint32_t k = 0; k < COLS; k++) {
            const size_t i = (size_t)r * COLS + k;
            off = fmax(off, fabs(c[i] - w[i] / (double)cs[r]));
            squares += (double)c[i] * c[i];
            own += (double)w[i] * w[i];
        }
        norm = fmax(norm, sqrt(squares));
        longest = fmax(longest, own);
    }
    int failed = report("weights, most of a code off", off, 0.5001);
    failed += report("weights, longest row of codes", norm, 2048);  // 2^11: two such rows, 2^22
    failed += report("weights, longest row not seen", fabs(fetch(seen, 1)[0].span / longest - 1), 1e-5);

    // Heads: loud and quiet blocks, and a token whose groups repeat a row each.
    std::vector<float> heads((size_t)tokens * LOW / RANK * COLS);
    for (size_t b = 0; b < heads.size() / STAGE; b++) {
        const float gain = exp2f(2 * normal(rng));
        for (uint32_t i = 0; i < STAGE; i++) { heads[b * STAGE + i] = normal(rng) * gain; }
    }
    for (uint32_t g = 0; g < GROUPS; g++) {
        for (uint32_t k = 0; k < COLS; k++) { heads[(size_t)g * COLS + k] = w[((size_t)g * RANK + 5) * COLS + k]; }
    }
    auto *heads_d = upload(heads);
    auto *x = device<int8_t>(heads.size());
    auto *x_scale = device<uint16_t>(heads.size() / STAGE);
    encode<<<tokens * GROUPS, THREADS>>>(x, x_scale, heads_d);
    CK(cudaGetLastError());
    const auto xc = fetch(x, heads.size());
    const auto xs = fetch(x_scale, heads.size() / STAGE);
    off = 0;
    for (size_t i = 0; i < heads.size(); i++) { off = fmax(off, fabs(xc[i] - heads[i] / (double)bf16(xs[i / STAGE]))); }
    failed += report("heads, most of a code off", off, 0.5001);

    const auto product = [&](uint32_t t, uint32_t r, auto value) {
        double v = 0;
        const size_t from = ((size_t)t * GROUPS + r / RANK) * COLS;
        for (uint32_t k = 0; k < COLS; k++) { v += (double)c[(size_t)r * COLS + k] * value(from + k); }
        return v * cs[r];
    };
    auto *y = device<float>((size_t)3 * LOW);
    flash_dense::few<flash_dense::S8>(3, {(const uint8_t *)codes, y, LOW, scales}, {}, heads_d, COLS, GROUPS, {}, 0);
    CK(cudaGetLastError());
    const auto got = fetch(y, (size_t)3 * LOW);
    double diff = 0, all = 0;
    for (uint32_t i = 0; i < 3 * LOW; i += 7) {
        const double want = product(i / LOW, i % LOW, [&](size_t k) { return heads[k]; });
        diff += (got[i] - want) * (got[i] - want);
        all += want * want;
    }
    failed += report("3 tokens, F32 heads", sqrt(diff / all), 1e-5);

    const float top = [&] {
        double v = 0;
        for (uint32_t t = 0; t < tokens; t++) { for (uint32_t r = 0; r < LOW; r += 5) { v = fmax(v, fabs(product(t, r, [&](size_t k) { return heads[k]; }))); } }
        return (float)v;
    }();
    const float scale = flash_dense::fit(top * 1.5f);
    auto *low = device<uint8_t>((size_t)tokens * LOW);
    CK(cudaFuncSetAttribute(project, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(ring)));
    const run j{x, x_scale, codes, scales, low, scale, tokens};
    for (uint32_t blocks : {48u, 5u, j.items() + 3u}) {
        CK(cudaMemset(low, 0x7f, (size_t)tokens * LOW));
        project<<<blocks, THREADS, sizeof(ring)>>>(j);
        CK(cudaGetLastError());
        const auto out = fetch(low, (size_t)tokens * LOW);
        uint32_t wrong = 0, count = 0;
        for (size_t i = 0; i < out.size(); i += 5, count++) {
            const double want = product(i / LOW, i % LOW, [&](size_t k) { return xc[k] * (double)bf16(xs[k / STAGE]); }) * scale;
            // Half a code, and the whole numbers the sum rounded to on its way.
            double unit = 0;
            for (uint32_t k = 0; k < STAGES; k++) { unit = fmax(unit, bf16(xs[(i / LOW * GROUPS + i % LOW / RANK) * STAGES + k])); }
            __nv_fp8_e4m3 e;
            e.__x = out[i];
            wrong += !(fabs((float)e - want) <= fmax(fabs(want), 1.0 / 64) * (1.0 / 16 + 1e-4) + STAGES / 2 * unit * cs[i % LOW] * scale);
        }
        char name[64];
        snprintf(name, sizeof name, "%u tokens on %u blocks, share of codes wrong", tokens, blocks);
        failed += report(name, (double)wrong / count, 0);
    }
    return failed;
}

static void timing(uint32_t tokens) {
    auto *x = device<int8_t>((uint64_t)tokens * GROUPS * COLS), *w = device<int8_t>((uint64_t)LOW * COLS);
    auto *x_scale = device<uint16_t>((uint64_t)tokens * GROUPS * STAGES);
    auto *w_scale = device<float>(LOW);
    auto *low = device<uint8_t>((uint64_t)tokens * LOW);
    CK(cudaMemset(x, 1, (uint64_t)tokens * GROUPS * COLS));
    CK(cudaMemset(w, 1, (uint64_t)LOW * COLS));
    CK(cudaMemset(x_scale, 0x3f, (uint64_t)tokens * GROUPS * STAGES * 2));
    CK(cudaMemset(w_scale, 0, LOW * 4));
    const run j{x, x_scale, w, w_scale, low, 1.0f, tokens};
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = -1; i < 10; i++) {
        if (i == 0) { CK(cudaEventRecord(a)); }
        project<<<48, THREADS, sizeof(ring)>>>(j);
    }
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    printf("%u tokens: %.3f ms (%.0f TOPS)\n", tokens, ms / 10, 2e-9 * tokens * LOW * COLS / (ms / 10));
}

int main() {
    const char *v = getenv("DS4_FO_ROWS");
    const int failed = check(300);
    timing(v ? (uint32_t)atoi(v) : 1024);
    return failed != 0;
}
