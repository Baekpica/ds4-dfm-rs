// The fused passes of Ling's vision tower (cuda/l32_vit_rows.cuh) against the
// separate steps in F64, each rounded to the BF16 rows the next product reads.
#include <cmath>
#include <cstdio>
#include <vector>

#include "cuda/l32_vit_rows.cuh"

enum { ROWS = 70, D = L32_VIT_WIDTH, FF = 4304 };

static std::vector<float> noise(size_t n, float scale, uint32_t s) {
    std::vector<float> v(n);
    for (float &x : v) {
        s = s * 1664525u + 1013904223u;
        x = ((float)(s >> 8) / 16777216.0f - 0.5f) * 2.0f * scale;
    }
    return v;
}

template<typename T>
static T *put(const std::vector<T> &v) {
    T *p;
    cudaMalloc(&p, v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template<typename T>
static std::vector<T> get(const T *p, size_t n) {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}

static __nv_bfloat16 *rows16(size_t n) {
    __nv_bfloat16 *p;
    cudaMalloc(&p, n * sizeof(__nv_bfloat16));
    cudaMemset(p, 0xff, n * sizeof(__nv_bfloat16));
    return p;
}

// BF16 keeps eight bits: half a step, and the F32 pass's own error.
static bool near(const char *what, __nv_bfloat16 got, double want, size_t at) {
    const double g = __bfloat162float(got);
    if (std::fabs(g - want) <= std::fabs(want) * (1.0 / 256.0) + 2e-5) { return true; }
    printf("%s: value %zu is %g, not %g  FAIL\n", what, at, g, want);
    return false;
}

static bool norm(bool residual) {
    std::vector<float> hidden = noise(ROWS * D, 3.0f, 7), x = noise(ROWS * D, 1.0f, 11), bias = noise(D, 0.2f, 13);
    std::vector<float> gain = noise(D, 1.5f, 17), shift = noise(D, 0.3f, 19);
    float *h = put(hidden);
    __nv_bfloat16 *out = rows16(ROWS * D);
    l32_vit_norm<<<ROWS, L32_VIT_LN_THREADS>>>(out, h, residual ? put(x) : nullptr, put(bias), put(gain), put(shift), 1e-6f);
    const auto got = get(out, ROWS * D);
    const auto kept = get(h, ROWS * D);
    for (size_t r = 0; r < ROWS; r++) {
        double mean = 0.0, square = 0.0;
        for (size_t d = 0; d < D; d++) {
            float &v = hidden[r * D + d];
            if (residual) { v += x[r * D + d] + bias[d]; }
            if (kept[r * D + d] != v) { printf("norm: residual %zu  FAIL\n", r * D + d); return false; }
            mean += v / (double)D;
        }
        for (size_t d = 0; d < D; d++) { square += std::pow(hidden[r * D + d] - mean, 2); }
        const double inv = 1.0 / std::sqrt(square / D + 1e-6);
        for (size_t d = 0; d < D; d++) {
            if (!near("norm", got[r * D + d], (hidden[r * D + d] - mean) * inv * gain[d] + shift[d], r * D + d)) { return false; }
        }
    }
    return true;
}

static bool planes() {
    const std::vector<float> qkv = noise(ROWS * 3 * D, 4.0f, 23), bias = noise(3 * D, 0.5f, 29);
    std::vector<int32_t> height(ROWS), width(ROWS);
    for (int r = 0; r < ROWS; r++) { height[r] = r * 3; width[r] = 200 - r; }
    __nv_bfloat16 *q = rows16(ROWS * D), *kv = rows16(2 * ROWS * D);
    // In two chunks of rows, as the tower runs it.
    const float *src = put(qkv), *b = put(bias);
    const int32_t *h = put(height), *w = put(width);
    for (uint32_t at = 0, n = ROWS / 3; at < ROWS; at += n, n = ROWS - at) {
        l32_vit_qkv<<<n, L32_VIT_LANES * L32_VIT_HALF>>>(q + at * D, kv + at * D, src + at * 3 * D, b, h + at, w + at, ROWS, 1e4f);
    }
    const auto gq = get(q, ROWS * D), gkv = get(kv, 2 * ROWS * D);
    const size_t half = L32_VIT_HALF, axis = half / 2;
    for (size_t r = 0; r < ROWS; r++) {
        for (size_t p = 0; p < 3; p++) {
            const __nv_bfloat16 *got = p == 0 ? &gq[r * D] : &gkv[((p - 1) * ROWS + r) * D];
            for (size_t d = 0; d < D; d++) {
                const size_t lane = d % L32_VIT_HEAD, f = lane % half, lo = d - lane + f, hi = lo + half;
                const double a = (double)qkv[(3 * r + p) * D + lo] + bias[p * D + lo];
                const double c = (double)qkv[(3 * r + p) * D + hi] + bias[p * D + hi];
                const double angle = (f < axis ? height[r] : width[r]) * std::pow(1e4, -2.0 * (f % axis) / half);
                const double turned = lane < half ? a * std::cos(angle) - c * std::sin(angle)
                                                  : c * std::cos(angle) + a * std::sin(angle);
                // A turn cancels: its error is of the pair's size.
                const double want = p == 2 ? (lane < half ? a : c) : turned, slack = (std::fabs(a) + std::fabs(c)) * 2e-4;
                if (std::fabs(__bfloat162float(got[d]) - want) > std::fabs(want) / 256.0 + slack) {
                    printf("planes: row %zu plane %zu lane %zu  FAIL\n", r, p, d);
                    return false;
                }
            }
        }
    }
    return true;
}

template<bool exact>
static bool gelu() {
    const size_t count = (size_t)ROWS * FF - 5;
    const std::vector<float> x = noise(count, 6.0f, 31), bias = noise(FF, 0.5f, 37);
    __nv_bfloat16 *out = rows16(count);
    l32_vit_gelu<exact><<<(uint32_t)((count + 255) / 256), 256>>>(out, put(x), put(bias), count, FF);
    const auto got = get(out, count);
    for (size_t i = 0; i < count; i++) {
        const double v = (double)x[i] + bias[i % FF];
        const double gate = exact ? std::erf(v * std::sqrt(0.5))
                                  : std::tanh(std::sqrt(2.0 / M_PI) * (v + 0.044715 * v * v * v));
        if (!near(exact ? "exact gelu" : "tanh gelu", got[i], 0.5 * v * (1.0 + gate), i)) { return false; }
    }
    return true;
}

int main() {
    const bool ok = norm(true) && norm(false) && planes() && gelu<false>() && gelu<true>() &&
        cudaDeviceSynchronize() == cudaSuccess;
    printf("Ling tower passes: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
