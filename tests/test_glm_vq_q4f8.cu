// glmvq_q4f8 (E4M3 prefill Q4_K GEMM) against FP64 dots of the dequantized
// Q4_K weights. Exact: the device's own E4M3 operand and scale, so only the
// FP16 minimum term (64 dmin m, sub-block sums) and F32 accumulation remain
// (bound 1e-3). Rounded: the F32 input, which adds E4M3's activation error
// (~3% relative RMS; bound 5e-2). Shapes cover a
// partial minimum-term window (cols 1280 and 256), token tails and more
// tiles than SMs. BF16 rows must prepare the same bytes as their F32 values.
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include "../cuda/glm_vq_q4f8.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)
static std::mt19937 rng(17);

static float h2f(const uint8_t *p) { __half h; memcpy(&h, p, 2); return __half2float(h); }

static double weight(const uint8_t *block, uint32_t j) {
    const uint8_t *q = block + 4;
    const uint32_t p = j / 64, within = j % 64, sub = 2 * p + (within >= 32), l = within % 32;
    const uint8_t byte = block[16 + 32 * p + l];
    const int value = within < 32 ? byte & 15 : byte >> 4;
    const int sc = sub < 4 ? q[sub] & 63 : (q[sub + 4] & 15) | ((q[sub - 4] >> 6) << 4);
    const int m = sub < 4 ? q[sub + 4] & 63 : (q[sub + 4] >> 4) | ((q[sub] >> 6) << 4);
    return (double)h2f(block) * sc * value - (double)h2f(block + 2) * m;
}

static double e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e ? ldexp(1.0 + m / 8.0, e - 7) : ldexp((double)m, -9);
    return b & 0x80 ? -v : v;
}

// Byte of value k in a prepared row: per 64, [c 4][sub-block 2][8].
static size_t at(uint32_t k, uint32_t token, uint32_t tokens) {
    const size_t stage = (size_t)(k / 64) * tokens + token;
    return stage * 64 + (k / 8 % 4) * 16 + (k / 32 % 2) * 8 + k % 8;
}

template <typename T> static std::vector<uint8_t> prepared(const T *host, uint32_t tokens, uint32_t cols) {
    T *dx; void *scratch;
    const uint64_t bytes = glmvq_q4f8_bytes(tokens, cols);
    CK(cudaMalloc(&dx, (size_t)tokens * cols * sizeof(T))); CK(cudaMalloc(&scratch, bytes));
    CK(cudaMemcpy(dx, host, (size_t)tokens * cols * sizeof(T), cudaMemcpyHostToDevice));
    CK(cudaMemset(scratch, 0, bytes));
    CK(glmvq_q4f8_prepare(glmvq_q4f8_layout(scratch, tokens, cols), dx, tokens, cols, 0));
    std::vector<uint8_t> out(bytes);
    CK(cudaMemcpy(out.data(), scratch, bytes, cudaMemcpyDeviceToHost));
    CK(cudaFree(dx)); CK(cudaFree(scratch));
    return out;
}

int main() {
    CK(glmvq_q4f8_init());
    int failures = 0;
    struct Case { uint32_t rows, cols, tokens; };
    for (Case c : {Case{8192, 4096, 640}, Case{4096, 1280, 300}, Case{2048, 10240, 257}, Case{128, 256, 129},
            Case{512, 1536, 1000}, Case{4096, 8192, 256}, Case{15360, 5632, 257}}) {
        const uint32_t blocks = c.cols / GLMVQ_Q4_BLOCK;
        std::vector<uint8_t> w((size_t)c.rows * blocks * GLMVQ_Q4_BYTES);
        for (size_t b = 0; b < w.size() / GLMVQ_Q4_BYTES; b++) {
            uint8_t *block = w.data() + b * GLMVQ_Q4_BYTES;
            const __half d = __float2half(0.0005f + (rng() % 1000) * 1e-6f), dmin = __float2half(0.0002f + (rng() % 1000) * 1e-6f);
            memcpy(block, &d, 2); memcpy(block + 2, &dmin, 2);
            for (uint32_t i = 4; i < GLMVQ_Q4_BYTES; i++) { block[i] = rng() & 0xff; }
        }
        // Gaussian rows with a few large channels, as normed activations carry.
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t)c.tokens * c.cols);
        for (size_t i = 0; i < x.size(); i++) { x[i] = nd(rng) * (i % c.cols % 97 == 5 ? 30.0f : 1.0f); }
        uint8_t *dw; float *dx, *dy; void *scratch;
        CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dx, x.size() * 4));
        CK(cudaMalloc(&dy, (size_t)c.tokens * c.rows * 4)); CK(cudaMalloc(&scratch, glmvq_q4f8_bytes(c.tokens, c.cols)));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        const glmvq_q4f8_input in = glmvq_q4f8_layout(scratch, c.tokens, c.cols);
        CK(glmvq_q4f8_prepare(in, dx, c.tokens, c.cols, 0));
        CK(glmvq_q4f8_gemm(dw, in, dy, c.rows, c.cols, c.tokens, 0));
        std::vector<float> y((size_t)c.tokens * c.rows), scale(c.tokens);
        std::vector<uint8_t> xe((size_t)c.tokens * c.cols);
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(xe.data(), in.xe, xe.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(scale.data(), in.xscale, scale.size() * 4, cudaMemcpyDeviceToHost));

        // Chained products of the same input: the second starts beside the first.
        float *pair[2];
        for (float *&p : pair) { CK(cudaMalloc(&p, y.size() * 4)); CK(cudaMemset(p, 0xff, y.size() * 4)); }
        CK(glmvq_q4f8_gemm(dw, in, pair[0], c.rows, c.cols, c.tokens, 0));
        CK(glmvq_q4f8_gemm(dw, in, pair[1], c.rows, c.cols, c.tokens, 0, GLMVQ_LAUNCH_PDL));
        for (float *p : pair) {
            std::vector<float> chained(y.size());
            CK(cudaMemcpy(chained.data(), p, y.size() * 4, cudaMemcpyDeviceToHost));
            if (memcmp(chained.data(), y.data(), y.size() * 4)) { printf("  a chained product differs\n"); failures++; }
            CK(cudaFree(p));
        }

        // Sampled outputs, every token tail included.
        double err = 0, ref2 = 0, rerr = 0, rref2 = 0;
        for (uint32_t i = 0; i < 2048; i++) {
            const uint32_t t = i < 64 ? c.tokens - 1 - i % 8 : rng() % c.tokens, r = rng() % c.rows;
            double exact = 0, real = 0;
            for (uint32_t k = 0; k < c.cols; k++) {
                const double wk = weight(w.data() + ((size_t)r * blocks + k / GLMVQ_Q4_BLOCK) * GLMVQ_Q4_BYTES, k % GLMVQ_Q4_BLOCK);
                exact += wk * e4m3(xe[at(k, t, c.tokens)]);
                real += wk * x[(size_t)t * c.cols + k];
            }
            exact *= (double)scale[t] * (1u << GLMVQ_Q4P_SHIFT);
            const double got = y[(size_t)t * c.rows + r];
            err += (got - exact) * (got - exact); ref2 += exact * exact;
            rerr += (got - real) * (got - real); rref2 += real * real;
        }
        const double rel = sqrt(err / ref2), rounded = sqrt(rerr / rref2);
        printf("rows=%u cols=%u tokens=%u: exact relRMS %.3g, vs F32 input %.3g\n", c.rows, c.cols, c.tokens, rel, rounded);
        if (!(rel < 1e-3) || !(rounded < 5e-2)) { failures++; }

        // BF16 rows of BF16-rounded values and the SwiGLU input prepare the same bytes.
        std::vector<__nv_bfloat16> xb(x.size());
        for (size_t i = 0; i < x.size(); i++) { xb[i] = __float2bfloat16_rn(x[i]); x[i] = __bfloat162float(xb[i]); }
        if (prepared(xb.data(), c.tokens, c.cols) != prepared(x.data(), c.tokens, c.cols)) {
            printf("  BF16 rows prepare a different operand\n");
            failures++;
        }
        CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(scratch));
    }
    puts(failures ? "GLMVQ_Q4F8_FAIL" : "GLMVQ_Q4F8_PASS");
    return failures != 0;
}
