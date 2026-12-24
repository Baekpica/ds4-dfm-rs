/* DeepSeek V4 Flash's fused hyper-connection step (cuda/flash_hc.cuh) against
 * a plain F64 evaluation: a chain of steps from an F32 state back to one, a
 * few channels far above the rest, a last block of tokens that is not full;
 * and one decoded token (cuda/hc4_decode.cuh) at Flash's and Pro's width.
 * No model. DS4_FHC_ROWS sets the timed length. */
#include "cuda/flash_hc.cuh"
#include "cuda/hc4_decode.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace flash_hc;

static constexpr float HC_EPS = 1e-6f, EPS = 1e-6f;
static constexpr uint32_t SINKHORN = 20;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

static std::mt19937_64 rng(7);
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

static std::vector<float> noise(uint64_t count, float scale) {
    std::vector<float> v(count);
    for (auto &x : v) { x = normal(rng) * scale; }
    return v;
}

struct mixer {
    std::vector<__half> fn;
    std::vector<float> scale, base, norm;

    explicit mixer(uint32_t dim = DIM) : fn((size_t)MIXES * HC * dim), scale(3), base(noise(MIXES, 1.0f)), norm(dim) {
        for (auto &x : fn) { x = __float2half(normal(rng) * 0.01f); }
        for (auto &x : scale) { x = 0.5f + 0.1f * normal(rng); }
        for (auto &x : norm) { x = 0.05f + 0.02f * fabsf(normal(rng)); }
    }
};

// One token, plainly: state S and the last mixes become S', the next mixes and x.
struct token {
    uint32_t dim;
    std::vector<double> state, x;
    double mix[MIXES] = {};

    explicit token(uint32_t width = DIM) : dim(width), state((size_t)HC * width), x(width) {}

    void expand(const std::vector<double> &f) {
        std::vector<double> to(state.size());
        for (uint32_t k = 0; k < HC; k++) {
            for (uint32_t c = 0; c < dim; c++) {
                double v = mix[HC + k] * f[c];
                for (uint32_t j = 0; j < HC; j++) { v += mix[2 * HC + j * HC + k] * state[(size_t)j * dim + c]; }
                to[(size_t)k * dim + c] = v;
            }
        }
        state = to;
    }

    void open(const mixer &w) {
        double square = 0, m[MIXES] = {};
        for (double v : state) { square += v * v; }
        const double flat = 1 / sqrt(square / (HC * dim) + EPS);
        for (uint32_t r = 0; r < MIXES; r++) {
            for (size_t i = 0; i < state.size(); i++) { m[r] += (double)__half2float(w.fn[r * state.size() + i]) * state[i]; }
            m[r] *= flat;
        }
        for (uint32_t i = 0; i < HC; i++) {
            mix[i] = 1 / (1 + exp(-(m[i] * w.scale[0] + w.base[i]))) + HC_EPS;
            mix[HC + i] = 2 / (1 + exp(-(m[HC + i] * w.scale[1] + w.base[HC + i])));
        }
        double *c = mix + 2 * HC;
        for (uint32_t j = 0; j < HC; j++) {
            double sum = 0;
            for (uint32_t k = 0; k < HC; k++) { sum += c[j * HC + k] = exp(m[2 * HC + j * HC + k] * w.scale[2] + w.base[2 * HC + j * HC + k]); }
            for (uint32_t k = 0; k < HC; k++) { c[j * HC + k] = c[j * HC + k] / sum + HC_EPS; }
        }
        auto even = [&](uint32_t outer, uint32_t inner) {
            for (uint32_t a = 0; a < HC; a++) {
                double sum = HC_EPS;
                for (uint32_t b = 0; b < HC; b++) { sum += c[a * outer + b * inner]; }
                for (uint32_t b = 0; b < HC; b++) { c[a * outer + b * inner] /= sum; }
            }
        };
        even(1, HC);
        for (uint32_t i = 1; i < SINKHORN; i++) { even(HC, 1); even(1, HC); }

        double norm = 0;
        for (uint32_t i = 0; i < dim; i++) {
            x[i] = 0;
            for (uint32_t h = 0; h < HC; h++) { x[i] += mix[h] * state[(size_t)h * dim + i]; }
            norm += x[i] * x[i];
        }
        for (uint32_t i = 0; i < dim; i++) { x[i] *= w.norm[i] / sqrt(norm / dim + EPS); }
    }
};

struct error {
    double diff = 0, norm = 0;
    void add(double have, double want) { diff += (have - want) * (have - want); norm += want * want; }
    double rel() const { return sqrt(diff / norm); }
};

template <typename F> static float milliseconds(F run) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    run();
    CK(cudaEventRecord(a));
    for (int i = 0; i < 10; i++) { run(); }
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms / 10;
}

template <stage AT> static void launch(__nv_bfloat16 *state, const float *open, float *close, block_out out, block_in in, float *split, uint32_t rows) {
    CK(cudaFuncSetAttribute(step<AT>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared)));
    step<AT><<<(rows + TOKENS - 1) / TOKENS, THREADS, sizeof(shared)>>>(state, open, close, out, in, split, rows);
    CK(cudaGetLastError());
}

static int check(uint32_t rows) {
    std::vector<float> first = noise((size_t)rows * HC * DIM, 0.3f);
    for (uint32_t t = 0; t < rows; t++) {
        for (uint32_t k = 0; k < HC; k++) { first[((size_t)t * HC + k) * DIM + 77] = 40 + normal(rng); }
    }
    std::vector<token> want(rows);
    for (uint32_t t = 0; t < rows; t++) {
        for (uint32_t i = 0; i < HC * DIM; i++) { want[t].state[i] = first[(size_t)t * HC * DIM + i]; }
    }
    auto *open = upload(first), *close = device<float>(first.size()), *split = device<float>((size_t)rows * MIXES);
    auto *state = device<__nv_bfloat16>(first.size());
    auto *half = device<__half>((size_t)rows * DIM);
    auto *codes = device<uint8_t>((size_t)rows * DIM), *tiles = device<uint8_t>((size_t)rows * DIM);
    auto *tiles_scale = device<float>(rows);
    constexpr float SCALE = 64.0f;

    int failed = 0;
    for (uint32_t i = 0; i < 4; i++) {
        const mixer w;
        const block_in in{upload(w.fn), upload(w.scale), upload(w.base), upload(w.norm), SINKHORN, HC_EPS, EPS, half, codes, i & 1 ? nullptr : tiles, tiles_scale, SCALE};
        block_out out{};
        const std::vector<float> weights = noise((size_t)rows * USED, 0.5f);
        std::vector<__nv_bfloat16> f((size_t)rows * DIM);
        for (auto &v : f) { v = __float2bfloat16(normal(rng) * 0.2f); }
        std::vector<__nv_bfloat16> routed((size_t)rows * USED * DIM);
        std::vector<uint32_t> place((size_t)rows * USED);
        for (size_t k = 0; k < place.size(); k++) { place[k] = (uint32_t)k; }
        std::shuffle(place.begin(), place.end(), rng);
        for (auto &v : routed) { v = __float2bfloat16(normal(rng) * 0.1f); }
        out.f = upload(f);
        if (i == 2) { out.routed = upload(routed); out.place = upload(place); out.weights = upload(weights); }
        for (uint32_t t = 0; t < rows; t++) {
            if (!i) { want[t].open(w); continue; }
            std::vector<double> sum(DIM);
            for (uint32_t c = 0; c < DIM; c++) {
                sum[c] = __bfloat162float(f[(size_t)t * DIM + c]);
                for (uint32_t e = 0; e < USED && i == 2; e++) {
                    sum[c] += (double)weights[(size_t)t * USED + e] * __bfloat162float(routed[(size_t)place[(size_t)t * USED + e] * DIM + c]);
                }
            }
            want[t].expand(sum);
            if (i < 3) { want[t].open(w); }
        }
        if (i == 0) { launch<OPEN>(state, open, nullptr, out, in, split, rows); }
        else if (i < 3) { launch<STEP>(state, nullptr, nullptr, out, in, split, rows); }
        else { launch<CLOSE>(state, nullptr, close, out, in, split, rows); }
        CK(cudaDeviceSynchronize());

        error se, me, xe, ce;
        float off = 0;                 // of the expert tiles' S8 from x, in codes
        if (i == 3) {
            const auto got = fetch(close, first.size());
            for (size_t k = 0; k < got.size(); k++) { se.add(got[k], want[k / (HC * DIM)].state[k % (HC * DIM)]); }
        } else {
            const auto got = fetch(state, first.size());
            const auto mix = fetch(split, (size_t)rows * MIXES);
            const auto x = fetch(half, (size_t)rows * DIM);
            const auto c8 = fetch(codes, (size_t)rows * DIM), t8 = fetch(tiles, (size_t)rows * DIM);
            const auto ts = fetch(tiles_scale, rows);
            for (size_t k = 0; k < got.size(); k++) { se.add(__bfloat162float(got[k]), want[k / (HC * DIM)].state[k % (HC * DIM)]); }
            for (size_t k = 0; k < mix.size(); k++) { me.add(mix[k], want[k / MIXES].mix[k % MIXES]); }
            for (size_t k = 0; k < x.size(); k++) {
                const double v = want[k / DIM].x[k % DIM];
                xe.add(__half2float(x[k]), v);
                __nv_fp8_e4m3 e;
                e.__x = c8[k];
                ce.add((float)e / SCALE, v);
                const int8_t code = (int8_t)t8[k / DIM * DIM + beam_w_perm((uint32_t)(k % DIM))];
                if (in.tiles) { off = std::max(off, fabsf(__half2float(x[k]) / ts[k / DIM] - code)); }
            }
        }
        const bool ok = se.rel() < 0.004 && (i == 3 || (me.rel() < 0.002 && xe.rel() < 0.004 && ce.rel() < 0.03 && off < 0.51f));
        printf("%4u tokens, %-22s state %.5f", rows, i == 0 ? "F32 state in" : i == 1 ? "after attention" : i == 2 ? "after routed experts" : "F32 state out", se.rel());
        if (i < 3) { printf("  mixes %.5f  x %.5f  E4M3 %.5f", me.rel(), xe.rel(), ce.rel()); }
        if (i < 3 && in.tiles) { printf("  S8 within %.3f codes", off); }
        printf("%s\n", ok ? "" : "  FAILED");
        failed += !ok;
    }
    for (void *p : {(void *)open, (void *)close, (void *)split, (void *)state, (void *)half, (void *)codes, (void *)tiles, (void *)tiles_scale}) { CK(cudaFree(p)); }
    return failed;
}

// Twice, since the first launch leaves the posts for the second.
template <uint32_t D> static int check_one() {
    const mixer w(D);
    token want(D);
    auto x = noise((size_t)HC * D, 0.3f);
    for (uint32_t k = 0; k < HC; k++) { x[(size_t)k * D + 77] = 40 + normal(rng); }
    for (size_t i = 0; i < x.size(); i++) { want.state[i] = x[i]; }
    want.open(w);
    const hc4_decode::output to{device<float>(D), device<float>(D), device<float>(MIXES), device<float>(MIXES),
        device<int8_t>(D), device<float>(D / 32), device<hc4_decode::q8_1>(D / 32)};
    auto *posts = device<uint32_t>(hc4_decode::POSTS);
    CK(hc4_decode::clear(posts));
    const hc4_decode::input in{upload(x), upload(w.fn), upload(w.scale), upload(w.base), upload(w.norm), SINKHORN, HC_EPS, EPS};
    const auto run = [&] { CK(hc4_decode::run(D, in, to, posts, 0)); };
    run();
    const float ms = milliseconds(run);

    error me, xe;
    float off = 0;                     // of both codes from x, in codes
    const auto split = fetch(to.split, MIXES), y = fetch(to.normed, D), scale = fetch(to.q8_0_scale, D / 32);
    const auto q = fetch(to.q8_0, D);
    const auto blocks = fetch(to.blocks, D / 32);
    for (uint32_t i = 0; i < MIXES; i++) { me.add(split[i], want.mix[i]); }
    for (uint32_t i = 0; i < D; i++) {
        xe.add(y[i], want.x[i]);
        const auto &b = blocks[i / 32];
        off = std::max(off, std::max(fabsf(y[i] / scale[i / 32] - q[i]), fabsf(y[i] / __half2float(b.ds.x) - b.qs[i % 32])));
    }
    const bool ok = me.rel() < 1e-5 && xe.rel() < 1e-5 && off < 0.6f;   // the blocks' scale is an F16
    printf("one token of %u: mixes %.7f  x %.7f  codes within %.3f, %.1f us%s\n", D, me.rel(), xe.rel(), off, ms * 1e3, ok ? "" : "  FAILED");
    return !ok;
}

static void timing(uint32_t rows) {
    const mixer w;
    auto *state = device<__nv_bfloat16>((size_t)rows * HC * DIM), *routed = device<__nv_bfloat16>((size_t)rows * USED * DIM);
    auto *wide = device<float>((size_t)rows * HC * DIM), *split = device<float>((size_t)rows * MIXES);
    auto *weights = device<float>((size_t)rows * USED);
    auto *f = device<__nv_bfloat16>((size_t)rows * DIM);
    CK(cudaMemset(state, 0, (size_t)rows * HC * DIM * 2));
    CK(cudaMemset(routed, 0, (size_t)rows * USED * DIM * 2));
    CK(cudaMemset(wide, 0, (size_t)rows * HC * DIM * 4));
    CK(cudaMemset(f, 0, (size_t)rows * DIM * 2));
    CK(cudaMemset(split, 0, (size_t)rows * MIXES * 4));
    CK(cudaMemset(weights, 0, (size_t)rows * USED * 4));
    std::vector<uint32_t> place((size_t)rows * USED);
    for (size_t k = 0; k < place.size(); k++) { place[k] = (uint32_t)k; }
    std::shuffle(place.begin(), place.end(), rng);
    const block_in in{upload(w.fn), upload(w.scale), upload(w.base), upload(w.norm), SINKHORN, HC_EPS, EPS, device<__half>((size_t)rows * DIM),
        device<uint8_t>((size_t)rows * DIM), device<uint8_t>((size_t)rows * DIM), device<float>(rows), 64.0f};
    const block_out plain{f}, experts{f, routed, upload(place), weights};
    printf("%u tokens: F32 in %.2f ms, after attention %.2f, after routed experts %.2f, F32 out %.2f\n", rows,
        milliseconds([&] { launch<OPEN>(state, wide, nullptr, {}, in, split, rows); }),
        milliseconds([&] { launch<STEP>(state, nullptr, nullptr, plain, in, split, rows); }),
        milliseconds([&] { launch<STEP>(state, nullptr, nullptr, experts, in, split, rows); }),
        milliseconds([&] { launch<CLOSE>(state, nullptr, wide, experts, in, split, rows); }));
}

int main() {
    const char *v = getenv("DS4_FHC_ROWS");
    const int failed = check(21) + check_one<4096>() + check_one<7168>();
    timing(v ? (uint32_t)atoi(v) : 1024);
    return failed != 0;
}
