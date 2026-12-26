/* Ling-3.3 DSpark kernels on synthetic weights:
 *
 *   router   the 128-expert drafter router against a host ranking
 *   experts  verify and draft rows' union pass against one row at a time
 *   kda      a verify pass and its rerun over the kept rows against
 *            glmvq_kda in place */
#include "cuda/l33_draft.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using bf16 = __nv_bfloat16;

static bool check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) { fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err)); }
    return err == cudaSuccess;
}

template <typename T>
struct device {
    T *p = nullptr;
    uint64_t n;
    explicit device(uint64_t count) : n(count) {
        if (!check(cudaMalloc(&p, n * sizeof(T)), "alloc") || !check(cudaMemset(p, 0, n * sizeof(T)), "zero")) { exit(1); }
    }
    explicit device(const std::vector<T> &v) : device(v.size()) { cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice); }
    device(const device &) = delete;
    ~device() { cudaFree(p); }
    std::vector<T> read() const {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
        return v;
    }
};

static std::vector<float> normals(uint64_t n, std::mt19937 &rng, float scale = 1.0f) {
    std::normal_distribution<float> unit(0.0f, scale);
    std::vector<float> v(n);
    for (auto &x : v) { x = __bfloat162float(__float2bfloat16_rn(unit(rng))); }
    return v;
}

static double apart(const std::vector<float> &a, const std::vector<float> &b, uint64_t from, uint64_t count) {
    double err = 0.0, norm = 0.0;
    for (uint64_t i = from; i < from + count; i++) {
        err += (a[i] - b[i]) * (double)(a[i] - b[i]);
        norm += b[i] * (double)b[i];
    }
    return std::sqrt(err / std::max(norm, 1e-30));
}

static bool router(std::mt19937 &rng) {
    constexpr uint32_t E = DS4_L33_DRAFT_EXPERTS, U = DS4_L33_DRAFT_USED, rows = 64;
    auto logits = normals(rows * E, rng, 2.0f);
    const auto bias = normals(E, rng, 0.05f);
    for (uint32_t e = 0; e < E; e++) { logits[e] = 0.5f; }   // one row of ties, broken by the bias
    device<int32_t> ids(rows * U);
    device<float> weights(rows * U);
    const device<float> d_logits(logits), d_bias(bias);
    l33_draft_router<<<rows, E>>>(ids.p, weights.p, d_logits.p, d_bias.p, 2.5f);
    if (!check(cudaDeviceSynchronize(), "router")) { return false; }
    const auto got = ids.read();
    const auto w = weights.read();
    uint32_t wrong = 0;
    for (uint32_t r = 0; r < rows; r++) {
        std::vector<float> p(E), s(E), group(8);
        for (uint32_t e = 0; e < E; e++) { p[e] = 1.0f / (1.0f + std::exp(-logits[r * E + e])); s[e] = p[e] + bias[e]; }
        for (uint32_t g = 0; g < 8; g++) {
            std::vector<float> v(s.begin() + g * 16, s.begin() + (g + 1) * 16);
            std::partial_sort(v.begin(), v.begin() + 2, v.end(), std::greater<float>());
            group[g] = v[0] + v[1];
        }
        const auto best = [](const std::vector<float> &v, uint32_t k) {
            std::vector<uint32_t> order(v.size());
            for (uint32_t i = 0; i < order.size(); i++) { order[i] = i; }
            std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return v[a] > v[b]; });
            order.resize(k);
            return order;
        };
        const auto keep = best(group, 4);
        for (uint32_t e = 0; e < E; e++) { if (std::find(keep.begin(), keep.end(), e / 16) == keep.end()) { s[e] = -INFINITY; } }
        const auto want = best(s, U);
        float sum = 0.0f;
        for (uint32_t e : want) { sum += p[e]; }
        for (uint32_t i = 0; i < U; i++) {
            wrong += got[r * U + i] != (int32_t)want[i] || std::fabs(w[r * U + i] - p[want[i]] / sum * 2.5f) > 1e-5f;
        }
    }
    printf("router: %u wrong of %u %s\n", wrong, rows * U, wrong ? "FAIL" : "ok");
    return !wrong;
}

/* Experts over a few distinct random matrices: `spread` experts per row, so
 * small values make rows share them. */
template <uint32_t BITS, uint32_t USED, uint32_t EXPERTS>
static bool experts(uint32_t rows, uint32_t spread, std::mt19937 &rng) {
    constexpr uint32_t H = DS4_L31_HIDDEN, F = DS4_L31_FFN, WORDS = 1u << BITS, DISTINCT = 12;
    const uint64_t main_bytes = (uint64_t)H * F * 3 / 16, plane_bytes = (uint64_t)H * F / 64;
    std::vector<uint8_t> codes(WORDS * 8), index(DISTINCT * 3 * main_bytes), plane(DISTINCT * 3 * plane_bytes);
    for (auto &c : codes) { c = (uint8_t)((rng() & 0x80) | (rng() % 0x48)); }
    for (auto &b : index) { b = (uint8_t)rng(); }
    for (auto &b : plane) { b = (uint8_t)rng(); }
    std::vector<__half> gain(DISTINCT * 3 * H);
    for (auto &g : gain) { g = __float2half(0.002f + 0.004f * (rng() % 1000) / 1000.0f); }
    const device<uint8_t> d_codes(codes), d_index(index), d_plane(plane);
    const device<__half> d_gain(gain);
    std::vector<glmvq_source> sources(DISTINCT * 3);
    for (uint32_t i = 0; i < sources.size(); i++) {
        const uint32_t height = i % 3 == 2 ? H : F, width = i % 3 == 2 ? F : H;
        glmvq_matrix m = {};
        m.main = d_index.p + i * main_bytes;
        m.plane = BITS == 13 ? d_plane.p + i * plane_bytes : nullptr;
        m.book = d_codes.p;
        m.gain = d_gain.p + i * H;
        m.rows = height;
        m.cols = width;
        m.precision = GLMVQ_E4M3;
        sources[i] = {nullptr, nullptr, m, height, width, GLMVQ_WEIGHT_VQ};
    }
    std::vector<uint32_t> table(3 * EXPERTS);
    for (uint32_t i = 0; i < table.size(); i++) { table[i] = i % EXPERTS % DISTINCT * 3 + i / EXPERTS; }
    std::vector<int32_t> selected(rows * USED);
    for (uint32_t r = 0; r < rows; r++) {
        std::vector<int32_t> all(spread);
        for (uint32_t e = 0; e < spread; e++) { all[e] = (int32_t)(e * (EXPERTS / spread)); }
        std::shuffle(all.begin(), all.end(), rng);
        std::copy_n(all.begin(), USED, &selected[r * USED]);
    }
    const auto input = normals((uint64_t)rows * H, rng), shared = normals((uint64_t)rows * H, rng, 0.1f);
    std::vector<float> weights(rows * USED);
    for (auto &w : weights) { w = 0.1f + (rng() % 100) / 200.0f; }
    const device<glmvq_source> d_sources(sources);
    const device<uint32_t> d_table(table);
    const device<int32_t> d_selected(selected);
    const device<float> d_input(input), d_shared(shared), d_weights(weights);
    device<float> all((uint64_t)rows * H), one((uint64_t)rows * H);
    device<uint8_t> scratch(l33_union_plan().bytes);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    bool ok = check(l33_union_prepare<BITS>(), "prepare");
    const auto run = [&](float *out, uint32_t row, uint32_t n) {
        return check(l33_union_launch<BITS, USED, EXPERTS>(scratch.p, d_sources.p, sms, out + (uint64_t)row * H,
            d_input.p + (uint64_t)row * H, d_selected.p + row * USED, d_weights.p + row * USED, d_table.p, d_codes.p, n,
            10.0f, d_shared.p + (uint64_t)row * H, GLMVQ_LAUNCH_PLAIN, 0), "experts");
    };
    ok = ok && run(all.p, 0, rows);
    for (uint32_t r = 0; r < rows; r++) { ok = ok && run(one.p, r, 1); }
    ok = ok && check(cudaDeviceSynchronize(), "experts");
    const auto a = all.read(), b = one.read();

    // One row against the weights themselves.
    double worst = 0.0;
    const auto word = [&](uint32_t m, uint64_t vector) {
        const uint8_t *p = &index[m * main_bytes + vector / 2 * 3];
        uint32_t v = vector & 1 ? p[1] >> 4 | (uint32_t)p[2] << 4 : p[0] | (uint32_t)(p[1] & 15) << 8;
        // The 13th bits are a row-major bit plane.
        if (BITS == 13) { v |= (uint32_t)(plane[m * plane_bytes + vector / 8] >> vector % 8 & 1) << 12; }
        return v;
    };
    const auto times = [&](uint32_t m, uint32_t row, const std::vector<float> &x) {
        const uint32_t cols = (uint32_t)x.size();
        double sum = 0.0;
        for (uint32_t c = 0; c < cols; c++) {
            const uint8_t code = codes[word(m, ((uint64_t)row * cols + c) / 8) * 8 + c % 8];
            sum += (double)__half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3))) * x[c];
        }
        return __bfloat162float(__float2bfloat16_rn((float)(sum * __half2float(gain[m * H + row]))));
    };
    const uint32_t r = rows - 1;
    const std::vector<float> x(input.begin() + (uint64_t)r * H, input.end());
    std::vector<double> want(64);
    for (uint32_t s = 0; ok && s < USED; s++) {
        const uint32_t e = (uint32_t)selected[r * USED + s] % DISTINCT * 3;
        std::vector<float> mid(F);
        for (uint32_t i = 0; i < F; i++) {
            const float g = times(e, i, x), u = times(e + 1, i, x), silu = g / (1.0f + std::exp(-g));
            mid[i] = __bfloat162float(__float2bfloat16_rn(std::min(silu, 10.0f) * std::max(-10.0f, std::min(u, 10.0f))));
        }
        for (uint32_t i = 0; i < want.size(); i++) { want[i] += times(e + 2, i, mid) * (double)weights[r * USED + s]; }
    }
    for (uint32_t i = 0; i < want.size(); i++) {
        const double have = a[(uint64_t)r * H + i], full = want[i] + shared[(uint64_t)r * H + i];
        worst = std::max(worst, std::fabs(have - full) / (std::fabs(full) + 0.1));
    }
    const double rel = apart(a, b, 0, a.size());
    ok = ok && rel < 1e-6 && worst < 0.02;
    printf("experts bits=%u used=%u rows=%u spread=%u: %.1e from one row at a time, %.1e from the weights %s\n", BITS, USED,
        rows, spread, rel, worst, ok ? "ok" : "FAIL");
    return ok;
}

static bool kda(uint32_t rows, uint32_t keep, std::mt19937 &rng) {
    constexpr uint32_t HEADS = DS4_L31_HEADS, D = GLMVQ_KDA_DIM, W = HEADS * D, STATE = W * D + 3 * W * GLMVQ_CONV;
    const auto start = normals(STATE, rng, 0.3f), q = normals(rows * W, rng), k = normals(rows * W, rng), v = normals(rows * W, rng);
    const auto forget = normals(rows * W, rng), beta = normals(rows * HEADS, rng), conv = normals(3 * W * GLMVQ_CONV, rng, 0.5f);
    const auto a_log = normals(HEADS, rng, 0.5f), bias = normals(W, rng);
    const device<float> d_q(q), d_k(k), d_v(v), d_f(forget), d_beta(beta), d_conv(conv), d_log(a_log), d_bias(bias), from(start);
    device<float> place(start), to(STATE), out(rows * W), ref(rows * W);
    const float *c = d_conv.p;
    const uint32_t step = W * GLMVQ_CONV;
    const auto run = [&](uint32_t n) {
        l33_kda<<<HEADS, D>>>(out.p, from.p, to.p, d_q.p, d_k.p, d_v.p, d_f.p, d_beta.p, c, c + step, c + 2 * step, d_log.p,
            d_bias.p, n, HEADS, -5.0f);
    };
    run(rows);
    bool ok = check(cudaDeviceSynchronize(), "kda");
    const auto outputs = out.read();
    run(keep);   // what a partial acceptance does
    float *tails = place.p + (uint64_t)W * D;
    glmvq_kda<true, GLMVQ_KDA_RELOAD, GLMVQ_KDA_VECTOR><<<HEADS, D>>>(ref.p, place.p, tails, tails + step, tails + 2 * step,
        d_q.p, d_k.p, d_v.p, d_f.p, d_beta.p, c, c + step, c + 2 * step, d_log.p, d_bias.p, keep, HEADS, -5.0f, glmvq_kda_snap{});
    ok = check(cudaDeviceSynchronize(), "kda") && ok;
    const auto state = to.read(), want = place.read(), kept = ref.read();
    const double rel = apart(state, want, 0, STATE), rel_out = apart(outputs, kept, 0, (uint64_t)keep * W);
    ok = ok && rel < 1e-5 && rel_out < 1e-4;
    printf("kda rows=%u keep=%u: state %.1e, outputs %.1e %s\n", rows, keep, rel, rel_out, ok ? "ok" : "FAIL");
    return ok;
}

int main() {
    std::mt19937 rng(33);
    bool ok = router(rng);
    ok = experts<12, 8, 512>(6, 12, rng) && ok;     // every expert shared, some by five or six rows
    ok = experts<12, 8, 512>(5, 512, rng) && ok;
    ok = experts<13, 8, 512>(6, 16, rng) && ok;     // two slices
    ok = experts<12, 4, 128>(5, 6, rng) && ok;
    ok = experts<12, 4, 128>(5, 128, rng) && ok;
    ok = kda(6, 6, rng) && kda(6, 1, rng) && kda(6, 4, rng) && kda(2, 1, rng) && ok;
    puts(ok ? "LING33_DRAFT_PASS" : "LING33_DRAFT_FAIL");
    return ok ? 0 : 1;
}
