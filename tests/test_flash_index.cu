/* DeepSeek V4 Flash's key index (cuda/flash_index.cuh): every token of a run,
 * and each decoded one, gets the best 512 keys a plain evaluation finds, whether all
 * scores are ranked or only those above a sampled floor, also where every key
 * ties and where a floor kept too few pairs or too many; no model.
 * DS4_FI_ROWS and DS4_FI_KEYS set the timed run. */
#include "cuda/flash_index.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifndef DS4_CUDA_HAVE_MXF4
int main() {
    printf("test_flash_index: SKIP, MXF4 needs CUDA_ARCH=sm_121\n");
    return 0;
}
#else
using namespace flash_index;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

static std::mt19937 rng(7);

template <typename T> static T *upload(const std::vector<T> &v) {
    void *p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return (T *)p;
}

struct rows_of {
    std::vector<uint8_t> codes;
    std::vector<float> scales;
    explicit rows_of(uint64_t n) : codes(n * CODES), scales(n * SCALES) {
        for (auto &c : codes) { c = rng(); }
        for (auto &s : scales) { s = exp2f((int)(rng() % 4) - 5); }
    }
    // Twice each value, an integer.
    std::vector<int8_t> twice() const {
        static const int8_t level[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        std::vector<int8_t> v(codes.size() * 2);
        for (uint64_t i = 0; i < v.size(); i++) {
            const uint32_t code = codes[i / 2] >> i % 2 * 4 & 15;
            v[i] = code & 8 ? -level[code & 7] : level[code & 7];
        }
        return v;
    }
};

struct fixture {
    uint32_t tokens, n, seen;
    rows_of q, k;
    std::vector<float> w;
    queries dq;
    keys dk;

    fixture(uint32_t tokens_, uint32_t n_, uint32_t seen_, bool same) : tokens(tokens_), n(n_), seen(seen_),
            q((uint64_t)tokens_ * HEADS), k(n_), w((uint64_t)tokens_ * HEADS) {
        std::normal_distribution<float> normal;
        for (auto &v : w) { v = normal(rng); }
        for (uint32_t i = 1; same && i < n; i++) {
            std::copy_n(&k.codes[0], CODES, &k.codes[(uint64_t)i * CODES]);
            std::copy_n(&k.scales[0], SCALES, &k.scales[(uint64_t)i * SCALES]);
        }
        dq = {upload(q.codes), upload(q.scales), upload(w), tokens};
        dk = {upload(k.codes), upload(k.scales), n, 4, seen};
    }
    ~fixture() {
        for (const void *p : {(const void *)dq.codes, (const void *)dq.scales, (const void *)dq.weights,
                (const void *)dk.codes, (const void *)dk.scales}) { CK(cudaFree((void *)p)); }
    }

    // Tokens whose picks are not their best keys in ascending order.
    uint32_t wrong(const std::vector<int32_t> &picks) const {
        const std::vector<int8_t> a = q.twice(), b = k.twice();
        uint32_t bad = 0;
        std::vector<std::pair<float, uint32_t>> best;
        for (uint32_t t = 0; t < tokens; t++) {
            const uint32_t visible = std::min((seen + t) / 4, n), want = std::min<uint32_t>(visible, TOP);
            best.resize(visible);
            for (uint32_t key = 0; key < visible; key++) {
                float sum = 0;
                for (uint32_t h = 0; h < HEADS; h++) {
                    const uint64_t row = (uint64_t)t * HEADS + h;
                    float dot = 0;   // exact, as the products share a grid
                    for (uint32_t block = 0; block < SCALES; block++) {
                        int32_t units = 0;
                        for (uint32_t i = 0; i < 32; i++) {
                            units += a[row * DIM + block * 32 + i] * b[(uint64_t)key * DIM + block * 32 + i];
                        }
                        dot += units * 0.25f * q.scales[row * SCALES + block] * k.scales[(uint64_t)key * SCALES + block];
                    }
                    sum = fmaf(std::max(dot, 0.f), w[row], sum);
                }
                best[key] = {-sum, key};
            }
            std::nth_element(best.begin(), best.begin() + want - (want == visible), best.end());
            std::vector<int32_t> expect(want);
            for (uint32_t i = 0; i < want; i++) { expect[i] = best[i].second; }
            std::sort(expect.begin(), expect.end());

            const int32_t *have = &picks[(uint64_t)t * TOP];
            std::vector<int32_t> seen_picks;
            std::copy_if(have, have + TOP, std::back_inserter(seen_picks), [&](int32_t p) { return (uint32_t)p < visible; });
            bad += seen_picks != expect || !std::is_sorted(have, have + TOP);
        }
        return bad;
    }
};

static std::vector<int32_t> fetch(const int32_t *p, uint64_t n) {
    std::vector<int32_t> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
    return v;
}

// Scratch for the whole of a run's pairs.
static uint64_t room(uint32_t tokens, uint32_t n) {
    return (uint64_t)tokens * (CAP * sizeof(uint64_t) + n / STEP * sizeof(float) + 64);
}

enum content { TEXT, ONE_TOKEN };
enum floors { SAMPLED, TOO_HIGH, TOO_LOW };

static uint32_t check(const char *what, uint32_t tokens, uint32_t n, uint32_t seen, content c, floors f = SAMPLED) {
    const fixture x(tokens, n, seen, c == ONE_TOKEN);
    const uint64_t bytes = room(tokens, n);
    int32_t *picks;
    void *work;
    CK(cudaMalloc(&picks, (uint64_t)tokens * TOP * sizeof(int32_t)));
    CK(cudaMalloc(&work, bytes));
    bool ok = run(picks, work, bytes, x.dq, x.dk, 48, nullptr);
    if (f != SAMPLED) {   // run once more from counts such a floor would leave
        const std::vector<uint32_t> count(tokens, f == TOO_HIGH ? TOP - 1 : CAP + 1);
        uint32_t *left = upload(count);
        CK(cudaMemset(picks, 0xff, (uint64_t)tokens * TOP * sizeof(int32_t)));
        select<<<(tokens + RANKERS - 1) / RANKERS, RANKERS * 32>>>(picks, nullptr, pairs{(uint64_t *)work, left, CAP}, x.dq, x.dk);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaFree(left));
    }
    const uint32_t bad = ok ? x.wrong(fetch(picks, (uint64_t)tokens * TOP)) : tokens;
    CK(cudaFree(work));
    CK(cudaFree(picks));
    printf("%-34s %4u tokens %6u keys: %u wrong%s\n", what, tokens, n, bad, bad ? "  FAILED" : "");
    return bad;
}

// Decoded tokens, one or each in a bank of its own; their counts lie on the device, and the one at the launch is stale.
static uint32_t check_few(const char *what, uint32_t tokens, uint32_t n, content c) {
    const fixture x(tokens, n, n * 4, c == ONE_TOKEN);
    const uint32_t cap = n + 3;
    const uint64_t bytes = (cap + READ) * sizeof(float);
    std::vector<uint8_t> codes((uint64_t)tokens * cap * CODES, 0x77);
    std::vector<float> scales((uint64_t)tokens * cap * SCALES, 1.0f);
    std::vector<int32_t> position, sequence;
    for (uint32_t t = 0; t < tokens; t++) {   // the last token's bank comes first
        position.push_back(n * 4 + t);
        sequence.push_back(tokens - 1 - t);
        std::copy(x.k.codes.begin(), x.k.codes.end(), &codes[(uint64_t)sequence[t] * cap * CODES]);
        std::copy(x.k.scales.begin(), x.k.scales.end(), &scales[(uint64_t)sequence[t] * cap * SCALES]);
    }
    int32_t *picks;
    float *scores;
    CK(cudaMalloc(&picks, tokens * TOP * sizeof(int32_t)));
    CK(cudaMalloc(&scores, bytes));
    const keys k{upload(codes), upload(scales), TOP + 1, 4, 0};
    const lone at{upload(std::vector<uint32_t>{tokens > 1 ? n + 2 : n}), tokens > 1 ? upload(position) : nullptr,
        tokens > 1 ? upload(sequence) : nullptr, cap};
    const bool ok = few(picks, scores, bytes, x.dq, k, at, cap, 48, nullptr);
    CK(cudaGetLastError());
    const uint32_t bad = ok ? x.wrong(fetch(picks, tokens * TOP)) : tokens;
    double best = 1e9;
    for (int i = 0; ok && i < 9; i++) {
        CK(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        few(picks, scores, bytes, x.dq, k, at, cap, 48, nullptr);
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
    }
    for (const void *p : {(const void *)picks, (const void *)scores, (const void *)k.codes, (const void *)k.scales,
            (const void *)at.live, (const void *)at.position, (const void *)at.sequence}) { CK(cudaFree((void *)p)); }
    printf("%-34s %4u tokens %6u keys: %u wrong, %.1f us%s\n", what, tokens, n, bad, best, bad ? "  FAILED" : "");
    return bad;
}

static void timed(uint32_t tokens, uint32_t n) {
    const fixture x(tokens, n, n * 4 - tokens + 1, false);
    const uint64_t bytes = room(tokens, n);
    int32_t *picks;
    void *work;
    CK(cudaMalloc(&picks, (uint64_t)tokens * TOP * sizeof(int32_t)));
    CK(cudaMalloc(&work, bytes));
    double best = 1e9;
    for (int i = 0; i < 5; i++) {
        CK(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        if (!run(picks, work, bytes, x.dq, x.dk, 48, nullptr)) { return; }
        CK(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    printf("%u tokens over %u keys: %.3f ms\n", tokens, n, best);
}

int main() {
    uint32_t bad = 0;
    bad += check("rows, few keys seen", 70, 600, 1, TEXT);
    bad += check("rows", 33, 4096, 4096 * 4 - 40, TEXT);
    bad += check("pairs", 40, 9001, 9001 * 4 - 30, TEXT);
    bad += check("pairs, one repeated token", 20, 6000, 6000 * 4 - 19, ONE_TOKEN);
    bad += check("a floor too high", 9, 4200, 4200 * 4 - 8, TEXT, TOO_HIGH);
    bad += check("a floor too low", 9, 4200, 4200 * 4 - 8, TEXT, TOO_LOW);
    for (uint32_t n : {513u, 4096u, 4097u, 60001u, 200003u}) { bad += check_few("decoded", 1, n, TEXT); }
    bad += check_few("decoded, one repeated token", 1, 9000, ONE_TOKEN);
    for (uint32_t n : {0u, 300u, 5000u}) { bad += check_few("decoded in banks", 3, n, TEXT); }
    const char *rows = getenv("DS4_FI_ROWS"), *n = getenv("DS4_FI_KEYS");
    timed(rows ? atoi(rows) : 256, n ? atoi(n) : 16384);
    printf("test_flash_index: %s\n", bad ? "FAILED" : "OK");
    return bad != 0;
}
#endif
