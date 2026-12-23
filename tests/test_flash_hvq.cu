/* DeepSeek V4 Flash's R13+8 routed experts (cuda/flash_hvq.cuh) against a
 * plain F32 evaluation of the same tensors: random books, indices, gains and
 * routes at full shape, SwiGLU limits reached; no model. One token at a time
 * and tiles must both land within their activations' rounding (BF16, E4M3),
 * for every token and every number of pairs an item may hold.
 * DS4_FHVQ_ROWS sets the tile rows (default 640); the times are printed. */
#include "cuda/flash_hvq.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static constexpr float LIMIT = 10.0f;
static constexpr double ROW_ERROR = 0.01, TILE_ERROR = 0.08;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

static std::mt19937_64 rng(4);

template <typename T> static T *device(uint64_t count) {
    void *p = nullptr;
    CK(cudaMalloc(&p, count * sizeof(T)));
    return (T *)p;
}

template <typename T> static void upload(void *to, const std::vector<T> &v) {
    CK(cudaMemcpy(to, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}

static float e4m3(uint8_t b) {
    const int e = b >> 3 & 15, m = b & 7;
    const float v = e ? ldexpf(1.0f + m / 8.0f, e - 7) : ldexpf((float)m, -9);
    return b & 0x80 ? -v : v;
}

// One tensor's bytes: a random block repeated over every expert, then its books and gains.
static uint8_t *make_tensor(uint32_t m, const std::vector<uint8_t> &books) {
    std::vector<uint8_t> noise((16u << 20) - 4096);
    for (size_t i = 0; i < noise.size(); i += 8) {
        const uint64_t r = rng();
        memcpy(noise.data() + i, &r, 8);
    }
    const uint64_t bytes = flash_hvq_experts::bytes(m);
    auto *w = device<uint8_t>(bytes);
    for (uint64_t at = 0; at < bytes; at += noise.size()) {
        CK(cudaMemcpy(w + at, noise.data(), std::min<uint64_t>(noise.size(), bytes - at), cudaMemcpyHostToDevice));
    }
    upload(w, books);

    const flash_hvq_experts at{{w, w, w}};
    std::uniform_real_distribution<float> gain(0.004f, 0.02f);
    std::vector<__half> gains(flash_hvq_experts::rows(m));
    for (uint32_t e = 0; e < FHVQ_EXPERTS; e++) {
        for (auto &g : gains) { g = __float2half(gain(rng)); }
        upload((void *)(w + (at[e].slot[m] - at.tensor[m]) + FHVQ_HEADER), gains);
    }
    return w;
}

// y = W x from the documented byte layout, in F32.
static std::vector<float> project(const flash_hvq_experts &w, uint32_t m, uint32_t e, const std::vector<float> &x) {
    const uint32_t rows = flash_hvq_experts::rows(m), words = FHVQ_WEIGHTS / rows / 8;
    std::vector<uint8_t> books(FHVQ_BOOKS), bytes(flash_hvq_experts::main_bytes(m) + FHVQ_RES);
    CK(cudaMemcpy(books.data(), w.tensor[m], books.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bytes.data(), w[e].slot[m], bytes.size(), cudaMemcpyDeviceToHost));
    std::vector<float> book(books.size());
    std::transform(books.begin(), books.end(), book.begin(), e4m3);

    const auto *gain = (const __half *)(bytes.data() + FHVQ_HEADER);
    const uint8_t *low = bytes.data() + FHVQ_HEADER + 2 * rows, *high = low + FHVQ_WEIGHTS / 16 * 3;
    const uint8_t *res = high + FHVQ_WEIGHTS / 64 + FHVQ_HEADER;
    std::vector<float> y(rows);
    for (uint32_t r = 0; r < rows; r++) {
        float sum = 0.0f;
        for (uint32_t c = 0; c < words; c++) {
            const uint32_t v = r * words + c, at = v / 2 * 3;
            const uint32_t pair = low[at] | low[at + 1] << 8 | low[at + 2] << 16;
            const uint32_t i = (pair >> (v % 2 * 12) & 4095u) | (high[v / 8] >> v % 8 & 1u) << 12;
            const float *c1 = &book[i * 8], *c2 = &book[MW_BOOK + res[v] * 8];
            for (uint32_t d = 0; d < 8; d++) { sum += (c1[d] + c2[d]) * x[c * 8 + d]; }
        }
        y[r] = sum * __half2float(gain[r]);
    }
    return y;
}

static std::vector<float> reference(const flash_hvq_experts &w, const std::vector<float> &x,
        const int32_t *ids, const float *weights, uint32_t *limited) {
    std::vector<float> out(FHVQ_HIDDEN);
    for (uint32_t k = 0; k < FHVQ_USED; k++) {
        std::vector<float> g = project(w, 0, ids[k], x), u = project(w, 1, ids[k], x);
        for (uint32_t i = 0; i < FHVQ_FFN; i++) {
            *limited += g[i] > LIMIT || fabsf(u[i]) > LIMIT;
            const float gate = std::min(g[i], LIMIT);
            g[i] = gate / (1.0f + expf(-gate)) * std::max(-LIMIT, std::min(u[i], LIMIT));
        }
        const std::vector<float> y = project(w, 2, ids[k], g);
        for (uint32_t i = 0; i < FHVQ_HIDDEN; i++) { out[i] += weights[k] * y[i]; }
    }
    return out;
}

static double error(const std::vector<float> &want, const float *device_row) {
    std::vector<float> got(want.size());
    CK(cudaMemcpy(got.data(), device_row, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double diff = 0, norm = 0;
    for (size_t i = 0; i < got.size(); i++) {
        diff += ((double)got[i] - want[i]) * ((double)got[i] - want[i]);
        norm += (double)want[i] * want[i];
    }
    return sqrt(diff / norm);
}

template <typename F> static float milliseconds(F run) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(run());
    CK(cudaEventRecord(a));
    for (int i = 0; i < 5; i++) { CK(run()); }
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms / 5;
}

int main() {
    const char *asked = getenv("DS4_FHVQ_ROWS");
    const uint32_t rows = asked ? (uint32_t)std::max(2, atoi(asked)) : 640;
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));

    // Finite codewords of moderate size; gate and up share their books.
    std::vector<uint8_t> books[2] = {std::vector<uint8_t>(FHVQ_BOOKS), std::vector<uint8_t>(FHVQ_BOOKS)};
    for (auto &book : books) {
        for (auto &b : book) { b = (uint8_t)((rng() & 0x80u) | (0x20u + (rng() & 0x3fu))); }
    }
    const flash_hvq_experts w{{make_tensor(0, books[0]), make_tensor(1, books[0]), make_tensor(2, books[1])}};

    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x((size_t)rows * FHVQ_HIDDEN), weights(rows * FHVQ_USED);
    std::vector<int32_t> ids(rows * FHVQ_USED);
    std::vector<uint32_t> crowd(FHVQ_EXPERTS);
    for (auto &v : x) { v = normal(rng); }
    // Expert e is asked for in proportion to 1 / (e + 1): several items for the first, a pair or two for the last.
    std::vector<double> chance(FHVQ_EXPERTS);
    for (uint32_t e = 0; e < FHVQ_EXPERTS; e++) { chance[e] = 1.0 / (e + 1); }
    std::discrete_distribution<int32_t> popular(chance.begin(), chance.end());
    for (uint32_t i = 0; i < ids.size(); i++) {
        const auto token = ids.begin() + i / FHVQ_USED * FHVQ_USED;
        do { ids[i] = popular(rng); } while (std::find(token, ids.begin() + i, ids[i]) != ids.begin() + i);
        crowd[ids[i]]++;
        weights[i] = 0.05f + fabsf(normal(rng)) * 0.2f;
    }
    uint32_t sizes = 0;
    for (uint32_t n : crowd) {
        if (n >= flash_tiles::PAIRS) { sizes |= 1u << (flash_tiles::TILES - 1); }
        if (n % flash_tiles::PAIRS) { sizes |= 1u << (n % flash_tiles::PAIRS - 1) / flash_tiles::TILE; }
    }
    auto *xd = device<float>(x.size()), *weight_d = device<float>(weights.size()), *out = device<float>(x.size());
    auto *ids_d = device<int32_t>(ids.size());
    upload(xd, x);
    upload(weight_d, weights);
    upload(ids_d, ids);
    const uint64_t pairs = (uint64_t)rows * FHVQ_USED;
    const flash_hvq_scratch scratch{device<uint8_t>(flash_hvq_work_bytes(rows)),
        device<__nv_bfloat16>(pairs * FHVQ_FFN), device<float>(pairs * FHVQ_HIDDEN)};

    auto step = [&](uint32_t t) {
        return flash_hvq_step{xd + (size_t)t * FHVQ_HIDDEN, ids_d + t * FHVQ_USED, weight_d + t * FHVQ_USED,
            out + (size_t)t * FHVQ_HIDDEN, LIMIT};
    };
    int failed = 0;
    uint32_t limited = 0;
    for (uint32_t t : {0u, 1u, rows / 2, rows - 1}) {
        const std::vector<float> token(x.begin() + (size_t)t * FHVQ_HIDDEN, x.begin() + (size_t)(t + 1) * FHVQ_HIDDEN);
        const std::vector<float> want = reference(w, token, &ids[t * FHVQ_USED], &weights[t * FHVQ_USED], &limited);
        CK(flash_hvq_row(w, step(t), scratch, sms, 0));
        const double row = error(want, step(t).out);
        CK(flash_hvq_tiles(w, step(t), 1, scratch, sms, 0));
        const double tile = error(want, step(t).out);
        CK(flash_hvq_tiles(w, step(0), rows, scratch, sms, 0));
        const double tiles = error(want, step(t).out);
        const bool ok = row < ROW_ERROR && tile < TILE_ERROR && tiles < TILE_ERROR;
        printf("token %u: relative error %.5f by row, %.5f in a one-token tile, %.5f among %u%s\n", t, row, tile, tiles,
            rows, ok ? "" : "  FAILED");
        failed += !ok;
    }
    // The rest of the run against the path just checked.
    std::vector<float> tiled(x.size());
    CK(flash_hvq_tiles(w, step(0), rows, scratch, sms, 0));
    CK(cudaMemcpy(tiled.data(), out, tiled.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (uint32_t t = 0; t < rows; t++) {
        CK(flash_hvq_row(w, step(t), scratch, sms, 0));
        const auto from = tiled.begin() + (size_t)t * FHVQ_HIDDEN;
        worst = std::max(worst, error(std::vector<float>(from, from + FHVQ_HIDDEN), step(t).out));
    }
    const bool whole = worst < TILE_ERROR && (rows != 640 || sizes + 1 == 1u << flash_tiles::TILES);
    printf("%u tokens in tiles against rows: worst relative error %.5f, item sizes %#x%s\n", rows, worst, sizes, whole ? "" : "  FAILED");
    failed += !whole;

    // NaN logits leave a token expert -1 at weight 0: it adds nothing, and the next token keeps its experts.
    std::fill_n(ids.begin(), FHVQ_USED, -1);
    std::fill_n(weights.begin(), FHVQ_USED, 0.0f);
    upload(ids_d, ids);
    upload(weight_d, weights);
    const std::vector<float> next(x.begin() + FHVQ_HIDDEN, x.begin() + 2 * FHVQ_HIDDEN);
    const std::vector<float> want = reference(w, next, &ids[FHVQ_USED], &weights[FHVQ_USED], &limited);
    std::vector<float> lost(FHVQ_HIDDEN);
    for (const bool tiles : {false, true}) {
        for (uint32_t t = 0; t < 2 && !tiles; t++) { CK(flash_hvq_row(w, step(t), scratch, sms, 0)); }
        if (tiles) { CK(flash_hvq_tiles(w, step(0), rows, scratch, sms, 0)); }
        CK(cudaMemcpy(lost.data(), out, lost.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const bool zero = std::all_of(lost.begin(), lost.end(), [](float v) { return v == 0.0f; });
        const bool ok = zero && error(want, step(1).out) < (tiles ? TILE_ERROR : ROW_ERROR);
        printf("a token without experts, %s: %s\n", tiles ? "tiles" : "by row", ok ? "ok" : "FAILED");
        failed += !ok;
    }
    if (!limited) { failed++; }
    printf("%u SwiGLU inputs passed the limit\n", limited);
    printf("one token %.3f ms, %u tokens %.2f ms\n", milliseconds([&] { return flash_hvq_row(w, step(0), scratch, sms, 0); }),
        rows, milliseconds([&] { return flash_hvq_tiles(w, step(0), rows, scratch, sms, 0); }));
    return failed != 0;
}
