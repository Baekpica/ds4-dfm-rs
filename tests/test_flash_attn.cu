/* DeepSeek V4 Flash's prefill attention tile (cuda/flash_attn.cuh) against a
 * plain F64 evaluation of the same rows: random latents in the cache's own
 * layout, peaked and flat heads, a wrapping ring, picks that are empty or not
 * yet visible; no model. DS4_FA_ROWS / DS4_FA_COMP set the timed shape. */
#include "cuda/flash_attn.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace flash_attn;

static constexpr double ERROR = 0.03;  // relative RMS of a head's 512 channels, over a token
static constexpr double FEW_ERROR = 0.002;  // and over the worst head of a decoded one, in F16
static constexpr uint32_t CAP = 4352;
static constexpr float UNIT = 0.0625f, EPS = 1e-6f, Q_SCALE = 16.0f;  // code of a Q value of 1

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

static std::mt19937_64 rng(4);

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

static uint32_t env(const char *name, uint32_t fallback) {
    const char *v = getenv(name);
    return v ? (uint32_t)atoi(v) : fallback;
}

static uint8_t code_of(float v) { return __nv_fp8_e4m3(v).__x; }

static float value_of(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return (float)v;
}

// Latents as the engine leaves them: E4M3 at a power of two per 64 channels, F16 rotary tail.
struct latents {
    std::vector<float> wide;
    std::vector<uint8_t> codes;
    std::vector<float> scales;

    explicit latents(uint32_t rows) : wide((size_t)rows * DIM), codes((size_t)rows * PACKED_ROW),
            scales((size_t)rows * PACKED_SCALES) {
        std::normal_distribution<float> normal;
        for (uint32_t r = 0; r < rows; r++) {
            float *row = &wide[(size_t)r * DIM];
            for (uint32_t d = 0; d < DIM; d++) { row[d] = normal(rng) * (0.1f + 0.9f * (d % 64) / 64); }
            for (uint32_t b = 0; b < PACKED_SCALES; b++) {
                float top = 0;
                for (uint32_t d = 0; d < 64; d++) { top = std::max(top, fabsf(row[b * 64 + d])); }
                const float scale = exp2f(ceilf(log2f(top / flash_dense::E4M3_TOP)));
                scales[(size_t)r * PACKED_SCALES + b] = scale;
                for (uint32_t d = b * 64; d < b * 64 + 64; d++) {
                    const uint8_t code = code_of(row[d] / scale);
                    codes[(size_t)r * PACKED_ROW + d] = code;
                    row[d] = value_of(code) * scale;
                }
            }
            for (uint32_t d = NOPE; d < DIM; d++) { row[d] = __half2float(__float2half(row[d])); }
            memcpy(&codes[(size_t)r * PACKED_ROW + NOPE], row + NOPE, ROPE * sizeof(float));
        }
    }
};

struct scene {
    uint32_t rows, pos0, n_comp, ratio, seen;
    bool picks;
};

template <typename F> static float milliseconds(F run) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    run();
    CK(cudaEventRecord(a));
    for (int i = 0; i < 5; i++) { run(); }
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms / 5;
}

static int check(const char *name, const scene &at) {
    const uint32_t before = std::min(at.pos0, WINDOW - 1), first_raw = WINDOW - 1 - before, mirror = at.rows + WINDOW - 1;
    const latents raw(CAP), comp(std::max(at.n_comp, 1u));

    // Half the heads look for one key each, the others spread out.
    std::normal_distribution<float> normal;
    std::vector<float> q((size_t)at.rows * HEADS * DIM), sinks(HEADS);
    for (auto &v : q) { v = normal(rng); }
    for (uint32_t t = 0; t < at.rows; t++) {
        for (uint32_t h = 0; h < HEADS; h += 2) {
            const uint32_t back = (uint32_t)(rng() % (std::min(at.pos0 + t, WINDOW - 1) + 1));
            const float *key = &raw.wide[(size_t)((at.pos0 + t - back) % CAP) * DIM];
            for (uint32_t d = 0; d < NOPE; d++) { q[((size_t)t * HEADS + h) * DIM + d] += 3 * key[d]; }
        }
    }
    for (uint32_t h = 0; h < HEADS; h++) { sinks[h] = normal(rng) * 3; }
    std::vector<float2> turn((size_t)at.rows * ROPE / 2);
    for (uint32_t t = 0; t < at.rows; t++) {
        for (uint32_t j = 0; j < ROPE / 2; j++) {
            const double a = (at.pos0 + t) * pow(10000.0, -(double)(2 * j) / ROPE);
            turn[(size_t)t * ROPE / 2 + j] = make_float2((float)cos(a), (float)-sin(a));
        }
    }
    std::vector<int32_t> top;
    if (at.picks) {
        top.resize((size_t)at.rows * TOP);
        for (uint32_t t = 0; t < at.rows; t++) {
            std::vector<int32_t> all(at.n_comp);
            for (uint32_t c = 0; c < at.n_comp; c++) { all[c] = (int32_t)c; }
            for (uint32_t i = 0; i < TOP; i++) {
                std::swap(all[i], all[i + rng() % (at.n_comp - i)]);
                top[(size_t)t * TOP + i] = i % 37 == 5 ? -1 : all[i];
            }
        }
    }

    auto *raw_out = device<uint8_t>((size_t)mirror * KV_ROW), *comp_out = device<uint8_t>((size_t)comp.scales.size() / PACKED_SCALES * KV_ROW);
    std::vector<uint8_t> q8(q.size());
    for (size_t i = 0; i < q.size(); i++) { q8[i] = code_of(q[i] * Q_SCALE); }
    auto *heads = device<int8_t>(q.size());
    auto *values = device<uint16_t>(q.size() / BLOCK);
    auto *q_d = upload(q8);
    auto *sinks_d = upload(sinks), *ring_d = upload(raw.wide), *scales_d = upload(comp.scales);
    auto *codes_d = upload(comp.codes);
    auto *turn_d = upload(turn);
    auto *top_d = at.picks ? upload(top) : nullptr;
    const keys kv{raw_out, comp_out, top_d, first_raw, at.n_comp, at.ratio, at.seen};
    CK(cudaFuncSetAttribute(tile, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared)));
    auto pack = [&] {
        pack_raw<<<(mirror + 7) / 8, 256>>>(raw_out, ring_d, CAP, at.pos0, mirror, first_raw, UNIT);
        if (at.n_comp) { pack_comp<<<(at.n_comp + 7) / 8, 256>>>(comp_out, codes_d, scales_d, at.n_comp, UNIT); }
    };
    auto run = [&] { tile<<<at.rows, THREADS, sizeof(shared)>>>(heads, values, q_d, sinks_d, turn_d, kv, at.pos0, UNIT, EPS * Q_SCALE * Q_SCALE); };
    pack();
    run();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<int8_t> got((size_t)HEADS * DIM);
    std::vector<uint16_t> value((size_t)HEADS * DIM / BLOCK);
    double worst = 0;
    for (uint32_t t : {0u, 1u, at.rows / 3, at.rows / 2, at.rows - 1}) {
        CK(cudaMemcpy(got.data(), heads + (size_t)t * got.size(), got.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(value.data(), values + (size_t)t * value.size(), value.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        const uint32_t pos = at.pos0 + t, visible = at.ratio ? std::min((pos + at.seen) / at.ratio, at.n_comp) : 0;
        std::vector<const float *> seen;
        for (uint32_t back = 0; back < WINDOW && back <= pos; back++) { seen.push_back(&raw.wide[(size_t)((pos - back) % CAP) * DIM]); }
        for (uint32_t i = 0; i < (at.picks ? TOP : visible); i++) {
            const uint32_t c = at.picks ? (uint32_t)top[(size_t)t * TOP + i] : i;
            if (c < visible) { seen.push_back(&comp.wide[(size_t)c * DIM]); }
        }
        double diff = 0, norm = 0;
        for (uint32_t h = 0; h < HEADS; h++) {
            std::vector<double> v(DIM), out(DIM), score(seen.size());
            const float *src = &q[((size_t)t * HEADS + h) * DIM];
            double square = 0;
            for (uint32_t d = 0; d < DIM; d++) { square += (double)src[d] * src[d]; }
            for (uint32_t d = 0; d < DIM; d++) { v[d] = src[d] / sqrt(square / DIM + EPS); }
            const float2 *cs = &turn[(size_t)t * ROPE / 2];
            for (uint32_t j = 0; j < ROPE / 2; j++) {
                const double a = v[NOPE + 2 * j], b = v[NOPE + 2 * j + 1], c = cs[j].x, n = -cs[j].y;
                v[NOPE + 2 * j] = a * c - b * n;
                v[NOPE + 2 * j + 1] = a * n + b * c;
            }
            double peak = sinks[h];
            for (size_t k = 0; k < seen.size(); k++) {
                for (uint32_t d = 0; d < DIM; d++) { score[k] += v[d] * seen[k][d]; }
                score[k] /= sqrt((double)DIM);
                peak = std::max(peak, score[k]);
            }
            double total = exp(sinks[h] - peak);
            for (size_t k = 0; k < seen.size(); k++) {
                const double p = exp(score[k] - peak);
                total += p;
                for (uint32_t d = 0; d < DIM; d++) { out[d] += p * seen[k][d]; }
            }
            for (uint32_t j = 0; j < ROPE / 2; j++) {
                const double a = out[NOPE + 2 * j], b = out[NOPE + 2 * j + 1], c = cs[j].x, n = -cs[j].y;
                out[NOPE + 2 * j] = a * c + b * n;
                out[NOPE + 2 * j + 1] = b * c - a * n;
            }
            for (uint32_t d = 0; d < DIM; d++) {
                const size_t i = (size_t)h * DIM + d;
                const uint32_t bits = (uint32_t)value[i / BLOCK] << 16;
                float unit;
                memcpy(&unit, &bits, sizeof unit);
                const double want = out[d] / total, have = (double)got[i] * unit;
                diff += (have - want) * (have - want);
                norm += want * want;
            }
        }
        worst = std::max(worst, sqrt(diff / norm));
    }
    const bool ok = worst < ERROR;
    printf("%-28s %4u tokens at %6u, %5u compressed: error %.5f, pack %.2f ms, tile %.2f ms%s\n", name, at.rows, at.pos0,
        at.n_comp, worst, milliseconds(pack), milliseconds(run), ok ? "" : "  FAILED");
    for (void *p : {(void *)raw_out, (void *)comp_out, (void *)heads, (void *)values, (void *)q_d, (void *)sinks_d, (void *)ring_d,
            (void *)scales_d, (void *)codes_d, (void *)turn_d, (void *)top_d}) { CK(cudaFree(p)); }
    return !ok;
}

/* Decoded tokens: one of a sequence whose counts lie on the device, or one of
 * each of several sequences in their banks. */
static int check_few(const char *name, uint32_t tokens, uint32_t pos, uint32_t n_comp, uint32_t ratio, bool picks, bool live) {
    static constexpr uint32_t STEP = 777;  // between the sequences' positions
    const uint32_t last = pos + (tokens - 1) * STEP;
    const latents raw(CAP * tokens), comp(std::max(n_comp, 1u) * tokens);
    std::normal_distribution<float> normal;
    std::vector<float> q((size_t)tokens * HEADS * DIM), sinks(HEADS);
    std::vector<int32_t> top, position(tokens), sequence(tokens);
    std::vector<uint32_t> visible(tokens);
    for (auto &v : q) { v = normal(rng); }
    for (uint32_t h = 0; h < HEADS; h++) { sinks[h] = normal(rng) * 3; }
    for (uint32_t t = 0; t < tokens; t++) {
        position[t] = (int32_t)(pos + t * STEP);
        sequence[t] = (int32_t)(tokens - 1 - t);
        visible[t] = !ratio ? 0 : live ? n_comp : std::min((pos + t * STEP) / ratio, n_comp);
        for (uint32_t h = 0; h < HEADS; h += 2) {
            const uint32_t back = (uint32_t)(rng() % (std::min((uint32_t)position[t], WINDOW - 1) + 1));
            const float *key = &raw.wide[((size_t)sequence[t] * CAP + (position[t] - back) % CAP) * DIM];
            for (uint32_t d = 0; d < DIM; d++) { q[((size_t)t * HEADS + h) * DIM + d] += 3 * key[d]; }
        }
        for (uint32_t i = 0; picks && i < TOP; i++) { top.push_back(i % 37 == 5 ? -1 : (int32_t)(rng() % (n_comp + 9))); }
    }

    const uint32_t n_raw = std::min<uint32_t>(pos + 1, WINDOW);
    std::vector<uint32_t> counts{(pos + 1 - n_raw) % CAP, n_raw, n_comp};
    auto *heads = device<float>(q.size());
    const uint64_t bytes = (uint64_t)tokens * HEADS * SPANS * (DIM + 2) * sizeof(float);
    auto *work = device<float>(bytes / sizeof(float));
    auto *q_d = upload(q), *sinks_d = upload(sinks), *raw_d = upload(raw.wide), *scales_d = upload(comp.scales);
    auto *codes_d = upload(comp.codes);
    auto *top_d = picks ? upload(top) : nullptr;
    auto *position_d = upload(position), *sequence_d = upload(sequence);
    auto *counts_d = upload(counts);
    few_rows kv{raw_d, codes_d, scales_d, top_d, position_d, sequence_d, nullptr, nullptr, 0, 0, n_comp, CAP, std::max(n_comp, 1u), ratio};
    if (live) {
        kv.position = kv.sequence = nullptr;
        kv.live_ring = counts_d;
        kv.live_comp = counts_d + 2;
        kv.n_comp = 0;
    }
    bool ran = true;
    auto run = [&] { ran = decode(heads, q_d, sinks_d, HEADS, tokens, kv, work, bytes, 48, 0) && ran; };
    run();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<float> got(q.size());
    CK(cudaMemcpy(got.data(), heads, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (uint32_t t = 0; t < tokens; t++) {
        std::vector<const float *> seen;
        for (uint32_t back = 0; back < WINDOW && back <= (uint32_t)position[t]; back++) {
            seen.push_back(&raw.wide[((size_t)sequence[t] * CAP + (position[t] - back) % CAP) * DIM]);
        }
        for (uint32_t i = 0; i < (picks ? TOP : visible[t]); i++) {
            const uint32_t c = picks ? (uint32_t)top[(size_t)t * TOP + i] : i;
            if (c < visible[t]) { seen.push_back(&comp.wide[((size_t)sequence[t] * n_comp + c) * DIM]); }
        }
        for (uint32_t h = 0; h < HEADS; h++) {
            const float *v = &q[((size_t)t * HEADS + h) * DIM];
            std::vector<double> out(DIM), score(seen.size());
            double peak = sinks[h], diff = 0, norm = 0;
            for (size_t k = 0; k < seen.size(); k++) {
                for (uint32_t d = 0; d < DIM; d++) { score[k] += (double)v[d] * seen[k][d]; }
                score[k] /= sqrt((double)DIM);
                peak = std::max(peak, score[k]);
            }
            double total = exp(sinks[h] - peak);
            for (size_t k = 0; k < seen.size(); k++) {
                const double p = exp(score[k] - peak);
                total += p;
                for (uint32_t d = 0; d < DIM; d++) { out[d] += p * seen[k][d]; }
            }
            for (uint32_t d = 0; d < DIM; d++) {
                const double want = out[d] / total, have = got[((size_t)t * HEADS + h) * DIM + d];
                diff += (have - want) * (have - want);
                norm += want * want;
            }
            worst = std::max(worst, sqrt(diff / norm));
        }
    }
    const bool ok = ran && worst < FEW_ERROR;
    printf("%-28s %4u tokens at %6u, %5u compressed: error %.6f, %.1f us%s\n", name, tokens, last, n_comp, worst,
        milliseconds(run) * 1000, ok ? "" : "  FAILED");
    for (void *p : {(void *)heads, (void *)work, (void *)q_d, (void *)sinks_d, (void *)raw_d, (void *)scales_d, (void *)codes_d,
            (void *)top_d, (void *)position_d, (void *)sequence_d, (void *)counts_d}) { CK(cudaFree(p)); }
    return !ok;
}

int main() {
    const uint32_t rows = env("DS4_FA_ROWS", 256), comp = env("DS4_FA_COMP", 16384);
    int failed = 0;
    failed += check_few("one, first token", 1, 0, 0, 0, false, true);
    failed += check_few("one, window only", 1, 3 * CAP - 100, 0, 0, false, true);
    failed += check_few("one, few rows", 1, 1000, 7, 128, false, true);
    failed += check_few("one, every row", 1, 65536, 512, 128, false, true);
    failed += check_few("one, every row, deep", 1, 1040000, 8125, 128, false, true);
    failed += check_few("one, picks", 1, comp * 4, comp, 4, true, true);
    failed += check_few("banks, every row", 5, 4000, 60, 128, false, false);
    failed += check_few("banks, picks", 8, 3000, 2100, 4, true, false);
    failed += check("window only, from zero", {rows, 0, 0, 0, 1, false});
    failed += check("window only, ring wrapped", {rows, 3 * CAP - 100, 0, 0, 1, false});
    failed += check("every row, from zero", {rows, 0, rows / 4, 4, 1, false});
    failed += check("every row, deep", {rows, 65536, (65536 + rows) / 128, 128, 1, false});
    failed += check("picks", {rows, comp * 4 - rows / 2, comp, 4, 1, true});
    failed += check("picks, a shared batch", {rows, comp * 4 - rows / 2, comp, 4, 0, true});
    return failed != 0;
}
