/* Ling-3.3 sparse attention kernels against host references:
 *
 *   pool    index keys of a history fed in uneven chunks, against FP64 and
 *           against the same rows in one chunk (bit for bit)
 *   select  a decoded row's 512 blocks against an FP64 ranking, and against
 *           the wide rows' picks: from score rows, or past 4,096 blocks by floor
 *   attend  picked and unfinished-block rows against FP64, FP8 and BF16 rows,
 *           split decode rows and one block per row; and bit for bit against
 *           the same rows in a ring and a stage, by row and by slot */
#include "cuda/l33_fa8.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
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

static float rounded(double v) { return __bfloat162float(__float2bfloat16_rn((float)v)); }

static std::vector<float> normals(uint64_t n, std::mt19937 &rng, float scale = 1.0f, bool round = true) {
    std::normal_distribution<float> unit(0.0f, scale);
    std::vector<float> v(n);
    for (auto &x : v) { x = round ? rounded(unit(rng)) : unit(rng); }
    return v;
}

static std::vector<bf16> packed(const std::vector<float> &v) {
    std::vector<bf16> out(v.size());
    for (size_t i = 0; i < v.size(); i++) { out[i] = __float2bfloat16_rn(v[i]); }
    return out;
}

static bool pool(std::mt19937 &rng) {
    constexpr uint32_t D = DS4_L33_KEY, rows = 1030;
    const uint32_t chunks[] = {1, 2, 3, 1, 1, 6, 500, 2, 511, 3};
    const auto raw = normals(rows * D, rng), gate = normals(rows * D, rng, 2.0f), ape = normals(4 * D, rng);
    const auto norm = normals(D, rng), bias = normals(D, rng, 0.1f);
    std::vector<int32_t> positions(rows * 3);
    for (uint32_t i = 0; i < positions.size(); i++) { positions[i] = (int32_t)(rng() % 3000) - 40; }
    std::vector<float> freq(32);
    for (uint32_t i = 0; i < 32; i++) { freq[i] = (float)(1.0 / std::pow(2.0e7, i / 32.0)); }
    const device<bf16> d_ape(packed(ape)), d_norm(packed(norm)), d_bias(packed(bias));
    const device<float> d_raw(raw), d_gate(gate), d_freq(freq);
    const device<int32_t> d_positions(positions);

    std::vector<bf16> got[2];
    for (uint32_t whole = 0; whole < 2; whole++) {
        device<bf16> keys(rows / 4 * D);
        device<float> recent(DS4_L33_RECENT * DS4_L33_OPERANDS);
        for (uint32_t pos = 0, c = 0; pos < rows; c++) {
            const uint32_t n = whole ? rows : chunks[c], first = pos / 4 * 4, blocks = (pos + n) / 4 - pos / 4;
            const int32_t *at = &positions[first * 3];
            const uint64_t skip = (uint64_t)pos * D;
            if (blocks) {
                l33_pool<<<blocks, D>>>(keys.p, recent.p, d_raw.p + skip, d_gate.p + skip, d_ape.p, d_norm.p, d_bias.p,
                    d_freq.p, d_positions.p + (uint64_t)pos * 3, make_int3(at[0], at[1], at[2]), pos);
            }
            l33_keep<<<std::min(n, (uint32_t)DS4_L33_RECENT), D>>>(recent.p, d_raw.p + skip, d_gate.p + skip, pos, n);
            pos += n;
        }
        if (!check(cudaDeviceSynchronize(), "pool")) { return false; }
        got[whole] = keys.read();
    }

    double worst = 0.0;
    for (uint32_t b = 0; b < rows / 4; b++) {
        double key[D], mean = 0.0, variance = 0.0;
        for (uint32_t d = 0; d < D; d++) {
            double w[4], z = 0.0, sum = 0.0;
            for (uint32_t r = 0; r < 4; r++) { z += w[r] = std::exp((double)gate[(b * 4 + r) * D + d] + ape[r * D + d]); }
            for (uint32_t r = 0; r < 4; r++) { sum += raw[(b * 4 + r) * D + d] * w[r] / z; }
            mean += (key[d] = rounded(sum)) / D;
        }
        for (double v : key) { variance += (v - mean) * (v - mean) / D; }
        for (uint32_t d = 0; d < D; d++) { key[d] = rounded((key[d] - mean) / std::sqrt(variance + 1e-6) * norm[d] + bias[d]); }
        for (uint32_t p = 0; p < 32; p++) {
            const double a = positions[b * 12 + (p < 24 ? 1 + p % 2 : 0)] * (double)freq[p], x = key[2 * p], y = key[2 * p + 1];
            key[2 * p] = x * std::cos(a) - y * std::sin(a);
            key[2 * p + 1] = x * std::sin(a) + y * std::cos(a);
        }
        // Three BF16 roundings of values of order one.
        for (uint32_t d = 0; d < D; d++) { worst = std::max(worst, std::fabs(key[d] - __bfloat162float(got[0][b * D + d]))); }
    }
    const bool same = !memcmp(got[0].data(), got[1].data(), got[0].size() * sizeof(bf16)), ok = same && worst < 0.04;
    printf("pool worst %.4f, chunks %s one pass: %s\n", worst, same ? "match" : "DIFFER from", ok ? "ok" : "FAIL");
    return ok;
}

// Query rows, their blocks by the FP64 score, and how near each row's cut is.
static bool select(uint32_t pos, uint32_t rows, std::mt19937 &rng) {
#ifdef DS4_CUDA_HAVE_MXF4
    constexpr uint32_t D = DS4_L33_KEY, H = DS4_L33_HEADS, K = DS4_L33_TOP;
    const uint32_t n = (pos + rows) / 4;
    const auto keys = normals((uint64_t)n * D, rng), query = normals((uint64_t)rows * H * D, rng), weights = normals(rows * H, rng);
    const device<bf16> d_keys(packed(keys));
    const device<float> d_query(query), d_weights(weights);
    device<float> scores((uint64_t)rows * n + flash_index::READ);
    device<int32_t> few(rows * K);
    device<uint32_t> wide(rows * K);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    bool ok = check(cudaFuncSetAttribute(flash_index::pick_one, cudaFuncAttributeMaxDynamicSharedMemorySize,
                  sizeof(flash_index::pick_room)), "pick") &&
        check(cudaFuncSetAttribute(glmvq_index_walk, cudaFuncAttributeMaxDynamicSharedMemorySize, GLMVQ_IDW_SMEM), "walk");
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t seen = (pos + r + 1) / 4;
        l33_score_one<<<sms, L33_ONE_WARPS * 32>>>(scores.p, d_query.p + r * H * D, d_weights.p + r * H, d_keys.p, seen);
        flash_index::pick_one<<<1, flash_index::PICKERS * 32, sizeof(flash_index::pick_room)>>>(few.p + r * K, scores.p,
            flash_index::keys{nullptr, nullptr, seen, 4, 0}, flash_index::lone{});
    }
    ok = ok && check(cudaDeviceSynchronize(), "few") &&
        check(glmvq_index_walk_launch(scores.p, d_query.p, d_weights.p, d_keys.p, n, rows, pos, 0), "walk") &&
        check(cudaDeviceSynchronize(), "walk");
    axk2_topk_kernel<K><<<rows, AXK2_TOPK_THREADS>>>(wide.p, scores.p, n, n);
    if (n > flash_index::CAP) {
        const auto smem = cudaFuncAttributeMaxDynamicSharedMemorySize;
        device<uint8_t> room(rows * l33_floor_bytes(n));
        ok = ok && check(cudaDeviceSynchronize(), "topk") &&
            check(cudaFuncSetAttribute(l33_walk<flash_index::SAMPLE>, smem, GLMVQ_IDW_SMEM), "walk") &&
            check(cudaFuncSetAttribute(l33_walk<flash_index::PICK>, smem, GLMVQ_IDW_SMEM), "walk") &&
            check(l33_floor_picks((int32_t *)wide.p, room.p, d_query.p, d_weights.p, d_keys.p, rows, pos, n, sms, 0), "floor") &&
            check(cudaDeviceSynchronize(), "floor");
    }
    ok = ok && check(cudaDeviceSynchronize(), "topk");
    const auto a = few.read();
    const auto b = wide.read();
    uint32_t astray = 0, apart = 0;
    for (uint32_t r = 0; ok && r < rows; r++) {
        const uint32_t seen = (pos + r + 1) / 4;
        std::vector<double> s(seen);
        for (uint32_t k = 0; k < seen; k++) {
            for (uint32_t h = 0; h < H; h++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; d++) { dot += (double)query[(r * H + h) * D + d] * keys[(uint64_t)k * D + d]; }
                s[k] += std::max(dot, 0.0) * weights[r * H + h];
            }
        }
        std::vector<double> order(s);
        std::nth_element(order.begin(), order.begin() + K - 1, order.end(), std::greater<double>());
        const std::set<int32_t> picks(a.begin() + r * K, a.begin() + (r + 1) * K);
        const std::set<int32_t> others(b.begin() + r * K, b.begin() + (r + 1) * K);
        ok = ok && picks.size() == K && *picks.begin() >= 0 && *picks.rbegin() < (int32_t)seen &&
            std::is_sorted(a.begin() + r * K, a.begin() + (r + 1) * K);
        for (int32_t k : picks) { astray += ok && s[k] < order[K - 1] - 1e-3; }
        for (int32_t k : picks) { apart += ok && !others.count(k) && std::fabs(s[k] - order[K - 1]) > 1e-3; }
    }
    ok = ok && !astray && !apart;
    printf("select pos=%u rows=%u: %u astray, %u apart from wide rows: %s\n", pos, rows, astray, apart, ok ? "ok" : "FAIL");
    return ok;
#else
    printf("select: needs MXF4\n");
    return true;
#endif
}

// The FP8 rows [0, end) as a tiered context holds them: the newest in a ring
// of 4,096, older ones behind it by row or in shuffled blocks.
struct tiered {
    static constexpr uint32_t RING = 4096;
    uint32_t cold;
    std::vector<int32_t> slot;
    std::vector<uint8_t> rows;
    std::vector<bf16> rope;
    tiered(const std::vector<uint8_t> &r, const std::vector<bf16> &p, uint32_t cap, uint32_t end, std::mt19937 *rng) {
        constexpr uint32_t L = GLMVQ_FA_LATENT, R = L31_FA_ROPE;
        cold = (end - RING + 3) / 4 * 4;
        slot.resize(cold / 4);
        for (uint32_t b = 0; b < slot.size(); b++) { slot[b] = (int32_t)b; }
        if (rng) { std::shuffle(slot.begin(), slot.end(), *rng); }
        const uint64_t all = RING + cold;
        rows.resize(all * (L + 1));
        rope.resize(all * R);
        for (uint64_t k = 0; k < end; k++) {
            const uint64_t at = k >= cold ? k % RING : RING + (uint64_t)slot[k / 4] * 4 + k % 4;
            std::copy_n(&r[k * L], L, &rows[at * L]);
            rows[all * L + at] = r[(uint64_t)cap * L + k];
            std::copy_n(&p[k * R], R, &rope[at * R]);
        }
    }
};

// A few rows split their keys over blocks; wide chunks take a block a row, FP8 rows on the BF16 or the E4M3 tile.
enum tile_path { SPLIT, WIDE, WIDE_E4M3 };
static bool attend(uint32_t pos, uint32_t rows, bool fp8, tile_path path, std::mt19937 &rng) {
    const bool split = path == SPLIT;
    constexpr uint32_t H = GLMVQ_FA_HEADS, L = GLMVQ_FA_LATENT, R = L31_FA_ROPE, K = L31_FA_KEY, TOP = DS4_L33_TOP;
    const uint32_t cap = pos + rows + 3;
    const auto q = normals((uint64_t)rows * H * K, rng), q_abs = normals((uint64_t)rows * H * L, rng, 0.5f);
    const auto latent = normals((uint64_t)cap * L, rng, 0.5f), rope = normals((uint64_t)cap * R, rng);
    std::vector<float> raw((uint64_t)cap * (L + R));
    for (uint64_t i = 0; i < cap; i++) { std::copy_n(&rope[i * R], R, &raw[i * (L + R) + L]); }
    std::vector<uint32_t> blocks(rows * TOP);
    for (uint32_t r = 0; r < rows; r++) {
        std::vector<uint32_t> all((pos + r + 1) / 4);
        for (uint32_t i = 0; i < all.size(); i++) { all[i] = i; }
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + TOP);
        std::copy_n(all.begin(), TOP, &blocks[r * TOP]);
    }
    const device<float> d_q(q), d_abs(q_abs), d_latent(latent), d_raw(raw);
    const device<bf16> d_abs16(packed(q_abs));
    const device<uint32_t> d_blocks(blocks);
    device<uint8_t> rows8(ds4_l31_latent_bytes(cap, DS4_L31_LATENT_BF16));
    device<bf16> d_rope((uint64_t)cap * R), low16((uint64_t)rows * H * L), values((uint64_t)cap * L);
    device<float> low((uint64_t)rows * H * L);
    device<uint8_t> scratch(l31_fa_scratch_bytes());
    if (fp8) {
        l31_store_latent<DS4_L31_LATENT_FP8><<<cap, L31_LATENT_THREADS>>>(rows8.p, d_rope.p, d_latent.p, d_raw.p, 0, cap);
        l31_latent_dequant<<<cap, L / 16>>>(values.p, rows8.p, 0, cap);
    } else {
        l31_store_latent<DS4_L31_LATENT_SIM><<<cap, L31_LATENT_THREADS>>>(rows8.p, d_rope.p, d_latent.p, d_raw.p, 0, cap);
        cudaMemcpy(values.p, rows8.p, values.n * sizeof(bf16), cudaMemcpyDeviceToDevice);
    }
    const auto *exps = fp8 ? (const int8_t *)(rows8.p + (uint64_t)cap * L) : nullptr;
    const float scale = 1.0f / sqrtf((float)K);
    const auto run = [&](const uint8_t *latents, const int8_t *e, const bf16 *p, const l33_keys &keys) {
        return check(path == WIDE_E4M3 ? l33_fa8::launch(low16.p, d_q.p, d_abs16.p, latents, e, p, keys, rows, scale, 0)
            : split ? l33_fa_launch<float>(low.p, scratch.p, d_q.p, d_abs.p, latents, e, p, keys, rows, scale, GLMVQ_LAUNCH_PLAIN, 0)
            : l33_fa_launch<bf16>(low16.p, nullptr, d_q.p, d_abs16.p, latents, e, p, keys, rows, scale, GLMVQ_LAUNCH_PLAIN, 0),
            "attend") && check(cudaDeviceSynchronize(), "attend");
    };
    bool ok = run(rows8.p, exps, d_rope.p, l33_keys{pos, d_blocks.p});
    const auto v = values.read(), got16 = low16.read();
    const auto got32 = low.read();
    for (uint32_t by_slot = 0; ok && fp8 && pos + rows > tiered::RING && by_slot < 2; by_slot++) {
        const tiered t(rows8.read(), d_rope.read(), cap, pos + rows, by_slot ? &rng : nullptr);
        const device<uint8_t> t_rows(t.rows);
        const device<bf16> t_rope(t.rope);
        const device<int32_t> t_slot(t.slot);
        const uint64_t all = tiered::RING + t.cold;
        ok = run(t_rows.p, (const int8_t *)(t_rows.p + all * L), t_rope.p, l33_keys{pos, d_blocks.p, tiered::RING - 1, t.cold,
            tiered::RING, by_slot ? t_slot.p : nullptr});
        const auto again16 = low16.read();
        const auto again32 = low.read();
        const bool same = !memcmp(again16.data(), got16.data(), got16.size() * sizeof(bf16)) &&
            !memcmp(again32.data(), got32.data(), got32.size() * sizeof(float));
        if (!same) { printf("attend pos=%u rows=%u: tiered rows differ (%s)\n", pos, rows, by_slot ? "slots" : "rows"); }
        ok = ok && same;
    }
    double worst = 0.0;
    for (uint32_t r = 0; ok && r < rows; r++) {
        std::vector<uint32_t> seen;
        for (uint32_t i = 0; i < TOP * 4; i++) { seen.push_back(blocks[r * TOP + i / 4] * 4 + i % 4); }
        for (uint32_t k = (pos + r + 1) / 4 * 4; k <= pos + r; k++) { seen.push_back(k); }
        for (uint32_t h = r % 7; h < H; h += 9) {
            const float *qa = &q_abs[(r * H + h) * L], *qp = &q[(r * H + h) * K + L31_FA_NOPE];
            std::vector<double> s;
            double peak = -INFINITY, sum = 0.0, norm = 0.0, err = 0.0;
            for (uint32_t k : seen) {
                double dot = 0.0;
                for (uint32_t d = 0; d < L; d++) { dot += (double)qa[d] * __bfloat162float(v[(uint64_t)k * L + d]); }
                for (uint32_t d = 0; d < R; d++) { dot += (double)qp[d] * rope[(uint64_t)k * R + d]; }
                s.push_back(dot * scale);
                peak = std::max(peak, s.back());
            }
            for (auto &x : s) { sum += x = std::exp(x - peak); }
            for (uint32_t d = 0; d < L; d++) {
                double want = 0.0;
                for (size_t i = 0; i < seen.size(); i++) { want += s[i] * __bfloat162float(v[(uint64_t)seen[i] * L + d]); }
                want /= sum;
                const uint64_t at = (uint64_t)(r * H + h) * L + d;
                const double have = split ? got32[at] : __bfloat162float(got16[at]);
                norm += want * want;
                err += (have - want) * (have - want);
            }
            worst = std::max(worst, std::sqrt(err / std::max(norm, 1e-30)));
        }
    }
    // BF16 queries, probabilities and outputs; E4M3's keep three mantissa bits.
    ok = ok && worst < (path == WIDE_E4M3 ? 5.0e-2 : 1.0e-2);
    printf("attend pos=%u rows=%u %s %s: rel_rms %.2e %s\n", pos, rows, fp8 ? "fp8" : "bf16",
        split ? "split" : path == WIDE ? "wide" : "wide e4m3", worst, ok ? "ok" : "FAIL");
    return ok;
}

int main() {
    using kernel_f = void (*)(float *, float *, float *, const float *, const float *, const void *, const int8_t *, const bf16 *,
        l33_keys, uint32_t, float);
    using kernel_b = void (*)(bf16 *, float *, float *, const float *, const bf16 *, const void *, const int8_t *, const bf16 *,
        l33_keys, uint32_t, float);
    const auto smem = cudaFuncAttributeMaxDynamicSharedMemorySize;
    const kernel_f f8 = l33_fa_kernel<true, float>, f16 = l33_fa_kernel<false, float>;
    const kernel_b b8 = l33_fa_kernel<true, bf16>, b16 = l33_fa_kernel<false, bf16>;
    if (!check(cudaFuncSetAttribute(f8, smem, L31_FA8_SMEM), "smem") || !check(cudaFuncSetAttribute(f16, smem, L31_FA_SMEM), "smem") ||
        !check(cudaFuncSetAttribute(b8, smem, L31_FA8_SMEM), "smem") || !check(cudaFuncSetAttribute(b16, smem, L31_FA_SMEM), "smem")) { return 1; }
    std::mt19937 rng(33);
    bool ok = pool(rng);
    for (uint32_t pos : {2047u, 2051u, 16381u, 70000u}) { ok = select(pos, 6, rng) && ok; }
    ok = select(200001, 40, rng) && ok;
    for (bool fp8 : {true, false}) {
        for (uint32_t pos : {2047u, 2050u, 6001u}) {
            ok = attend(pos, 1, fp8, SPLIT, rng) && attend(pos, 6, fp8, SPLIT, rng) && attend(pos, 19, fp8, WIDE, rng) && ok;
            if (fp8) { ok = attend(pos, 19, fp8, WIDE_E4M3, rng) && ok; }
        }
    }
    puts(ok ? "LING33_CSA_PASS" : "LING33_CSA_FAIL");
    return ok ? 0 : 1;
}
