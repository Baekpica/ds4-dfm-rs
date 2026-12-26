/* Ling-3.1 fused residual + RMS parity: cur and norm must equal ds4_cuda.cu's
 * add_kernel, glmvq_round_rows and glmvq_rms bit for bit, at prefill and
 * decode row counts; BF16 norm rows hold the same values. */
#include "cuda/l31_residual.cuh"
#include "cuda/glm_vq_mma.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// ds4_cuda.cu add_kernel, compiled with the same flags.
__global__ static void reference_add(float *out, const float *a, const float *b, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = a[i] + b[i]; }
}

static bool check(cudaError_t err, const char *what) {
    if (err == cudaSuccess) { return true; }
    fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
    return false;
}

static bool run(uint32_t rows, uint32_t width, std::mt19937 &rng) {
    const uint64_t n = (uint64_t)rows * width;
    std::normal_distribution<float> residual(0.0f, 4.0f), branch(0.0f, 0.5f);
    std::vector<float> cur(n), add(n);
    std::vector<__nv_bfloat16> weight(width);
    // BF16-rounded residuals, as the graph keeps them, plus a raw branch.
    for (uint64_t i = 0; i < n; i++) {
        cur[i] = __bfloat162float(__float2bfloat16_rn(residual(rng)));
        add[i] = branch(rng);
    }
    for (uint32_t i = 0; i < width; i++) { weight[i] = __float2bfloat16_rn(1.0f + 0.1f * branch(rng)); }
    float *d_ref = nullptr, *d_fused = nullptr, *d_add = nullptr, *d_norm_ref = nullptr, *d_norm = nullptr;
    float *d_twice = nullptr;
    __nv_bfloat16 *d_weight = nullptr, *d_norm16 = nullptr;
    const uint64_t bytes = n * sizeof(float);
    bool ok = check(cudaMalloc(&d_ref, bytes), "alloc") && check(cudaMalloc(&d_fused, bytes), "alloc") &&
        check(cudaMalloc(&d_add, bytes), "alloc") && check(cudaMalloc(&d_norm_ref, bytes), "alloc") &&
        check(cudaMalloc(&d_norm, bytes), "alloc") && check(cudaMalloc(&d_twice, bytes), "alloc") &&
        check(cudaMalloc(&d_norm16, n * sizeof(__nv_bfloat16)), "alloc") &&
        check(cudaMalloc(&d_weight, width * sizeof(__nv_bfloat16)), "alloc") &&
        check(cudaMemcpy(d_ref, cur.data(), bytes, cudaMemcpyHostToDevice), "copy") &&
        check(cudaMemcpy(d_fused, cur.data(), bytes, cudaMemcpyHostToDevice), "copy") &&
        check(cudaMemcpy(d_twice, cur.data(), bytes, cudaMemcpyHostToDevice), "copy") &&
        check(cudaMemcpy(d_add, add.data(), bytes, cudaMemcpyHostToDevice), "copy") &&
        check(cudaMemcpy(d_weight, weight.data(), width * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "copy");
    if (ok) {
        const float eps = 1.0e-6f;
        reference_add<<<(uint32_t)((n + 255) / 256), 256>>>(d_ref, d_ref, d_add, (uint32_t)n);
        glmvq_round_rows<<<(uint32_t)((n + GLMVQ_THREADS - 1) / GLMVQ_THREADS), GLMVQ_THREADS>>>(d_ref, n);
        glmvq_rms<<<rows, GLMVQ_THREADS>>>(d_ref, d_weight, nullptr, d_norm_ref, width, eps, GLMVQ_RMS_WEIGHTED);
        l31_residual_rms<float><<<rows, GLMVQ_THREADS>>>(d_fused, d_add, d_weight, d_norm, width, eps);
        l31_residual_rms<__nv_bfloat16><<<rows, GLMVQ_THREADS>>>(d_twice, d_add, d_weight, d_norm16, width, eps);
        ok = check(cudaDeviceSynchronize(), "kernels");
    }
    std::vector<float> ref(n), fused(n), norm_ref(n), norm(n), twice(n);
    std::vector<__nv_bfloat16> norm16(n);
    ok = ok && check(cudaMemcpy(ref.data(), d_ref, bytes, cudaMemcpyDeviceToHost), "read") &&
        check(cudaMemcpy(twice.data(), d_twice, bytes, cudaMemcpyDeviceToHost), "read") &&
        check(cudaMemcpy(norm16.data(), d_norm16, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "read") &&
        check(cudaMemcpy(fused.data(), d_fused, bytes, cudaMemcpyDeviceToHost), "read") &&
        check(cudaMemcpy(norm_ref.data(), d_norm_ref, bytes, cudaMemcpyDeviceToHost), "read") &&
        check(cudaMemcpy(norm.data(), d_norm, bytes, cudaMemcpyDeviceToHost), "read");
    bool same = ok && !memcmp(ref.data(), fused.data(), bytes) && !memcmp(norm_ref.data(), norm.data(), bytes) &&
        !memcmp(ref.data(), twice.data(), bytes);
    for (uint64_t i = 0; same && i < n; i++) { same = __bfloat162float(norm16[i]) == norm[i]; }
    printf("rows=%u width=%u residual+norm (F32 and BF16 rows) %s\n", rows, width, same ? "bit-identical" : "DIFFER");

    float *d_compact = nullptr;
    same = same && check(cudaMalloc(&d_compact, bytes + 16), "compact alloc") &&
        check(cudaMemcpy(d_compact, cur.data(), bytes, cudaMemcpyHostToDevice), "compact copy") &&
        check(cudaMemcpy(d_twice, cur.data(), bytes, cudaMemcpyHostToDevice), "compact copy") &&
        check(cudaMemset((uint8_t *)d_compact + bytes, 0x5a, 16), "canary");
    std::vector<uint16_t> packed(n * 2);
    for (int stage = 0; same && stage < 3; stage++) {
        if (stage) {
            reference_add<<<(uint32_t)((n + 255) / 256), 256>>>(d_ref, d_ref, d_add, (uint32_t)n);
            glmvq_round_rows<<<(uint32_t)((n + 255) / 256), 256>>>(d_ref, n);
            if (stage == 1) {
                glmvq_rms<<<rows, GLMVQ_THREADS>>>(d_ref, d_weight, nullptr, d_norm_ref, width, 1e-6f, GLMVQ_RMS_WEIGHTED);
            }
        }
        if (!stage) {
            l31_residual_rms<float, float, __nv_bfloat16><<<rows, GLMVQ_THREADS>>>(
                d_compact, d_add, d_weight, d_norm, width, 1e-6f);
            l31_residual_rms<__nv_bfloat16, float, __nv_bfloat16><<<rows, GLMVQ_THREADS>>>(
                d_twice, d_add, d_weight, d_norm16, width, 1e-6f);
        } else if (stage == 1) {
            l31_residual_rms<__nv_bfloat16, __nv_bfloat16><<<rows, GLMVQ_THREADS>>>(
                d_compact, d_add, d_weight, d_norm16, width, 1e-6f);
            l31_residual_rms<float, __nv_bfloat16><<<rows, GLMVQ_THREADS>>>(
                d_twice, d_add, d_weight, d_norm, width, 1e-6f);
        } else { l31_residual_unpack<<<rows, GLMVQ_THREADS>>>(d_compact, d_add, width); }
        same = check(cudaDeviceSynchronize(), "compact kernels") &&
            check(cudaMemcpy(ref.data(), d_ref, bytes, cudaMemcpyDeviceToHost), "reference read") &&
            check(cudaMemcpy(packed.data(), d_compact, bytes, cudaMemcpyDeviceToHost), "compact read");
        if (stage == 2) { same = same && !memcmp(ref.data(), packed.data(), bytes); }
        for (uint64_t i = 0; same && stage < 2 && i < n; i++) {
            uint32_t bits;
            memcpy(&bits, &ref[i], sizeof(bits));
            same = bits == ((uint32_t)packed[(i / width) * width * 2 + i % width] << 16);
        }
        if (stage < 2) {
            same = same && check(cudaMemcpy(twice.data(), d_twice, bytes, cudaMemcpyDeviceToHost), "compact read") &&
                !memcmp(packed.data(), twice.data(), bytes) &&
                check(cudaMemcpy(norm_ref.data(), d_norm_ref, bytes, cudaMemcpyDeviceToHost), "norm read") &&
                check(cudaMemcpy(norm.data(), d_norm, bytes, cudaMemcpyDeviceToHost), "norm read") &&
                check(cudaMemcpy(norm16.data(), d_norm16, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "norm read") &&
                !memcmp(norm_ref.data(), norm.data(), bytes);
            for (uint64_t i = 0; same && i < n; i++) { same = __bfloat162float(norm16[i]) == norm_ref[i]; }
        }
        uint8_t canary[16];
        same = same && check(cudaMemcpy(canary, (uint8_t *)d_compact + bytes, 16, cudaMemcpyDeviceToHost), "canary read");
        for (uint32_t i = 0; same && i < 16; i++) { same = canary[i] == 0x5a; }
    }
    printf("rows=%u width=%u compact pack/update/unpack %s\n", rows, width, same ? "bit-identical" : "DIFFER");
    cudaFree(d_compact);
    cudaFree(d_ref); cudaFree(d_fused); cudaFree(d_add); cudaFree(d_norm_ref); cudaFree(d_norm); cudaFree(d_weight);
    cudaFree(d_twice); cudaFree(d_norm16);
    return same;
}

/* The one-pass MoE residual against glmvq_mma_reduce and l31_residual_rms:
 * the residual bit for bit, the norm within one BF16 step (its squares add in
 * another order). BF16 branch rows equal F32 rows of the same values. */
static bool run_moe(uint32_t rows, std::mt19937 &rng) {
    using bf16 = __nv_bfloat16;
    constexpr uint32_t W = DS4_L31_HIDDEN, USED = 8;
    const uint64_t n = (uint64_t)rows * W, pairs = (uint64_t)rows * USED;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> weights(pairs), shared(n);
    std::vector<bf16> experts(pairs * W), shared16(n), cur(2 * n), weight(W);
    std::vector<uint32_t> grouped(pairs), order(pairs);
    for (auto &v : experts) { v = __float2bfloat16_rn(normal(rng)); }
    for (auto &v : cur) { v = __float2bfloat16_rn(4.0f * normal(rng)); }
    for (auto &v : weight) { v = __float2bfloat16_rn(1.0f + 0.1f * normal(rng)); }
    for (auto &v : weights) { v = 0.3f + 0.1f * normal(rng); }
    for (uint64_t i = 0; i < n; i++) { shared16[i] = __float2bfloat16_rn(normal(rng)); shared[i] = __bfloat162float(shared16[i]); }
    for (uint64_t i = 0; i < pairs; i++) { grouped[i] = (uint32_t)i; }
    std::shuffle(grouped.begin(), grouped.end(), rng);
    std::vector<uint32_t> used(rows, 0);
    for (uint64_t i = 0; i < pairs; i++) { const uint32_t token = grouped[i] / USED; order[token * USED + used[token]++] = (uint32_t)i; }

    const auto up = [](const auto &v) {
        auto *p = (std::remove_const_t<std::remove_reference_t<decltype(v[0])>> *)nullptr;
        if (!check(cudaMalloc(&p, v.size() * sizeof(v[0])), "alloc") ||
            !check(cudaMemcpy(p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice), "copy")) { exit(2); }
        return p;
    };
    const auto down = [](const auto *p, uint64_t count) {
        std::vector<std::remove_const_t<std::remove_pointer_t<decltype(p)>>> v(count);
        if (!check(cudaMemcpy(v.data(), p, count * sizeof(v[0]), cudaMemcpyDeviceToHost), "read")) { exit(2); }
        return v;
    };
    bf16 *d_experts = up(experts), *d_shared16 = up(shared16), *d_weight = up(weight), *d_ref = up(cur), *d_one = up(cur),
        *d_half = up(cur), *d_norm_ref = up(shared16), *d_norm = up(shared16), *d_branch16 = up(shared16);
    float *d_weights = up(weights), *d_shared = up(shared), *d_branch = up(shared), *d_norm32 = up(shared);
    uint32_t *d_grouped = up(grouped), *d_order = up(order);
    const float eps = 1.0e-6f;
    glmvq_mma_reduce<bf16, GLMVQ_REDUCE_F32><<<(uint32_t)((n + 255) / 256), 256>>>(d_branch, d_experts, d_weights, d_grouped,
        d_order, USED, W, n, d_shared);
    glmvq_convert<<<(uint32_t)((n + 255) / 256), 256>>>((const float *)d_branch, d_branch16, n);
    l31_residual_rms<bf16, bf16><<<rows, GLMVQ_THREADS>>>((float *)d_ref, d_branch, d_weight, d_norm_ref, W, eps);
    l31_residual_rms<bf16, bf16, bf16, bf16><<<rows, GLMVQ_THREADS>>>((float *)d_half, d_branch16, d_weight, d_norm, W, eps);
    if (!check(cudaDeviceSynchronize(), "residual")) { return false; }
    const auto ref = down(d_ref, 2 * n), norm_ref = down(d_norm_ref, n);
    bool same = !memcmp(ref.data(), down(d_half, 2 * n).data(), 4 * n) && !memcmp(norm_ref.data(), down(d_norm, n).data(), 2 * n);
    l31_moe_residual<<<rows, GLMVQ_THREADS>>>((float *)d_one, d_experts, d_weights, d_grouped, d_order, d_shared16, d_weight,
        d_norm, eps);
    if (!check(cudaDeviceSynchronize(), "MoE residual")) { return false; }
    same = same && !memcmp(ref.data(), down(d_one, 2 * n).data(), 4 * n);
    const auto norm = down(d_norm, n);
    if (!check(cudaMemcpy(d_one, cur.data(), 4 * n, cudaMemcpyHostToDevice), "copy")) { return false; }
    l31_moe_residual<<<rows, GLMVQ_THREADS>>>((float *)d_one, d_experts, d_weights, d_grouped, d_order, d_shared16, d_weight,
        d_norm32, eps);
    const auto norm32 = down(d_norm32, n);
    uint64_t moved = 0;
    for (uint64_t i = 0; i < n; i++) {
        const int step = (int)__bfloat16_as_ushort(norm[i]) - (int)__bfloat16_as_ushort(norm_ref[i]);
        moved += step != 0;
        same = same && step >= -1 && step <= 1 && norm32[i] == __bfloat162float(norm[i]);
    }
    same = same && moved * 100 <= n;
    printf("rows=%u MoE residual %s, %llu of %llu norms one step off\n", rows, same ? "ok" : "DIFFER",
        (unsigned long long)moved, (unsigned long long)n);
    for (void *p : {(void *)d_experts, (void *)d_shared16, (void *)d_weight, (void *)d_ref, (void *)d_one, (void *)d_half,
            (void *)d_norm_ref, (void *)d_norm, (void *)d_branch16, (void *)d_weights, (void *)d_shared, (void *)d_branch,
            (void *)d_norm32, (void *)d_grouped, (void *)d_order}) { cudaFree(p); }
    return same;
}

int main() {
    std::mt19937 rng(31);
    bool ok = true;
    for (uint32_t rows : {1u, 3u, 2048u}) { ok = run(rows, 4096u, rng) && ok; }
    ok = run(65u, 3073u, rng) && ok;
    ok = run_moe(97u, rng) && ok;
    return ok ? 0 : 1;
}
