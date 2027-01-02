/* Inkling-2 ViT dense attention, flash style: 16 heads of 64 over one image's
 * rows (packed BF16 [q | k | v], 3,072 per row), scale 1/8, no mask.
 * Ling-3.2 uses the same tile with 72-wide heads and separate Q, K, V planes.
 *
 *   CTA = 64 query rows x 1 head, 4 warps of 16 rows, or 192 rows, 12 warps
 *   for each block of 64 keys (K and V double-buffered through cp.async):
 *       S = Q K^T            m16n8k16 BF16 MMA, F32
 *       online softmax       exp2 of S * log2(e) / 8, F32 row max and sum
 *       O += P V             P rounded to BF16 (unnormalized, in [0, 1])
 *   O / l, rounded to BF16
 *
 * V4.1's tiled path materializes S (F32) and P (BF16) for every query and key:
 * ~460 GB of traffic per layer at 10,609 tokens (108 s per image); here S
 * and P stay in registers. Shared rows are 128 bytes (64 BF16): their 16-byte
 * chunks are XOR-swizzled by row so ldmatrix reads eight rows conflict-free.
 * Standalone: tests/test_inkling2_vit_attn.cu includes it. */
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

enum {
    INK2_FA_HEAD = 64, INK2_FA_HEADS = 16, INK2_FA_ROW = 3 * INK2_FA_HEADS * INK2_FA_HEAD,
    L32_VIT_HEAD = 72,
    INK2_FA_BQ = 64, INK2_FA_BK = 64, INK2_FA_THREADS = 128,
};

// Keep the 64-column swizzle. Ling's last eight columns follow the tile.
// Both halves of the final ldmatrix read them. Q zeroes the unused half.
__device__ __forceinline__ uint32_t ink2_fa_at(uint32_t row, uint32_t chunk) {
    if (chunk >= 8u) { return (INK2_FA_BQ * 8u + row) * 16u; }
    return row * 128u + ((chunk ^ (row & 7u)) << 4);
}

// A 64-row tile of one head's q, k or v columns (rows past n read as zero).
template<uint32_t head, uint32_t threads>
__device__ __forceinline__ void ink2_fa_load(uint32_t tile, const __nv_bfloat16 *qkv, uint32_t row0, uint32_t n,
        uint32_t col) {
    constexpr uint32_t stride = head == L32_VIT_HEAD ? head * INK2_FA_HEADS : INK2_FA_ROW;
    constexpr uint32_t chunks = head / 8u;
    for (uint32_t i = threadIdx.x; i < INK2_FA_BQ * chunks; i += threads) {
        const uint32_t r = i / chunks, ch = i % chunks, row = row0 + r;
        const __nv_bfloat16 *src = qkv + (uint64_t)(row < n ? row : 0u) * stride + col + ch * 8u;
        const uint32_t bytes = row < n ? 16u : 0u;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(tile + ink2_fa_at(r, ch)), "l"(src), "r"(bytes));
    }
}

__device__ __forceinline__ void ink2_fa_ldsm4(uint32_t addr, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ink2_fa_ldsm4t(uint32_t addr, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ink2_fa_mma(float *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ink2_fa_pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__ void ink2_fa_store(float *o, __nv_bfloat16 v) { *o = __bfloat162float(v); }
__device__ __forceinline__ void ink2_fa_store(__nv_bfloat16 *o, __nv_bfloat16 v) { *o = v; }

// Each CTA computes 16 queries a warp of one head over a single image or frame pair.
// `Out` is what holds the BF16 result: F32, or BF16 for a product that reads it.
template<uint32_t head, typename Out, uint32_t warps = INK2_FA_THREADS / 32>
__global__ void __launch_bounds__(32 * warps) ink2_vit_flash_kernel(Out *o, const __nv_bfloat16 *q,
        const __nv_bfloat16 *k_plane, const __nv_bfloat16 *v, uint32_t n, uint32_t q0, uint32_t m) {
    static_assert(head == INK2_FA_HEAD || head == L32_VIT_HEAD);
    constexpr uint32_t cols = head / 8u, steps = (head + 15u) / 16u, threads = 32 * warps;
    constexpr uint32_t rows = 16 * warps, qt = rows / INK2_FA_BQ;
    __shared__ __align__(128) __nv_bfloat16 smem[(qt + 4) * INK2_FA_BQ * head];
    // `qt` tiles of Q, then K of key blocks b at qt + b % 2 and V two tiles on
    // (no runtime-indexed arrays: those land on the stack).
    const uint32_t sq = (uint32_t)__cvta_generic_to_shared(smem), tile = INK2_FA_BQ * head * 2u;
    const uint32_t h = blockIdx.y, w = threadIdx.x / 32u, lane = threadIdx.x % 32u, g = lane / 4u, t = lane % 4u;
    const uint32_t row0 = q0 + blockIdx.x * rows, end = q0 + m;
    const uint32_t qc = h * head;
    const uint32_t blocks = (n + INK2_FA_BK - 1u) / INK2_FA_BK;

    for (uint32_t i = 0; i < qt; i++) { ink2_fa_load<head, threads>(sq + i * tile, q, row0 + i * INK2_FA_BQ, end, qc); }
    ink2_fa_load<head, threads>(sq + qt * tile, k_plane, 0u, n, qc);
    ink2_fa_load<head, threads>(sq + (qt + 2u) * tile, v, 0u, n, qc);
    asm volatile("cp.async.commit_group;\n");

    uint32_t qa[steps][4];
    float acc[cols][4] = {}, mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    const float scale = rsqrtf(float(head)) * 1.4426950408889634f;
    for (uint32_t b = 0; b < blocks; b++) {
        if (b + 1u < blocks) {
            const uint32_t next = ((b + 1u) & 1u) * tile;
            ink2_fa_load<head, threads>(sq + qt * tile + next, k_plane, (b + 1u) * INK2_FA_BK, n, qc);
            ink2_fa_load<head, threads>(sq + (qt + 2u) * tile + next, v, (b + 1u) * INK2_FA_BK, n, qc);
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        if (b == 0u) {
            // A fragments of this warp's 16 query rows, in steps of 16 dims.
            for (uint32_t k = 0; k < steps; k++) {
                const uint32_t r = w % 4u * 16u + lane % 8u + (lane / 8u) % 2u * 8u, ch = 2u * k + lane / 16u;
                ink2_fa_ldsm4(sq + w / 4u * tile + ink2_fa_at(r, ch), qa[k][0], qa[k][1], qa[k][2], qa[k][3]);
            }
            if constexpr (head == L32_VIT_HEAD) { qa[steps - 1][2] = qa[steps - 1][3] = 0; }
        }
        const uint32_t kt = sq + (qt + (b & 1u)) * tile, vt = kt + 2u * tile, key0 = b * INK2_FA_BK;

        // S = Q K^T: eight n tiles of 8 keys; ldmatrix x4 covers two of them per k step.
        float s[8][4] = {};
        for (uint32_t j = 0; j < 8u; j += 2u) {
            for (uint32_t k = 0; k < steps; k++) {
                const uint32_t mtx = lane / 8u, r = j * 8u + lane % 8u + mtx / 2u * 8u, ch = 2u * k + mtx % 2u;
                uint32_t b0, b1, b2, b3;
                ink2_fa_ldsm4(kt + ink2_fa_at(r, ch), b0, b1, b2, b3);
                ink2_fa_mma(s[j], qa[k], b0, b1);
                ink2_fa_mma(s[j + 1u], qa[k], b2, b3);
            }
        }

        // Online softmax over this block (rows g and g + 8 of the warp).
        float top[2] = {-INFINITY, -INFINITY};
        for (uint32_t j = 0; j < 8u; j++) {
            for (uint32_t e = 0; e < 4u; e++) {
                const uint32_t key = key0 + j * 8u + 2u * t + e % 2u;
                s[j][e] = key < n ? s[j][e] * scale : -INFINITY;
                top[e / 2u] = fmaxf(top[e / 2u], s[j][e]);
            }
        }
        float alpha[2];
        for (uint32_t i = 0; i < 2u; i++) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 1));
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], 2));
            const float next = fmaxf(mx[i], top[i]);
            alpha[i] = exp2f(mx[i] - next);
            mx[i] = next;
            sum[i] *= alpha[i];
        }
        for (uint32_t j = 0; j < 8u; j++) {
            for (uint32_t e = 0; e < 4u; e++) {
                s[j][e] = exp2f(s[j][e] - mx[e / 2u]);
                sum[e / 2u] += s[j][e];
                acc[j][e] *= alpha[e / 2u];
            }
        }

        if constexpr (cols > 8u) {
            for (uint32_t e = 0; e < 4u; e++) { acc[8][e] *= alpha[e / 2u]; }
        }

        // O += P V: P's C fragments of key tiles 2k and 2k + 1 are the A
        // fragment of k step k; V through ldmatrix.trans, two dim tiles each.
        for (uint32_t k = 0; k < 4u; k++) {
            const uint32_t pa[4] = {ink2_fa_pack(s[2u * k][0], s[2u * k][1]), ink2_fa_pack(s[2u * k][2], s[2u * k][3]),
                                    ink2_fa_pack(s[2u * k + 1u][0], s[2u * k + 1u][1]),
                                    ink2_fa_pack(s[2u * k + 1u][2], s[2u * k + 1u][3])};
            for (uint32_t j = 0; j < cols; j += 2u) {
                const uint32_t mtx = lane / 8u, r = 16u * k + lane % 8u + mtx % 2u * 8u, ch = j + mtx / 2u;
                uint32_t b0, b1, b2, b3;
                ink2_fa_ldsm4t(vt + ink2_fa_at(r, ch), b0, b1, b2, b3);
                ink2_fa_mma(acc[j], pa, b0, b1);
                if (j + 1u < cols) { ink2_fa_mma(acc[j + 1u], pa, b2, b3); }
            }
        }
        __syncthreads();
    }

    for (uint32_t i = 0; i < 2u; i++) {
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], 2);
    }
    for (uint32_t i = 0; i < 2u; i++) {
        const uint32_t row = row0 + w * 16u + g + 8u * i;
        if (row >= end) { continue; }
        Out *out = o + (uint64_t)(row - q0) * (INK2_FA_HEADS * head) + qc + 2u * t;
        const float inv = 1.0f / sum[i];
        for (uint32_t j = 0; j < cols; j++) {
            ink2_fa_store(out + j * 8u, __float2bfloat16_rn(acc[j][2u * i] * inv));
            ink2_fa_store(out + j * 8u + 1u, __float2bfloat16_rn(acc[j][2u * i + 1u] * inv));
        }
    }
}

static inline cudaError_t ink2_vit_flash(float *o, const __nv_bfloat16 *qkv, uint32_t n, uint32_t q0, uint32_t m,
        cudaStream_t stream) {
    const dim3 grid((m + INK2_FA_BQ - 1u) / INK2_FA_BQ, INK2_FA_HEADS);
    constexpr uint32_t width = INK2_FA_HEADS * INK2_FA_HEAD;
    ink2_vit_flash_kernel<INK2_FA_HEAD><<<grid, INK2_FA_THREADS, 0, stream>>>(
        o, qkv, qkv + width, qkv + 2u * width, n, q0, m);
    return cudaGetLastError();
}

// Ling-3.2 produces interleaved F32 QKV. Pack once before the quadratic pass.
constexpr uint32_t L32_VIT_WIDTH = INK2_FA_HEADS * L32_VIT_HEAD;

__global__ void l32_vit_pack(__nv_bfloat16 *q, __nv_bfloat16 *kv, const float *src, uint32_t n) {
    const uint32_t row = blockIdx.x, plane = blockIdx.y;
    auto *dst = plane == 0 ? q : kv + (plane - 1u) * n * L32_VIT_WIDTH;
    for (uint32_t i = threadIdx.x; i < L32_VIT_WIDTH; i += blockDim.x) {
        dst[row * L32_VIT_WIDTH + i] = __float2bfloat16_rn(src[(3u * row + plane) * L32_VIT_WIDTH + i]);
    }
}

template<uint32_t warps, typename Out>
static inline cudaError_t l32_vit_tiles(Out *out, const __nv_bfloat16 *q, const __nv_bfloat16 *kv, uint32_t n,
        uint32_t q0, uint32_t m, cudaStream_t stream) {
    const dim3 grid((m + 16u * warps - 1u) / (16u * warps), INK2_FA_HEADS);
    ink2_vit_flash_kernel<L32_VIT_HEAD, Out, warps><<<grid, 32 * warps, 0, stream>>>(
        out, q, kv, kv + n * L32_VIT_WIDTH, n, q0, m);
    return cudaGetLastError();
}

// Packed planes in: q, then k and v of all n rows. A CTA of 64 queries a head
// spends 82% of L2's bandwidth on K and V; 192 share them (same bits, 18% faster).
// Only sm_121a takes their 63 KiB of static shared memory; other targets stop at 48.
#ifdef DS4_CUDA_HAVE_MXF4
enum { L32_VIT_WIDE_ROWS = 4096, L32_VIT_WIDE_WARPS = 12 };
#else
enum { L32_VIT_WIDE_ROWS = 4096, L32_VIT_WIDE_WARPS = 4 };
#endif

template<typename Out>
static inline cudaError_t l32_vit_planes(Out *out, const __nv_bfloat16 *q, const __nv_bfloat16 *kv, uint32_t n,
        uint32_t q0, uint32_t m, cudaStream_t stream) {
    return m < L32_VIT_WIDE_ROWS ? l32_vit_tiles<4>(out, q, kv, n, q0, m, stream)
                                 : l32_vit_tiles<L32_VIT_WIDE_WARPS>(out, q, kv, n, q0, m, stream);
}

static inline cudaError_t l32_vit_flash(float *out, const float *src, __nv_bfloat16 *q, __nv_bfloat16 *kv,
        uint32_t n, uint32_t q0, uint32_t m, cudaStream_t stream) {
    l32_vit_pack<<<dim3(n, 3), 128, 0, stream>>>(q, kv, src, n);
    const cudaError_t status = cudaGetLastError();
    return status == cudaSuccess ? l32_vit_planes(out, q, kv, n, q0, m, stream) : status;
}
