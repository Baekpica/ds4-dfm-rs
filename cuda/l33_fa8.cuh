#ifndef DS4_L33_FA8_CUH
#define DS4_L33_FA8_CUH

#include "l33_csa.cuh"
#include "xing41_fa8.cuh"

/* l33_fa_kernel<true, BF16> for a wide chunk on E4M3 tensor cores, after
 * Xing's tile (xing_fa8::kernel): the FP8 latents are the B operand of both
 * products as stored, half the MMAs and no BF16 tile between them.
 *
 *   QK  Q rounds to E4M3, one scale per head and latent half; a key's
 *       power-of-two scale multiplies its column of scores
 *   PV  the key scale folds into P, P * scale * 256 / top rounds to E4M3 (top:
 *       the tile's largest), and O follows top with the softmax correction
 *
 * Rope scores stay BF16, softmax and O F32. One block per row, 64 heads,
 * eight warps = four head groups x two latent halves. The row's 512 blocks
 * and their exponents land in shared memory first, so a tile costs no
 * round trip; tiles are staged two ahead. */
namespace l33_fa8 {

enum { KEYS = GLMVQ_FA_KEYS, LATENT = GLMVQ_FA_LATENT, STAGES = 3, THREADS = GLMVQ_FA_THREADS,
       POOL = DS4_L33_POOL, ENTRIES = DS4_L33_TOP + 1 };
static_assert(KEYS / GLMVQ_FA_WARPS == POOL, "a warp stages one block of rows");
static constexpr uint32_t STAGE = KEYS * LATENT;
static constexpr uint32_t SMEM = STAGES * (STAGE + L31_FA_PE_TILE + KEYS * sizeof(float)) + L31_FA_EXCHANGE + L31_FA_QPE +
    2 * ENTRIES * sizeof(uint32_t);
static_assert(SMEM <= 101376, "one CTA per SM");
static constexpr float P_RANGE = 256.0f;   // P's bound after the key factor, below E4M3's 448

template <typename Q>
__global__ void __launch_bounds__(THREADS, 1) kernel(__nv_bfloat16 *out, const Q *q, const __nv_bfloat16 *q_abs,
        const uint8_t *latent, const int8_t *exps, const __nv_bfloat16 *k_pe, l33_keys keys, float scale) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t *stages = smem, *pe_tiles = stages + STAGES * STAGE;
    float *exchange = (float *)(pe_tiles + STAGES * L31_FA_PE_TILE);
    uint8_t *qpe = (uint8_t *)exchange + L31_FA_EXCHANGE;
    float *kscale = (float *)(qpe + L31_FA_QPE);
    uint32_t *at = (uint32_t *)(kscale + STAGES * KEYS), *exponents = at + ENTRIES;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t r = lane >> 2, q4 = lane & 3u, group = warp & 3u, half = warp >> 2, head0 = group * 16;
    const uint32_t row = blockIdx.x, position = keys.pos0 + row, slots = keys.count(position);
    const uint32_t tiles = (slots + KEYS - 1) / KEYS;
    // Row k = 4q + i of this lane's PV matrix is key 8(i >> 1) + 2q + (i & 1) of its half (xing_fa8).
    const uint32_t pv_row = lane & 15u;
    const uint32_t pv_key = 16u * (lane >> 4) + 8u * ((pv_row & 3u) >> 1) + 2u * (pv_row >> 2) + (pv_row & 1u);

    // Where each block's four rows lie, and their exponents.
    for (uint32_t i = tid; i < ENTRIES; i += THREADS) {
        const uint32_t first = i * POOL < slots ? keys.at(row, position, i * POOL) : GLMVQ_FA_NONE;
        at[i] = first;
        exponents[i] = first == GLMVQ_FA_NONE ? 0u : *(const uint32_t *)(exps + first);
    }
    for (uint32_t i = tid; i < GLMVQ_FA_HEADS * (L31_FA_ROPE / 8); i += THREADS) {
        const uint32_t head = i / (L31_FA_ROPE / 8), chunk = i % (L31_FA_ROPE / 8);
        const Q *src = q + ((uint64_t)row * GLMVQ_FA_HEADS + head) * L31_FA_KEY + L31_FA_NOPE + chunk * 8;
        *(uint4 *)(qpe + l31_fa_pe_swz(head, chunk)) =
            make_uint4(l31_fa_pack2(src), l31_fa_pack2(src + 2), l31_fa_pack2(src + 4), l31_fa_pack2(src + 6));
    }

    // Q fragments of this warp's 16 heads x 256 channels.
    uint32_t qa[8][4];
    float qs[2] = {};
    {
        float v[8][4][4];
        const __nv_bfloat16 *base = q_abs + ((uint64_t)row * GLMVQ_FA_HEADS + head0) * LATENT + half * GLMVQ_FA_HALF;
        #pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
            #pragma unroll
            for (uint32_t f = 0; f < 4; f++) {
                const uint32_t h = r + 8 * (f & 1u), col = k * 32 + 16 * (f >> 1) + 4 * q4;
                const uint2 raw = *(const uint2 *)(base + (uint64_t)h * LATENT + col);
                const float2 lo = __bfloat1622float2(*(const __nv_bfloat162 *)&raw.x);
                const float2 hi = __bfloat1622float2(*(const __nv_bfloat162 *)&raw.y);
                v[k][f][0] = lo.x; v[k][f][1] = lo.y; v[k][f][2] = hi.x; v[k][f][3] = hi.y;
                #pragma unroll
                for (uint32_t e = 0; e < 4; e++) { qs[f & 1u] = fmaxf(qs[f & 1u], fabsf(v[k][f][e])); }
            }
        }
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            qs[h] = fmaxf(qs[h], __shfl_xor_sync(0xffffffffu, qs[h], 1));
            qs[h] = fmaxf(qs[h], __shfl_xor_sync(0xffffffffu, qs[h], 2));
            qs[h] = qs[h] > 0.0f ? qs[h] / 448.0f : 1.0f;
        }
        const float inv[2] = {1.0f / qs[0], 1.0f / qs[1]};
        #pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
            #pragma unroll
            for (uint32_t f = 0; f < 4; f++) {
                const float i = inv[f & 1u];
                qa[k][f] = xing_fa8::e4m3x4(v[k][f][0] * i, v[k][f][1] * i, v[k][f][2] * i, v[k][f][3] * i);
            }
        }
    }
    __syncthreads();

    // Warp w stages the tile's block w: 2 KiB of latents, the rotary keys and the row scales.
    const auto issue = [&](uint32_t tile, uint32_t buf) {
        uint8_t *stage = stages + buf * STAGE, *pe = pe_tiles + buf * L31_FA_PE_TILE;
        const uint32_t entry = tile * GLMVQ_FA_WARPS + warp, used = entry * POOL;
        const uint32_t live = used < slots ? min((uint32_t)POOL, slots - used) : 0u;
        const uint64_t first = live ? at[entry] : 0u;
        const uint32_t e4 = live ? exponents[entry] : 0u;
        #pragma unroll
        for (uint32_t i = 0; i < POOL; i++) {
            const uint32_t key = warp * POOL + i, bytes = i < live ? 16 : 0;
            glmvq_fa_copy(stage + xing_fa8::k_swz(key, lane), latent + (first + i) * LATENT + lane * 16, bytes);
            if (lane < L31_FA_PE_ROW / 16) {
                glmvq_fa_copy(pe + l31_fa_pe_swz(key, lane), (const uint8_t *)(k_pe + (first + i) * L31_FA_ROPE) + lane * 16, bytes);
            }
        }
        if (lane < POOL) {
            kscale[buf * KEYS + warp * POOL + lane] = lane < live ? l31_pow2((int8_t)(e4 >> (8 * lane))) : 0.0f;
        }
    };

    float o[32][4] = {};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f}, top = 0.0f;
    const float log2_scale = scale * 1.4426950408889634f;
    #pragma unroll
    for (uint32_t t = 0; t + 1 < STAGES; t++) {
        if (t < tiles) { issue(t, t); }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    for (uint32_t tile = 0; tile < tiles; tile++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        // Every warp is past tile - 1, whose stage the tile two ahead takes.
        if (tile + STAGES - 1 < tiles) { issue(tile + STAGES - 1, (tile + STAGES - 1) % STAGES); }
        asm volatile("cp.async.commit_group;" ::: "memory");
        const uint32_t buf = tile % STAGES;
        const uint8_t *stage = stages + buf * STAGE, *pt = pe_tiles + buf * L31_FA_PE_TILE;

        // Scales of this lane's keys 8j + 2q + e; 0 marks an empty slot of the last tile.
        float kf[4][2], next = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            const float2 v = *(const float2 *)(kscale + buf * KEYS + 8 * j + 2 * q4);
            kf[j][0] = v.x; kf[j][1] = v.y;
            next = fmaxf(next, fmaxf(v.x, v.y));
        }
        next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 1));
        next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 2));

        // Scores of this warp's latent half, then half of the rotary channels.
        float s[4][4] = {};
        #pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
            const uint32_t chunk = (half * GLMVQ_FA_HALF + k * 32) / 16;
            #pragma unroll
            for (uint32_t j = 0; j < 4; j += 2) {
                uint32_t b[4];
                const uint32_t mat = lane >> 3, key = (j + (mat >> 1)) * 8 + (lane & 7u);
                glmvq_fa_ldsm4(b, stage + xing_fa8::k_swz(key, chunk + (mat & 1u)), false);
                xing_fa8::mma8(s[j], qa[k], b[0], b[1]);
                xing_fa8::mma8(s[j + 1], qa[k], b[2], b[3]);
            }
        }
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            #pragma unroll
            for (uint32_t e = 0; e < 2; e++) {
                s[j][e] *= qs[0] * kf[j][e];
                s[j][e + 2] *= qs[1] * kf[j][e];
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < L31_FA_ROPE / 32; i++) {
            const uint32_t k = half * (L31_FA_ROPE / 32) + i, mat = lane >> 3;
            uint32_t a[4];
            glmvq_fa_ldsm4(a, qpe + l31_fa_pe_swz(head0 + (mat & 1u) * 8 + (lane & 7u), k * 2 + (mat >> 1)), false);
            #pragma unroll
            for (uint32_t j = 0; j < 4; j += 2) {
                uint32_t b[4];
                const uint32_t key = (j + (mat >> 1)) * 8 + (lane & 7u);
                glmvq_fa_ldsm4(b, pt + l31_fa_pe_swz(key, k * 2 + (mat & 1u)), false);
                glmvq_fa_mma(s[j], a, b[0], b[1]);
                glmvq_fa_mma(s[j + 1], a, b[2], b[3]);
            }
        }
        // The halves of a head group add their scores.
        float *mine = exchange + (group + 4 * half) * 16 * KEYS;
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            *(float2 *)(mine + glmvq_fa_slot(r, 4 * j + q4)) = make_float2(s[j][0], s[j][1]);
            *(float2 *)(mine + glmvq_fa_slot(r + 8, 4 * j + q4)) = make_float2(s[j][2], s[j][3]);
        }
        asm volatile("bar.sync %0, %1;" :: "r"(1 + group), "r"(64) : "memory");
        const float *other = exchange + (group + 4 * (half ^ 1u)) * 16 * KEYS;
        float peak[2] = {m[0], m[1]};
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            const float2 a = *(const float2 *)(other + glmvq_fa_slot(r, 4 * j + q4));
            const float2 c = *(const float2 *)(other + glmvq_fa_slot(r + 8, 4 * j + q4));
            const float add[4] = {a.x, a.y, c.x, c.y};
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) {
                s[j][i] = kf[j][i & 1u] > 0.0f ? (s[j][i] + add[i]) * log2_scale : -INFINITY;
                peak[i >> 1] = fmaxf(peak[i >> 1], s[j][i]);
            }
        }

        // Online softmax; O also moves to the new tile's largest key scale.
        float alpha[2];
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            peak[h] = fmaxf(peak[h], __shfl_xor_sync(0xffffffffu, peak[h], 1));
            peak[h] = fmaxf(peak[h], __shfl_xor_sync(0xffffffffu, peak[h], 2));
            alpha[h] = exp2f(m[h] - peak[h]);
            m[h] = peak[h];
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < 4; j++) {
                s[j][2 * h] = exp2f(s[j][2 * h] - peak[h]);
                s[j][2 * h + 1] = exp2f(s[j][2 * h + 1] - peak[h]);
                sum += s[j][2 * h] + s[j][2 * h + 1];
            }
            l[h] = l[h] * alpha[h] + sum;
        }
        const float ratio = top / next, unit = P_RANGE / next;
        top = next;
        const float a0 = alpha[0] * ratio, a1 = alpha[1] * ratio;
        #pragma unroll
        for (uint32_t t = 0; t < 32; t++) { o[t][0] *= a0; o[t][1] *= a0; o[t][2] *= a1; o[t][3] *= a1; }
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) { s[j][i] *= kf[j][i & 1u] * unit; }
        }
        const uint32_t pa[4] = {xing_fa8::e4m3x4(s[0][0], s[0][1], s[1][0], s[1][1]),
            xing_fa8::e4m3x4(s[0][2], s[0][3], s[1][2], s[1][3]), xing_fa8::e4m3x4(s[2][0], s[2][1], s[3][0], s[3][1]),
            xing_fa8::e4m3x4(s[2][2], s[2][3], s[3][2], s[3][3])};
        // o[u] holds channels 8u + 2q, 8u + 2q + 1 of the half.
        #pragma unroll
        for (uint32_t t = 0; t < 16; t++) {
            uint32_t v[4];
            xing_fa8::ldsm8t(v, stage + xing_fa8::k_swz(pv_key, half * GLMVQ_FA_HALF / 16 + t));
            xing_fa8::mma8(o[2 * t], pa, v[0], v[2]);
            xing_fa8::mma8(o[2 * t + 1], pa, v[1], v[3]);
        }
    }

    #pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
        const float inv = l[h] > 0.0f ? top / (l[h] * P_RANGE) : 0.0f;
        __nv_bfloat16 *dst = out + ((uint64_t)row * GLMVQ_FA_HEADS + head0 + r + 8 * h) * LATENT + half * GLMVQ_FA_HALF + 2 * q4;
        #pragma unroll
        for (uint32_t t = 0; t < 32; t++) {
            *(__nv_bfloat162 *)(dst + t * 8) = __floats2bfloat162_rn(o[t][2 * h] * inv, o[t][2 * h + 1] * inv);
        }
    }
}

// `q` holds F32 or BF16 rows, their rotary channels turned.
template <typename Q>
static cudaError_t launch(__nv_bfloat16 *out, const Q *q, const __nv_bfloat16 *q_abs, const void *latent,
        const int8_t *exps, const __nv_bfloat16 *k_pe, l33_keys keys, uint32_t rows, float scale, cudaStream_t stream) {
    static const cudaError_t sized = cudaFuncSetAttribute(kernel<Q>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (sized != cudaSuccess) { return sized; }
    kernel<Q><<<rows, THREADS, SMEM, stream>>>(out, q, q_abs, (const uint8_t *)latent, exps, k_pe, keys, scale);
    return cudaGetLastError();
}

}  // namespace l33_fa8

#endif
