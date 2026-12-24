#ifndef DS4_XING41_FA8_CUH
#define DS4_XING41_FA8_CUH

#include "axk2_flash.cuh"
#include "xing41_kernels.cuh"
#include <cuda_fp8.h>

/* Xing sparse MLA prefill on E4M3 tensor cores. The cache already stores each
 * latent as 512 E4M3 values with one F32 scale per 128 channels; the BF16 tile
 * (ax_fa_kernel<..., xing_bf16>) widens them and runs m16n8k16. Here both
 * products take m16n8k32 E4M3, half the MMA count and shared-memory reads:
 *   QK: Q rounds to E4M3 with one scale per (head, 128 channels); each
 *       channel group accumulates alone, then scales by q_scale * k_scale.
 *   PV: the key's group scale folds into P, P * k_scale * 256 / tile_max
 *       rounds to E4M3, and O rescales by the tile factor with the softmax
 *       correction it already takes.
 * Rope scores stay BF16, softmax and O stay F32; Q's rope pairs turn here by
 * the row's phases (a separate pass read and wrote 128 x 64 F32 per token).
 * Wide chunks can recode the cache once at a layer-wide scale. Both products
 * then apply one scale outside the key loop, with one softmax P for every
 * channel. The source cache remains in the four-scale release format.
 * Same CTA shape as the BF16
 * tile: one row, 64 heads, 8 warps = 4 head groups x 2 latent halves.
 * PV needs keys contiguous per channel: the 8-bit transposing ldmatrix
 * (m16n16.x2.trans.b8) hands each lane four keys of one channel, the B
 * fragment as is. Its row addresses put keys 2q, 2q+1, 8+2q, 9+2q at
 * k = 4q..4q+3, where the QK accumulator already holds them, so P feeds the
 * A fragment from registers. */
namespace xing_fa8 {

enum { KEYS = GLMVQ_FA_KEYS, LATENT = GLMVQ_FA_LATENT, ROW = 656, TILE_ROW = 640, THREADS = GLMVQ_FA_THREADS };
static constexpr uint32_t STAGE = KEYS * LATENT;                // FP8 K/V rows, chunk-swizzled
static constexpr uint32_t SCALES = KEYS * 4 * sizeof(float);
static constexpr uint32_t SMEM = 2 * STAGE + 2 * L31_FA_PE_TILE + 2 * SCALES + L31_FA_EXCHANGE + L31_FA_QPE +
    2 * KEYS * sizeof(uint32_t) + DS4_AXK2_TOPK * sizeof(uint32_t);
static_assert(SMEM <= 101376, "one CTA per SM");
// P stays at most this after the key factor, below E4M3's 448.
static constexpr float P_RANGE = 256.f;

__device__ __forceinline__ void mma8(float *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}


__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return lo | hi << 16;
}

// Four keys of one channel per register: keys 0-15 in v[0] (channels c) and
// v[1] (c + 8), keys 16-31 in v[2] and v[3]; lanes 0-15 and 16-31 address
// the rows of the two 16-key matrices.
__device__ __forceinline__ void ldsm8t(uint32_t *v, const void *p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(a));
#else
    // Each half warp supplies the row addresses of one 16x16 byte matrix.
    const unsigned lane = threadIdx.x & 31;
    #pragma unroll
    for (unsigned reg = 0; reg < 4; reg++) {
        uint32_t word = 0;
        #pragma unroll
        for (unsigned byte = 0; byte < 4; byte++) {
            const unsigned row = 16 * (reg / 2) + 4 * (lane % 4) + byte;
            const uint32_t addr = __shfl_sync(0xffffffffu, a, row);
            const auto *src = (const uint8_t *)__cvta_shared_to_generic(addr);
            word |= (uint32_t)src[8 * (reg % 2) + lane / 4] << (8 * byte);
        }
        v[reg] = word;
    }
#endif
}

// Rows: 32 chunks of 16 bytes, chunk ^ (key & 7) spreads one ldmatrix.
__device__ __forceinline__ uint32_t k_swz(uint32_t key, uint32_t chunk) {
    return key * LATENT + ((chunk ^ (key & 7u)) << 4);
}

// One warp recodes a canonical cache row at the layer's RMS bound.
__global__ void pack(uint8_t *out, const uint8_t *src, unsigned rows, float unit) {
    const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) { return; }
    const unsigned lane = threadIdx.x & 31u;
    src += (size_t)row * ROW;
    out += (size_t)row * TILE_ROW;
    const float scale = ((const float *)(src + 512))[lane / 8] / unit;
    const uint4 v = ((const uint4 *)src)[lane];
    const uint32_t raw[4] = {v.x, v.y, v.z, v.w};
    uint4 packed;
    #pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        const uint32_t x = raw[i];
        ((uint32_t *)&packed)[i] = e4m3x4(xing41::f8(x) * scale, xing41::f8(x >> 8) * scale,
                                         xing41::f8(x >> 16) * scale, xing41::f8(x >> 24) * scale);
    }
    ((uint4 *)out)[lane] = packed;
    if (lane < 8) { ((uint4 *)(out + 512))[lane] = ((const uint4 *)(src + 528))[lane]; }
}

// A row's heads, Q width and its unrotated part. LOOP adds a causal window of
// a second cache after the selected keys, under the same softmax.
struct xing_shape { enum { HEADS = 128, KEY = L31_FA_KEY, NOPE = L31_FA_NOPE, LOOP = 0 }; };
static constexpr uint32_t OWN = 1u << 31;   // key of the second cache

template<bool COMMON, bool RING = false, typename SHAPE = xing_shape, typename Q = float>
__global__ void __launch_bounds__(THREADS, 1) kernel(
        __nv_bfloat16 *out, const Q *q, const __nv_bfloat16 *q_abs, const uint8_t *latent,
        const uint32_t *selected, uint32_t pos0, float scale, const float2 *phases, float unit,
        const uint8_t *cold = nullptr, unsigned oldest = 0, unsigned hot = 0, unsigned wrap = 0,
        const uint8_t *own = nullptr, unsigned own_rows = 1) {
    static_assert(!SHAPE::LOOP || !(COMMON || RING), "the loop window reads canonical rows");
    constexpr unsigned groups = COMMON ? 1 : 2, steps = 8 / groups;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t *stages = smem;
    uint8_t *pe_tiles = stages + 2 * STAGE;
    float *kscale = (float *)(pe_tiles + 2 * L31_FA_PE_TILE);
    float *exchange = kscale + 2 * KEYS * 4;
    uint8_t *qpe = (uint8_t *)exchange + L31_FA_EXCHANGE;
    uint32_t *kidx = (uint32_t *)(qpe + L31_FA_QPE);
    uint32_t *ids_all = kidx + 2 * KEYS;
    glmvq_pdl_open();
    glmvq_pdl_wait();

    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t r = lane >> 2, q4 = lane & 3u, group = warp & 3u, half = warp >> 2;
    const uint32_t row = blockIdx.x, head_base = blockIdx.z * GLMVQ_FA_HEADS;
    const uint64_t head_row = (uint64_t)row * SHAPE::HEADS + head_base;
    const uint32_t position = pos0 + row;
    const uint32_t shared = min(position + 1, (uint32_t)DS4_AXK2_TOPK);
    const uint32_t slots = shared + (SHAPE::LOOP ? min(position + 1, (uint32_t)SHAPE::LOOP) : 0u);
    const uint32_t tiles = (slots + KEYS - 1) / KEYS;
    const uint32_t head0 = group * 16;
    const uint32_t *sel = selected + (uint64_t)row * DS4_AXK2_TOPK;
    // Row k = 4q + i of this lane's PV matrix is key 8(i >> 1) + 2q + (i & 1) of its half.
    const uint32_t pv_row = lane & 15u;
    const uint32_t pv_key = 16u * (lane >> 4) + 8u * ((pv_row & 3u) >> 1) + 2u * (pv_row >> 2) + (pv_row & 1u);

    // Pairs (2j, 2j + 1) turn by phase j, as xing41::rope(half_split = false).
    for (uint32_t i = tid; i < GLMVQ_FA_HEADS * (L31_FA_ROPE / 8); i += THREADS) {
        const uint32_t head = i / (L31_FA_ROPE / 8), chunk = i % (L31_FA_ROPE / 8);
        const Q *src = q + (head_row + head) * SHAPE::KEY + SHAPE::NOPE + chunk * 8;
        float v[8];
        #pragma unroll
        for (uint32_t p = 0; p < 4; p++) {
            const uint32_t j = chunk * 4 + p;
            const float2 cs = phases ? phases[row * 32 + j] : xing41::yarn_phase(j, position);
            const float a = float(src[2 * p]), b = float(src[2 * p + 1]);
            v[2 * p] = a * cs.x - b * cs.y;
            v[2 * p + 1] = a * cs.y + b * cs.x;
        }
        *(uint4 *)(qpe + l31_fa_pe_swz(head, chunk)) =
            make_uint4(l31_fa_pack2(v), l31_fa_pack2(v + 2), l31_fa_pack2(v + 4), l31_fa_pack2(v + 6));
    }

    // Q fragments of this warp's 16 heads x 256 channels, one scale per (head, group).
    uint32_t qa[8][4];
    float qs[2][groups];
    {
        float v[8][4][4];
        float amax[2][groups] = {};
        const __nv_bfloat16 *base = q_abs + (head_row + head0) * LATENT + half * GLMVQ_FA_HALF;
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
                for (uint32_t e = 0; e < 4; e++) {
                    amax[f & 1u][k / steps] = fmaxf(amax[f & 1u][k / steps], fabsf(v[k][f][e]));
                }
            }
        }
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            #pragma unroll
            for (uint32_t c = 0; c < groups; c++) {
                float a = amax[h][c];
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
                a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
                qs[h][c] = a > 0.f ? a / 448.f : 1.f;
            }
        }
        #pragma unroll
        for (uint32_t k = 0; k < 8; k++) {
            #pragma unroll
            for (uint32_t f = 0; f < 4; f++) {
                const float inv = 1.f / qs[f & 1u][k / steps];
                qa[k][f] = e4m3x4(v[k][f][0] * inv, v[k][f][1] * inv, v[k][f][2] * inv, v[k][f][3] * inv);
            }
        }
    }

    // The row's 2,048 selected ids land in shared memory with the first tile;
    // every causal key competes, including the token itself.
    constexpr uint32_t per_warp = KEYS / GLMVQ_FA_WARPS;
    const bool listed = position >= DS4_AXK2_TOPK;
    if (listed) {
        for (uint32_t i = tid; i < DS4_AXK2_TOPK / 4; i += THREADS) { glmvq_fa_copy(ids_all + 4 * i, sel + 4 * i, 16); }
    }

    // Warp w gathers keys 4w..4w+3: 512 latent bytes, the scale chunk and rope.
    auto issue = [&](uint32_t tile, uint32_t buf) {
        uint8_t *stage = stages + buf * STAGE;
        uint8_t *pe = pe_tiles + buf * L31_FA_PE_TILE;
        uint32_t my_key = GLMVQ_FA_NONE;
        if (lane < per_warp) {
            const uint32_t slot = tile * KEYS + warp * per_warp + lane;
            if (slot < shared) { my_key = listed ? ids_all[slot] : slot; }
            else if (SHAPE::LOOP && slot < slots) { my_key = OWN | (position - (slot - shared)) % own_rows; }
            kidx[buf * KEYS + warp * per_warp + lane] = my_key;
        }
        #pragma unroll
        for (uint32_t i = 0; i < per_warp; i++) {
            const uint32_t key_slot = warp * per_warp + i;
            const uint32_t key = __shfl_sync(0xffffffffu, my_key, i);
            const uint32_t bytes = key == GLMVQ_FA_NONE ? 0 : 16;
            unsigned at = key == GLMVQ_FA_NONE ? 0 : key;
            const uint8_t *base = latent;
            if constexpr (SHAPE::LOOP != 0) {
                if (at & OWN) { base = own; at &= ~OWN; }
            }
            if constexpr (RING) {
                if (at < oldest) { base = cold; }
                else { at = at >= wrap ? at - wrap : at + hot - wrap; }
            }
            const uint8_t *kv = base + (uint64_t)at * (COMMON ? TILE_ROW : ROW);
            glmvq_fa_copy(stage + k_swz(key_slot, lane), kv + lane * 16, bytes);
            if (lane < L31_FA_PE_ROW / 16) {
                glmvq_fa_copy(pe + l31_fa_pe_swz(key_slot, lane), kv + (COMMON ? 512 : 528) + lane * 16, bytes);
            }
            if (!COMMON && lane == 8) {
                glmvq_fa_copy(kscale + (buf * KEYS + key_slot) * 4, kv + 512, bytes);
            }
        }
    };

    float o[32][4] = {};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, pscale[2] = {0.f, 0.f};
    const float log2_scale = scale * 1.4426950408889634f;
    if (listed) {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
    }
    issue(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (uint32_t tile = 0; tile < tiles; tile++) {
        const uint32_t buf = tile & 1u;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (tile + 1 < tiles) { issue(tile + 1, buf ^ 1u); }
        asm volatile("cp.async.commit_group;" ::: "memory");
        const uint8_t *stage = stages + buf * STAGE;
        const uint8_t *pt = pe_tiles + buf * L31_FA_PE_TILE;
        const float *ks = kscale + buf * KEYS * 4;

        // Key scales of this lane's keys 8j + 2q + e for the warp's two channel groups.
        float2 kf[4][2];
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            #pragma unroll
            for (uint32_t e = 0; e < 2; e++) {
                if constexpr (!COMMON) { kf[j][e] = *(const float2 *)(ks + (8 * j + 2 * q4 + e) * 4 + 2 * half); }
            }
        }

        // Scores of this warp's latent half, group by group.
        float s[4][4] = {};
        #pragma unroll
        for (uint32_t c = 0; c < groups; c++) {
            float acc[4][4] = {};
            #pragma unroll
            for (uint32_t k = 0; k < steps; k++) {
                const uint32_t chunk = (half * GLMVQ_FA_HALF + (steps * c + k) * 32) / 16;
                #pragma unroll
                for (uint32_t j = 0; j < 4; j += 2) {
                    uint32_t b[4];
                    const uint32_t mat = lane >> 3, key = (j + (mat >> 1)) * 8 + (lane & 7u);
                    glmvq_fa_ldsm4(b, stage + k_swz(key, chunk + (mat & 1u)), false);
                    mma8(acc[j], qa[steps * c + k], b[0], b[1]);
                    mma8(acc[j + 1], qa[steps * c + k], b[2], b[3]);
                }
            }
            #pragma unroll
            for (uint32_t j = 0; j < 4; j++) {
                #pragma unroll
                for (uint32_t e = 0; e < 2; e++) {
                    const float f = COMMON ? unit : (c ? kf[j][e].y : kf[j][e].x);
                    s[j][e] = fmaf(acc[j][e], qs[0][c] * f, s[j][e]);
                    s[j][e + 2] = fmaf(acc[j][e + 2], qs[1][c] * f, s[j][e + 2]);
                }
            }
        }
        if (!half) {
            #pragma unroll
            for (uint32_t k = 0; k < L31_FA_ROPE / 16; k++) {
                uint32_t a[4];
                const uint32_t mat = lane >> 3;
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
        }
        float *mine = exchange + (group + 4 * half) * 16 * KEYS;
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            *(float2 *)(mine + glmvq_fa_slot(r, 4 * j + q4)) = make_float2(s[j][0], s[j][1]);
            *(float2 *)(mine + glmvq_fa_slot(r + 8, 4 * j + q4)) = make_float2(s[j][2], s[j][3]);
        }
        asm volatile("bar.sync %0, %1;" :: "r"(1 + group), "r"(64) : "memory");
        const float *other = exchange + (group + 4 * (half ^ 1u)) * 16 * KEYS;
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            const float2 a = *(const float2 *)(other + glmvq_fa_slot(r, 4 * j + q4));
            const float2 c = *(const float2 *)(other + glmvq_fa_slot(r + 8, 4 * j + q4));
            s[j][0] += a.x; s[j][1] += a.y; s[j][2] += c.x; s[j][3] += c.y;
        }

        // Only the last tile of a causal row holds empty slots.
        const uint32_t *ids = kidx + buf * KEYS;
        const bool full = (tile + 1) * KEYS <= slots;
        float peak[2] = {m[0], m[1]};
        #pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
            #pragma unroll
            for (uint32_t e = 0; e < 2; e++) {
                const bool valid = full || ids[j * 8 + 2 * q4 + e] != GLMVQ_FA_NONE;
                s[j][e] = valid ? s[j][e] * log2_scale : -INFINITY;
                s[j][e + 2] = valid ? s[j][e + 2] * log2_scale : -INFINITY;
                peak[0] = fmaxf(peak[0], s[j][e]);
                peak[1] = fmaxf(peak[1], s[j][e + 2]);
            }
        }
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            peak[h] = fmaxf(peak[h], __shfl_xor_sync(0xffffffffu, peak[h], 1));
            peak[h] = fmaxf(peak[h], __shfl_xor_sync(0xffffffffu, peak[h], 2));
        }
        float alpha[2], sum[2] = {0.f, 0.f};
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            const float ref = peak[h] == -INFINITY ? 0.f : peak[h];
            alpha[h] = exp2f(m[h] - ref);
            m[h] = peak[h];
            #pragma unroll
            for (uint32_t j = 0; j < 4; j++) {
                s[j][2 * h] = exp2f(s[j][2 * h] - ref);
                s[j][2 * h + 1] = exp2f(s[j][2 * h + 1] - ref);
                sum[h] += s[j][2 * h] + s[j][2 * h + 1];
            }
        }
        // Lanes keep partial sums of their own keys; the quad adds them once at the end.
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) { l[h] = l[h] * alpha[h] + sum[h]; }

        #pragma unroll
        for (uint32_t c = 0; c < groups; c++) {
            float ratio = 1.f;
            if constexpr (!COMMON) {
                // Match P's scale to this tile only when its current range overflows or underflows.
                float top = 0.f;
                #pragma unroll
                for (uint32_t j = 0; j < 4; j++) {
                    top = fmaxf(top, fmaxf(c ? kf[j][0].y : kf[j][0].x, c ? kf[j][1].y : kf[j][1].x));
                }
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
                const float factor = pscale[c];
                if (top > 0.f && (top * factor > 448.f || top * factor < 32.f)) {
                    pscale[c] = P_RANGE / top;
                    ratio = factor > 0.f ? pscale[c] / factor : 1.f;
                }
            }
            const float a0 = alpha[0] * ratio, a1 = alpha[1] * ratio;
            if (__any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
                #pragma unroll
                for (uint32_t t = 0; t < 32 / groups; t++) {
                    float *acc = o[c * (32 / groups) + t];
                    acc[0] *= a0; acc[1] *= a0; acc[2] *= a1; acc[3] *= a1;
                }
            }
            float f[4][2];
            #pragma unroll
            for (uint32_t j = 0; j < 4; j++) {
                f[j][0] = COMMON ? P_RANGE : (c ? kf[j][0].y : kf[j][0].x) * pscale[c];
                f[j][1] = COMMON ? P_RANGE : (c ? kf[j][1].y : kf[j][1].x) * pscale[c];
            }
            const uint32_t pa[4] = {
                e4m3x4(s[0][0] * f[0][0], s[0][1] * f[0][1], s[1][0] * f[1][0], s[1][1] * f[1][1]),
                e4m3x4(s[0][2] * f[0][0], s[0][3] * f[0][1], s[1][2] * f[1][0], s[1][3] * f[1][1]),
                e4m3x4(s[2][0] * f[2][0], s[2][1] * f[2][1], s[3][0] * f[3][0], s[3][1] * f[3][1]),
                e4m3x4(s[2][2] * f[2][0], s[2][3] * f[2][1], s[3][2] * f[3][0], s[3][3] * f[3][1])};
            // o[16c + u] holds channels 8u + 2q, 8u + 2q + 1 of the group.
            #pragma unroll
            for (uint32_t t = 0; t < 16 / groups; t++) {
                uint32_t v[4];
                const uint32_t chunk = (half * GLMVQ_FA_HALF + c * (GLMVQ_FA_HALF / groups)) / 16 + t;
                ldsm8t(v, stage + k_swz(pv_key, chunk));
                mma8(o[(32 / groups) * c + 2 * t], pa, v[0], v[2]);
                mma8(o[(32 / groups) * c + 2 * t + 1], pa, v[1], v[3]);
            }
        }
    }

    #pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
        l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
    }
    #pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
        __nv_bfloat16 *dst = out + (head_row + head0 + r + 8 * h) * LATENT + half * GLMVQ_FA_HALF + 2 * q4;
        #pragma unroll
        for (uint32_t c = 0; c < groups; c++) {
            const float inv = COMMON ? (l[h] > 0.f ? unit / (l[h] * P_RANGE) : 0.f) :
                (l[h] > 0.f && pscale[c] > 0.f ? 1.f / (l[h] * pscale[c]) : 0.f);
            #pragma unroll
            for (uint32_t u = 0; u < 32 / groups; u++) {
                *(__nv_bfloat162 *)(dst + ((32 / groups) * c + u) * 8) =
                    __floats2bfloat162_rn(o[(32 / groups) * c + u][2 * h] * inv, o[(32 / groups) * c + u][2 * h + 1] * inv);
            }
        }
    }
}

}  // namespace xing_fa8

#endif
