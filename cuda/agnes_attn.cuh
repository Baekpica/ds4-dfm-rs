#ifndef DS4_AGNES_ATTN_CUH
#define DS4_AGNES_ATTN_CUH

/* Agnes-3.1-Pro's sparse attention over FP8 K/V rows, for wide calls.
 *
 * Every query row reads its own slots (2,048 tokens of the selected blocks and
 * an open tail), so no two rows share a key tile. One warp owns one row and KV
 * head: the twelve query heads that read it are the M of the MMAs.
 *
 *   s[h][n] = q[h] . k[n] 2^ek[n] / 16        m16 = 12 heads + 4 idle
 *   o[h]    = sum_n p[h][n] 2^ev[n] v[n]      16 slots a step
 *
 * The codes convert to FP16 exactly in registers; the exponents multiply the
 * scores and the weights, never the 256 channels. A dot product does not care
 * about the order of its channels, so a lane keeps the 16 contiguous bytes it
 * loads: lane (q, j) = (lane / 4, lane % 4) holds key channels 64c + 16j.. of
 * slot q, and value channels 32q.. of slots 2j and 2j + 1. */
enum { AGA_HEADS = 12, AGA_DIM = 256, AGA_WARPS = 4, AGA_SLOTS = 16, AGA_COLS = AGA_DIM / 8 };

__device__ __forceinline__ void aga_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two E4M3 codes in the low half of w as FP16.
__device__ __forceinline__ uint32_t aga_wide(uint32_t w) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)w, __NV_E4M3);
    return *(const uint32_t *)&h;
}

__device__ __forceinline__ uint32_t aga_half2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *(const uint32_t *)&v;
}

__device__ __forceinline__ float aga_pow2(int e) {
    return __uint_as_float((uint32_t)(127 + max(-127, min(e, 127))) << 23);
}

// The maximum or sum over the four lanes that share q.
__device__ __forceinline__ float aga_max4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float aga_sum4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

__device__ __forceinline__ float aga_sigmoid(float x) {
    return x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
}

__global__ static void __launch_bounds__(AGA_WARPS * 32, 2) agnes_attention_mma(
        float *out, const float *query, const float *gate, const uint8_t *k_rows, const uint8_t *v_rows,
        const uint32_t *exps, const int32_t *selected, const uint32_t *counts, uint32_t selected_cap,
        uint32_t rows) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u, q = lane >> 2u, j = lane & 3u;
    const uint32_t work = blockIdx.x * AGA_WARPS + warp;
    if (work >= rows * 2u) { return; }
    const uint32_t row = work >> 1u, kv = work & 1u;
    const uint64_t head = ((uint64_t)row * 2u + kv) * AGA_HEADS * AGA_DIM;
    const bool upper = q < AGA_HEADS - 8u; // heads 8..11 share lanes with 0..3

    // The queries as the A fragments of the sixteen channel steps.
    __shared__ uint4 frag[AGA_WARPS][AGA_DIM / 16][32];
#pragma unroll
    for (uint32_t c = 0; c < 4u; c++) {
#pragma unroll
        for (uint32_t u = 0; u < 4u; u++) {
            const uint32_t d = 64u * c + 16u * j + 4u * u;
            const float4 a = *(const float4 *)(query + head + q * AGA_DIM + d);
            const float4 b = upper ? *(const float4 *)(query + head + (q + 8u) * AGA_DIM + d)
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            frag[warp][4u * c + u][lane] = make_uint4(aga_half2(a.x, a.y), aga_half2(b.x, b.y),
                                                      aga_half2(a.z, a.w), aga_half2(b.z, b.w));
        }
    }

    const int32_t *slots = selected + (uint64_t)row * selected_cap;
    const uint32_t count = min(counts[row], selected_cap);
    float o[AGA_COLS][4];
#pragma unroll
    for (uint32_t n = 0; n < AGA_COLS; n++) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f; }
    float peak[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    int top = -127; // o is in units of 2^top

    for (uint32_t base = 0; base < count; base += AGA_SLOTS) {
        const uint32_t at[4] = {base + 2u * j, base + 2u * j + 1u, base + 2u * j + 8u, base + 2u * j + 9u};
        uint4 key[2][4], value[4][2];
        uint32_t ex[4];
#pragma unroll
        for (uint32_t i = 0; i < 2u; i++) {
            const uint32_t s = base + 8u * i + q;
            const uint64_t t = s < count ? (uint64_t)slots[s] : 0u;
#pragma unroll
            for (uint32_t c = 0; c < 4u; c++) {
                key[i][c] = *(const uint4 *)(k_rows + (t * 2u + kv) * AGA_DIM + 64u * c + 16u * j);
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < 4u; i++) {
            const uint64_t t = at[i] < count ? (uint64_t)slots[at[i]] : 0u;
            ex[i] = exps[t];
#pragma unroll
            for (uint32_t c = 0; c < 2u; c++) {
                value[i][c] = *(const uint4 *)(v_rows + (t * 2u + kv) * AGA_DIM + 32u * q + 16u * c);
            }
        }

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t c = 0; c < 4u; c++) {
            const uint32_t w0[4] = {key[0][c].x, key[0][c].y, key[0][c].z, key[0][c].w};
            const uint32_t w1[4] = {key[1][c].x, key[1][c].y, key[1][c].z, key[1][c].w};
#pragma unroll
            for (uint32_t u = 0; u < 4u; u++) {
                const uint4 f = frag[warp][4u * c + u][lane];
                const uint32_t a[4] = {f.x, f.y, f.z, f.w};
                aga_mma(s0, a, aga_wide(w0[u]), aga_wide(w0[u] >> 16));
                aga_mma(s1, a, aga_wide(w1[u]), aga_wide(w1[u] >> 16));
            }
        }

        // Online softmax; an invalid slot scores -inf and weighs nothing.
        float s[2][4] = {{s0[0], s0[1], s1[0], s1[1]}, {s0[2], s0[3], s1[2], s1[3]}};
        float unit[4];
        int now = top;
#pragma unroll
        for (uint32_t i = 0; i < 4u; i++) {
            const bool valid = at[i] < count;
            const float scale = aga_pow2((int)(int8_t)(ex[i] >> (8u * kv)) - 4);
            s[0][i] = valid ? s[0][i] * scale : -INFINITY;
            s[1][i] = valid ? s[1][i] * scale : -INFINITY;
            if (valid) { now = max(now, (int)(int8_t)(ex[i] >> (16u + 8u * kv))); }
        }
        now = max(now, __shfl_xor_sync(0xffffffffu, now, 1));
        now = max(now, __shfl_xor_sync(0xffffffffu, now, 2));
#pragma unroll
        for (uint32_t i = 0; i < 4u; i++) {
            unit[i] = aga_pow2((int)(int8_t)(ex[i] >> (16u + 8u * kv)) - now);
        }
        const float shift = aga_pow2(top - now);
        top = now;

        uint32_t a[4];
        float keep[2];
#pragma unroll
        for (uint32_t h = 0; h < 2u; h++) {
            const float before = peak[h];
            peak[h] = fmaxf(before, aga_max4(fmaxf(fmaxf(s[h][0], s[h][1]), fmaxf(s[h][2], s[h][3]))));
            float p[4];
#pragma unroll
            for (uint32_t i = 0; i < 4u; i++) { p[i] = expf(s[h][i] - peak[h]); }
            const float fade = expf(before - peak[h]);
            sum[h] = sum[h] * fade + aga_sum4(p[0] + p[1] + p[2] + p[3]);
            keep[h] = fade * shift;
            a[h] = aga_half2(p[0] * unit[0], p[1] * unit[1]);
            a[2u + h] = aga_half2(p[2] * unit[2], p[3] * unit[3]);
        }
        if (keep[0] != 1.0f || keep[1] != 1.0f) {
#pragma unroll
            for (uint32_t n = 0; n < AGA_COLS; n++) {
                o[n][0] *= keep[0];
                o[n][1] *= keep[0];
                o[n][2] *= keep[1];
                o[n][3] *= keep[1];
            }
        }

#pragma unroll
        for (uint32_t c = 0; c < 2u; c++) {
            const uint32_t w[4][4] = {{value[0][c].x, value[0][c].y, value[0][c].z, value[0][c].w},
                                      {value[1][c].x, value[1][c].y, value[1][c].z, value[1][c].w},
                                      {value[2][c].x, value[2][c].y, value[2][c].z, value[2][c].w},
                                      {value[3][c].x, value[3][c].y, value[3][c].z, value[3][c].w}};
#pragma unroll
            for (uint32_t u = 0; u < 4u; u++) {
                // Bytes of two slots, channel by channel.
                const uint32_t lo0 = __byte_perm(w[0][u], w[1][u], 0x5140), hi0 = __byte_perm(w[0][u], w[1][u], 0x7362);
                const uint32_t lo1 = __byte_perm(w[2][u], w[3][u], 0x5140), hi1 = __byte_perm(w[2][u], w[3][u], 0x7362);
                const uint32_t n = 16u * c + 4u * u;
                aga_mma(o[n], a, aga_wide(lo0), aga_wide(lo1));
                aga_mma(o[n + 1u], a, aga_wide(lo0 >> 16), aga_wide(lo1 >> 16));
                aga_mma(o[n + 2u], a, aga_wide(hi0), aga_wide(hi1));
                aga_mma(o[n + 3u], a, aga_wide(hi0 >> 16), aga_wide(hi1 >> 16));
            }
        }
    }

    // Lane (q, j) ends with channels 64j.. of heads q and q + 8.
#pragma unroll
    for (uint32_t h = 0; h < 2u; h++) {
        if (h && !upper) { break; }
        const float scale = sum[h] > 0.0f ? aga_pow2(top) / sum[h] : 0.0f;
#pragma unroll
        for (uint32_t half = 0; half < 2u; half++) {
#pragma unroll
            for (uint32_t n = 0; n < AGA_COLS; n += 4u) {
                const uint64_t d = head + (q + 8u * h) * AGA_DIM + 64u * j + 32u * half + n;
                const float4 g = *(const float4 *)(gate + d);
                const uint32_t i = 2u * h + half;
                *(float4 *)(out + d) = make_float4(
                    o[n][i] * scale * aga_sigmoid(g.x), o[n + 1u][i] * scale * aga_sigmoid(g.y),
                    o[n + 2u][i] * scale * aga_sigmoid(g.z), o[n + 3u][i] * scale * aga_sigmoid(g.w));
            }
        }
    }
}

#endif
