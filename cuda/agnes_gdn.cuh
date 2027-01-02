#ifndef DS4_AGNES_GDN_CUH
#define DS4_AGNES_GDN_CUH

#include "beam_mma8w.cuh"

/* Agnes-3.1-Pro's Gated DeltaNet over a run of tokens.
 *
 * Each of 48 value heads carries S, 128 keys by 128 value columns. Token t
 * brings k and q (unit rows of its key head), v, a decay d and a gate b:
 *
 *   e_t = b_t (v_t - d_t k_t S)       S <- d_t S + k_t^T e_t       o_t = q_t S
 *
 * Token by token that is four F32 operations an entry of S. Over a tile of
 * sixteen tokens S enters through two products and changes in a third, on
 * the tensor cores; what the tokens of a tile do to each other needs only
 * their keys. With P_t the decay from the tile's start through t and R_tj
 * that from j to t:
 *
 *   e_t = b_t (v_t - P_t (K S)_t) - sum_(j < t) L_tj e_j     L_tj = b_t R_tj k_t . k_j
 *   o_t = P_t (Q S)_t + sum_(j <= t) U_tj e_j                U_tj = R_tj q_t . k_j
 *   S  <- P_15 S + K^T (R_15 e)
 *
 * S stays F32 in the registers of eight warps, as the accumulators of the
 * third product: sixteen columns by 128 keys a warp. The same registers,
 * rounded to FP16, are the left operand of the first two.
 *
 * A block holds one head for the whole run. Its tiles pass through shared
 * memory, one barrier a step:
 *
 *   step i   warps 8-10  convolve q, k and v of tile i; warp 10 then takes
 *                        L and U of tile i - 1
 *            warps 0-7   tile i - 2
 *            warp 11     normalizes and gates the rows of tile i - 3 */
namespace agd {

enum : uint32_t {
    KEYS = 128, COLS = 128, KEY_HEADS = 16, HEADS = 48, SHARE = HEADS / KEY_HEADS,
    K_AT = KEY_HEADS * KEYS, V_AT = 2 * K_AT, QKV = V_AT + HEADS * COLS, OUT = HEADS * COLS,
    TAPS = 4, TILE = 16,
    WALKERS = 8, THREADS = (WALKERS + 4) * 32,
    TILES = 3, OUTS = 2, LAG = 3,                 // steps between a tile's convolution and its rows
};

/* A tile's operands as the products' lanes take them. Lane (g, c) has row g
 * and g + 8 of a left operand, row g of a right one, and positions 2c,
 * 2c + 1, 2c + 8 and 2c + 9 of the sixteen they share. */
struct tile {
    uint2 k[2][KEYS / 16][8][4], q[2][KEYS / 16][8][4];     // token / 8, key / 16, token % 8, c
    uint2 kt[KEYS / 8][8][4];                               // key / 8, key % 8, c: four tokens
    float4 v[COLS][4];                                      // column, c: four tokens
    float4 lu[TILE][TILE / 2];                              // t, j / 2: L and U at j and j + 1
    float4 gate[TILE];                                      // b, b P, P, the decay after t
    float log_decay[TILE], b[TILE];
    float span;                                             // P_15
};
struct room {
    tile tiles[TILES];
    float out[OUTS][TILE][COLS];
};
static_assert(sizeof(room) <= 101376, "one head a processor");

// Rows of the projections, the convolution's and the output norm's weights.
struct input {
    const float *qkv, *z, *b, *log_decay;         // rows x 10240, x 6144, x 48, x 48
    const __nv_bfloat16 *conv;                    // 10240 x 4 taps
    const float *past;                            // 10240 x 4 rows before the run
    const float *norm;                            // 128
};

__device__ __forceinline__ uint32_t half_pair(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { v += __shfl_xor_sync(~0u, v, i); }
    return v;
}

// Four neighbouring channels a lane through the causal convolution and SiLU.
struct strand {
    const float *at;
    float w[4][TAPS], past[4][TAPS - 1];
    float4 row[TILE];
    __device__ __forceinline__ strand(const input &in, uint32_t channel) : at(in.qkv + channel) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            #pragma unroll
            for (uint32_t j = 0; j < TAPS; j++) { w[i][j] = __bfloat162float(in.conv[(channel + i) * TAPS + j]); }
            #pragma unroll
            for (uint32_t j = 1; j < TAPS; j++) { past[i][j - 1] = in.past[(channel + i) * TAPS + j]; }
        }
    }
    // A tile's rows; the ones of two tiles later go to L2.
    __device__ __forceinline__ void load(uint32_t t0, uint32_t rows, uint32_t lane) {
        #pragma unroll
        for (uint32_t t = 0; t < TILE; t++) {
            row[t] = t0 + t < rows ? *(const float4 *)(at + (uint64_t)(t0 + t) * QKV) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t later = t0 + t + 2 * TILE;
            if (!(lane & 7u) && later < rows) { asm volatile("prefetch.global.L2 [%0];" :: "l"(at + (uint64_t)later * QKV)); }
        }
    }
    __device__ __forceinline__ void next(uint32_t t, float (&y)[4]) {
        const float now[4] = {row[t].x, row[t].y, row[t].z, row[t].w};
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const float u = fmaf(w[i][0], past[i][0], fmaf(w[i][1], past[i][1], fmaf(w[i][2], past[i][2], w[i][3] * now[i])));
            past[i][0] = past[i][1];
            past[i][1] = past[i][2];
            past[i][2] = now[i];
            y[i] = u / (1.0f + expf(-u));
        }
    }
};

enum side { Q, K };

// Unit rows of q (times 128^-1/2) or k, as both products' right operands.
template <side WHICH> __device__ __forceinline__ void unit_rows(tile &to, strand &s, uint32_t live, uint32_t lane) {
    #pragma unroll
    for (uint32_t t = 0; t < TILE; t++) {
        float y[4];
        s.next(t, y);
        const float sum = warp_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]);
        const float by = t < live ? rsqrtf(sum + 1e-6f) * (WHICH == Q ? 0.08838834764831845f : 1.0f) : 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < 4; i += 2) {
            const uint32_t key = lane * 4 + i, pair = half_pair(y[i] * by, y[i + 1] * by);
            uint2 &word = (WHICH == Q ? to.q : to.k)[t / 8][key / 16][t % 8][key / 2 % 4];
            (key & 8u ? word.y : word.x) = pair;
            if constexpr (WHICH == K) {
                #pragma unroll
                for (uint32_t j = 0; j < 2; j++) {
                    ((uint16_t *)&to.kt[key / 8][key % 8 + j][t / 2 % 4])[t / 8 * 2 + t % 2] = (uint16_t)(pair >> 16 * j);
                }
            }
        }
    }
}

__device__ __forceinline__ void value_rows(tile &to, strand &s, uint32_t live, uint32_t lane) {
    #pragma unroll
    for (uint32_t t = 0; t < TILE; t++) {
        float y[4];
        s.next(t, y);
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) { ((float *)&to.v[lane * 4 + i][t / 2 % 4])[t / 8 * 2 + t % 2] = t < live ? y[i] : 0.0f; }
    }
}

// The gates, L and U of a tile whose q and k are in place.
__device__ __forceinline__ void couple(tile &m, uint32_t lane) {
    const uint32_t g = lane >> 2, c = lane & 3u;
    float gram[2][4] = {}, mix[2][4] = {};        // k . k and q . k by j / 8; rows g and g + 8
    #pragma unroll
    for (uint32_t i = 0; i < KEYS / 16; i++) {
        const uint2 k[2] = {m.k[0][i][g][c], m.k[1][i][g][c]}, q[2] = {m.q[0][i][g][c], m.q[1][i][g][c]};
        #pragma unroll
        for (uint32_t u = 0; u < 2; u++) {
            mma(gram[u], k[0].x, k[1].x, k[0].y, k[1].y, k[u]);
            mma(mix[u], q[0].x, q[1].x, q[0].y, q[1].y, k[u]);
        }
    }
    float sum = 0.0f;
    if (lane < TILE) {
        #pragma unroll
        for (uint32_t t = 0; t < TILE; t++) { sum += t <= lane ? m.log_decay[t] : 0.0f; }
    }
    __syncwarp();
    if (lane < TILE) { m.log_decay[lane] = sum; }           // now from the tile's start
    __syncwarp();
    if (lane < TILE) {
        const float last = m.log_decay[TILE - 1], p = expf(sum), b = m.b[lane];
        m.gate[lane] = make_float4(b, b * p, p, expf(last - sum));
        if (!lane) { m.span = expf(last); }
    }
    #pragma unroll
    for (uint32_t r = 0; r < 2; r++) {
        const uint32_t t = g + 8 * r;
        const float here = m.log_decay[t], b = m.b[t];
        #pragma unroll
        for (uint32_t u = 0; u < 2; u++) {
            const uint32_t j = 8 * u + 2 * c;
            const float a0 = j <= t ? expf(here - m.log_decay[j]) : 0.0f, a1 = j + 1 <= t ? expf(here - m.log_decay[j + 1]) : 0.0f;
            m.lu[t][j / 2] = make_float4(b * a0 * gram[u][2 * r], b * a1 * gram[u][2 * r + 1], a0 * mix[u][2 * r], a1 * mix[u][2 * r + 1]);
        }
    }
}

// Sixteen columns of S through a tile; their rows of o.
__device__ __forceinline__ void walk(float (&s)[KEYS / 8][4], const tile &m, float (*out)[COLS], uint32_t warp, uint32_t lane) {
    const uint32_t g = lane >> 2, c = lane & 3u;
    float ks[2][4] = {}, qs[2][4] = {};           // by token / 8; columns g and g + 8
    #pragma unroll
    for (uint32_t i = 0; i < KEYS / 16; i++) {
        const uint32_t a0 = half_pair(s[2 * i][0], s[2 * i][1]), a1 = half_pair(s[2 * i][2], s[2 * i][3]);
        const uint32_t a2 = half_pair(s[2 * i + 1][0], s[2 * i + 1][1]), a3 = half_pair(s[2 * i + 1][2], s[2 * i + 1][3]);
        #pragma unroll
        for (uint32_t u = 0; u < 2; u++) {
            mma(ks[u], a0, a1, a2, a3, m.k[u][i][g][c]);
            mma(qs[u], a0, a1, a2, a3, m.q[u][i][g][c]);
        }
    }

    // Own tokens 2c, 2c + 1, 2c + 8, 2c + 9 of both columns.
    float4 gate[4];
    float e[2][4], o[2][4], r[2][4];
    #pragma unroll
    for (uint32_t i = 0; i < 4; i++) { gate[i] = m.gate[i / 2 * 8 + 2 * c + i % 2]; }
    #pragma unroll
    for (uint32_t x = 0; x < 2; x++) {
        const float4 v4 = m.v[warp * 16 + g + 8 * x][c];
        const float v[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            r[x][i] = gate[i].x * v[i] - gate[i].y * ks[i / 2][2 * x + i % 2];
            o[x][i] = gate[i].z * qs[i / 2][2 * x + i % 2];
        }
    }
    // Tokens 2p and 2p + 1 belong to one lane of four: it solves them, all four use them.
    #pragma unroll
    for (uint32_t p = 0; p < TILE / 2; p++) {
        const uint32_t u = p / 4, own = (lane & ~3u) | p % 4;
        float4 lu[4];
        #pragma unroll
        for (uint32_t i = 2 * u; i < 4; i++) { lu[i] = m.lu[i / 2 * 8 + 2 * c + i % 2][p]; }
        #pragma unroll
        for (uint32_t x = 0; x < 2; x++) {
            float e0 = r[x][2 * u], e1 = fmaf(-lu[2 * u + 1].x, e0, r[x][2 * u + 1]);
            e0 = __shfl_sync(~0u, e0, own);
            e1 = __shfl_sync(~0u, e1, own);
            if (c == p % 4) {
                e[x][2 * u] = e0;
                e[x][2 * u + 1] = e1;
            }
            #pragma unroll
            for (uint32_t i = 2 * u; i < 4; i++) {
                r[x][i] = fmaf(-lu[i].x, e0, fmaf(-lu[i].y, e1, r[x][i]));
                o[x][i] = fmaf(lu[i].z, e0, fmaf(lu[i].w, e1, o[x][i]));
            }
        }
    }

    const uint32_t a0 = half_pair(e[0][0] * gate[0].w, e[0][1] * gate[1].w), a1 = half_pair(e[1][0] * gate[0].w, e[1][1] * gate[1].w);
    const uint32_t a2 = half_pair(e[0][2] * gate[2].w, e[0][3] * gate[3].w), a3 = half_pair(e[1][2] * gate[2].w, e[1][3] * gate[3].w);
    const float span = m.span;
    #pragma unroll
    for (uint32_t j = 0; j < KEYS / 8; j++) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) { s[j][i] *= span; }
        mma(s[j], a0, a1, a2, a3, m.kt[j][g][c]);
    }
    #pragma unroll
    for (uint32_t x = 0; x < 2; x++) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) { out[i / 2 * 8 + 2 * c + i % 2][warp * 16 + g + 8 * x] = o[x][i]; }
    }
}

__global__ void __launch_bounds__(THREADS, 1) run(float *out, float *state, input in, uint32_t rows, float eps) {
    extern __shared__ __align__(16) uint8_t memory[];
    room &m = *(room *)memory;
    const uint32_t head = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t tiles = (rows + TILE - 1) / TILE, steps = tiles + LAG;

    if (warp < WALKERS) {
        const uint32_t g = lane >> 2, c = lane & 3u;
        float *mine = state + (uint64_t)head * KEYS * COLS + warp * 16 + g;     // S by key, then column
        float s[KEYS / 8][4];
        #pragma unroll
        for (uint32_t j = 0; j < KEYS / 8; j++) {
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) { s[j][i] = mine[(8 * j + 2 * c + i % 2) * COLS + i / 2 * 8]; }
        }
        for (uint32_t i = 0; i < steps; i++) {
            if (i >= 2 && i - 2 < tiles) { walk(s, m.tiles[(i - 2) % TILES], m.out[i % OUTS], warp, lane); }
            __syncthreads();
        }
        #pragma unroll
        for (uint32_t j = 0; j < KEYS / 8; j++) {
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) { mine[(8 * j + 2 * c + i % 2) * COLS + i / 2 * 8] = s[j][i]; }
        }
        return;
    }

    if (warp < WALKERS + 3) {
        const uint32_t part = warp - WALKERS, first = part == 2 ? V_AT + head * COLS : part * K_AT + head / SHARE * KEYS;
        strand s(in, first + lane * 4);
        for (uint32_t i = 0; i < steps; i++) {
            if (i < tiles) {
                tile &to = m.tiles[i % TILES];
                const uint32_t t0 = i * TILE, live = min((uint32_t)TILE, rows - t0);
                s.load(t0, rows, lane);
                if (part == 0) { unit_rows<Q>(to, s, live, lane); }
                else if (part == 1) { unit_rows<K>(to, s, live, lane); }
                else {
                    if (lane < TILE) {
                        const uint64_t at = (uint64_t)(t0 + lane) * HEADS + head;
                        to.b[lane] = lane < live ? in.b[at] : 0.0f;
                        to.log_decay[lane] = lane < live ? in.log_decay[at] : 0.0f;
                    }
                    value_rows(to, s, live, lane);
                }
            }
            if (part == 2 && i >= 1 && i - 1 < tiles) { couple(m.tiles[(i - 1) % TILES], lane); }
            __syncthreads();
        }
        return;
    }

    const float4 w = ((const float4 *)in.norm)[lane];
    const uint64_t at = head * COLS + lane * 4;
    for (uint32_t i = 0; i < steps; i++) {
        if (i >= LAG) {
            const uint32_t t0 = (i - LAG) * TILE, live = min((uint32_t)TILE, rows - t0);
            float4 z[TILE];
            #pragma unroll
            for (uint32_t t = 0; t < TILE; t++) {
                if (t < live) { z[t] = *(const float4 *)(in.z + (uint64_t)(t0 + t) * OUT + at); }
                const uint32_t later = t0 + t + 2 * TILE;
                if (!(lane & 7u) && later < rows) { asm volatile("prefetch.global.L2 [%0];" :: "l"(in.z + (uint64_t)later * OUT + at)); }
            }
            #pragma unroll
            for (uint32_t t = 0; t < TILE; t++) {
                if (t >= live) { break; }
                const float4 o = ((const float4 *)m.out[(i - 1) % OUTS][t])[lane];
                const float scale = rsqrtf(warp_sum(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w) / COLS + eps);
                *(float4 *)(out + (uint64_t)(t0 + t) * OUT + at) = make_float4(
                    o.x * scale * w.x / (1.0f + expf(-z[t].x)), o.y * scale * w.y / (1.0f + expf(-z[t].y)),
                    o.z * scale * w.z / (1.0f + expf(-z[t].z)), o.w * scale * w.w / (1.0f + expf(-z[t].w)));
            }
        }
        __syncthreads();
    }
}

// The last four raw rows stay behind for the next run's convolution.
__global__ void keep(float *past, const float *qkv, uint32_t rows) {
    const uint32_t channel = blockIdx.x * blockDim.x + threadIdx.x;
    float v[TAPS];
    #pragma unroll
    for (uint32_t j = 0; j < TAPS; j++) {
        v[j] = rows + j >= TAPS ? qkv[(uint64_t)(rows + j - TAPS) * QKV + channel] : past[channel * TAPS + rows + j];
    }
    *(float4 *)(past + channel * TAPS) = make_float4(v[0], v[1], v[2], v[3]);
}

}  // namespace agd

#endif
