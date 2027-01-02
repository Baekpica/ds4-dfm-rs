#ifndef DS4_AGNES_GDN_CUH
#define DS4_AGNES_GDN_CUH

#include "agnes_dense.cuh"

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
 *            warp 11     normalizes, gates and encodes the rows of tile i - 3 */
namespace agd {

enum : uint32_t {
    KEYS = 128, COLS = 128, KEY_HEADS = 16, HEADS = 48, SHARE = HEADS / KEY_HEADS,
    K_AT = KEY_HEADS * KEYS, V_AT = 2 * K_AT, QKV = V_AT + HEADS * COLS, OUT = HEADS * COLS,
    TAPS = 4, TILE = 16,
    WALKERS = 8, THREADS = (WALKERS + 4) * 32,
    TILES = 3, OUTS = 2, LAG = 3,                 // steps between a tile's convolution and its rows
    BLOCKS = 56,                                  // most states one launch advances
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
    float4 each[4][TILE / 4];                     // a value a token, by the warps that are no walkers
};
static_assert(sizeof(room) <= 101376 && (uint32_t)COLS == (uint32_t)agn::GROUP);

typedef __nv_bfloat16 bf16;

// Rows of the projections, the convolution's and the output norm's weights.
struct input {
    const bf16 *qkv, *z;                          // rows x 10240, x 6144
    const float *b, *log_decay;                   // rows x 48
    const bf16 *conv;                             // 10240 x 4 taps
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

/* Four neighbouring BF16 channels of a tile's rows. Loads are issued a step
 * before their use, and the lines of two tiles later go to L2. */
struct quad {
    uint2 row[TILE];
    __device__ __forceinline__ void load(const bf16 *at, uint32_t width, uint32_t t0, uint32_t rows, uint32_t lane) {
        #pragma unroll
        for (uint32_t t = 0; t < TILE; t++) {
            row[t] = t0 + t < rows ? *(const uint2 *)(at + (uint64_t)(t0 + t) * width) : make_uint2(0, 0);
            const uint32_t later = t0 + t + 2 * TILE;
            if (!(lane & 15u) && later < rows) { asm volatile("prefetch.global.L2 [%0];" :: "l"(at + (uint64_t)later * width)); }
        }
    }
    __device__ __forceinline__ float at(uint32_t t, uint32_t i) const {
        const uint32_t v = i < 2 ? row[t].x : row[t].y;
        return __uint_as_float(i % 2 ? v & 0xffff0000u : v << 16);
    }
};

/* A lane's values of sixteen tokens, each reduced over the warp: half of them
 * change hands at a time. Lanes 2t and 2t + 1 end with token t's. */
template <class OP> __device__ __forceinline__ float across(float (&v)[TILE], uint32_t lane, OP op) {
    #pragma unroll
    for (uint32_t n = TILE / 2; n; n /= 2) {
        const bool high = lane & 2 * n;
        #pragma unroll
        for (uint32_t i = 0; i < n; i++) { v[i] = op(high ? v[n + i] : v[i], __shfl_xor_sync(~0u, high ? v[i] : v[n + i], 2 * n)); }
    }
    return op(v[0], __shfl_xor_sync(~0u, v[0], 1));
}
__device__ __forceinline__ float across_sum(float (&v)[TILE], uint32_t lane) { return across(v, lane, [](float a, float b) { return a + b; }); }

// Posts token lane / 2's value and takes all sixteen.
__device__ __forceinline__ void exchange(float (&all)[TILE], float4 (&each)[TILE / 4], float mine, uint32_t lane) {
    if (!(lane & 1u)) { ((float *)each)[lane / 2] = mine; }
    __syncwarp();
    #pragma unroll
    for (uint32_t i = 0; i < TILE / 4; i++) {
        const float4 v = each[i];
        all[4 * i] = v.x;
        all[4 * i + 1] = v.y;
        all[4 * i + 2] = v.z;
        all[4 * i + 3] = v.w;
    }
}

// Four neighbouring channels a lane through the causal convolution and SiLU.
struct strand {
    const bf16 *at;
    float w[4][TAPS], past[4][TAPS - 1];
    quad raw;
    __device__ __forceinline__ strand(const input &in, uint32_t channel) : at(in.qkv + channel) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            #pragma unroll
            for (uint32_t j = 0; j < TAPS; j++) { w[i][j] = __bfloat162float(in.conv[(channel + i) * TAPS + j]); }
            #pragma unroll
            for (uint32_t j = 1; j < TAPS; j++) { past[i][j - 1] = in.past[(channel + i) * TAPS + j]; }
        }
    }
    __device__ __forceinline__ void load(uint32_t t0, uint32_t rows, uint32_t lane) { raw.load(at, QKV, t0, rows, lane); }
    __device__ __forceinline__ void convolve(float (&y)[TILE][4]) {
        #pragma unroll
        for (uint32_t t = 0; t < TILE; t++) {
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) {
                const float now = raw.at(t, i), u = fmaf(w[i][0], past[i][0], fmaf(w[i][1], past[i][1], fmaf(w[i][2], past[i][2], w[i][3] * now)));
                past[i][0] = past[i][1];
                past[i][1] = past[i][2];
                past[i][2] = now;
                y[t][i] = u / (1.0f + expf(-u));
            }
        }
    }
};

enum side { Q, K };

// Unit rows of q (times 128^-1/2) or k, as both products' right operands.
template <side WHICH> __device__ __forceinline__ void unit_rows(tile &to, strand &s, float4 (&each)[TILE / 4], uint32_t live, uint32_t lane) {
    float y[TILE][4], sum[TILE], by[TILE];
    s.convolve(y);
    #pragma unroll
    for (uint32_t t = 0; t < TILE; t++) { sum[t] = y[t][0] * y[t][0] + y[t][1] * y[t][1] + y[t][2] * y[t][2] + y[t][3] * y[t][3]; }
    const float norm = rsqrtf(across_sum(sum, lane) + 1e-6f) * (WHICH == Q ? 0.08838834764831845f : 1.0f);
    exchange(by, each, lane / 2 < live ? norm : 0.0f, lane);
    #pragma unroll
    for (uint32_t t = 0; t < TILE; t++) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) { y[t][i] *= by[t]; }
        #pragma unroll
        for (uint32_t i = 0; i < 4; i += 2) {
            const uint32_t key = lane * 4 + i;
            uint2 &word = (WHICH == Q ? to.q : to.k)[t / 8][key / 16][t % 8][key / 2 % 4];
            (key & 8u ? word.y : word.x) = half_pair(y[t][i], y[t][i + 1]);
        }
    }
    if constexpr (WHICH == K) {
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            #pragma unroll
            for (uint32_t c = 0; c < 4; c++) {
                to.kt[lane / 2][lane % 2 * 4 + i][c] = make_uint2(half_pair(y[2 * c][i], y[2 * c + 1][i]), half_pair(y[2 * c + 8][i], y[2 * c + 9][i]));
            }
        }
    }
}

__device__ __forceinline__ void value_rows(tile &to, strand &s, uint32_t live, uint32_t lane) {
    float y[TILE][4];
    s.convolve(y);
    const auto at = [&](uint32_t t, uint32_t i) { return t < live ? y[t][i] : 0.0f; };
    #pragma unroll
    for (uint32_t i = 0; i < 4; i++) {
        #pragma unroll
        for (uint32_t c = 0; c < 4; c++) { to.v[lane * 4 + i][c] = make_float4(at(2 * c, i), at(2 * c + 1, i), at(2 * c + 8, i), at(2 * c + 9, i)); }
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

/* One head. `out` takes the rows as tokens `first` on of the projection that
 * follows, if there is one; the state behind them goes to `next`, if it is
 * wanted. */
__device__ __forceinline__ void pass(room &m, uint32_t head, agn::stage *out, float *next, const float *state, const input &in, uint32_t first, uint32_t rows, float eps) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t tiles = (rows + TILE - 1) / TILE, steps = tiles + LAG;

    if (warp < WALKERS) {
        const uint32_t g = lane >> 2, c = lane & 3u;
        const uint64_t at = (uint64_t)head * KEYS * COLS + warp * 16 + g;       // S by key, then column
        float s[KEYS / 8][4];
        #pragma unroll
        for (uint32_t j = 0; j < KEYS / 8; j++) {
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) { s[j][i] = state[at + (8 * j + 2 * c + i % 2) * COLS + i / 2 * 8]; }
        }
        for (uint32_t i = 0; i < steps; i++) {
            if (i >= 2 && i - 2 < tiles) { walk(s, m.tiles[(i - 2) % TILES], m.out[i % OUTS], warp, lane); }
            __syncthreads();
        }
        if (!next) { return; }
        #pragma unroll
        for (uint32_t j = 0; j < KEYS / 8; j++) {
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) { next[at + (8 * j + 2 * c + i % 2) * COLS + i / 2 * 8] = s[j][i]; }
        }
        return;
    }

    if (warp < WALKERS + 3) {
        const uint32_t part = warp - WALKERS, channel = part == 2 ? V_AT + head * COLS : part * K_AT + head / SHARE * KEYS;
        strand s(in, channel + lane * 4);
        s.load(0, rows, lane);
        for (uint32_t i = 0; i < steps; i++) {
            if (i < tiles) {
                tile &to = m.tiles[i % TILES];
                const uint32_t t0 = i * TILE, live = min((uint32_t)TILE, rows - t0);
                if (part == 0) { unit_rows<Q>(to, s, m.each[0], live, lane); }
                else if (part == 1) { unit_rows<K>(to, s, m.each[1], live, lane); }
                else {
                    if (lane < TILE) {
                        const uint64_t at = (uint64_t)(t0 + lane) * HEADS + head;
                        to.b[lane] = lane < live ? in.b[at] : 0.0f;
                        to.log_decay[lane] = lane < live ? in.log_decay[at] : 0.0f;
                    }
                    value_rows(to, s, live, lane);
                }
                if (i + 1 < tiles) { s.load(t0 + TILE, rows, lane); }
            }
            if (part == 2 && i >= 1 && i - 1 < tiles) { couple(m.tiles[(i - 1) % TILES], lane); }
            __syncthreads();
        }
        return;
    }

    if (!out) {
        for (uint32_t i = 0; i < steps; i++) { __syncthreads(); }
        return;
    }
    const float4 w4 = ((const float4 *)in.norm)[lane];
    const float w[4] = {w4.x, w4.y, w4.z, w4.w};
    quad z;
    for (uint32_t i = 0; i < steps; i++) {
        if (i >= LAG) {
            const uint32_t t0 = (i - LAG) * TILE, live = min((uint32_t)TILE, rows - t0);
            float v[TILE][4], one[TILE], by[TILE];
            #pragma unroll
            for (uint32_t t = 0; t < TILE; t++) {
                const float4 o = ((const float4 *)m.out[(i - 1) % OUTS][t])[lane];
                v[t][0] = o.x;
                v[t][1] = o.y;
                v[t][2] = o.z;
                v[t][3] = o.w;
                one[t] = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
            }
            exchange(by, m.each[3], rsqrtf(across_sum(one, lane) / COLS + eps), lane);
            #pragma unroll
            for (uint32_t t = 0; t < TILE; t++) {
                #pragma unroll
                for (uint32_t i = 0; i < 4; i++) { v[t][i] *= by[t] * w[i] / (1.0f + expf(-z.at(t, i))); }
                one[t] = fmaxf(fmaxf(fabsf(v[t][0]), fabsf(v[t][1])), fmaxf(fabsf(v[t][2]), fabsf(v[t][3])));
            }
            const float peak = fmaxf(across(one, lane, [](float a, float b) { return fmaxf(a, b); }), agn::TINY);
            if (!(lane & 1u) && lane / 2 < live) { agn::slot(out, OUT, first + t0 + lane / 2, head).scale(peak / 127.0f); }
            exchange(by, m.each[3], 127.0f / peak, lane);
            #pragma unroll
            for (uint32_t t = 0; t < TILE; t++) {
                if (t < live) { agn::slot(out, OUT, first + t0 + t, head).put(lane * 4, agn::four_codes(v[t], by[t])); }
            }
        }
        if (i + 1 >= LAG && i + 1 < steps) { z.load(in.z + head * COLS + lane * 4, OUT, (i + 1 - LAG) * TILE, rows, lane); }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(THREADS, 1) run(agn::stage *out, float *next, const float *state, input in, uint32_t first, uint32_t rows, float eps) {
    extern __shared__ __align__(16) uint8_t memory[];
    pass(*(room *)memory, blockIdx.x, out, next, state, in, first, rows, eps);
}

/* The states of many blocks behind the same few rows: one launch lets a
 * block's loads fill another's arithmetic. */
struct strides { float *state, *past; input in; };
struct march { strides of[BLOCKS]; };
__global__ void __launch_bounds__(THREADS, 1) advance(march all, uint32_t rows) {
    extern __shared__ __align__(16) uint8_t memory[];
    const strides &b = all.of[blockIdx.y];
    if (blockIdx.y + 1 < gridDim.y) {             // the state of the head this SM takes next
        constexpr uint32_t LINE = 128 / sizeof(float), LINES = KEYS * COLS / LINE;
        const float *later = all.of[blockIdx.y + 1].state + (uint64_t)blockIdx.x * KEYS * COLS;
        for (uint32_t i = threadIdx.x; i < LINES; i += blockDim.x) { asm volatile("prefetch.global.L2 [%0];" :: "l"(later + i * LINE)); }
    }
    pass(*(room *)memory, blockIdx.x, nullptr, b.state, b.state, b.in, 0, rows, 0.0f);
}

/* The gates of up to eight rows x: b = sigmoid(in_b x) and the decay
 * -exp(a_log) softplus(in_a x + bias). A warp takes a row of in_a or in_b. */
struct gates { const bf16 *in_a, *in_b; const float *a_log, *bias; };
enum : uint32_t { WIDTH = 2560, GATE_WARPS = 8, GATE_BLOCKS = 2 * HEADS / GATE_WARPS, LOADS = WIDTH / 32 / 8 };
__global__ void __launch_bounds__(GATE_WARPS * 32) controls(float *b, float *log_decay, const bf16 *x, gates w, uint32_t rows) {
    const uint32_t lane = threadIdx.x & 31u, r = blockIdx.x * GATE_WARPS + (threadIdx.x >> 5), head = r % HEADS;
    const bool decay = r < HEADS;
    float m[LOADS][8];
    #pragma unroll
    for (uint32_t i = 0; i < LOADS; i++) { agn::read((decay ? w.in_a : w.in_b) + (uint64_t)head * WIDTH, (i * 32 + lane) * 8, m[i]); }
    for (uint32_t t = 0; t < rows; t++) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < LOADS; i++) {
            float v[8];
            agn::read(x + (uint64_t)t * WIDTH, (i * 32 + lane) * 8, v);
            #pragma unroll
            for (uint32_t k = 0; k < 8; k++) { sum = fmaf(v[k], m[i][k], sum); }
        }
        #pragma unroll
        for (uint32_t i = 16; i; i >>= 1) { sum += __shfl_xor_sync(~0u, sum, i); }
        if (lane) { continue; }
        if (!decay) { b[(uint64_t)t * HEADS + head] = 1.0f / (1.0f + expf(-sum)); }
        else {
            const float v = sum + w.bias[head];
            log_decay[(uint64_t)t * HEADS + head] = -expf(w.a_log[head]) * (fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v))));
        }
    }
}

// The last four raw rows stay behind for the next run's convolution.
__device__ __forceinline__ void leave(float *past, const bf16 *qkv, uint32_t rows) {
    const uint32_t channel = blockIdx.x * blockDim.x + threadIdx.x;
    float v[TAPS];
    #pragma unroll
    for (uint32_t j = 0; j < TAPS; j++) {
        v[j] = rows + j >= TAPS ? __bfloat162float(qkv[(uint64_t)(rows + j - TAPS) * QKV + channel]) : past[channel * TAPS + rows + j];
    }
    *(float4 *)(past + channel * TAPS) = make_float4(v[0], v[1], v[2], v[3]);
}
__global__ void keep(float *past, const bf16 *qkv, uint32_t rows) { leave(past, qkv, rows); }
__global__ void keep_all(march all, uint32_t rows) { leave(all.of[blockIdx.y].past, all.of[blockIdx.y].in.qkv, rows); }

}  // namespace agd

#endif
