#ifndef DS4_AGNES_ATTN_CUH
#define DS4_AGNES_ATTN_CUH

#include "agnes_index.cuh"

/* Agnes-3.1-Pro's sparse attention over FP8 K/V rows.
 *
 * Every query row reads its own slots, the 2,048 tokens of its blocks and the
 * open block's, so no two rows share a key tile. One warp owns a row and KV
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
namespace aga {

using agi::bf16;

enum : uint32_t {
    KV = 2, HEADS = 12, DIM = 256,                // query heads of a KV head
    OUT = KV * HEADS * DIM,                       // of a row
    PAIR = 2 * DIM,                               // of a projected head: its query, then its gate
    WARPS = 4, SLOTS = 16, COLS = DIM / 8,
    MOST = agi::TOP * agi::POOL + agi::POOL - 1,  // slots of a row
    FEW = 4, PART_WARPS = 8,                      // rows that split their slots, sixteen a warp
    PARTS = (MOST + SLOTS - 1) / SLOTS, JOIN_WARPS = 8,
};

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Two E4M3 codes in the low half of w as FP16.
__device__ __forceinline__ uint32_t wide(uint32_t w) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)w, __NV_E4M3);
    return *(const uint32_t *)&h;
}
__device__ __forceinline__ uint32_t half2(float a, float b) {
    const __half2 v = __floats2half2_rn(a, b);
    return *(const uint32_t *)&v;
}
__device__ __forceinline__ float pow2(int e) { return __uint_as_float((uint32_t)(127 + max(-127, min(e, 127))) << 23); }
// The maximum or sum over the four lanes that share q.
__device__ __forceinline__ float max4(float v) {
    v = fmaxf(v, __shfl_xor_sync(~0u, v, 1));
    return fmaxf(v, __shfl_xor_sync(~0u, v, 2));
}
__device__ __forceinline__ float sum4(float v) {
    v += __shfl_xor_sync(~0u, v, 1);
    return v + __shfl_xor_sync(~0u, v, 2);
}
__device__ __forceinline__ void eight(const bf16 *x, float (&v)[8]) { agn::read(x, 0, v); }

/* K and V rows into the cache: K normalized and turned, both E4M3 at a power
 * of two a head: x = code 2^e with the peak's code in [224, 448]. A warp takes
 * one of a token's four vectors. */
struct cache {
    uint8_t *k, *v;          // [token][KV][DIM]
    int8_t *exps;            // [token]: K of both heads, V of both
};
__global__ void store(cache to, const bf16 *key, const bf16 *value, const float *weight, agi::places turn, uint32_t pos0, float eps) {
    const uint32_t lane = threadIdx.x & 31u, which = threadIdx.x >> 5, head = which % KV, token = pos0 + blockIdx.x;
    const bool is_key = which < KV;
    float x[8];
    eight((is_key ? key : value) + ((uint64_t)blockIdx.x * KV + head) * DIM + lane * 8, x);
    if (is_key) { agi::settle(x, weight, turn, token, eps, lane); }
    float most = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 8; i++) { most = fmaxf(most, fabsf(x[i])); }
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, i)); }
    int e = 0;
    if (most > 0.0f) { (void)frexpf(most * (1.0f / 448.0f), &e); }
    e = max(-126, min(e, 127));
    const float by = pow2(-e);
    uint32_t word[2] = {};
    #pragma unroll
    for (uint32_t i = 0; i < 8; i++) { word[i / 4] |= (uint32_t)__nv_cvt_float_to_fp8(x[i] * by, __NV_SATFINITE, __NV_E4M3) << 8 * (i % 4); }
    *(uint2 *)((is_key ? to.k : to.v) + ((uint64_t)token * KV + head) * DIM + lane * 8) = make_uint2(word[0], word[1]);
    if (!lane) { to.exps[(uint64_t)token * 2 * KV + which] = (int8_t)e; }
}

// The slots of a row: its blocks in order, then the tokens of the open one.
struct slots {
    const int32_t *picks;    // null: every block
    uint32_t seen, blocks, count;
    __device__ __forceinline__ slots(const int32_t *p, uint32_t token)
        : picks(p), seen((token + 1) / agi::POOL), blocks(min(seen, (uint32_t)agi::TOP)), count(blocks * agi::POOL + (token + 1) % agi::POOL) {}
};

// Projected rows and what turns them; they leave as tokens `first` on.
struct asked {
    const bf16 *rows;        // [row][2][OUT]
    const float *weight;
    agi::places turn;
    uint32_t n, pos0, first;
    float eps;
    const int32_t *picks;    // [row][TOP], or null
    __device__ __forceinline__ slots of(uint32_t row) const { return slots(picks ? picks + (uint64_t)row * agi::TOP : nullptr, pos0 + row); }
};

typedef uint4 fragments[DIM / 16][32];            // queries of twelve heads as the A of the sixteen channel steps

// Heads first, first + step .. from `x`, normalized and turned, as fragments.
__device__ __forceinline__ void cut(fragments &to, const asked &q, const bf16 *x, uint32_t token, uint32_t lane, uint32_t first, uint32_t step) {
    #pragma unroll
    for (uint32_t h = first; h < 16; h += step) {
        float v[8] = {};                          // the four idle heads ask nothing
        if (h < HEADS) {
            eight(x + h * PAIR + lane * 8, v);
            agi::settle(v, q.weight, q.turn, token, q.eps, lane);
        }
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            uint32_t *words = (uint32_t *)&to[lane / 8 * 4 + lane % 2 * 2 + i][h % 8 * 4 + lane % 8 / 2] + h / 8;
            words[0] = half2(v[4 * i], v[4 * i + 1]);
            words[2] = half2(v[4 * i + 2], v[4 * i + 3]);
        }
    }
}

// A warp's softmax over the slots it has taken, unnormalized.
struct walk {
    float o[COLS][4];        // in units of 2^top: lane (q, j), head q + 8 (i / 2), channel 64 j + 32 (i % 2) + n
    float peak[2], sum[2];
    int top;

    __device__ __forceinline__ walk() : peak{-INFINITY, -INFINITY}, sum{0.0f, 0.0f}, top(-127) {
        #pragma unroll
        for (uint32_t n = 0; n < COLS; n++) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f; }
    }

    __device__ __forceinline__ void take(const fragments &frag, const cache &in, const slots &at, uint32_t kv, uint32_t base, uint32_t lane) {
        const uint32_t q = lane >> 2, j = lane & 3u;
        const uint4 near = at.picks && base < at.blocks * agi::POOL ? *(const uint4 *)(at.picks + base / agi::POOL) : make_uint4(0, 0, 0, 0);
        const auto token = [&](uint32_t slot) -> uint32_t {
            const uint32_t i = slot / agi::POOL % 4;
            if (slot >= at.blocks * agi::POOL) { return slot < at.count ? slot + (at.seen - at.blocks) * agi::POOL : 0; }
            return at.picks ? (i < 2 ? (i ? near.y : near.x) : (i == 2 ? near.z : near.w)) * agi::POOL + slot % agi::POOL : slot;
        };
        const uint32_t mine[4] = {base + 2 * j, base + 2 * j + 1, base + 2 * j + 8, base + 2 * j + 9};
        uint4 key[2][4], value[4][2];
        uint32_t ex[4];
        #pragma unroll
        for (uint32_t i = 0; i < 2; i++) {
            const uint8_t *row = in.k + ((uint64_t)token(base + 8 * i + q) * KV + kv) * DIM + 16 * j;
            #pragma unroll
            for (uint32_t c = 0; c < 4; c++) { key[i][c] = *(const uint4 *)(row + 64 * c); }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const uint64_t t = token(mine[i]);
            ex[i] = *(const uint32_t *)(in.exps + t * 2 * KV);
            #pragma unroll
            for (uint32_t c = 0; c < 2; c++) { value[i][c] = *(const uint4 *)(in.v + (t * KV + kv) * DIM + 32 * q + 16 * c); }
        }

        float s0[4] = {}, s1[4] = {};
        #pragma unroll
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t w0[4] = {key[0][c].x, key[0][c].y, key[0][c].z, key[0][c].w};
            const uint32_t w1[4] = {key[1][c].x, key[1][c].y, key[1][c].z, key[1][c].w};
            #pragma unroll
            for (uint32_t u = 0; u < 4; u++) {
                const uint4 f = frag[4 * c + u][lane];
                const uint32_t a[4] = {f.x, f.y, f.z, f.w};
                mma(s0, a, wide(w0[u]), wide(w0[u] >> 16));
                mma(s1, a, wide(w1[u]), wide(w1[u] >> 16));
            }
        }

        // Online softmax; an invalid slot scores -inf and weighs nothing.
        float s[2][4] = {{s0[0], s0[1], s1[0], s1[1]}, {s0[2], s0[3], s1[2], s1[3]}};
        float unit[4];
        int now = top;
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) {
            const bool valid = mine[i] < at.count;
            const float scale = pow2((int)(int8_t)(ex[i] >> (8 * kv)) - 4);
            s[0][i] = valid ? s[0][i] * scale : -INFINITY;
            s[1][i] = valid ? s[1][i] * scale : -INFINITY;
            if (valid) { now = max(now, (int)(int8_t)(ex[i] >> (16 + 8 * kv))); }
        }
        now = max(now, __shfl_xor_sync(~0u, now, 1));
        now = max(now, __shfl_xor_sync(~0u, now, 2));
        #pragma unroll
        for (uint32_t i = 0; i < 4; i++) { unit[i] = pow2((int)(int8_t)(ex[i] >> (16 + 8 * kv)) - now); }
        const float shift = pow2(top - now);
        top = now;

        uint32_t a[4];
        float held[2];
        #pragma unroll
        for (uint32_t h = 0; h < 2; h++) {
            const float before = peak[h];
            peak[h] = fmaxf(before, max4(fmaxf(fmaxf(s[h][0], s[h][1]), fmaxf(s[h][2], s[h][3]))));
            float p[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4; i++) { p[i] = expf(s[h][i] - peak[h]); }
            const float fade = expf(before - peak[h]);
            sum[h] = sum[h] * fade + sum4(p[0] + p[1] + p[2] + p[3]);
            held[h] = fade * shift;
            a[h] = half2(p[0] * unit[0], p[1] * unit[1]);
            a[2 + h] = half2(p[2] * unit[2], p[3] * unit[3]);
        }
        if (held[0] != 1.0f || held[1] != 1.0f) {
            #pragma unroll
            for (uint32_t n = 0; n < COLS; n++) {
                o[n][0] *= held[0];
                o[n][1] *= held[0];
                o[n][2] *= held[1];
                o[n][3] *= held[1];
            }
        }

        #pragma unroll
        for (uint32_t c = 0; c < 2; c++) {
            const uint32_t w[4][4] = {{value[0][c].x, value[0][c].y, value[0][c].z, value[0][c].w},
                                      {value[1][c].x, value[1][c].y, value[1][c].z, value[1][c].w},
                                      {value[2][c].x, value[2][c].y, value[2][c].z, value[2][c].w},
                                      {value[3][c].x, value[3][c].y, value[3][c].z, value[3][c].w}};
            #pragma unroll
            for (uint32_t u = 0; u < 4; u++) {
                // Bytes of two slots, channel by channel.
                const uint32_t lo0 = __byte_perm(w[0][u], w[1][u], 0x5140), hi0 = __byte_perm(w[0][u], w[1][u], 0x7362);
                const uint32_t lo1 = __byte_perm(w[2][u], w[3][u], 0x5140), hi1 = __byte_perm(w[2][u], w[3][u], 0x7362);
                const uint32_t n = 16 * c + 4 * u;
                mma(o[n], a, wide(lo0), wide(lo1));
                mma(o[n + 1], a, wide(lo0 >> 16), wide(lo1 >> 16));
                mma(o[n + 2], a, wide(hi0), wide(hi1));
                mma(o[n + 3], a, wide(hi0 >> 16), wide(hi1 >> 16));
            }
        }
    }
};

/* Gated rows as input tiles of the output projection. Lane (q, j) has channels
 * 64 j .. of head q or q + 8, half of a tile's group. */
__device__ __forceinline__ void finish(agn::stage *out, const float (&v)[64], const bf16 *x, uint32_t token, uint32_t head, uint32_t j) {
    float y[64], most = agn::TINY;
    #pragma unroll
    for (uint32_t n = 0; n < 64; n += 8) {
        float g[8];
        eight(x + head * PAIR + DIM + 64 * j + n, g);
        #pragma unroll
        for (uint32_t i = 0; i < 8; i++) {
            y[n + i] = v[n + i] / (1.0f + expf(-g[i]));
            most = fmaxf(most, fabsf(y[n + i]));
        }
    }
    most = fmaxf(most, __shfl_xor_sync(3u << (threadIdx.x & 30u), most, 1));
    const agn::slot to(out, OUT, token, head * (DIM / agn::GROUP) + j / 2);
    const float by = 127.0f / most;
    #pragma unroll
    for (uint32_t n = 0; n < 64; n += 16) {
        to.put(j % 2 * 64 + n, make_uint4(agn::four_codes(y + n, by), agn::four_codes(y + n + 4, by),
                                          agn::four_codes(y + n + 8, by), agn::four_codes(y + n + 12, by)));
    }
    if (j % 2 == 0) { to.scale(most / 127.0f); }
}

__global__ void __launch_bounds__(WARPS * 32, 2) attend(agn::stage *out, asked q, cache in) {
    __shared__ fragments frag[WARPS];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, work = blockIdx.x * WARPS + warp, row = work / KV, kv = work % KV;
    if (row >= q.n) { return; }
    const bf16 *x = q.rows + (uint64_t)row * 2 * OUT;
    cut(frag[warp], q, x + kv * HEADS * PAIR, q.pos0 + row, lane, 0, 1);
    __syncwarp();

    const slots at = q.of(row);
    walk w;
    for (uint32_t base = 0; base < at.count; base += SLOTS) { w.take(frag[warp], in, at, kv, base, lane); }

    #pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
        float v[64];
        const float scale = w.sum[h] > 0.0f ? pow2(w.top) / w.sum[h] : 0.0f;
        #pragma unroll
        for (uint32_t n = 0; n < 64; n++) { v[n] = w.o[n % COLS][2 * h + n / COLS] * scale; }
        const uint32_t head = lane / 4 + 8 * h;
        if (head < HEADS) { finish(out, v, x, q.first + row, kv * HEADS + head, lane & 3u); }
    }
}

/* Up to FEW rows: a block has a row and KV head, its warps sixteen of the
 * slots each, and the heads are put together from what each found. */
struct found {
    float4 o[2][16][32];     // lane (q, j): channels 64 j + 4 n .. of head q + 8 h at [h][n][lane]
    float peak[HEADS], sum[HEADS];
};
__global__ void __launch_bounds__(PART_WARPS * 32, 1) attend_part(found *parts, asked q, cache in) {
    enum : uint32_t { BLOCKS = (PARTS + PART_WARPS - 1) / PART_WARPS };
    __shared__ fragments frag;
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t part = blockIdx.x % BLOCKS * PART_WARPS + warp, kv = blockIdx.x / BLOCKS % KV, row = blockIdx.x / BLOCKS / KV;
    cut(frag, q, q.rows + (uint64_t)row * 2 * OUT + kv * HEADS * PAIR, q.pos0 + row, lane, warp, PART_WARPS);
    __syncthreads();
    if (part >= PARTS) { return; }

    const slots at = q.of(row);
    walk w;
    if (part * SLOTS < at.count) { w.take(frag, in, at, kv, part * SLOTS, lane); }
    found &to = parts[((uint64_t)row * KV + kv) * PARTS + part];
    const float unit = pow2(w.top);
    #pragma unroll
    for (uint32_t h = 0; h < 2; h++) {
        const uint32_t head = lane / 4 + 8 * h;
        if (head >= HEADS) { continue; }
        #pragma unroll
        for (uint32_t n = 0; n < 16; n++) {
            const uint32_t i = 2 * h + 4 * n / COLS, c = 4 * n % COLS;
            to.o[h][n][lane] = make_float4(w.o[c][i] * unit, w.o[c + 1][i] * unit, w.o[c + 2][i] * unit, w.o[c + 3][i] * unit);
        }
        if (!(lane & 3u)) {
            to.peak[head] = w.peak[h];
            to.sum[head] = w.sum[h];
        }
    }
}
// A block a head: its warps take the parts in turn, eight channels a lane.
__global__ void __launch_bounds__(JOIN_WARPS * 32) join(agn::stage *out, const found *parts, asked q) {
    enum : uint32_t { EACH = (PARTS + JOIN_WARPS - 1) / JOIN_WARPS };
    __shared__ float held[JOIN_WARPS][DIM], share[PARTS], total[JOIN_WARPS];
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, head = blockIdx.x % (KV * HEADS), row = blockIdx.x / (KV * HEADS), h = head % HEADS;
    const found *mine = parts + ((uint64_t)row * KV + head / HEADS) * PARTS;
    if (threadIdx.x < PARTS) { share[threadIdx.x] = mine[threadIdx.x].peak[h]; }
    __syncthreads();
    float most = -INFINITY;
    for (uint32_t p = lane; p < PARTS; p += 32) { most = fmaxf(most, share[p]); }
    #pragma unroll
    for (uint32_t i = 16; i; i >>= 1) { most = fmaxf(most, __shfl_xor_sync(~0u, most, i)); }

    float4 o[EACH][2];
    float by[EACH], sum = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < EACH; i++) {
        const uint32_t p = min(warp + i * JOIN_WARPS, PARTS - 1);
        by[i] = warp + i * JOIN_WARPS < PARTS ? expf(share[p] - most) : 0.0f;
        sum += by[i] * mine[p].sum[h];
        #pragma unroll
        for (uint32_t c = 0; c < 2; c++) { o[i][c] = mine[p].o[h / 8][2 * (lane % 8) + c][h % 8 * 4 + lane / 8]; }
    }
    #pragma unroll
    for (uint32_t c = 0; c < 2; c++) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t i = 0; i < EACH; i++) {
            v.x += by[i] * o[i][c].x;
            v.y += by[i] * o[i][c].y;
            v.z += by[i] * o[i][c].z;
            v.w += by[i] * o[i][c].w;
        }
        *(float4 *)(held[warp] + lane * 8 + 4 * c) = v;
    }
    if (!lane) { total[warp] = sum; }
    __syncthreads();
    if (threadIdx.x >= 4) { return; }

    float v[64] = {}, all = 0.0f;
    #pragma unroll
    for (uint32_t w = 0; w < JOIN_WARPS; w++) {
        all += total[w];
        #pragma unroll
        for (uint32_t n = 0; n < 64; n++) { v[n] += held[w][64 * lane + n]; }
    }
    #pragma unroll
    for (uint32_t n = 0; n < 64; n++) { v[n] /= all; }
    finish(out, v, q.rows + (uint64_t)row * 2 * OUT, q.first + row, head, lane);
}

}  // namespace aga

#endif
