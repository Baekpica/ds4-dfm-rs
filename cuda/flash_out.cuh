#ifndef DS4_FLASH_OUT_CUH
#define DS4_FLASH_OUT_CUH

#include "flash_attn.cuh"

/* DeepSeek V4 Flash's output projection A over a run: in each of eight groups,
 * 1,024 rows read the 4,096 channels of their own eight heads.
 *
 * Heads come in S8 at a scale per 128 channels, as flash_attn::tile leaves
 * them, weights in S8 at a scale per row (flash_dense::recode_rows). The
 * product leaves as the E4M3 codes B reads. In F16 it was twice the tensor
 * time and twice the bytes.
 *
 * A block works on items of 256 tokens x 128 rows of a group, a warp on 32
 * tokens and all the rows, and walks the channels once, in stages of 128:
 *
 *            stage k             stage k + 1
 *   [ products, their sums ]  [ products, ...        tensor cores
 *   [ copies of k + 1      ]  [ copies of k + 2 ...  global -> shared
 *
 * A stage is one scale of the heads, so its S32 products add up as they are.
 * They start from the bits of BIAS: read as an F32 the sum is BIAS plus a whole
 * number, and one FMA takes it into the next stage's units. Norms of codes
 * below S8_NORM keep that number within 2^22. */
namespace flash_out {

using flash_attn::BIAS;

enum : uint32_t {
    GROUPS = 8, COLS = 4096, RANK = 1024, LOW = GROUPS * RANK,
    TOKENS = 256, ROWS = 128,                     // of an item
    STAGE = flash_attn::BLOCK, STEP = 32, STEPS = STAGE / STEP, STAGES = COLS / STAGE,
    WARPS = 8, THREADS = WARPS * 32,
    MT = TOKENS / 16 / WARPS, NT = ROWS / 8,      // m16 and n8 tiles of a warp
    COPIES = TOKENS / 32 + ROWS / 32,             // a lane's 16-byte copies per stage
};

struct ring {
    uint8_t x[2][TOKENS * STAGE], w[2][ROWS * STAGE];
    uint16_t x_scale[2][TOKENS];
};
static_assert(sizeof(ring) <= 101376, "one block per SM");

__device__ __forceinline__ uint32_t at(uint32_t row, uint32_t chunk) { return row * STAGE + ((chunk ^ (row & 7u)) << 4); }

__device__ __forceinline__ void mma(float *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct run {
    const int8_t *x;              // [token][group][channel]
    const uint16_t *x_scale;      // [token][group][stage], BF16: the value of a code of 1
    const int8_t *w;              // [group][row][channel]
    const float *w_scale;
    uint8_t *low;                 // [token][group][row], E4M3
    float low_scale;              // code of a value of 1
    uint32_t tokens;

    __host__ __device__ uint32_t items() const { return (tokens + TOKENS - 1) / TOKENS * (LOW / ROWS); }
};

struct item {
    uint32_t group, token, row;   // the first ones
    __device__ item(uint32_t i, uint32_t items) {
        const uint32_t in_group = i % (items / GROUPS);
        group = i / (items / GROUPS);
        token = in_group / (RANK / ROWS) * TOKENS;
        row = group * RANK + in_group % (RANK / ROWS) * ROWS;
    }
};

__global__ void __launch_bounds__(THREADS, 1) project(run j) {
    extern __shared__ __align__(16) uint8_t bytes[];
    ring &s = *reinterpret_cast<ring *>(bytes);
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, r = lane >> 2, q = lane & 3u, mat = lane >> 3;
    const uint32_t m0 = warp * 16 * MT, pass = tid >> 3, chunk = tid & 7u;
    const uint32_t items = j.items();

    // Copy i of a lane: a stage's rows, eight lanes a row.
    const auto copy = [&](const item &it, uint32_t stage, uint32_t buf, uint32_t i) {
        const uint32_t row = pass + 32 * (i < TOKENS / 32 ? i : i - TOKENS / 32), from = stage * STAGE + chunk * 16;
        if (i < TOKENS / 32) {
            const uint64_t t = it.token + row;
            glmvq_fa_copy(s.x[buf] + at(row, chunk), j.x + (t * GROUPS + it.group) * COLS + from, t < j.tokens ? 16 : 0);
        } else {
            glmvq_fa_copy(s.w[buf] + at(row, chunk), j.w + (uint64_t)(it.row + row) * COLS + from, 16);
        }
    };
    const auto scale_of = [&](const item &it, uint32_t stage) {
        const uint64_t t = it.token + tid;
        return t < j.tokens ? j.x_scale[(t * GROUPS + it.group) * STAGES + stage] : (uint16_t)0x3f80;  // 1
    };

    if (blockIdx.x >= items) { return; }
    item now(blockIdx.x, items);
    #pragma unroll
    for (uint32_t i = 0; i < COPIES; i++) { copy(now, 0, 0, i); }
    asm volatile("cp.async.commit_group;" ::: "memory");
    s.x_scale[0][tid] = scale_of(now, 0);

    for (uint32_t work = blockIdx.x; work < items; work += gridDim.x) {
        const bool last = work + gridDim.x >= items;
        const item then(last ? work : work + gridDim.x, items);
        float sum[MT][NT][4], unit[MT][2];                // BIAS + the sum in units of x_scale
        #pragma unroll
        for (uint32_t i = 0; i < MT * NT * 4; i++) { sum[i / NT / 4][i / 4 % NT][i % 4] = BIAS; }
        #pragma unroll
        for (uint32_t m = 0; m < MT; m++) { unit[m][0] = unit[m][1] = 1.0f; }

        for (uint32_t stage = 0; stage < STAGES; stage++) {
            const uint32_t buf = stage & 1u, next = (stage + 1) % STAGES;
            const item &from = next ? now : then;
            const bool more = next || !last;
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            const uint16_t coming = more ? scale_of(from, next) : 0;

            float turn[MT][2], keep[MT][2];               // to this stage's units
            #pragma unroll
            for (uint32_t m = 0; m < MT; m++) {
                #pragma unroll
                for (uint32_t h = 0; h < 2; h++) {
                    const float u = __uint_as_float((uint32_t)s.x_scale[buf][m0 + 16 * m + r + 8 * h] << 16);
                    turn[m][h] = unit[m][h] / u;
                    keep[m][h] = fmaf(-BIAS, turn[m][h], BIAS);
                    unit[m][h] = u;
                }
            }
            #pragma unroll
            for (uint32_t i = 0; i < MT * NT * 4; i++) {
                float &v = sum[i / NT / 4][i / 4 % NT][i % 4];
                v = fmaf(v, turn[i / NT / 4][i % 4 >> 1], keep[i / NT / 4][i % 4 >> 1]);
            }
            #pragma unroll
            for (uint32_t k = 0; k < STEPS; k++) {
                uint32_t a[MT][4];
                #pragma unroll
                for (uint32_t m = 0; m < MT; m++) {
                    glmvq_fa_ldsm4(a[m], s.x[buf] + at(m0 + 16 * m + 8 * (mat & 1u) + (lane & 7u), 2 * k + (mat >> 1)), false);
                }
                #pragma unroll
                for (uint32_t n = 0; n < NT; n += 2) {
                    uint32_t b[4];
                    glmvq_fa_ldsm4(b, s.w[buf] + at(8 * n + 8 * (mat >> 1) + (lane & 7u), 2 * k + (mat & 1u)), false);
                    #pragma unroll
                    for (uint32_t m = 0; m < MT; m++) {
                        mma(sum[m][n], a[m], b[0], b[1]);
                        mma(sum[m][n + 1], a[m], b[2], b[3]);
                    }
                    // In one burst the copies hold the warp until the memory pipe took them all: 3.2 ms against 2.0.
                    const uint32_t i = (k * NT + n) / 4;
                    if (more && n % 4 == 0 && i < COPIES) { copy(from, next, buf ^ 1u, i); }
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            if (more) { s.x_scale[buf ^ 1u][tid] = coming; }
        }

        // Codes cross the warp's own heads, done with by now, to leave as whole lines.
        uint8_t *mine = s.x[1];
        float2 gain[NT];
        #pragma unroll
        for (uint32_t n = 0; n < NT; n++) { gain[n] = *(const float2 *)(j.w_scale + now.row + 8 * n + 2 * q); }
        #pragma unroll
        for (uint32_t m = 0; m < MT; m++) {
            #pragma unroll
            for (uint32_t h = 0; h < 2; h++) {
                const float f = unit[m][h] * j.low_scale;
                #pragma unroll
                for (uint32_t n = 0; n < NT; n++) {
                    *(uint16_t *)(mine + at(m0 + 16 * m + r + 8 * h, n / 2) + n % 2 * 8 + 2 * q) = (uint16_t)flash_dense::code2(
                        (sum[m][n][2 * h] - BIAS) * (f * gain[n].x), (sum[m][n][2 * h + 1] - BIAS) * (f * gain[n].y));
                }
            }
        }
        __syncwarp();
        #pragma unroll
        for (uint32_t i = 0; i < 16 * MT / 4; i++) {
            const uint32_t row = m0 + 4 * i + mat, c = lane & 7u;
            const uint64_t t = now.token + row;
            if (t < j.tokens) { *(uint4 *)(j.low + t * LOW + now.row + 16 * c) = *(const uint4 *)(mine + at(row, c)); }
        }
        now = then;
    }
}

/* F32 heads -> what the tile leaves, for runs it does not take: a token's
 * group per launch block. */
__global__ void encode(int8_t *codes, uint16_t *scales, const float *heads) {
    constexpr uint32_t QUADS = COLS / THREADS / 4;
    const uint32_t tid = threadIdx.x;
    const uint64_t at = (uint64_t)blockIdx.x * COLS + tid * QUADS * 4;
    float4 v[QUADS];
    float top = 0.0f, all = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < QUADS; i++) {
        v[i] = ((const float4 *)(heads + at))[i];
        top = fmaxf(fmaxf(fmaxf(top, fabsf(v[i].x)), fmaxf(fabsf(v[i].y), fabsf(v[i].z))), fabsf(v[i].w));
        all = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, fmaf(v[i].z, v[i].z, fmaf(v[i].w, v[i].w, all))));
    }
    #pragma unroll
    for (uint32_t i = 1; i < STAGE / (QUADS * 4); i <<= 1) { top = fmaxf(top, __shfl_xor_sync(~0u, top, i)); }
    const float unit = flash_attn::s8_unit(top, flash_dense::over_block<false>(all)), inv = 1.0f / unit;
    if (tid % (STAGE / (QUADS * 4)) == 0) { scales[at / STAGE] = (uint16_t)(__float_as_uint(unit) >> 16); }
    #pragma unroll
    for (uint32_t i = 0; i < QUADS; i++) {
        ((char4 *)(codes + at))[i] = make_char4((signed char)rintf(v[i].x * inv), (signed char)rintf(v[i].y * inv),
            (signed char)rintf(v[i].z * inv), (signed char)rintf(v[i].w * inv));
    }
}

}  // namespace flash_out

#endif
