#ifndef DS4_FLASH_HVQ_CUH
#define DS4_FLASH_HVQ_CUH

#include "glm_vq_decode.cuh"
#include "flash_tiles.cuh"

/* DeepSeek V4 Flash's routed experts as R13+8 vectors (tensor type GVE8,
 * INTELLECT-4-VQ): eight weights of row r are gain[r] * (C1[i] + C2[j]).
 * One tensor holds a projection's 256 experts, every piece 128-byte aligned:
 *
 *   [C1: 8,192 x 8 E4M3][C2: 256 x 8 E4M3]
 *   256 x { [header][F16 gain per row][i, low 12 bits][i, 13th bits]
 *           [header][j, 8 bits] }
 *
 * Gate and up carry the same two books, down its own. */
enum {
    FHVQ_HIDDEN = 4096,
    FHVQ_FFN = 2048,
    FHVQ_EXPERTS = 256,
    FHVQ_USED = 6,
    FHVQ_HEADER = 128,
    FHVQ_WEIGHTS = FHVQ_HIDDEN * FHVQ_FFN,
    FHVQ_BOOKS = MW_BOOK + MW_RBOOK,
    FHVQ_RES = FHVQ_HEADER + FHVQ_WEIGHTS / GLMVQ_VECTOR,
};

struct flash_hvq_expert { const uint8_t *slot[6]; };  // gate, up, down, then their residuals

// A layer's three tensors; an expert's place follows from its number.
struct flash_hvq_experts {
    const uint8_t *tensor[3];

    static __host__ __device__ constexpr uint32_t rows(uint32_t m) { return m == 2 ? FHVQ_HIDDEN : FHVQ_FFN; }

    static __host__ __device__ constexpr uint64_t main_bytes(uint32_t m) {
        return FHVQ_HEADER + 2 * rows(m) + FHVQ_WEIGHTS / 64 * 13;
    }

    static __host__ __device__ constexpr uint64_t bytes(uint32_t m) {
        return FHVQ_BOOKS + FHVQ_EXPERTS * (main_bytes(m) + FHVQ_RES);
    }

    __host__ __device__ flash_hvq_expert operator[](uint32_t e) const {
        flash_hvq_expert x;
        for (uint32_t m = 0; m < 3; m++) {
            x.slot[m] = tensor[m] + FHVQ_BOOKS + e * (main_bytes(m) + FHVQ_RES);
            x.slot[m + 3] = x.slot[m] + main_bytes(m);
        }
        return x;
    }

    const uint32_t *books(uint32_t m) const { return (const uint32_t *)tensor[m]; }
};

// A step's tokens: their inputs, routes and output rows.
struct flash_hvq_step {
    const float *x;          // null: the tiles' work space has them already
    const int32_t *ids;
    const float *weights;
    float *out;              // null: leave the tiles' rows apart
    float clamp;
};

struct flash_hvq_scratch {
    void *work;          // tiles: flash_hvq_work_bytes(rows)
    __nv_bfloat16 *mid;  // one token: its hidden values, 6 x 2048
    void *down;          // tiles: rows x 6 x 4096 in BF16
};

/* One token. Every SM keeps a projection's books in shared memory; its warps
 * take 2,048 weights at a time, 672 bytes of indices, and ask for the next
 * AHEAD blocks while they sum one: eight warps with a single block in flight
 * wait for DRAM. BF16 activations, F32 sums, as glmvq_decode_dot has them. */
namespace flash_row {

enum { WARPS = 8, THREADS = WARPS * 32, BLOCK = 2048, SLOTS = 4, AHEAD = 3 };
enum { DOWN_BLOCKS = 32 };  // at least, or a block's products outgrow its shared memory

// 2,048 weights of a row, and that row's gain.
struct piece { glmvq_decode_block index; __half gain; };

struct hidden_room { uint8_t books[FHVQ_BOOKS]; __nv_bfloat16 x[FHVQ_HIDDEN]; uint32_t ids[FHVQ_USED]; };
struct down_room { uint8_t books[FHVQ_BOOKS]; __nv_bfloat16 x[FHVQ_USED * FHVQ_FFN]; uint32_t ids[FHVQ_USED]; float y[]; };

// Block b of expert e's projection m.
__device__ __forceinline__ piece ask(const flash_hvq_experts &w, uint32_t m, uint32_t e, uint32_t b) {
    const flash_hvq_expert expert = w[e];
    const uint32_t rows = flash_hvq_experts::rows(m);
    const uint8_t *gain = expert.slot[m] + FHVQ_HEADER, *low = gain + 2 * rows, *high = low + FHVQ_WEIGHTS / 16 * 3;
    const uint8_t *res = expert.slot[m + 3] + FHVQ_HEADER;
    return {glmvq_decode_load<13, 8, true>((const uint32_t *)low + b * 96, (const uint32_t *)high + b * 8, (const uint32_t *)res + b * 64),
            ((const __half *)gain)[b / (FHVQ_WEIGHTS / BLOCK / rows)]};
}

// This lane's index at step k: 12 bits of the three lines, the 13th from the plane.
__device__ __forceinline__ uint32_t index(const glmvq_decode_block &b, uint32_t k) {
    const uint32_t lane = threadIdx.x & 31u, first = k * 12, offset = lane * 12 / 32;
    const uint32_t lr = (first & 31u) > 20 ? (first + 31 - lane) / 32 : first / 32;
    const uint32_t hr = ((first + 1) & 31u) > 20 ? (first + 32 - lane) / 32 : (first + 1) / 32;
    const uint32_t lo = __shfl_sync(~0u, glmvq_decode_word(b, lr), first + offset);
    const uint32_t hi = __shfl_sync(~0u, glmvq_decode_word(b, hr), first + offset + 1);
    return (__funnelshift_r(lo, hi, lane * 12 % 32) & 4095u) | ((__shfl_sync(~0u, b.plane, k) >> lane) & 1u) << 12;
}

// sum += a block's weights . x, before the gain.
__device__ __forceinline__ float dot(const glmvq_decode_block &b, const uint8_t *books, const __nv_bfloat16 *x, float sum) {
    const auto *c1 = (const uint2 *)books, *c2 = (const uint2 *)(books + MW_BOOK);
    #pragma unroll
    for (uint32_t k = 0; k < BLOCK / 256; k++) {
        const uint4 values = *(const uint4 *)(x + k * 256 + (threadIdx.x & 31u) * GLMVQ_VECTOR);
        sum = glmvq_decode_word8_res<GLMVQ_GAIN_DOT>(c1[index(b, k)], c2[glmvq_decode_res(b, k)], values, 1.0f, sum);
    }
    return sum;
}

// A row's value from its lanes' sums.
__device__ __forceinline__ float total(float sum, __half gain) {
    #pragma unroll
    for (uint32_t s = 16; s; s >>= 1) { sum += __shfl_xor_sync(~0u, sum, s); }
    return glmvq_round(sum * __half2float(gain));
}

// `bytes` into shared memory, every thread's pieces in flight at once: a loop of loads and stores took 15 us for the books.
__device__ __forceinline__ void fetch(void *to, const void *from, uint32_t bytes) {
    for (uint32_t i = threadIdx.x * 16; i < bytes; i += THREADS * 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(beam_w_smem((uint8_t *)to + i)), "l"((const uint8_t *)from + i) : "memory");
    }
}

// The token's experts; then all of the block's room is filled.
__device__ __forceinline__ void name(uint32_t *names, const int32_t *ids) {
    // The router names expert -1, at weight 0, where a token's logits are NaN.
    if (threadIdx.x < FHVQ_USED) { names[threadIdx.x] = min((uint32_t)ids[threadIdx.x], FHVQ_EXPERTS - 1); }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
}

// SwiGLU of gate and up: 6 x 2,048 hidden values.
__global__ void __launch_bounds__(THREADS, 1) hidden(flash_hvq_experts w, flash_hvq_step s, __nv_bfloat16 *mid) {
    extern __shared__ __align__(16) uint8_t room[];
    auto &at = *(hidden_room *)room;
    fetch(at.books, w.tensor[0], sizeof at.books);
    constexpr uint32_t FOURS = FHVQ_HIDDEN / 4 / THREADS;
    float4 v[FOURS];
    #pragma unroll
    for (uint32_t i = 0; i < FOURS; i++) { v[i] = ((const float4 *)s.x)[threadIdx.x + i * THREADS]; }
    #pragma unroll
    for (uint32_t i = 0; i < FOURS; i++) {
        auto *to = (__nv_bfloat162 *)at.x + 2 * (threadIdx.x + i * THREADS);
        to[0] = __floats2bfloat162_rn(v[i].x, v[i].y);
        to[1] = __floats2bfloat162_rn(v[i].z, v[i].w);
    }
    name(at.ids, s.ids);

    // A task is a row of gate, two blocks, then the same row of up.
    constexpr uint32_t TASKS = FHVQ_USED * FHVQ_FFN;
    const uint32_t stride = gridDim.x * WARPS;
    const auto next = [&](uint32_t task, uint32_t i) { return ask(w, i / 2, at.ids[task / FHVQ_FFN], task % FHVQ_FFN * 2 + i % 2); };
    uint32_t task = blockIdx.x * WARPS + (threadIdx.x >> 5);
    piece slot[SLOTS];
    #pragma unroll
    for (uint32_t i = 0; i < AHEAD; i++) { slot[i] = next(task, i); }
    for (; task < TASKS; task += stride) {
        float y[2] = {};
        #pragma unroll
        for (uint32_t i = 0; i < SLOTS; i++) {
            const uint32_t then = i + AHEAD, of = then < SLOTS ? task : task + stride;
            if (of < TASKS) { slot[then % SLOTS] = next(of, then % SLOTS); }
            y[i / 2] = dot(slot[i].index, at.books, at.x + i % 2 * BLOCK, y[i / 2]);
            if (i % 2) { y[i / 2] = total(y[i / 2], slot[i].gain); }
        }
        if (!(threadIdx.x & 31u)) { mid[task] = __float2bfloat16_rn(glmvq_swiglu_value<GLMVQ_CLAMP_BOTH>(y[0], y[1], s.clamp)); }
    }
}

/* The hidden values through down, summed by router weight. A block takes every
 * gridDim.x-th row, its warps the rows' six products in turn: whole rows would
 * give a warp ten or eleven, and the GPU would wait for the eleventh. */
__global__ void __launch_bounds__(THREADS, 1) down(flash_hvq_experts w, flash_hvq_step s, const __nv_bfloat16 *mid) {
    extern __shared__ __align__(16) uint8_t room[];
    auto &at = *(down_room *)room;
    fetch(at.books, w.tensor[2], sizeof at.books);
    fetch(at.x, mid, sizeof at.x);
    float weight[FHVQ_USED];
    #pragma unroll
    for (uint32_t k = 0; k < FHVQ_USED; k++) { weight[k] = s.weights[k]; }
    name(at.ids, s.ids);

    const uint32_t rows = (FHVQ_HIDDEN - 1 - blockIdx.x) / gridDim.x + 1, products = rows * FHVQ_USED;
    const auto next = [&](uint32_t p) { return ask(w, 2, at.ids[p % FHVQ_USED], blockIdx.x + p / FHVQ_USED * gridDim.x); };
    uint32_t p = threadIdx.x >> 5;
    piece slot[SLOTS];
    #pragma unroll
    for (uint32_t i = 0; i < AHEAD; i++) { slot[i] = next(p + i * WARPS); }
    while (p < products) {
        #pragma unroll
        for (uint32_t i = 0; i < SLOTS && p < products; i++, p += WARPS) {
            if (p + AHEAD * WARPS < products) { slot[(i + AHEAD) % SLOTS] = next(p + AHEAD * WARPS); }
            const float y = total(dot(slot[i].index, at.books, at.x + p % FHVQ_USED * FHVQ_FFN, 0.0f), slot[i].gain);
            if (!(threadIdx.x & 31u)) { at.y[p] = y; }
        }
    }
    __syncthreads();
    if (threadIdx.x >= rows) { return; }
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < FHVQ_USED; k++) { sum = fmaf(weight[k], at.y[threadIdx.x * FHVQ_USED + k], sum); }
    s.out[blockIdx.x + threadIdx.x * gridDim.x] = sum;
}

}  // namespace flash_row

static cudaError_t flash_hvq_row(const flash_hvq_experts &w, const flash_hvq_step &s, const flash_hvq_scratch &to,
        uint32_t sms, cudaStream_t st) {
    using namespace flash_row;
    const uint32_t blocks = sms > DOWN_BLOCKS ? sms : (uint32_t)DOWN_BLOCKS;
    const uint32_t down_bytes = sizeof(down_room) + ((FHVQ_HIDDEN - 1) / blocks + 1) * FHVQ_USED * sizeof(float);
    static const cudaError_t ready = [&] {
        const cudaError_t err = cudaFuncSetAttribute(hidden, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(hidden_room));
        return err != cudaSuccess ? err : cudaFuncSetAttribute(down, cudaFuncAttributeMaxDynamicSharedMemorySize, down_bytes);
    }();
    if (ready != cudaSuccess) { return ready; }
    hidden<<<sms, THREADS, sizeof(hidden_room), st>>>(w, s, to.mid);
    down<<<blocks, THREADS, down_bytes, st>>>(w, s, to.mid);
    return cudaGetLastError();
}

// The tiles' work space: who computes what, inputs and hidden values in S8.
struct flash_hvq_space {
    uint32_t pairs, capacity;
    mw_item *items;
    uint8_t *act, *mid;
    float *part_scale, *mid_scale, *act_scale;
    uint32_t *tokens, *place, *count;

    flash_hvq_space(void *work, uint32_t rows) : pairs(rows * FHVQ_USED), capacity(FHVQ_EXPERTS + pairs / flash_tiles::PAIRS) {
        items = (mw_item *)work;
        act = (uint8_t *)(items + 3 * capacity);
        mid = act + (uint64_t)rows * FHVQ_HIDDEN;
        part_scale = (float *)(mid + (uint64_t)pairs * FHVQ_FFN);
        mid_scale = part_scale + (uint64_t)pairs * PARTS;
        act_scale = mid_scale + pairs;
        tokens = (uint32_t *)(act_scale + rows);
        place = tokens + pairs;
        count = place + pairs;
    }

    static constexpr uint32_t PARTS = flash_tiles::shape<flash_tiles::HIDDEN, flash_tiles::v4_flash>::UNITS;    // scales of a pair's hidden row
};

static constexpr uint64_t flash_hvq_work_bytes(uint32_t rows) {
    const uint64_t pairs = (uint64_t)rows * FHVQ_USED;
    return 3 * (FHVQ_EXPERTS + pairs / flash_tiles::PAIRS) * sizeof(mw_item) + rows * (FHVQ_HIDDEN + sizeof(float)) +
        pairs * (FHVQ_FFN + (flash_hvq_space::PARTS + 1) * sizeof(float) + 2 * sizeof(uint32_t)) + sizeof(uint32_t);
}

// Every token's experts by router weight, in F32: a pair's row lies where `place` says, pairs being grouped by expert.
__global__ void flash_hvq_sum(float *out, const __nv_bfloat16 *down, const uint32_t *place, const float *weights) {
    const uint32_t t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (uint32_t k = 0; k < FHVQ_USED; k++) {
        const uint32_t pair = t * FHVQ_USED + k;
        sum = fmaf(weights[pair], (float)down[(uint64_t)place[pair] * FHVQ_HIDDEN + d], sum);
    }
    out[(uint64_t)t * FHVQ_HIDDEN + d] = sum;
}

// Many tokens: pairs grouped by expert, tensor-core tiles, S8 activations.
static cudaError_t flash_hvq_tiles(const flash_hvq_experts &w, const flash_hvq_step &s, uint32_t rows,
        const flash_hvq_scratch &to, uint32_t sms, cudaStream_t st) {
    using namespace flash_tiles;
    const auto launch = [&](void (*kernel)(job), const job &j) {
        kernel<<<sms, THREADS, ring::BYTES, st>>>(j);
        return cudaGetLastError();
    };
    static const cudaError_t ready = [] {
        const cudaError_t err = cudaFuncSetAttribute(project<HIDDEN, v4_flash>, cudaFuncAttributeMaxDynamicSharedMemorySize, ring::BYTES);
        return err != cudaSuccess ? err
            : cudaFuncSetAttribute(project<DOWN, v4_flash>, cudaFuncAttributeMaxDynamicSharedMemorySize, ring::BYTES);
    }();
    if (ready != cudaSuccess) { return ready; }

    const flash_hvq_space at(to.work, rows);
    auto *out = (__nv_bfloat16 *)to.down;
    mw_routed_items<FHVQ_EXPERTS, FHVQ_USED, FHVQ_HIDDEN, FHVQ_FFN, PAIRS><<<1, FHVQ_EXPERTS, 0, st>>>(
        at.items, at.capacity, at.count, at.tokens, at.place, s.ids, w, at.pairs);
    if (s.x) { encode<v4_flash><<<rows, ENCODERS, 0, st>>>(at.act, at.act_scale, s.x); }

    const job hidden{at.items, at.items + at.capacity, at.count, w.books(0), at.act, at.act_scale, at.tokens,
        at.mid, at.mid_scale, at.part_scale, s.clamp};
    const job down{at.items + 2 * at.capacity, nullptr, at.count, w.books(2), at.mid, at.mid_scale, nullptr,
        nullptr, nullptr, nullptr, 0.0f, out};
    cudaError_t err = launch(project<HIDDEN, v4_flash>, hidden);
    if (err == cudaSuccess) { err = launch(project<DOWN, v4_flash>, down); }
    if (err != cudaSuccess) { return err; }
    if (s.out) {
        flash_hvq_sum<<<dim3(FHVQ_HIDDEN / 256, rows), 256, 0, st>>>(s.out, out, at.place, s.weights);
    }
    return cudaGetLastError();
}

#endif
