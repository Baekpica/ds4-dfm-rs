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

    const uint8_t *book(uint32_t m) const { return tensor[m]; }
    const uint8_t *residual_book(uint32_t m) const { return tensor[m] + MW_BOOK; }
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
    void *work;          // tiles: flash_hvq_work_bytes(rows); one token: its six items
    __nv_bfloat16 *mid;  // one token's hidden values, 6 x 2048
    void *down;          // rows x 6 x 4096: BF16 from tiles, F32 from one token
};

__global__ void flash_hvq_items(glmvq_decode_item *items, flash_hvq_experts experts, const int32_t *ids) {
    const uint32_t k = threadIdx.x;
    // The router names expert -1, at weight 0, where a token's logits are NaN.
    const flash_hvq_expert expert = experts[min((uint32_t)ids[k], FHVQ_EXPERTS - 1)];
    glmvq_matrix m[3];
    for (uint32_t i = 0; i < 3; i++) {
        const uint32_t rows = flash_hvq_experts::rows(i);
        const uint8_t *gain = expert.slot[i] + FHVQ_HEADER, *low = gain + 2 * rows;
        m[i] = {low, low + FHVQ_WEIGHTS / 16 * 3, nullptr, (const __half *)gain, rows, FHVQ_WEIGHTS / rows,
                GLMVQ_E4M3, expert.slot[i + 3] + FHVQ_HEADER, nullptr};
    }
    items[k] = {m[0], m[1], m[2], k};
}

// A token's experts by router weight, in F32. `place` finds a pair's row once pairs are grouped by expert.
template <typename T>
__global__ void flash_hvq_sum(float *out, const T *down, const uint32_t *place, const float *weights) {
    const uint32_t t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (uint32_t k = 0; k < FHVQ_USED; k++) {
        const uint32_t pair = t * FHVQ_USED + k;
        const uint64_t row = place ? place[pair] : pair;
        sum = fmaf(weights[pair], (float)down[row * FHVQ_HIDDEN + d], sum);
    }
    out[(uint64_t)t * FHVQ_HIDDEN + d] = sum;
}

// One token: GLM's persistent decode kernels, BF16 activations.
static cudaError_t flash_hvq_row(const flash_hvq_experts &w, const flash_hvq_step &s, const flash_hvq_scratch &to,
        uint32_t sms, cudaStream_t st) {
    constexpr uint32_t warps = 8;
    constexpr uint32_t gu_bytes = FHVQ_BOOKS + FHVQ_HIDDEN * sizeof(__nv_bfloat16);
    constexpr uint32_t down_bytes = FHVQ_BOOKS + FHVQ_USED * FHVQ_FFN * sizeof(__nv_bfloat16);
    const auto gu = glmvq_decode_gu<13, warps, GLMVQ_DEC_NORMAL, GLMVQ_GAIN_DOT, FHVQ_FFN, GLMVQ_CLAMP_BOTH, true,
        FHVQ_HIDDEN, GLMVQ_DEC_FULL, FHVQ_USED>;
    const auto down = glmvq_decode_down<13, warps, GLMVQ_GAIN_DOT, FHVQ_FFN, true, FHVQ_HIDDEN, FHVQ_USED, FHVQ_USED>;
    static const cudaError_t ready = [&] {
        const cudaError_t err = cudaFuncSetAttribute(gu, cudaFuncAttributeMaxDynamicSharedMemorySize, gu_bytes);
        return err != cudaSuccess ? err
            : cudaFuncSetAttribute(down, cudaFuncAttributeMaxDynamicSharedMemorySize, down_bytes);
    }();
    if (ready != cudaSuccess) { return ready; }

    auto *items = (glmvq_decode_item *)to.work;
    auto *rows = (float *)to.down;
    flash_hvq_items<<<1, FHVQ_USED, 0, st>>>(items, w, s.ids);
    gu<<<sms, warps * 32, gu_bytes, st>>>(items, (const uint4 *)w.book(0), s.x, to.mid, s.clamp, nullptr, nullptr,
        (const uint4 *)w.residual_book(0));
    down<<<sms, warps * 32, down_bytes, st>>>(items, (const uint4 *)w.book(2), to.mid, rows,
        (const uint4 *)w.residual_book(2));
    flash_hvq_sum<float><<<FHVQ_HIDDEN / 256, 256, 0, st>>>(s.out, rows, nullptr, s.weights);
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

    static constexpr uint32_t PARTS = flash_tiles::shape<flash_tiles::HIDDEN>::UNITS;    // scales of a pair's hidden row
};

static constexpr uint64_t flash_hvq_work_bytes(uint32_t rows) {
    const uint64_t pairs = (uint64_t)rows * FHVQ_USED;
    return 3 * (FHVQ_EXPERTS + pairs / flash_tiles::PAIRS) * sizeof(mw_item) + rows * (FHVQ_HIDDEN + sizeof(float)) +
        pairs * (FHVQ_FFN + (flash_hvq_space::PARTS + 1) * sizeof(float) + 2 * sizeof(uint32_t)) + sizeof(uint32_t);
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
        const cudaError_t err = cudaFuncSetAttribute(project<HIDDEN>, cudaFuncAttributeMaxDynamicSharedMemorySize, ring::BYTES);
        return err != cudaSuccess ? err
            : cudaFuncSetAttribute(project<DOWN>, cudaFuncAttributeMaxDynamicSharedMemorySize, ring::BYTES);
    }();
    if (ready != cudaSuccess) { return ready; }

    const flash_hvq_space at(to.work, rows);
    auto *out = (__nv_bfloat16 *)to.down;
    mw_routed_items<FHVQ_EXPERTS, FHVQ_USED, FHVQ_HIDDEN, FHVQ_FFN, PAIRS><<<1, FHVQ_EXPERTS, 0, st>>>(
        at.items, at.capacity, at.count, at.tokens, at.place, s.ids, w, at.pairs);
    if (s.x) { encode<<<rows, ENCODERS, 0, st>>>(at.act, at.act_scale, s.x); }

    const job hidden{at.items, at.items + at.capacity, at.count, w.books(0), at.act, at.act_scale, at.tokens,
        at.mid, at.mid_scale, at.part_scale, s.clamp};
    const job down{at.items + 2 * at.capacity, nullptr, at.count, w.books(2), at.mid, at.mid_scale, nullptr,
        nullptr, nullptr, nullptr, 0.0f, out};
    cudaError_t err = launch(project<HIDDEN>, hidden);
    if (err == cudaSuccess) { err = launch(project<DOWN>, down); }
    if (err != cudaSuccess) { return err; }
    if (s.out) {
        flash_hvq_sum<__nv_bfloat16><<<dim3(FHVQ_HIDDEN / 256, rows), 256, 0, st>>>(s.out, out, at.place, s.weights);
    }
    return cudaGetLastError();
}

#endif
