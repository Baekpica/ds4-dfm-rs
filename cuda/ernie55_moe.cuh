/* The packed pair order is local to the experts. Reduce in token/top-k order
 * using inverse[], with one BF16 result per expert and an FP32 sum. */
struct ernie_mw_count {
    const uint32_t *value;
    __device__ operator uint32_t() const { return *value; }
};

__global__ void ernie_moe_items(mw_item *items, uint32_t capacity, uint32_t *nitems, uint32_t *tokens,
                                uint32_t *inverse, const int *ids, const ernie_expert *experts, int pairs) {
    __shared__ uint2 offsets[ERNIE_EXPERTS];
    __shared__ uint32_t cursors[ERNIE_EXPERTS];
    unsigned e = threadIdx.x;
    cursors[e] = 0;
    __syncthreads();
    for (int i = e; i < pairs; i += ERNIE_EXPERTS) {
        atomicAdd(cursors + ids[i], 1u);
    }
    __syncthreads();
    unsigned count = cursors[e], tiles = (count + MW_BT - 1) / MW_BT;
    offsets[e] = make_uint2(count, tiles);
    for (unsigned step = 1; step < ERNIE_EXPERTS; step <<= 1) {
        __syncthreads();
        uint2 prev = e >= step ? offsets[e - step] : make_uint2(0, 0);
        __syncthreads();
        offsets[e].x += prev.x;
        offsets[e].y += prev.y;
    }
    const uint32_t first_pair = offsets[e].x - count, first_item = offsets[e].y - tiles;
    cursors[e] = first_pair;
    if (e + 1 == ERNIE_EXPERTS) {
        *nitems = offsets[e].y;
    }
    for (uint32_t j = 0; j < tiles; j++) {
        for (int m = 0; m < 3; m++) {
            const uint8_t *w = experts[e].slot[m];
            items[m * capacity + first_item + j] = {first_pair + j * MW_BT,
                                                    min((unsigned)MW_BT, count - j * MW_BT),
                                                    (const __half *)(w + 128),
                                                    w + 4224,
                                                    w + 790656,
                                                    experts[e].slot[m + 3] + 128,
                                                    0};
        }
    }
    __syncthreads();
    for (int i = e; i < pairs; i += ERNIE_EXPERTS) {
        uint32_t packed = atomicAdd(cursors + ids[i], 1u);
        inverse[i] = packed;
        tokens[packed] = i / ERNIE_USED;
    }
}

__global__ void ernie_moe_gather(float *out, const ernie_bf *down, const uint32_t *inverse,
                                 const float *weights) {
    int t = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    float sum = 0.f;
    for (int k = 0; k < ERNIE_USED; k++) {
        int p = t * ERNIE_USED + k;
        sum = fmaf(float(down[(size_t)inverse[p] * 2048 + d]), weights[p], sum);
    }
    out[t * 2048 + d] = glmvq_round(sum);
}
