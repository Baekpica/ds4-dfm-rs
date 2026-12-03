/* The packed pair order is local to the experts. Reduce in token/top-k order
 * using inverse[], with one BF16 result per expert and an FP32 sum. */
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
