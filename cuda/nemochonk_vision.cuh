// Pixtral uses adjacent complex pairs, row frequencies even and column frequencies odd.
// Only one projection matrix is resident. Query tiling bounds the attention scratch.
namespace nemo::vit {
constexpr int D = 2048, F = 6144, HD = 128, HEADS = D / HD, TILE = 128;

__global__ void widen(float *out, const bf *in, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = float(in[i]); }
}

__global__ void residual(bf *x, const bf *add, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { x[i] = bf(float(x[i]) + float(add[i])); }
}

__global__ void norm(bf *y, const bf *x, const bf *w) {
    __shared__ float part[8];
    const unsigned off = blockIdx.x * D;
    float ss = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float a = float(x[off + i]);
        ss += a * a;
    }
    const float scale = rsqrtf(block_sum(ss, part, 8) / D + EPS);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        y[off + i] = bf(float(x[off + i]) * scale * float(w[i]));
    }
}

__global__ void rotary(float *y, const bf *x, int cols, int n) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n * D / 2) { return; }
    const int row = 2 * p / D, j = p % (HD / 2);
    const bool vertical = j < HD / 4;
    const int f = 2 * (j % (HD / 4)) + !vertical;
    const float a = (vertical ? row / cols : row % cols) * powf(10000.f, -2.f * f / HD);
    float c, s;
    sincosf(a, &s, &c);
    const float u = float(x[2 * p]), v = float(x[2 * p + 1]);
    y[2 * p] = u * c - v * s;
    y[2 * p + 1] = v * c + u * s;
}

__global__ void probs(float *s, int n) {
    __shared__ float part[8];
    s += blockIdx.x * n;
    float peak = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { peak = fmaxf(peak, s[i]); }
    peak = warp_max(peak);
    if (!(threadIdx.x & 31)) { part[threadIdx.x / 32] = peak; }
    __syncthreads();
    for (float a : part) { peak = fmaxf(peak, a); }
    __syncthreads();
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { sum += s[i] = expf(s[i] - peak); }
    const float inv = 1.f / block_sum(sum, part, 8);
    for (int i = threadIdx.x; i < n; i += blockDim.x) { s[i] *= inv; }
}

__global__ void merge(bf *y, const bf *x, int cols, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * D) { return; }
    const int cell = i / (4 * D), d = i / 4 % D;
    const int row = (cell / (cols / 2) * 2 + (i / 2 % 2)) * cols + cell % (cols / 2) * 2 + i % 2;
    y[i] = x[row * D + d];
}

__global__ void swiglu(bf *gate, const bf *up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { gate[i] = bf(silu(float(gate[i])) * float(up[i])); }
}

__global__ void gelu(bf *x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const float a = float(x[i]);
    x[i] = bf(0.5f * a * (1.f + tanhf(0.79788456f * a * (1.f + 0.044715f * a * a))));
}

static bool forward(const nemo_vision &w, const float *patches, int n, int cols, bf *buf, uint16_t *out) {
    const auto st = ds4_current_stream();
    if (cublasSetStream(g_cublas, st) != CUBLAS_STATUS_SUCCESS) { return false; }
    bf *wt = buf, *x = wt + H * H, *z = x + n * D, *a = z + n * D, *b = a + n * F;
    float *q = (float *)(b + n * F), *k = q + n * D, *v = k + n * D, *o = v + n * D, *s = o + n * D;
    auto upload = [&](const uint16_t *src, size_t count) {
        return cudaMemcpyAsync(wt, src, count * sizeof(bf), cudaMemcpyHostToDevice, st) == cudaSuccess;
    };
    const float one = 1.f, zero = 0.f, scale = 1.f / sqrtf(HD);
    auto linear = [&](const uint16_t *src, const bf *input, bf *dst, int m, int width, int rows) {
        return upload(src, m * width) && cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, rows, width,
            &one, wt, CUDA_R_16BF, width, input, CUDA_R_16BF, width, &zero, dst, CUDA_R_16BF, m,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    };
    if (cudaMemcpyAsync(q, patches, n * NEMO_PATCH * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    bf_rows<<<nemo_blocks(n * NEMO_PATCH), 256, 0, st>>>(a, q, n * NEMO_PATCH);
    if (!linear(w.patch, a, x, D, NEMO_PATCH, n) || !upload(w.pre, D)) { return false; }
    norm<<<n, 256, 0, st>>>(x, x, wt);
    for (const auto &l : w.layer) {
        if (!upload(l.an, D)) { return false; }
        norm<<<n, 256, 0, st>>>(z, x, wt);
        if (!linear(l.q, z, a, D, D, n)) { return false; }
        rotary<<<nemo_blocks(n * D / 2), 256, 0, st>>>(q, a, cols, n);
        if (!linear(l.k, z, a, D, D, n)) { return false; }
        rotary<<<nemo_blocks(n * D / 2), 256, 0, st>>>(k, a, cols, n);
        if (!linear(l.v, z, a, D, D, n)) { return false; }
        widen<<<nemo_blocks(n * D), 256, 0, st>>>(v, a, n * D);
        for (int start = 0; start < n; start += TILE) {
            const int h = std::min(TILE, n - start);
            if (cublasSgemmStridedBatched(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, n, h, HD,
                    &scale, k, D, HD, q + start * D, D, HD, &zero, s, n, n * h, HEADS) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
            probs<<<h * HEADS, 256, 0, st>>>(s, n);
            if (cublasSgemmStridedBatched(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, HD, h, n,
                    &one, v, D, HD, s, n, n * h, &zero, o + start * D, D, HD, HEADS) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
        }
        bf_rows<<<nemo_blocks(n * D), 256, 0, st>>>(a, o, n * D);
        if (!linear(l.o, a, z, D, D, n) || !upload(l.fn, D)) { return false; }
        residual<<<nemo_blocks(n * D), 256, 0, st>>>(x, z, n * D);
        norm<<<n, 256, 0, st>>>(z, x, wt);
        if (!linear(l.w1, z, a, F, D, n) || !linear(l.w3, z, b, F, D, n)) { return false; }
        swiglu<<<nemo_blocks(n * F), 256, 0, st>>>(a, b, n * F);
        if (!linear(l.w2, a, z, D, F, n)) { return false; }
        residual<<<nemo_blocks(n * D), 256, 0, st>>>(x, z, n * D);
    }
    if (!upload(w.post, D)) { return false; }
    norm<<<n, 256, 0, st>>>(z, x, wt);
    merge<<<nemo_blocks(n * D), 256, 0, st>>>(a, z, cols, n);
    if (!linear(w.merge, a, x, D, 4 * D, n / 4) || !linear(w.in, x, a, H, D, n / 4)) { return false; }
    gelu<<<nemo_blocks(n * H / 4), 256, 0, st>>>(a, n * H / 4);
    return linear(w.out, a, b, H, H, n / 4) && cudaGetLastError() == cudaSuccess &&
           cudaMemcpyAsync(out, b, n / 4 * H * sizeof(bf), cudaMemcpyDeviceToHost, st) == cudaSuccess;
}
} // namespace nemo::vit

extern "C" bool ds4_gpu_nemo_vision(const nemo_vision *w, const float *patches, unsigned rows, unsigned cols,
                                     uint16_t *out) {
    using namespace nemo::vit;
    const size_t n = rows * cols;
    const size_t bytes = (nemo::H * nemo::H + n * (2 * D + 2 * F)) * sizeof(nemo::bf) +
                         n * (4 * D + HEADS * TILE) * sizeof(float);
    auto *scratch = ds4_gpu_tensor_alloc(bytes);
    if (!scratch) { return false; }
    const bool ok = forward(*w, patches, n, cols, (nemo::bf *)scratch->ptr, out);
    const auto rc = cudaStreamSynchronize(ds4_current_stream());
    ds4_gpu_tensor_free(scratch);
    return ok && rc == cudaSuccess;
}
