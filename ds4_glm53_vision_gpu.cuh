/* GLM-5.3 vision operations shared by CUDA and ROCm. */

#ifndef DS4_GLM53_VISION_TYPES_DEFINED
#define DS4_GLM53_VISION_TYPES_DEFINED
#define DS4_GLM53_VISION_LAYERS 24u
typedef struct {
    uint64_t norm1;
    uint64_t qkv_weight;
    uint64_t qkv_bias;
    uint64_t q_norm;
    uint64_t k_norm;
    uint64_t attn_proj_weight;
    uint64_t attn_proj_bias;
    uint64_t norm2;
    uint64_t gate_weight;
    uint64_t gate_bias;
    uint64_t up_weight;
    uint64_t up_bias;
    uint64_t down_weight;
    uint64_t down_bias;
} ds4_glm53_vision_layer_weights;

typedef struct ds4_glm53_vision_weights {
    uint64_t patch_weight;
    uint64_t patch_bias;
    uint64_t post_norm;
    uint64_t downsample_weight;
    uint64_t downsample_bias;
    uint64_t merger_proj;
    uint64_t merger_norm;
    uint64_t merger_norm_bias;
    uint64_t merger_gate;
    uint64_t merger_up;
    uint64_t merger_down;
    uint32_t out_width;   /* the text hidden size */
    float clamp;          /* bound of the SwiGLU inputs, FLT_MAX for none */
    ds4_glm53_vision_layer_weights layer[DS4_GLM53_VISION_LAYERS];
} ds4_glm53_vision_weights;
#endif


#ifndef DS4_GLM53_VISION_STREAM
#define DS4_GLM53_VISION_STREAM 0
#endif

#include <functional>
#include "cuda/glm53_vision_norm.cuh"
#if !defined(__HIP_PLATFORM_AMD__)
#include "cuda/inkling2_vit_attn.cuh"

// Q, K and V rows packed as the flash tile reads them.
__global__ static void glm53_vision_pack_kernel(
        __nv_bfloat16 *qkv, const float *q, const float *k, const float *v, uint64_t count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const uint64_t at = i / 1024u * 3072u + i % 1024u;
    qkv[at] = __float2bfloat16_rn(q[i]);
    qkv[at + 1024u] = __float2bfloat16_rn(k[i]);
    qkv[at + 2048u] = __float2bfloat16_rn(v[i]);
}

static bool glm53_vision_flash(void) {
    static const bool on = [] {
        const char *v = getenv("DS4_GLM53_VIT_FLASH");
        return !v || v[0] != '0';
    }();
    return on;
}
#endif

__global__ static void glm53_vision_bias_kernel(
        float          *x,
        const uint16_t *bias,
        const float    *residual,
        uint64_t        count,
        uint32_t        width) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = x[i] + glm53_vision_bf16(bias + i % width);
    if (residual) v += residual[i];
    x[i] = v;
}

__global__ static void glm53_vision_rms_kernel(
        float          *out,
        const float    *x,
        const uint16_t *weight,
        uint32_t        width,
        float           eps) {
    __shared__ float partial[256];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float *xr = x + (uint64_t)row * width;
    float *yr = out + (uint64_t)row * width;
    float sum = 0.0f;
    for (uint32_t d = tid; d < width; d += blockDim.x) {
        sum = fmaf(xr[d], xr[d], sum);
    }
    partial[tid] = sum;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2u; stride != 0u; stride >>= 1u) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(partial[0] / (float)width + eps);
    for (uint32_t d = tid; d < width; d += blockDim.x) {
        yr[d] = xr[d] * inv * glm53_vision_bf16(weight + d);
    }
}

__global__ static void glm53_vision_qkv_rope_kernel(
        float          *q,
        float          *k,
        float          *v,
        const float    *qkv,
        const uint16_t *bias,
        const uint16_t *q_weight,
        const uint16_t *k_weight,
        uint32_t        rows,
        uint32_t        grid_w,
        float           eps) {
    __shared__ float qsum[32];
    __shared__ float ksum[32];
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (row >= rows || head >= 16u || lane >= 32u) return;
    const uint64_t qkv_base = (uint64_t)row * 3072u +
                              (uint64_t)head * 64u;
    const uint64_t out_base = (uint64_t)row * 1024u +
                              (uint64_t)head * 64u;
    float q0 = qkv[qkv_base + lane] +
               glm53_vision_bf16(bias + (uint64_t)head * 64u + lane);
    float q1 = qkv[qkv_base + lane + 32u] +
               glm53_vision_bf16(bias + (uint64_t)head * 64u + lane + 32u);
    float k0 = qkv[qkv_base + 1024u + lane] +
               glm53_vision_bf16(bias + 1024u +
                                 (uint64_t)head * 64u + lane);
    float k1 = qkv[qkv_base + 1024u + lane + 32u] +
               glm53_vision_bf16(bias + 1024u +
                                 (uint64_t)head * 64u + lane + 32u);
    qsum[lane] = fmaf(q0, q0, q1 * q1);
    ksum[lane] = fmaf(k0, k0, k1 * k1);
    __syncthreads();
    for (uint32_t stride = 16u; stride != 0u; stride >>= 1u) {
        if (lane < stride) {
            qsum[lane] += qsum[lane + stride];
            ksum[lane] += ksum[lane + stride];
        }
        __syncthreads();
    }
    const float qinv = rsqrtf(qsum[0] / 64.0f + eps);
    const float kinv = rsqrtf(ksum[0] / 64.0f + eps);
    q0 *= qinv * glm53_vision_bf16(q_weight + lane);
    q1 *= qinv * glm53_vision_bf16(q_weight + lane + 32u);
    k0 *= kinv * glm53_vision_bf16(k_weight + lane);
    k1 *= kinv * glm53_vision_bf16(k_weight + lane + 32u);

    const uint32_t merge_w = grid_w / 2u;
    const uint32_t group_index = row / 4u;
    const uint32_t within = row & 3u;
    const uint32_t py = (group_index / merge_w) * 2u + within / 2u;
    const uint32_t px = (group_index % merge_w) * 2u + within % 2u;
    const uint32_t freq_index = lane & 15u;
    const uint32_t pos = lane < 16u ? py : px;
    const float inv_freq = powf(10000.0f, -(float)freq_index / 16.0f);
    const float angle = (float)pos * inv_freq;
    const float cs = cosf(angle);
    const float sn = sinf(angle);
    q[out_base + lane] = q0 * cs - q1 * sn;
    q[out_base + lane + 32u] = q1 * cs + q0 * sn;
    k[out_base + lane] = k0 * cs - k1 * sn;
    k[out_base + lane + 32u] = k1 * cs + k0 * sn;
    v[out_base + lane] = qkv[qkv_base + 2048u + lane] +
                         glm53_vision_bf16(bias + 2048u +
                                           (uint64_t)head * 64u + lane);
    v[out_base + lane + 32u] = qkv[qkv_base + 2048u + lane + 32u] +
                               glm53_vision_bf16(
                                   bias + 2048u +
                                   (uint64_t)head * 64u + lane + 32u);
}

__global__ static void glm53_vision_attention_kernel(
        float       *out,
        const float *q,
        const float *k,
        const float *v,
        uint32_t     rows) {
    __shared__ float dot[32];
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (row >= rows || head >= 16u || lane >= 32u) return;
    const uint64_t base = (uint64_t)row * 1024u +
                          (uint64_t)head * 64u;
    const float q0 = q[base + lane];
    const float q1 = q[base + lane + 32u];
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float max_score = -INFINITY;
    float denom = 0.0f;
    for (uint32_t key_row = 0; key_row < rows; key_row++) {
        const uint64_t kb = (uint64_t)key_row * 1024u +
                            (uint64_t)head * 64u;
        dot[lane] = q0 * k[kb + lane] + q1 * k[kb + lane + 32u];
        __syncthreads();
        for (uint32_t stride = 16u; stride != 0u; stride >>= 1u) {
            if (lane < stride) dot[lane] += dot[lane + stride];
            __syncthreads();
        }
        const float score = dot[0] * 0.125f;
        const float next_max = fmaxf(max_score, score);
        const float old_scale = key_row == 0u ? 0.0f :
                                expf(max_score - next_max);
        const float new_scale = expf(score - next_max);
        denom = denom * old_scale + new_scale;
        acc0 = acc0 * old_scale + new_scale * v[kb + lane];
        acc1 = acc1 * old_scale + new_scale * v[kb + lane + 32u];
        max_score = next_max;
        __syncthreads();
    }
    out[base + lane] = acc0 / denom;
    out[base + lane + 32u] = acc1 / denom;
}

__global__ static void glm53_vision_swiglu_bias_kernel(
        float          *out,
        const float    *gate,
        const uint16_t *gate_bias,
        const float    *up,
        const uint16_t *up_bias,
        uint64_t        count,
        uint32_t        width,
        float           clamp) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint32_t d = (uint32_t)(i % width);
    const float g = fminf(gate[i] + glm53_vision_bf16(gate_bias + d), clamp);
    const float u = fminf(fmaxf(up[i] + glm53_vision_bf16(up_bias + d),
                                -clamp), clamp);
    out[i] = (g / (1.0f + expf(-g))) * u;
}

__global__ static void glm53_vision_reorder_kernel(
        float       *out,
        const float *x,
        uint64_t     count) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint32_t d = (uint32_t)(i % 4096u);
    const uint64_t row = i / 4096u;
    const uint32_t channel = d / 4u;
    const uint32_t within = d & 3u;
    out[i] = x[(row * 4u + within) * 1024u + channel];
}

__global__ static void glm53_vision_scatter_hc_kernel(
        float       *hc,
        const float *image,
        uint32_t     dst_row,
        uint32_t     image_row,
        uint32_t     rows,
        uint32_t     total_rows,
        uint32_t     width,
        uint32_t     n_hc) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t count = (uint64_t)rows * n_hc * width;
    if (i >= count) return;
    const uint32_t d = (uint32_t)(i % width);
    const uint64_t linear_row = i / width;
    const uint32_t image_delta = (uint32_t)(linear_row / n_hc);
    const uint32_t hc_index = (uint32_t)(linear_row % n_hc);
    if (dst_row + image_delta >= total_rows) return;
    const uint64_t dst = ((uint64_t)(dst_row + image_delta) * n_hc +
                          hc_index) * width + d;
    const uint64_t src = (uint64_t)(image_row + image_delta) * width + d;
    hc[dst] = image[src];
}

static const uint16_t *glm53_vision_weight(
        const void *model_map,
        uint64_t    model_size,
        uint64_t    offset,
        uint64_t    elements,
        const char *label) {
    if (!model_map || elements > UINT64_MAX / sizeof(uint16_t) ||
        offset > model_size) return NULL;
    const uint64_t bytes = elements * sizeof(uint16_t);
    if (bytes > model_size - offset) return NULL;
#if defined(__HIP_PLATFORM_AMD__)
    return (const uint16_t *)cuda_model_range_ptr(
            model_map, offset, bytes, label);
#else
    return (const uint16_t *)cuda_resolve_weight_ptr(
            model_map, offset, bytes, 0, label);
#endif
}

// The encoder's buffers, from the device or, when a caller lends, packed into its segments.
struct glm53_vision_loan {
    std::function<uint8_t *()> more;
    uint64_t segment;
    std::vector<ds4_gpu_tensor> held;
    std::vector<uint64_t> used;
};
static glm53_vision_loan *g_glm53_vision_loan;

static ds4_gpu_tensor *glm53_vision_alloc(uint64_t bytes) {
    glm53_vision_loan *l = g_glm53_vision_loan;
    if (!l) { return ds4_gpu_tensor_alloc(bytes); }
    bytes = (bytes + 255u) / 256u * 256u;
    if (bytes > l->segment) { return NULL; }
    size_t i = 0;
    while (i < l->held.size() && bytes > l->segment - l->used[i]) { i++; }
    if (i == l->held.size()) {
        ds4_gpu_tensor t = {};
        t.ptr = l->more();
        t.bytes = l->segment;
        if (!t.ptr) { return NULL; }
        l->held.push_back(t);
        l->used.push_back(0);
    }
    l->used[i] += bytes;
    return ds4_gpu_tensor_view(&l->held[i], l->used[i] - bytes, bytes);
}

static int glm53_vision_launch_ok(const char *label) {
    return cuda_ok(cudaGetLastError(), label);
}

extern "C" int ds4_gpu_glm53_vision_encode(
        float                          *out,
        const float                    *patches,
        uint32_t                        grid_h,
        uint32_t                        grid_w,
        const void                     *model_map,
        uint64_t                        model_size,
        const ds4_glm53_vision_weights *weights) {
    if (!out || !patches || !model_map || !weights || grid_h == 0u ||
        grid_w == 0u || (grid_h & 1u) != 0u || (grid_w & 1u) != 0u ||
        grid_h > UINT32_MAX / grid_w) return 0;
    const uint32_t rows = grid_h * grid_w;
    const uint32_t merged_rows = rows / 4u;
    const uint64_t row1024 = (uint64_t)rows * 1024u;
    const uint64_t row3072 = (uint64_t)rows * 3072u;
    const uint64_t row4096 = (uint64_t)rows * 4096u;
    const uint64_t merged10240 = (uint64_t)merged_rows * 10240u;
    const uint32_t width = weights->out_width;
    const uint64_t merged_out = (uint64_t)merged_rows * width;
    const uint64_t state = row1024 > merged_out ? row1024 : merged_out;
    if (row4096 > SIZE_MAX / sizeof(float) ||
        merged10240 > SIZE_MAX / sizeof(float) ||
        merged10240 > UINT32_MAX) return 0;

    ds4_gpu_tensor *patch = NULL, *a = NULL, *b = NULL, *qkv = NULL;
    ds4_gpu_tensor *q = NULL, *k = NULL, *v = NULL, *attn = NULL;
    ds4_gpu_tensor *gate = NULL, *up = NULL, *mid = NULL;
    ds4_gpu_tensor *cur = NULL, *tmp = NULL;
    const uint16_t *bias = NULL;
    const uint16_t *merger_norm = NULL, *merger_bias = NULL;
    const uint64_t merged4096 = (uint64_t)merged_rows * 4096u;
    int ok = 0;
#define VISION_ALLOC(name_, count_) do { \
        name_ = glm53_vision_alloc((count_) * sizeof(float)); \
        if (!(name_)) goto cleanup; \
    } while (0)
    VISION_ALLOC(patch, (uint64_t)rows * 1176u);
    VISION_ALLOC(a, state);
    VISION_ALLOC(b, state);
    VISION_ALLOC(qkv, row3072);
    VISION_ALLOC(q, row1024);
    VISION_ALLOC(k, row1024);
    VISION_ALLOC(v, row1024);
    VISION_ALLOC(attn, row1024);
    VISION_ALLOC(gate, row4096);
    VISION_ALLOC(up, row4096);
    VISION_ALLOC(mid, row4096);
#undef VISION_ALLOC
    if (!ds4_gpu_tensor_write(patch, 0, patches,
            (uint64_t)rows * 1176u * sizeof(float)) ||
        !ds4_gpu_begin_commands()) goto cleanup;
    ok = ds4_gpu_glm53_matmul_bf16(
            a, model_map, model_size, weights->patch_weight,
            1176u, 1024u, patch, rows);
    if (ok) {
        bias = glm53_vision_weight(model_map, model_size,
                weights->patch_bias, 1024u, "vision patch bias");
        if (!bias) ok = 0;
    }
    if (ok) {
        glm53_vision_bias_kernel<<<
            (unsigned)((row1024 + 255u) / 256u), 256u, 0,
            DS4_GLM53_VISION_STREAM>>>(
                (float *)a->ptr, bias, NULL, row1024, 1024u);
        ok = glm53_vision_launch_ok("GLM-5.3 vision patch bias");
    }

    cur = a;
    tmp = b;
    for (uint32_t il = 0; ok && il < DS4_GLM53_VISION_LAYERS; il++) {
        const ds4_glm53_vision_layer_weights *w = &weights->layer[il];
        const uint16_t *norm = glm53_vision_weight(
                model_map, model_size, w->norm1, 1024u, "vision norm1");
        if (!norm) { ok = 0; break; }
        glm53_vision_rms_kernel<<<rows, 256u, 0,
            DS4_GLM53_VISION_STREAM>>>(
                (float *)tmp->ptr, (const float *)cur->ptr,
                norm, 1024u, 1.0e-5f);
        ok = glm53_vision_launch_ok("GLM-5.3 vision norm1");
        if (ok) ok = ds4_gpu_glm53_matmul_bf16(
                qkv, model_map, model_size, w->qkv_weight,
                1024u, 3072u, tmp, rows);
        const uint16_t *qkv_bias = NULL, *q_norm = NULL, *k_norm = NULL;
        if (ok) {
            qkv_bias = glm53_vision_weight(model_map, model_size,
                    w->qkv_bias, 3072u, "vision QKV bias");
            q_norm = glm53_vision_weight(model_map, model_size,
                    w->q_norm, 64u, "vision Q norm");
            k_norm = glm53_vision_weight(model_map, model_size,
                    w->k_norm, 64u, "vision K norm");
            if (!qkv_bias || !q_norm || !k_norm) ok = 0;
        }
        if (ok) {
            glm53_vision_qkv_rope_kernel<<<dim3(rows, 16u, 1u), 32u, 0,
                DS4_GLM53_VISION_STREAM>>>(
                    (float *)q->ptr, (float *)k->ptr, (float *)v->ptr,
                    (const float *)qkv->ptr, qkv_bias, q_norm, k_norm,
                    rows, grid_w, 1.0e-5f);
            ok = glm53_vision_launch_ok("GLM-5.3 vision QKV");
        }
        bool attended = false;
#if !defined(__HIP_PLATFORM_AMD__)
        if (ok && glm53_vision_flash()) {
            // The projected QKV is spent; its F32 buffer holds the packed rows.
            __nv_bfloat16 *packed = (__nv_bfloat16 *)qkv->ptr;
            glm53_vision_pack_kernel<<<(unsigned)((row1024 + 255u) / 256u), 256u, 0, DS4_GLM53_VISION_STREAM>>>(
                    packed, (const float *)q->ptr, (const float *)k->ptr, (const float *)v->ptr, row1024);
            attended = ink2_vit_flash((float *)attn->ptr, packed, rows, 0u, rows, DS4_GLM53_VISION_STREAM) == cudaSuccess;
            ok = glm53_vision_launch_ok("GLM-5.3 vision flash attention") && attended;
        }
#endif
        if (ok && !attended) {
            glm53_vision_attention_kernel<<<dim3(rows, 16u, 1u), 32u, 0,
                DS4_GLM53_VISION_STREAM>>>(
                    (float *)attn->ptr, (const float *)q->ptr,
                    (const float *)k->ptr, (const float *)v->ptr, rows);
            ok = glm53_vision_launch_ok("GLM-5.3 vision attention");
        }
        if (ok) ok = ds4_gpu_glm53_matmul_bf16(
                tmp, model_map, model_size, w->attn_proj_weight,
                1024u, 1024u, attn, rows);
        if (ok) {
            bias = glm53_vision_weight(model_map, model_size,
                    w->attn_proj_bias, 1024u, "vision attention bias");
            if (!bias) ok = 0;
        }
        if (ok) {
            glm53_vision_bias_kernel<<<
                (unsigned)((row1024 + 255u) / 256u), 256u, 0,
                DS4_GLM53_VISION_STREAM>>>(
                    (float *)tmp->ptr, bias, (const float *)cur->ptr,
                    row1024, 1024u);
            ok = glm53_vision_launch_ok("GLM-5.3 vision attention residual");
        }
        ds4_gpu_tensor *swap = cur; cur = tmp; tmp = swap;

        if (ok) {
            norm = glm53_vision_weight(model_map, model_size,
                    w->norm2, 1024u, "vision norm2");
            if (!norm) ok = 0;
        }
        if (ok) {
            glm53_vision_rms_kernel<<<rows, 256u, 0,
                DS4_GLM53_VISION_STREAM>>>(
                    (float *)tmp->ptr, (const float *)cur->ptr,
                    norm, 1024u, 1.0e-5f);
            ok = glm53_vision_launch_ok("GLM-5.3 vision norm2");
        }
        if (ok) ok = ds4_gpu_glm53_matmul_bf16(
                gate, model_map, model_size, w->gate_weight,
                1024u, 4096u, tmp, rows);
        if (ok) ok = ds4_gpu_glm53_matmul_bf16(
                up, model_map, model_size, w->up_weight,
                1024u, 4096u, tmp, rows);
        const uint16_t *gate_bias = NULL, *up_bias = NULL;
        if (ok) {
            gate_bias = glm53_vision_weight(model_map, model_size,
                    w->gate_bias, 4096u, "vision gate bias");
            up_bias = glm53_vision_weight(model_map, model_size,
                    w->up_bias, 4096u, "vision up bias");
            if (!gate_bias || !up_bias) ok = 0;
        }
        if (ok) {
            glm53_vision_swiglu_bias_kernel<<<
                (unsigned)((row4096 + 255u) / 256u), 256u, 0,
                DS4_GLM53_VISION_STREAM>>>(
                    (float *)mid->ptr, (const float *)gate->ptr, gate_bias,
                    (const float *)up->ptr, up_bias, row4096, 4096u,
                    weights->clamp);
            ok = glm53_vision_launch_ok("GLM-5.3 vision SwiGLU");
        }
        if (ok) ok = ds4_gpu_glm53_matmul_bf16(
                tmp, model_map, model_size, w->down_weight,
                4096u, 1024u, mid, rows);
        if (ok) {
            bias = glm53_vision_weight(model_map, model_size,
                    w->down_bias, 1024u, "vision down bias");
            if (!bias) ok = 0;
        }
        if (ok) {
            glm53_vision_bias_kernel<<<
                (unsigned)((row1024 + 255u) / 256u), 256u, 0,
                DS4_GLM53_VISION_STREAM>>>(
                    (float *)tmp->ptr, bias, (const float *)cur->ptr,
                    row1024, 1024u);
            ok = glm53_vision_launch_ok("GLM-5.3 vision down residual");
        }
        swap = cur; cur = tmp; tmp = swap;
    }
    if (ok) {
        const uint16_t *norm = glm53_vision_weight(model_map, model_size,
                weights->post_norm, 1024u, "vision post norm");
        if (!norm) ok = 0;
        else {
            glm53_vision_rms_kernel<<<rows, 256u, 0,
                DS4_GLM53_VISION_STREAM>>>(
                    (float *)tmp->ptr, (const float *)cur->ptr,
                    norm, 1024u, 1.0e-5f);
            ok = glm53_vision_launch_ok("GLM-5.3 vision post norm");
        }
    }
    if (ok) {
        glm53_vision_reorder_kernel<<<
            (unsigned)((merged4096 + 255u) / 256u), 256u, 0,
            DS4_GLM53_VISION_STREAM>>>(
                (float *)cur->ptr, (const float *)tmp->ptr, merged4096);
        ok = glm53_vision_launch_ok("GLM-5.3 vision downsample reorder");
    }
    if (ok) ok = ds4_gpu_glm53_matmul_bf16(
            tmp, model_map, model_size, weights->downsample_weight,
            4096u, width, cur, merged_rows);
    if (ok) {
        bias = glm53_vision_weight(model_map, model_size,
                weights->downsample_bias, width, "vision downsample bias");
        if (!bias) ok = 0;
    }
    if (ok) {
        glm53_vision_bias_kernel<<<
            (unsigned)((merged_out + 255u) / 256u), 256u, 0,
            DS4_GLM53_VISION_STREAM>>>(
                (float *)tmp->ptr, bias, NULL, merged_out, width);
        ok = glm53_vision_launch_ok("GLM-5.3 vision downsample bias");
    }
    if (ok) ok = ds4_gpu_glm53_matmul_bf16(
            cur, model_map, model_size, weights->merger_proj,
            width, width, tmp, merged_rows);
    if (ok) {
        merger_norm = glm53_vision_weight(model_map, model_size,
                weights->merger_norm, width, "vision merger norm");
        merger_bias = glm53_vision_weight(model_map, model_size,
                weights->merger_norm_bias, width, "vision merger norm bias");
        if (!merger_norm || !merger_bias) ok = 0;
    }
    if (ok) {
        glm53_vision_layernorm_gelu_kernel<<<merged_rows, 256u, 0,
            DS4_GLM53_VISION_STREAM>>>(
                (float *)tmp->ptr, (const float *)cur->ptr,
                merger_norm, merger_bias, width, 1.0e-5f);
        ok = glm53_vision_launch_ok("GLM-5.3 vision merger norm");
    }
    if (ok) ok = ds4_gpu_glm53_matmul_bf16(
            gate, model_map, model_size, weights->merger_gate,
            width, 10240u, tmp, merged_rows);
    if (ok) ok = ds4_gpu_glm53_matmul_bf16(
            up, model_map, model_size, weights->merger_up,
            width, 10240u, tmp, merged_rows);
    if (ok) ok = ds4_gpu_swiglu_tensor(
            mid, gate, up, (uint32_t)merged10240, weights->clamp, 1.0f);
    if (ok) ok = ds4_gpu_glm53_matmul_bf16(
            cur, model_map, model_size, weights->merger_down,
            10240u, width, mid, merged_rows);
    if (ds4_gpu_end_commands() == 0) ok = 0;
    if (ok) ok = ds4_gpu_tensor_read(
            cur, 0, out, merged_out * sizeof(float));

cleanup:
    ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(up);
    ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(attn);
    ds4_gpu_tensor_free(v);
    ds4_gpu_tensor_free(k);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(qkv);
    ds4_gpu_tensor_free(b);
    ds4_gpu_tensor_free(a);
    ds4_gpu_tensor_free(patch);
    return ok;
}

extern "C" int ds4_gpu_glm53_scatter_image_hc(
        ds4_gpu_tensor       *hc,
        const ds4_gpu_tensor *image,
        uint32_t              dst_row,
        uint32_t              image_row,
        uint32_t              rows,
        uint32_t              total_rows,
        uint32_t              n_embd,
        uint32_t              n_hc) {
    if (!hc || !image || rows == 0u || n_embd == 0u || n_hc == 0u ||
        dst_row > total_rows || rows > total_rows - dst_row) return 0;
    const uint64_t count = (uint64_t)rows * n_hc * n_embd;
    glm53_vision_scatter_hc_kernel<<<
        (unsigned)((count + 255u) / 256u), 256u, 0,
        DS4_GLM53_VISION_STREAM>>>(
            (float *)hc->ptr, (const float *)image->ptr,
            dst_row, image_row, rows, total_rows, n_embd, n_hc);
    return glm53_vision_launch_ok("GLM-5.3 vision scatter");
}

#undef DS4_GLM53_VISION_STREAM
