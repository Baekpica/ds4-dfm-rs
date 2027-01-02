// Agnes-3.1-Pro on the Qwen4Exp graph: FP8 K/V rows and HSS4 version 3 experts.
#include "ds4_agnes.h"
#include "cuda/agnes_attn.cuh"
#include "cuda/agnes_experts.cuh"
#include "cuda/agnes_gdn.cuh"
#include "cuda/agnes_hc.cuh"

enum { AGNES_HEADS = 24, AGNES_KV_HEADS = 2, AGNES_HEAD_DIM = 256, AGNES_KV_DIM = AGNES_KV_HEADS * AGNES_HEAD_DIM };

static bool agnes_kv_bound(const ds4_agnes_kv *kv) {
    return kv && kv->k && kv->v && kv->exps && kv->k->bytes >= (uint64_t)kv->cap * AGNES_KV_DIM &&
           kv->v->bytes >= (uint64_t)kv->cap * AGNES_KV_DIM &&
           kv->exps->bytes >= (uint64_t)kv->cap * 2 * AGNES_KV_HEADS;
}

extern "C" int ds4_gpu_agnes_store_kv(const ds4_agnes_kv *kv, const ds4_gpu_tensor *key, const ds4_gpu_tensor *value,
                                      uint32_t rows, uint32_t pos0) {
    const uint64_t bytes = (uint64_t)rows * AGNES_KV_DIM * sizeof(float);
    if (!rows || !agnes_kv_bound(kv) || pos0 > kv->cap || rows > kv->cap - pos0 || key->bytes < bytes ||
        value->bytes < bytes) {
        return 0;
    }
    qsa_store_fp8_kernel<<<dim3(AGNES_KV_HEADS, rows), AGNES_HEAD_DIM, 0, ds4_current_stream()>>>(
        (uint8_t *)kv->k->ptr, (uint8_t *)kv->v->ptr, (int8_t *)kv->exps->ptr, (const float *)key->ptr,
        (const float *)value->ptr, pos0);
    return cuda_ok(cudaGetLastError(), "Agnes K/V store");
}

extern "C" int ds4_gpu_agnes_attention(ds4_gpu_tensor *out, ds4_gpu_tensor *scores, const ds4_gpu_tensor *query,
                                       const ds4_gpu_tensor *gate, const ds4_agnes_kv *kv,
                                       const ds4_gpu_tensor *selected, const ds4_gpu_tensor *counts, uint32_t rows,
                                       uint32_t selected_cap) {
    const uint64_t bytes = (uint64_t)rows * AGNES_HEADS * AGNES_HEAD_DIM * sizeof(float);
    const bool scored = !qsa_fused_applies(rows, AGNES_HEADS, AGNES_KV_HEADS, AGNES_HEAD_DIM);
    if (!rows || !selected_cap || !agnes_kv_bound(kv) || out->bytes < bytes || query->bytes < bytes ||
        gate->bytes < bytes || selected->bytes < (uint64_t)rows * selected_cap * sizeof(int32_t) ||
        counts->bytes < (uint64_t)rows * sizeof(uint32_t) ||
        (scored && scores->bytes < (uint64_t)rows * AGNES_HEADS * selected_cap * sizeof(float))) {
        return 0;
    }
    static const bool mma = agnes_on("DS4_AGNES_ATTN_MMA");
    if (mma && !scored) {
        agnes_attention_mma<<<(rows * AGNES_KV_HEADS + AGA_WARPS - 1) / AGA_WARPS, AGA_WARPS * 32, 0,
                              ds4_current_stream()>>>(
            (float *)out->ptr, (const float *)query->ptr, (const float *)gate->ptr, (const uint8_t *)kv->k->ptr,
            (const uint8_t *)kv->v->ptr, (const uint32_t *)kv->exps->ptr, (const int32_t *)selected->ptr,
            (const uint32_t *)counts->ptr, selected_cap, rows);
        return cuda_ok(cudaGetLastError(), "Agnes attention");
    }
    const int8_t *exps = (const int8_t *)kv->exps->ptr;
    return qsa_attention_gqa12(out, scores, query, gate, qsa_rows_fp8{(const uint8_t *)kv->k->ptr, exps},
                               qsa_rows_fp8{(const uint8_t *)kv->v->ptr, exps + AGNES_KV_HEADS}, selected, counts,
                               rows, selected_cap, kv->cap) == 1;
}

/* Routed experts (cuda/agnes_experts.cuh): records packed at load, then gate
 * and up to S8 features, down to S8 rows, and the rows' sum. */

extern "C" ds4_gpu_tensor *ds4_gpu_agnes_books(const uint8_t *const book[3], const uint8_t *const residual[3]) {
    // Entries become codes n standing for (n + 1/2) units. Clipping the magnitudes at seven tenths of the largest
    // leaves 1.5-1.8 % of a weight's rms; a unit that reaches all of them leaves 2.0-2.4 %.
    constexpr float KEEP = 0.7f, CODES = 126.0f;
    std::vector<uint32_t> table(3 * agx::BOOK + 3);
    const auto value = [](uint8_t v) { return __half2float(__nv_cvt_fp8_to_halfraw(v, __NV_E4M3)); };
    const auto most = [&](const uint8_t *v, uint32_t words) {
        return value(*std::max_element(v, v + 4 * words, [&](uint8_t a, uint8_t b) { return fabsf(value(a)) < fabsf(value(b)); }));
    };
    for (uint32_t p = 0; p < 3; p++) {
        const float rest = fabsf(most(residual[p], agx::RESIDUALS));
        const float unit = (KEEP * fabsf(most(book[p], agx::WORDS)) + rest) / CODES;
        const int top = (int)(CODES - floorf(rest / unit));
        for (uint32_t i = 0; i < agx::BOOK * 4; i++) {
            const bool main = i < agx::WORDS * 4;
            const int n = (int)floorf(value(main ? book[p][i] : residual[p][i - agx::WORDS * 4]) / unit);
            table[p * agx::BOOK + i / 4] += (uint32_t)(main ? std::min(std::max(n, -top - 1), top) + 128 : n + 1) << 8 * (i % 4);
        }
        memcpy(&table[3 * agx::BOOK + p], &unit, sizeof(unit));
    }
    const uint64_t bytes = table.size() * sizeof(uint32_t);
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    if (t && !ds4_gpu_tensor_write(t, 0, table.data(), bytes)) {
        ds4_gpu_tensor_free(t);
        return NULL;
    }
    return t;
}

extern "C" int ds4_gpu_agnes_pack(const void *map, uint64_t size, uint64_t offset, uint64_t bytes) {
    enum { PART = 32 };  // experts copied aside at a time
    // The release pads the last matrix: a mark there tells packed records from planes.
    constexpr uint64_t MARK_AT = 2ull * agx::MATRIX + agx::shape<agx::DOWN>::AT_RES +
                                 (uint64_t)agx::HIDDEN * agx::shape<agx::DOWN>::RES_ROW;
    constexpr uint64_t MARK = 0x31306b6361706761ull;
    uint8_t *span = (uint8_t *)cuda_model_range_ptr(map, offset, bytes, "Agnes experts");
    const uint8_t *file = (const uint8_t *)map;
    if (!span || (uintptr_t)span % sizeof(uint4) || (span >= file && span < file + size)) {
        fprintf(stderr, "ds4: Agnes experts need a device copy\n");
        return 0;
    }
    uint64_t mark = 0;
    if (!cuda_ok(cudaMemcpy(&mark, span + MARK_AT, sizeof(mark), cudaMemcpyDeviceToHost), "Agnes pack mark")) {
        return 0;
    }
    if (mark == MARK) {
        return 1;
    }
    uint8_t *aside = nullptr;
    if (!cuda_ok(cudaMalloc(&aside, (size_t)PART * agx::EXPERT), "Agnes pack copy")) {
        return 0;
    }
    const cudaStream_t st = ds4_current_stream();
    for (uint64_t at = 0; at < bytes; at += (uint64_t)PART * agx::EXPERT) {
        const uint64_t part = std::min(bytes - at, (uint64_t)PART * agx::EXPERT);
        const uint32_t experts = (uint32_t)((part + agx::EXPERT - 1) / agx::EXPERT);
        cudaMemcpyAsync(aside, span + at, part, cudaMemcpyDeviceToDevice, st);
        agx::pack<agx::GLU><<<experts * agx::shape<agx::GLU>::TILES * agx::shape<agx::GLU>::RECORDS, 256, 0, st>>>(span + at, aside);
        agx::pack<agx::DOWN><<<experts * agx::shape<agx::DOWN>::TILES * agx::shape<agx::DOWN>::RECORDS, 256, 0, st>>>(span + at, aside);
    }
    const bool ok = cuda_ok(cudaMemcpyAsync(span + MARK_AT, &MARK, sizeof(MARK), cudaMemcpyHostToDevice, st), "Agnes pack") &&
                    cuda_ok(cudaStreamSynchronize(st), "Agnes pack");
    cudaFree(aside);
    return ok && cuda_ok(cudaGetLastError(), "Agnes pack");
}

extern "C" int ds4_gpu_agnes_experts(ds4_gpu_tensor *rows, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids,
                                     const ds4_gpu_tensor *weights, const void *map, const ds4_agnes_experts *w,
                                     uint32_t tokens) {
    using glu = agx::shape<agx::GLU>;
    const uint32_t pairs = tokens * agx::USED;
    const uint8_t *span = (const uint8_t *)cuda_model_range_ptr(map, w->offset, w->bytes, "Agnes experts");
    if (!tokens || !span || !w->books || w->books->bytes < (3 * agx::BOOK + 3) * sizeof(uint32_t) ||
        rows->bytes < (uint64_t)tokens * DS4_AGNES_ROWS_BYTES || x->bytes < (uint64_t)tokens * agx::HIDDEN * sizeof(float)) {
        fprintf(stderr, "ds4: Agnes expert span, books or outputs are not bound\n");
        return 0;
    }
    static const bool ready = [] {
        return cudaFuncSetAttribute(agx::project<agx::GLU>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sizeof(agx::room<agx::GLU>)) == cudaSuccess &&
               cudaFuncSetAttribute(agx::project<agx::DOWN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sizeof(agx::room<agx::DOWN>)) == cudaSuccess;
    }();
    int sms = 0;
    if (!ready || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) {
        return 0;
    }

    const uint64_t batches = (uint64_t)pairs / agx::COLS + agx::EXPERTS;
    const uint64_t code_bytes = (uint64_t)tokens * agx::HIDDEN, feature_bytes = (uint64_t)pairs * agx::FF;
    const uint64_t words = tokens + (uint64_t)pairs * (glu::TILES + 1) + 3 * agx::EXPERTS + 2;
    uint8_t *codes = (uint8_t *)cuda_tmp_alloc(code_bytes + feature_bytes + 2 * batches * sizeof(agx::batch) + words * 4, "Agnes experts");
    if (!codes) {
        return 0;
    }
    uint8_t *features = codes + code_bytes;
    agx::batch *near = (agx::batch *)(features + feature_bytes), *spread = near + batches;
    float *scale = (float *)(spread + batches), *feature_scale = scale + tokens;
    uint32_t *sorted = (uint32_t *)(feature_scale + (uint64_t)pairs * glu::TILES), *count = sorted + pairs;
    uint32_t *bounds = count + agx::EXPERTS, *cursor = bounds + agx::EXPERTS + 1, *n = cursor + agx::EXPERTS;

    const cudaStream_t st = ds4_current_stream();
    const int32_t *route = (const int32_t *)ids->ptr;
    if (cudaMemsetAsync(count, 0, agx::EXPERTS * 4, st) != cudaSuccess) {
        return 0;
    }
    hy4m_count<<<(pairs + 255) / 256, 256, 0, st>>>(count, route, pairs);
    hy4m_scan<<<1, agx::EXPERTS, 0, st>>>(bounds, cursor, count, agx::EXPERTS);
    hy4m_scatter<<<(pairs + 255) / 256, 256, 0, st>>>(sorted, cursor, route, pairs);
    agx::split<<<1, agx::EXPERTS, 0, st>>>(near, spread, n, bounds);
    agx::encode<<<tokens, agx::HIDDEN / 4, 0, st>>>(codes, scale, (const float *)x->ptr);

    const uint32_t *books = (const uint32_t *)w->books->ptr;
    const float *units = (const float *)(books + 3 * agx::BOOK);
    uint8_t *down = (uint8_t *)rows->ptr;
    agx::project<agx::GLU><<<sms, agx::THREADS, sizeof(agx::room<agx::GLU>), st>>>(
        {span, books, units, codes, scale, sorted, near, n, nullptr, features, feature_scale});
    agx::project<agx::DOWN><<<sms, agx::THREADS, sizeof(agx::room<agx::DOWN>), st>>>(
        {span, books + 2 * agx::BOOK, units + 2, features, feature_scale, sorted, spread, n, (const float *)weights->ptr,
         down, (float *)(down + (uint64_t)pairs * agx::HIDDEN)});
    return cuda_ok(cudaGetLastError(), "Agnes experts");
}

static uint64_t agnes_value(ds4_agnes_form form) { return form == DS4_AGNES_F32 ? sizeof(float) : sizeof(__nv_bfloat16); }

extern "C" int ds4_gpu_agnes_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *shared,
                                 const ds4_gpu_tensor *gate, ds4_agnes_form form, uint32_t tokens) {
    enum { THREADS = 128 };
    const uint64_t bytes = (uint64_t)tokens * agx::HIDDEN * agnes_value(form);
    if (!tokens || out->bytes < bytes || shared->bytes < bytes || gate->bytes < (uint64_t)tokens * sizeof(float) ||
        rows->bytes < (uint64_t)tokens * DS4_AGNES_ROWS_BYTES) {
        return 0;
    }
    const uint8_t *down = (const uint8_t *)rows->ptr;
    const float *scale = (const float *)(down + (uint64_t)tokens * agx::USED * agx::HIDDEN), *open = (const float *)gate->ptr;
    const dim3 grid(agx::HIDDEN / 4 / THREADS, tokens);
    if (form == DS4_AGNES_F32) {
        agx::sum<<<grid, THREADS, 0, ds4_current_stream()>>>((float *)out->ptr, down, scale, (const float *)shared->ptr, open);
    } else {
        agx::sum<<<grid, THREADS, 0, ds4_current_stream()>>>((__nv_bfloat16 *)out->ptr, down, scale, (const __nv_bfloat16 *)shared->ptr, open);
    }
    return cuda_ok(cudaGetLastError(), "Agnes expert sum");
}
static_assert(DS4_AGNES_ROWS_BYTES == agx::USED * (agx::HIDDEN + agx::shape<agx::DOWN>::TILES * sizeof(float)));

// Dense matrices (cuda/agnes_dense.cuh).

static bool agnes_tiled(uint32_t in, uint32_t out) { return in && out && in % agn::GROUP == 0 && out % agn::ROWS == 0; }

static uint8_t *agnes_dense(const void *map, const ds4_agnes_matrix *w) {
    return agnes_tiled(w->in, w->out)
               ? (uint8_t *)cuda_model_range_ptr(map, w->offset, agn::packed_bytes(w->in, w->out), "Agnes dense matrix")
               : nullptr;
}

extern "C" int ds4_gpu_agnes_pack_dense(const void *map, uint64_t size, const ds4_agnes_matrix *w) {
    constexpr uint64_t ASIDE = 64ull << 20, MARK = 0x31386b6361706761ull;
    const uint64_t raw_tile = (uint64_t)agn::ROWS * (w->in / agn::BLOCK) * agn::BLOCK_BYTES, tile = agn::tile_bytes(w->in);
    const uint32_t tiles = w->out / agn::ROWS, part = (uint32_t)std::max<uint64_t>(1, ASIDE / std::max<uint64_t>(1, raw_tile));
    uint8_t *at = agnes_dense(map, w);
    const uint8_t *file = (const uint8_t *)map;
    if (!at || (uintptr_t)at % sizeof(uint4) || (at >= file && at < file + size)) {
        fprintf(stderr, "ds4: Agnes matrices need a device copy\n");
        return 0;
    }
    // Tiles shrink, so the end of the raw matrix is free for a mark.
    uint8_t *mark_at = at + tiles * raw_tile - sizeof(MARK);
    uint64_t mark = 0;
    if (!cuda_ok(cudaMemcpy(&mark, mark_at, sizeof(mark), cudaMemcpyDeviceToHost), "Agnes dense mark")) {
        return 0;
    }
    if (mark == MARK) {
        return 1;
    }
    uint8_t *aside = nullptr;
    if (!cuda_ok(cudaMalloc(&aside, std::min(part, tiles) * raw_tile), "Agnes dense copy")) {
        return 0;
    }
    // A packed tile ends before the next raw one starts: parts go front to back.
    const cudaStream_t st = ds4_current_stream();
    for (uint32_t t = 0; t < tiles; t += part) {
        const uint32_t n = std::min(part, tiles - t);
        cudaMemcpyAsync(aside, at + t * raw_tile, n * raw_tile, cudaMemcpyDeviceToDevice, st);
        agn::pack<<<dim3(n, w->in / agn::GROUP), agn::ROWS, 0, st>>>(at + t * tile, aside, w->in);
    }
    const bool ok = cuda_ok(cudaMemcpyAsync(mark_at, &MARK, sizeof(MARK), cudaMemcpyHostToDevice, st), "Agnes dense pack") &&
                    cuda_ok(cudaStreamSynchronize(st), "Agnes dense pack");
    cudaFree(aside);
    return ok && cuda_ok(cudaGetLastError(), "Agnes dense pack");
}

extern "C" uint64_t ds4_agnes_codes_bytes(uint32_t in, uint32_t rows) { return agn::input_stages(in, rows) * sizeof(agn::stage); }

template <class ROWS_OF> static int agnes_encode(agn::stage *codes, ROWS_OF x, uint32_t in, uint32_t rows) {
    enum { BLOCKS = 192, THREADS = 256 };
    const uint32_t blocks = std::min<uint64_t>(BLOCKS, ((uint64_t)rows * ((in / agn::GROUP + 1) / 2) * 32 + THREADS - 1) / THREADS);
    agn::encode<<<blocks, THREADS, 0, ds4_current_stream()>>>(codes, x, in, rows);
    return cuda_ok(cudaGetLastError(), "Agnes dense input");
}

static int agnes_encode(agn::stage *codes, const ds4_gpu_tensor *x, ds4_agnes_form form, uint32_t in, uint32_t rows) {
    return form == DS4_AGNES_F32 ? agnes_encode(codes, (const float *)x->ptr, in, rows) : agnes_encode(codes, (const __nv_bfloat16 *)x->ptr, in, rows);
}

extern "C" int ds4_gpu_agnes_encode(ds4_gpu_tensor *codes, const ds4_gpu_tensor *x, ds4_agnes_form form, uint32_t in, uint32_t rows) {
    return rows && agnes_tiled(in, agn::ROWS) && codes->bytes >= ds4_agnes_codes_bytes(in, rows) &&
           x->bytes >= (uint64_t)rows * in * agnes_value(form) && agnes_encode((agn::stage *)codes->ptr, x, form, in, rows);
}

extern "C" int ds4_gpu_agnes_encode_glu(ds4_gpu_tensor *codes, const ds4_gpu_tensor *gate, const ds4_gpu_tensor *up, uint32_t in, uint32_t rows) {
    const uint64_t bytes = (uint64_t)rows * in * sizeof(__nv_bfloat16);
    const agn::glu x = {(const __nv_bfloat16 *)gate->ptr, (const __nv_bfloat16 *)up->ptr};
    return rows && agnes_tiled(in, agn::ROWS) && codes->bytes >= ds4_agnes_codes_bytes(in, rows) && gate->bytes >= bytes && up->bytes >= bytes &&
           agnes_encode((agn::stage *)codes->ptr, x, in, rows);
}

template <class OUT> static int agnes_project(OUT *out, const void *map, const ds4_agnes_matrix *w, const agn::stage *codes, uint32_t rows) {
    static const bool ready = cudaFuncSetAttribute(agn::project<OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(agn::room)) == cudaSuccess;
    const uint8_t *at = agnes_dense(map, w);
    if (!ready || !at) {
        return 0;
    }
    if (rows <= agn::FEW) {
        agn::narrow<<<w->out / agn::STRIP, agn::NARROW_WARPS * 32, 0, ds4_current_stream()>>>(out, at, codes, w->in, w->out, rows);
        return cuda_ok(cudaGetLastError(), "Agnes dense rows");
    }
    const uint32_t tokens = (rows + agn::TOKENS - 1) / agn::TOKENS, tiles = w->out / agn::ROWS;
    const agn::nesting nest = w->out >= rows ? agn::TOKENS_INSIDE : agn::ROWS_INSIDE;
    agn::project<OUT><<<(nest == agn::TOKENS_INSIDE ? dim3(tokens, tiles) : dim3(tiles, tokens)), agn::THREADS, sizeof(agn::room), ds4_current_stream()>>>(
        out, at, codes, w->in, w->out, rows, nest);
    return cuda_ok(cudaGetLastError(), "Agnes dense product");
}

extern "C" int ds4_gpu_agnes_project(ds4_gpu_tensor *out, ds4_agnes_form form, const void *map, const ds4_agnes_matrix *w,
                                     const ds4_gpu_tensor *codes, uint32_t rows) {
    if (!rows || out->bytes < (uint64_t)rows * w->out * agnes_value(form) || codes->bytes < ds4_agnes_codes_bytes(w->in, rows)) {
        return 0;
    }
    const agn::stage *x = (const agn::stage *)codes->ptr;
    return form == DS4_AGNES_F32 ? agnes_project((float *)out->ptr, map, w, x, rows) : agnes_project((__nv_bfloat16 *)out->ptr, map, w, x, rows);
}

extern "C" int ds4_gpu_agnes_matmul(ds4_gpu_tensor *out, const void *map, const ds4_agnes_matrix *w, const ds4_gpu_tensor *x, uint32_t rows) {
    if (!rows || !agnes_tiled(w->in, w->out) || out->bytes < (uint64_t)rows * w->out * sizeof(float) ||
        x->bytes < (uint64_t)rows * w->in * sizeof(float)) {
        return 0;
    }
    agn::stage *codes = (agn::stage *)cuda_tmp_alloc(ds4_agnes_codes_bytes(w->in, rows), "Agnes dense input");
    return codes && agnes_encode(codes, x, DS4_AGNES_F32, w->in, rows) && agnes_project((float *)out->ptr, map, w, codes, rows);
}

// Hyper-connections (cuda/agnes_hc.cuh).

extern "C" int ds4_gpu_agnes_hc(ds4_gpu_tensor *state, const ds4_gpu_tensor *f32, ds4_agnes_from from, const ds4_gpu_tensor *y,
                                ds4_gpu_tensor *injection, ds4_gpu_tensor *x, ds4_gpu_tensor *x16, const void *map,
                                const ds4_agnes_visit *w, uint32_t first, uint32_t rows, float eps) {
    using agh::bf16;
    using agh::cell;
    const uint64_t end = (uint64_t)first + rows, stream = (uint64_t)agh::DIM * sizeof(float);
    const uint64_t f32_row = from == DS4_AGNES_F32_ROW ? stream : agh::HC * stream;
    if (!rows || state->bytes < end * agh::WIDTH * sizeof(cell) || (from != DS4_AGNES_STATE && (!f32 || f32->bytes < end * f32_row)) ||
        (y && y->bytes < end * stream / 2) || injection->bytes < end * agh::HC * sizeof(float) || x->bytes < rows * stream || x16->bytes < rows * stream / 2) {
        return 0;
    }
    const auto matrix = [&](uint64_t offset, uint64_t values, uint64_t size) {
        return offset ? cuda_model_range_ptr(map, offset, values * size, "Agnes hyper-connection") : nullptr;
    };
    const uint64_t low_values = (uint64_t)agh::LOW * agh::WIDTH;
    const agh::weights m = {(const float *)matrix(w->norm, agh::WIDTH, sizeof(float)), (const bf16 *)matrix(w->down, low_values, sizeof(bf16)),
                            (const bf16 *)matrix(w->inject, agh::HC * agh::WIDTH, sizeof(bf16)), (const bf16 *)matrix(w->up, low_values, sizeof(bf16))};
    if (!m.norm || !m.down || !m.up || (w->inject && !m.out)) {
        return 0;
    }
    static const bool ready = [] {
        return cudaFuncSetAttribute(agh::fold<cell>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(agh::fold_room)) == cudaSuccess &&
               cudaFuncSetAttribute(agh::fold<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(agh::fold_room)) == cudaSuccess &&
               cudaFuncSetAttribute(agh::mix, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(agh::mix_room)) == cudaSuccess;
    }();
    const uint64_t products = (uint64_t)rows * agh::HC * agh::SUMS, scales = (uint64_t)rows * agh::HC;
    float *work = (float *)cuda_tmp_alloc((products + scales) * sizeof(float) + (uint64_t)rows * agh::LOW * sizeof(bf16), "Agnes hyper-connections");
    if (!ready || !work) {
        return 0;
    }
    bf16 *low = (bf16 *)(work + products + scales);
    cell *to = (cell *)state->ptr + (uint64_t)first * agh::WIDTH;
    float *inject = (float *)injection->ptr + (uint64_t)first * agh::HC;
    const bf16 *out = y ? (const bf16 *)y->ptr + (uint64_t)first * agh::DIM : nullptr;
    const cudaStream_t st = ds4_current_stream();
    const uint32_t tiles = (rows + agh::TOKENS - 1) / agh::TOKENS;
    if (from == DS4_AGNES_STATE) {
        agh::fold<cell><<<dim3(agh::HC, tiles), agh::THREADS, sizeof(agh::fold_room), st>>>(
            to, {to, agh::WIDTH, agh::DIM}, out, inject, m, work, work + products, rows, eps);
    } else {
        const float *at = (const float *)f32->ptr + first * (f32_row / sizeof(float));
        agh::fold<float><<<dim3(agh::HC, tiles), agh::THREADS, sizeof(agh::fold_room), st>>>(
            to, {at, (uint32_t)(f32_row / sizeof(float)), from == DS4_AGNES_F32_ROW ? 0u : (uint32_t)agh::DIM}, out, inject, m, work,
            work + products, rows, eps);
    }
    agh::squash<<<rows, agh::SUMS, 0, st>>>(low, inject, work);
    agh::mix<<<dim3(agh::DIM / agh::MIX_CHANNELS, tiles), agh::THREADS, sizeof(agh::mix_room), st>>>(
        (float *)x->ptr, (bf16 *)x16->ptr, to, low, work + products, m, rows);
    return cuda_ok(cudaGetLastError(), "Agnes hyper-connections");
}

extern "C" int ds4_gpu_agnes_unfold(ds4_gpu_tensor *out, const ds4_gpu_tensor *state, const ds4_gpu_tensor *y,
                                    const ds4_gpu_tensor *injection, uint32_t rows) {
    enum { THREADS = 256 };
    const uint64_t values = (uint64_t)rows * agh::WIDTH;
    if (!rows || out->bytes < values * sizeof(float) || state->bytes < values * sizeof(agh::cell) ||
        y->bytes < (uint64_t)rows * agh::DIM * sizeof(agh::bf16) || injection->bytes < (uint64_t)rows * agh::HC * sizeof(float)) {
        return 0;
    }
    agh::unfold<<<dim3(agh::WIDTH / 4 / THREADS, rows), THREADS, 0, ds4_current_stream()>>>(
        (float *)out->ptr, (const agh::cell *)state->ptr, (const agh::bf16 *)y->ptr, (const float *)injection->ptr);
    return cuda_ok(cudaGetLastError(), "Agnes streams");
}

// Gated DeltaNet (cuda/agnes_gdn.cuh).

extern "C" int ds4_gpu_agnes_gdn(ds4_gpu_tensor *codes, ds4_gpu_tensor *state, ds4_gpu_tensor *past, const ds4_gpu_tensor *qkv,
                                 const ds4_gpu_tensor *z, const ds4_gpu_tensor *b, const ds4_gpu_tensor *log_decay,
                                 const void *map, uint64_t conv, uint64_t norm, uint32_t rows, float eps) {
    enum { KEEP_THREADS = 256 };
    using agd::bf16;
    const uint64_t taps = (uint64_t)agd::QKV * agd::TAPS, gates = (uint64_t)rows * agd::HEADS * sizeof(float);
    if (!rows || codes->bytes < ds4_agnes_codes_bytes(agd::OUT, rows) || qkv->bytes < (uint64_t)rows * agd::QKV * sizeof(bf16) ||
        z->bytes < (uint64_t)rows * agd::OUT * sizeof(bf16) || b->bytes < gates || log_decay->bytes < gates ||
        past->bytes < taps * sizeof(float) || state->bytes < (uint64_t)agd::HEADS * agd::KEYS * agd::COLS * sizeof(float)) {
        return 0;
    }
    const agd::input in = {(const bf16 *)qkv->ptr, (const bf16 *)z->ptr, (const float *)b->ptr, (const float *)log_decay->ptr,
                           (const bf16 *)cuda_model_range_ptr(map, conv, taps * sizeof(bf16), "Agnes convolution"),
                           (const float *)past->ptr,
                           (const float *)cuda_model_range_ptr(map, norm, agd::COLS * sizeof(float), "Agnes output norm")};
    static const bool ready = cudaFuncSetAttribute(agd::run, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(agd::room)) == cudaSuccess;
    if (!ready || !in.conv || !in.norm) {
        return 0;
    }
    const cudaStream_t st = ds4_current_stream();
    agd::run<<<agd::HEADS, agd::THREADS, sizeof(agd::room), st>>>((agn::stage *)codes->ptr, (float *)state->ptr, in, rows, eps);
    agd::keep<<<agd::QKV / KEEP_THREADS, KEEP_THREADS, 0, st>>>((float *)past->ptr, in.qkv, rows);
    return cuda_ok(cudaGetLastError(), "Agnes Gated DeltaNet");
}
