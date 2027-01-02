// Agnes-3.1-Pro on the Qwen4Exp graph: FP8 K/V rows and HSS4 version 3 experts.
#include "ds4_agnes.h"
#include "cuda/agnes_attn.cuh"
#include "cuda/agnes_experts.cuh"
#include "cuda/agnes_gdn.cuh"
#include "cuda/agnes_hc.cuh"
#include "cuda/agnes_draft.cuh"

enum { AGNES_HEADS = 24, AGNES_KV_HEADS = 2, AGNES_HEAD_DIM = 256, AGNES_KV_DIM = AGNES_KV_HEADS * AGNES_HEAD_DIM };

static bool agnes_kv_bound(const ds4_agnes_history *h) {
    return h && h->k && h->v && h->exps && h->k->bytes >= (uint64_t)h->cap * AGNES_KV_DIM &&
           h->v->bytes >= (uint64_t)h->cap * AGNES_KV_DIM &&
           h->exps->bytes >= (uint64_t)h->cap * 2 * AGNES_KV_HEADS;
}

extern "C" int ds4_gpu_agnes_store_kv(const ds4_agnes_history *h, const ds4_gpu_tensor *key, const ds4_gpu_tensor *value,
                                      uint32_t rows, uint32_t pos0) {
    const uint64_t bytes = (uint64_t)rows * AGNES_KV_DIM * sizeof(float);
    if (!rows || !agnes_kv_bound(h) || pos0 > h->cap || rows > h->cap - pos0 || key->bytes < bytes ||
        value->bytes < bytes) {
        return 0;
    }
    qsa_store_fp8_kernel<<<dim3(AGNES_KV_HEADS, rows), AGNES_HEAD_DIM, 0, ds4_current_stream()>>>(
        (uint8_t *)h->k->ptr, (uint8_t *)h->v->ptr, (int8_t *)h->exps->ptr, (const float *)key->ptr,
        (const float *)value->ptr, pos0);
    return cuda_ok(cudaGetLastError(), "Agnes K/V store");
}

extern "C" int ds4_gpu_agnes_attention(ds4_gpu_tensor *out, ds4_gpu_tensor *scores, const ds4_gpu_tensor *query,
                                       const ds4_gpu_tensor *gate, const ds4_agnes_history *h,
                                       const ds4_gpu_tensor *selected, const ds4_gpu_tensor *counts, uint32_t rows,
                                       uint32_t selected_cap) {
    const uint64_t bytes = (uint64_t)rows * AGNES_HEADS * AGNES_HEAD_DIM * sizeof(float);
    const bool scored = !qsa_fused_applies(rows, AGNES_HEADS, AGNES_KV_HEADS, AGNES_HEAD_DIM);
    if (!rows || !selected_cap || !agnes_kv_bound(h) || out->bytes < bytes || query->bytes < bytes ||
        gate->bytes < bytes || selected->bytes < (uint64_t)rows * selected_cap * sizeof(int32_t) ||
        counts->bytes < (uint64_t)rows * sizeof(uint32_t) ||
        (scored && scores->bytes < (uint64_t)rows * AGNES_HEADS * selected_cap * sizeof(float))) {
        return 0;
    }
    const int8_t *exps = (const int8_t *)h->exps->ptr;
    const int rc = qsa_attention_gqa12(out, scores, query, gate, qsa_rows_fp8{(const uint8_t *)h->k->ptr, exps},
                                       qsa_rows_fp8{(const uint8_t *)h->v->ptr, exps + AGNES_KV_HEADS}, selected, counts,
                                       rows, selected_cap, h->cap);
    if (rc < 0) { fprintf(stderr, "ds4: attention over FP8 K/V rows has no reduce without the split scratch\n"); }
    return rc == 1;
}

// Sparse attention (cuda/agnes_index.cuh, cuda/agnes_attn.cuh).

extern "C" int ds4_gpu_agnes_open(const ds4_agnes_history *h, const ds4_gpu_tensor *index, const ds4_agnes_run *run) {
    const uint32_t end = run->pos0 + run->rows, complete = end / agi::POOL * agi::POOL;
    const uint64_t row = agi::COLUMNS * sizeof(agi::bf16);
    if (!h->open || h->open->bytes < (uint64_t)agi::POOL * agi::DIM * sizeof(float) || index->bytes < (run->first + (uint64_t)run->rows) * row) {
        return 0;
    }
    if (end == complete) {
        return 1;
    }
    agi::keep<<<agi::POOL - 1, agi::DIM, 0, ds4_current_stream()>>>((float *)h->open->ptr, (const agi::bf16 *)index->ptr + (uint64_t)run->first * agi::COLUMNS,
                                                                   run->pos0, std::max(run->pos0, complete), end);
    return cuda_ok(cudaGetLastError(), "Agnes open block");
}

extern "C" int ds4_gpu_agnes_attend(ds4_gpu_tensor *codes, const ds4_agnes_history *h, const ds4_agnes_projections *p,
                                    const void *map, const ds4_agnes_norms *w, const ds4_agnes_rope *rope,
                                    const ds4_agnes_run *run, float eps, ds4_agnes_state then) {
#ifdef DS4_CUDA_HAVE_MXF4
    using agi::bf16;
    enum : uint32_t { ROTARY = 64, POOL_THREADS = 256 };
    constexpr uint64_t INDEX_WORK = 32ull << 20;  // more saves no time at any length
    const uint32_t rows = run->rows, pos0 = run->pos0, end = pos0 + rows, first_block = pos0 / agi::POOL, blocks = end / agi::POOL;
    const uint64_t first = run->first, held = first + rows;
    if (!rows || !agnes_kv_bound(h) || pos0 > h->cap || rows > h->cap - pos0 || !h->keys || !h->scales || !h->open ||
        h->keys->bytes < (uint64_t)blocks * agi::DIM || h->scales->bytes < (uint64_t)blocks * sizeof(float) ||
        h->open->bytes < (uint64_t)agi::POOL * agi::DIM * sizeof(float) ||
        p->index->bytes < held * agi::COLUMNS * sizeof(bf16) || p->q->bytes < held * 2 * aga::OUT * sizeof(bf16) ||
        p->k->bytes < held * AGNES_KV_DIM * sizeof(bf16) || p->v->bytes < held * AGNES_KV_DIM * sizeof(bf16) ||
        codes->bytes < ds4_agnes_codes_bytes(aga::OUT, (uint32_t)held) ||
        (rope->axes && rope->axes->bytes < (uint64_t)end * 3 * sizeof(int32_t))) {
        return 0;
    }
    qwen4exp_rope_freqs freqs;
    if (!qwen4exp_rope_freqs_init(&freqs, ROTARY, rope->base, rope->factor, rope->orig)) {
        return 0;
    }
    agi::places turn = {rope->axes ? (const int32_t *)rope->axes->ptr : nullptr, {}, freqs.attn_factor};
    memcpy(turn.inv_freq, freqs.inv_freq, sizeof(turn.inv_freq));
    const auto norm = [&](uint64_t offset, uint32_t values) {
        return (const float *)cuda_model_range_ptr(map, offset, values * sizeof(float), "Agnes attention norm");
    };
    const float *index_q = norm(w->index_q, agi::DIM), *index_k = norm(w->index_k, agi::DIM), *q_norm = norm(w->q, aga::DIM), *k_norm = norm(w->k, aga::DIM);
    const bool few = rows <= aga::FEW, picked = blocks > agi::TOP;
    const uint64_t query_bytes = (uint64_t)rows * agi::HEADS * agi::DIM, pick_bytes = picked ? (uint64_t)rows * agi::TOP * sizeof(int32_t) : 0;
    const uint64_t work_bytes = std::max<uint64_t>(picked ? INDEX_WORK : 0, few ? rows * sizeof(aga::found) * aga::KV * aga::PARTS : 0);
    int8_t *queries = (int8_t *)cuda_tmp_alloc(query_bytes + pick_bytes + work_bytes, "Agnes sparse attention");
    if (!index_q || !index_k || !q_norm || !k_norm || !queries) {
        return 0;
    }
    int32_t *picks = picked ? (int32_t *)(queries + query_bytes) : nullptr;
    void *work = queries + query_bytes + pick_bytes;

    const cudaStream_t st = ds4_current_stream();
    const bf16 *index = (const bf16 *)p->index->ptr + first * agi::COLUMNS;
    if (blocks > first_block) {
        agi::pool<<<(blocks - first_block + POOL_THREADS / 32 - 1) / (POOL_THREADS / 32), POOL_THREADS, 0, st>>>(
            (int8_t *)h->keys->ptr, (float *)h->scales->ptr, (const float *)h->open->ptr, index, index_k, turn, pos0, blocks - first_block, eps);
    }
    if (then == DS4_AGNES_ADVANCE && !ds4_gpu_agnes_open(h, p->index, run)) {
        return 0;
    }
    const aga::cache rows_of = {(uint8_t *)h->k->ptr, (uint8_t *)h->v->ptr, (int8_t *)h->exps->ptr};
    aga::store<<<rows, 2 * aga::KV * 32, 0, st>>>(
        rows_of, (const bf16 *)p->k->ptr + first * AGNES_KV_DIM, (const bf16 *)p->v->ptr + first * AGNES_KV_DIM, k_norm, turn, pos0, eps);

    if (picked) {
        agi::queries<<<rows, agi::HEADS * 32, 0, st>>>(queries, index, index_q, turn, pos0, eps);
        if (!agi::run(picks, work, INDEX_WORK, {queries, rows, pos0}, {(const int8_t *)h->keys->ptr, (const float *)h->scales->ptr, blocks}, (uint32_t)g_cuda_sm_count, st)) {
            return 0;
        }
    }
    const aga::asked asked = {(const bf16 *)p->q->ptr + first * 2 * aga::OUT, q_norm, turn, rows, pos0, run->first, eps, picks};
    agn::stage *out = (agn::stage *)codes->ptr;
    if (few) {
        aga::found *parts = (aga::found *)work;
        aga::attend_part<<<rows * aga::KV * ((aga::PARTS + aga::PART_WARPS - 1) / aga::PART_WARPS), aga::PART_WARPS * 32, 0, st>>>(parts, asked, rows_of);
        aga::join<<<rows * aga::KV * aga::HEADS, aga::JOIN_WARPS * 32, 0, st>>>(out, parts, asked);
    } else {
        aga::attend<<<(rows * aga::KV + aga::WARPS - 1) / aga::WARPS, aga::WARPS * 32, 0, st>>>(out, asked, rows_of);
    }
    return cuda_ok(cudaGetLastError(), "Agnes sparse attention");
#else
    (void)codes, (void)h, (void)p, (void)map, (void)w, (void)rope, (void)run, (void)eps, (void)then;
    return 0;                                     // ds4_gpu_agnes_pack_visit refused the model
#endif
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

// The device copy that packing rewrites: this process's, not the file nor a weight server's.
static uint8_t *agnes_own_copy(const void *map, uint64_t size, uint64_t offset, uint64_t bytes, const char *what) {
    uint8_t *at = (uint8_t *)cuda_model_range_ptr(map, offset, bytes, what);
    const uint8_t *file = (const uint8_t *)map;
    bool own = at && (uintptr_t)at % sizeof(uint4) == 0 && (at < file || at >= file + size);
    for (const cuda_model_range &r : g_model_ranges) {
        const uint8_t *from = (const uint8_t *)r.device_ptr;
        own = own && !((r.imported_ipc || r.imported_vmm) && at >= from && at < from + r.bytes);
    }
    if (!own) { fprintf(stderr, "ds4: %s need a device copy of this process's own\n", what); }
    return own ? at : nullptr;
}

extern "C" int ds4_gpu_agnes_pack(const void *map, uint64_t size, uint64_t offset, uint64_t bytes) {
    enum { PART = 32 };  // experts copied aside at a time
    // The release pads the last matrix: a mark there tells packed records from planes.
    constexpr uint64_t MARK_AT = 2ull * agx::MATRIX + agx::shape<agx::DOWN>::AT_RES +
                                 (uint64_t)agx::HIDDEN * agx::shape<agx::DOWN>::RES_ROW;
    constexpr uint64_t MARK = 0x31306b6361706761ull;
    uint8_t *span = agnes_own_copy(map, size, offset, bytes, "Agnes experts");
    if (!span) { return 0; }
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

// Features and their order, between gate and up and down.
struct agnes_expert_work {
    uint64_t pairs, batches, features, words;
    explicit agnes_expert_work(uint32_t tokens)
        : pairs((uint64_t)tokens * agx::USED), batches(pairs / agx::COLS + agx::EXPERTS),
          features((tokens <= agn::FEW ? pairs : batches) * agx::shape<agx::GLU>::TILES), words(pairs + 3 * agx::EXPERTS + 2) {}
    uint64_t bytes() const { return features * sizeof(agx::feature) + batches * sizeof(agx::batch) + words * sizeof(uint32_t); }
};

static int agnes_experts(ds4_gpu_tensor *rows, const agn::stage *tiles, const ds4_gpu_tensor *ids, const void *map,
                         const ds4_agnes_experts *w, uint32_t tokens, void *scratch) {
    using glu = agx::shape<agx::GLU>;
    using down = agx::shape<agx::DOWN>;
    const agnes_expert_work work(tokens);
    const uint64_t pairs = work.pairs;
    const uint8_t *span = (const uint8_t *)cuda_model_range_ptr(map, w->offset, w->bytes, "Agnes experts");
    if (!tokens || !scratch || !span || !w->books || w->books->bytes < (3 * agx::BOOK + 3) * sizeof(uint32_t) ||
        rows->bytes < (uint64_t)tokens * DS4_AGNES_ROWS_BYTES || ids->bytes < pairs * sizeof(int32_t)) {
        fprintf(stderr, "ds4: Agnes expert span, books or rows are not bound\n");
        return 0;
    }
    const uint32_t *books = (const uint32_t *)w->books->ptr, *route = (const uint32_t *)ids->ptr;
    const float *units = (const float *)(books + 3 * agx::BOOK);
    uint8_t *to = (uint8_t *)rows->ptr, *to_scale = to + pairs * agx::HIDDEN;
    agx::feature *features = (agx::feature *)scratch;
    agx::batch *batches = (agx::batch *)(features + work.features);
    uint32_t *sorted = (uint32_t *)(batches + work.batches), *count = sorted + pairs;
    uint32_t *bounds = count + agx::EXPERTS, *cursor = bounds + agx::EXPERTS + 1, *n = cursor + agx::EXPERTS;
    const cudaStream_t st = ds4_current_stream();

    if (tokens <= agn::FEW) {
        agx::few<agx::GLU><<<pairs * glu::TILES, agx::SUMS * 32, 0, st>>>(
            {span, books, units, tiles, route, nullptr, nullptr, features, nullptr, nullptr});
        agx::few<agx::DOWN><<<pairs * down::TILES, agx::SUMS * 32, 0, st>>>(
            {span, books + 2 * agx::BOOK, units + 2, nullptr, route, nullptr, nullptr, features, to, to_scale});
        return cuda_ok(cudaGetLastError(), "Agnes experts of a few rows");
    }

    static const bool ready = [] {
        return cudaFuncSetAttribute(agx::project<agx::GLU>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sizeof(agx::room<agx::GLU>)) == cudaSuccess &&
               cudaFuncSetAttribute(agx::project<agx::DOWN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sizeof(agx::room<agx::DOWN>)) == cudaSuccess;
    }();
    if (!ready || cudaMemsetAsync(count, 0, agx::EXPERTS * 4, st) != cudaSuccess) {
        return 0;
    }
    const int32_t *expert = (const int32_t *)route;
    hy4m_count<<<(pairs + 255) / 256, 256, 0, st>>>(count, expert, (uint32_t)pairs);
    hy4m_scan<<<1, agx::EXPERTS, 0, st>>>(bounds, cursor, count, agx::EXPERTS);
    hy4m_scatter<<<(pairs + 255) / 256, 256, 0, st>>>(sorted, cursor, expert, (uint32_t)pairs);
    agx::split<<<1, agx::EXPERTS, 0, st>>>(batches, n, bounds);
    agx::project<agx::GLU><<<g_cuda_sm_count, agx::THREADS, sizeof(agx::room<agx::GLU>), st>>>(
        {span, books, units, tiles, sorted, batches, n, features, nullptr, nullptr});
    agx::project<agx::DOWN><<<g_cuda_sm_count, agx::THREADS, sizeof(agx::room<agx::DOWN>), st>>>(
        {span, books + 2 * agx::BOOK, units + 2, nullptr, sorted, batches, n, features, to, to_scale});
    return cuda_ok(cudaGetLastError(), "Agnes experts");
}

extern "C" int ds4_gpu_agnes_experts(ds4_gpu_tensor *rows, const ds4_gpu_tensor *codes, const ds4_gpu_tensor *ids,
                                     const void *map, const ds4_agnes_experts *w, uint32_t tokens) {
    return codes->bytes >= ds4_agnes_codes_bytes(agx::HIDDEN, tokens) &&
           agnes_experts(rows, (const agn::stage *)codes->ptr, ids, map, w, tokens,
                         cuda_tmp_alloc(agnes_expert_work(tokens).bytes(), "Agnes experts"));
}

static uint64_t agnes_value(ds4_agnes_form form) { return form == DS4_AGNES_F32 ? sizeof(float) : sizeof(__nv_bfloat16); }

template <class T> static int agnes_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *weights,
                                        const ds4_gpu_tensor *shared, agx::gate gate, uint32_t tokens) {
    const uint64_t bytes = (uint64_t)tokens * agx::HIDDEN * sizeof(T), pairs = (uint64_t)tokens * agx::USED;
    if (!tokens || out->bytes < bytes || shared->bytes < bytes || rows->bytes < (uint64_t)tokens * DS4_AGNES_ROWS_BYTES ||
        weights->bytes < pairs * sizeof(float)) {
        return 0;
    }
    const uint8_t *down = (const uint8_t *)rows->ptr;
    agx::sum<<<tokens, agx::SUM_WARPS * 32, 0, ds4_current_stream()>>>(
        (T *)out->ptr, down, down + pairs * agx::HIDDEN, (const float *)weights->ptr, (const T *)shared->ptr, gate);
    return cuda_ok(cudaGetLastError(), "Agnes expert sum");
}
extern "C" int ds4_gpu_agnes_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *shared,
                                 const ds4_gpu_tensor *x, const void *map, uint64_t gate, uint32_t tokens) {
    using bf16 = __nv_bfloat16;
    const bf16 *w = (const bf16 *)cuda_model_range_ptr(map, gate, agx::HIDDEN * sizeof(bf16), "Agnes shared-expert gate");
    return w && x->bytes >= (uint64_t)tokens * agx::HIDDEN * sizeof(bf16) && agnes_sum<bf16>(out, rows, weights, shared, {(const bf16 *)x->ptr, w, nullptr}, tokens);
}
extern "C" int ds4_gpu_agnes_moe_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *rows, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *shared,
                                     const ds4_gpu_tensor *logit, uint32_t tokens) {
    return logit->bytes >= tokens * sizeof(float) && agnes_sum<float>(out, rows, weights, shared, {nullptr, nullptr, (const float *)logit->ptr}, tokens);
}
static_assert(DS4_AGNES_ROWS_BYTES == agx::USED * (agx::HIDDEN + agx::SCALES));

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
    uint8_t *at = agnes_tiled(w->in, w->out) ? agnes_own_copy(map, size, w->offset, tiles * raw_tile, "Agnes matrices") : nullptr;
    if (!at) { return 0; }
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

template <class OUT> static int agnes_project(const ds4_agnes_product *p, uint32_t n, const void *map, const agn::stage *codes, uint32_t rows) {
    constexpr uint32_t IN_L2 = 10u << 20;         // codes that every tile of weights finds there: 24 MiB in all
    static const bool ready = cudaFuncSetAttribute(agn::project<OUT>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(agn::room)) == cudaSuccess;
    const uint32_t in = p->w.in;
    agn::products<OUT> list = {};
    for (uint32_t i = 0; i < n; i++) {
        const uint8_t *at = agnes_dense(map, &p[i].w);
        if (!ready || !at || p[i].w.in != in || p[i].out->bytes < (uint64_t)rows * p[i].w.out * sizeof(OUT)) {
            return 0;
        }
        list.of[i] = {(OUT *)p[i].out->ptr, at, p[i].w.out};
    }
    if (rows <= agn::FEW) {
        agn::narrow<<<list.strips(), agn::NARROW_WARPS * 32, 0, ds4_current_stream()>>>(list, codes, in, rows);
        return cuda_ok(cudaGetLastError(), "Agnes dense rows");
    }
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t out = p[i].w.out, tiles = out / agn::ROWS;
        const agn::nesting nest = out >= rows ? agn::TOKENS_INSIDE : agn::ROWS_INSIDE;
        const uint32_t most = nest == agn::TOKENS_INSIDE ? IN_L2 / in / agn::TOKENS * agn::TOKENS : rows;
        for (uint32_t t = 0; t < rows; t += most) {
            const uint32_t part = std::min(most, rows - t), tokens = (part + agn::TOKENS - 1) / agn::TOKENS;
            agn::project<OUT><<<(nest == agn::TOKENS_INSIDE ? dim3(tokens, tiles) : dim3(tiles, tokens)), agn::THREADS, sizeof(agn::room), ds4_current_stream()>>>(
                list.of[i].y + (uint64_t)t * out, list.of[i].w, codes + agn::input_stages(in, t), in, out, part, nest);
        }
    }
    return cuda_ok(cudaGetLastError(), "Agnes dense product");
}

static_assert((uint32_t)DS4_AGNES_PRODUCTS == agn::MATRICES && (uint32_t)DS4_AGNES_FEW == agn::FEW);
extern "C" int ds4_gpu_agnes_project(const ds4_agnes_product *p, uint32_t n, ds4_agnes_form form, const void *map,
                                     const ds4_gpu_tensor *codes, uint32_t rows) {
    if (!rows || !n || n > DS4_AGNES_PRODUCTS || codes->bytes < ds4_agnes_codes_bytes(p->w.in, rows)) {
        return 0;
    }
    const agn::stage *x = (const agn::stage *)codes->ptr;
    return form == DS4_AGNES_F32 ? agnes_project<float>(p, n, map, x, rows) : agnes_project<__nv_bfloat16>(p, n, map, x, rows);
}

extern "C" int ds4_gpu_agnes_project_bf16(const ds4_agnes_product *p, const void *map, const ds4_gpu_tensor *x, uint32_t rows) {
    using bf16 = __nv_bfloat16;
    const uint32_t in = p->w.in, out = p->w.out, threads = in / agn::COLUMNS;
    const bf16 *w = (const bf16 *)cuda_model_range_ptr(map, p->w.offset, (uint64_t)in * out * sizeof(bf16), "Agnes BF16 matrix");
    if (!w || !rows || rows > agn::FEW || in % (32 * agn::COLUMNS) || threads > 1024 || out % agn::LINES ||
        x->bytes < (uint64_t)rows * in * sizeof(bf16) || p->out->bytes < (uint64_t)rows * out * sizeof(float)) {
        return 0;
    }
    agn::narrow_bf16<<<out / agn::LINES, threads, threads / 32 * rows * agn::LINES * sizeof(float), ds4_current_stream()>>>(
        (float *)p->out->ptr, w, (const bf16 *)x->ptr, in, out, rows);
    return cuda_ok(cudaGetLastError(), "Agnes BF16 rows");
}

extern "C" int ds4_gpu_agnes_matmul(ds4_gpu_tensor *out, const void *map, const ds4_agnes_matrix *w, const ds4_gpu_tensor *x, uint32_t rows) {
    if (!rows || !agnes_tiled(w->in, w->out) || x->bytes < (uint64_t)rows * w->in * sizeof(float)) {
        return 0;
    }
    const ds4_agnes_product p = {out, *w};
    agn::stage *codes = (agn::stage *)cuda_tmp_alloc(ds4_agnes_codes_bytes(w->in, rows), "Agnes dense input");
    return codes && agnes_encode(codes, x, DS4_AGNES_F32, w->in, rows) && agnes_project<float>(&p, 1, map, codes, rows);
}

extern "C" int ds4_gpu_agnes_moe(ds4_gpu_tensor *rows, const ds4_gpu_tensor *x, const ds4_gpu_tensor *ids, const void *map,
                                 const ds4_agnes_experts *w, uint32_t tokens) {
    const uint64_t code_bytes = ds4_agnes_codes_bytes(agx::HIDDEN, tokens);
    uint8_t *codes = (uint8_t *)cuda_tmp_alloc(code_bytes + agnes_expert_work(tokens).bytes(), "Agnes experts");
    return codes && x->bytes >= (uint64_t)tokens * agx::HIDDEN * sizeof(float) &&
           agnes_encode((agn::stage *)codes, x, DS4_AGNES_F32, agx::HIDDEN, tokens) &&
           agnes_experts(rows, (const agn::stage *)codes, ids, map, w, tokens, codes + code_bytes);
}

// Hyper-connections (cuda/agnes_hc.cuh).

extern "C" uint64_t ds4_agnes_visit_bytes(void) { return sizeof(agh::weights); }
static_assert(sizeof(agh::cell) * agh::WIDTH == 20480 && agh::PART == 512 && agn::TOKENS == 256 && sizeof(agn::stage) == 16896, "as ds4_agnes.h counts");

extern "C" int ds4_gpu_agnes_pack_visit(ds4_gpu_tensor *visit, const void *norm, const void *down, const void *inject, const void *up) {
#ifndef DS4_CUDA_HAVE_MXF4
    fprintf(stderr, "ds4: Agnes's graph needs a build for the GB10: make cuda-spark\n");
    return 0;
#endif
    using agh::bf16;
    constexpr uint64_t NORM = agh::WIDTH * sizeof(float), LOW = (uint64_t)agh::LOW * agh::WIDTH * sizeof(bf16), OUT = (uint64_t)agh::HC * agh::WIDTH * sizeof(bf16);
    uint8_t *aside = (uint8_t *)cuda_tmp_alloc(NORM + 2 * LOW + OUT, "Agnes hyper-connection copy");
    if (!aside || visit->bytes < sizeof(agh::weights) || !norm || !down || !up) {
        return 0;
    }
    const auto copy = [](uint8_t *to, const void *from, uint64_t bytes) { return !from || cuda_ok(cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice), "Agnes hyper-connection copy"); };
    uint8_t *to_down = aside + NORM, *to_up = to_down + LOW, *to_out = to_up + LOW;
    if (!copy(aside, norm, NORM) || !copy(to_down, down, LOW) || !copy(to_up, up, LOW) || !copy(to_out, inject, OUT)) {
        return 0;
    }
    agh::weights *to = (agh::weights *)visit->ptr;
    const cudaStream_t st = ds4_current_stream();
    agh::pack_down<<<agh::HC * agh::SPANS, agh::SUMS, 0, st>>>(to, (const bf16 *)to_down, inject ? (const bf16 *)to_out : nullptr, (const float *)aside);
    agh::pack_up<<<dim3(agh::CHANNEL_GROUPS, agh::LOW_SPANS), agh::UPS, 0, st>>>(to, (const bf16 *)to_up, (const float *)aside);
    return cuda_ok(cudaStreamSynchronize(st), "Agnes hyper-connection pack") && cuda_ok(cudaGetLastError(), "Agnes hyper-connection pack");
}

extern "C" int ds4_gpu_agnes_stow(ds4_gpu_tensor *streams, const ds4_gpu_tensor *rows, ds4_agnes_streams kind, uint32_t first, uint32_t n) {
    enum { THREADS = 256 };
    const uint32_t row = kind == DS4_AGNES_ONE ? agh::DIM : agh::WIDTH, stream = kind == DS4_AGNES_ONE ? 0 : agh::DIM;
    if (!n || streams->bytes < ds4_agnes_streams_bytes(first + n) || rows->bytes < (uint64_t)n * row * sizeof(float)) {
        return 0;
    }
    agh::stow<<<dim3(agh::WIDTH / 4 / THREADS, n), THREADS, 0, ds4_current_stream()>>>((agh::cell *)streams->ptr, (const float *)rows->ptr, row, stream, first);
    return cuda_ok(cudaGetLastError(), "Agnes streams");
}

extern "C" int ds4_gpu_agnes_unfold(ds4_gpu_tensor *rows, ds4_gpu_tensor *streams, const ds4_gpu_tensor *y,
                                    const ds4_gpu_tensor *injection, uint32_t first, uint32_t n) {
    enum { THREADS = 256 };
    const uint64_t end = (uint64_t)first + n;
    if (!n || rows->bytes < (uint64_t)n * agh::WIDTH * sizeof(float) || streams->bytes < ds4_agnes_streams_bytes((uint32_t)end) ||
        y->bytes < end * agh::DIM * sizeof(agh::bf16) || injection->bytes < end * agh::HC * sizeof(float)) {
        return 0;
    }
    agh::unfold<<<dim3(agh::WIDTH / 4 / THREADS, n), THREADS, 0, ds4_current_stream()>>>(
        (float *)rows->ptr, (agh::cell *)streams->ptr, (const agh::bf16 *)y->ptr, (const float *)injection->ptr, first);
    return cuda_ok(cudaGetLastError(), "Agnes streams");
}

extern "C" int ds4_gpu_agnes_visit(ds4_gpu_tensor *streams, const ds4_gpu_tensor *y, ds4_gpu_tensor *injection, ds4_gpu_tensor *x,
                                   ds4_gpu_tensor *codes, const ds4_gpu_tensor *visit, uint32_t first, uint32_t rows, float eps) {
    using agh::bf16;
    const uint64_t end = (uint64_t)first + rows, row = agh::DIM * sizeof(bf16);
    const bool few = rows <= agh::FEW;
    if (!rows || (first && !few) || visit->bytes < sizeof(agh::weights) || streams->bytes < ds4_agnes_streams_bytes((uint32_t)end) ||
        (y && y->bytes < end * row) || injection->bytes < end * agh::HC * sizeof(float) || x->bytes < rows * row ||
        codes->bytes < ds4_agnes_codes_bytes(agh::DIM, rows)) {
        return 0;
    }
    agh::cell *state = (agh::cell *)streams->ptr;
    const agh::weights *w = (const agh::weights *)visit->ptr;
    const bf16 *out = y ? (const bf16 *)y->ptr : nullptr;
    float *inject = (float *)injection->ptr;
    const agh::input_of to = {(bf16 *)x->ptr, (agn::stage *)codes->ptr};
    const cudaStream_t st = ds4_current_stream();
    if (few) {
        agh::few_rows *held = (agh::few_rows *)cuda_tmp_alloc(sizeof(agh::few_rows), "Agnes hyper-connections");
        if (!held) {
            return 0;
        }
        agh::gather<<<dim3(agh::HC, rows), agh::GATHER_WARPS * 32, 0, st>>>(held, state, out, inject, first, eps);
        agh::reduce<<<agh::SUMS / agh::STRIP, agh::FEW_WARPS * 32, 0, st>>>(held, inject, w, first, rows);
        agh::blend<<<agh::CHANNEL_GROUPS, agh::FEW_WARPS * 32, 0, st>>>(to, held, state, w, first, rows);
        return cuda_ok(cudaGetLastError(), "Agnes hyper-connections of a few rows");
    }

    static const bool ready = cudaFuncSetAttribute(agh::fold, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(agh::fold_room)) == cudaSuccess &&
                              cudaFuncSetAttribute(agh::mix, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(agh::mix_room)) == cudaSuccess;
    constexpr uint64_t PRODUCTS = (uint64_t)agh::PART * agh::HC * agh::SUMS;
    float *products = (float *)cuda_tmp_alloc(PRODUCTS * sizeof(float) + agh::PART * sizeof(agh::low_row), "Agnes hyper-connections");
    if (!ready || !products) {
        return 0;
    }
    agh::low_row *low = (agh::low_row *)(products + PRODUCTS);
    for (uint32_t t = 0; t < rows; t += agh::PART) {
        const uint32_t n = std::min<uint32_t>(agh::PART, rows - t), tiles = (n + agh::TOKENS - 1) / agh::TOKENS;
        const uint32_t each = std::min<uint32_t>(agh::CHANNEL_GROUPS, ((uint32_t)g_cuda_sm_count + tiles - 1) / tiles);   // blocks a tile, one a SM
        agh::fold<<<dim3(agh::HC, tiles), agh::FOLD_THREADS, sizeof(agh::fold_room), st>>>(state, out, inject, w, products, t, n, eps);
        agh::squash<<<n, agh::SQUASH_THREADS, 0, st>>>(low, inject, products, t);
        agh::mix<<<dim3(each, tiles), agh::THREADS, sizeof(agh::mix_room), st>>>(to, state, low, w, t, n);
    }
    return cuda_ok(cudaGetLastError(), "Agnes hyper-connections");
}

// Gated DeltaNet (cuda/agnes_gdn.cuh).

extern "C" int ds4_gpu_agnes_controls(ds4_gpu_tensor *b, ds4_gpu_tensor *log_decay, const ds4_gpu_tensor *x, const void *map,
                                      const ds4_agnes_gates *w, uint32_t rows) {
    using agd::bf16;
    const uint64_t gates = (uint64_t)rows * agd::HEADS * sizeof(float), matrix = (uint64_t)agd::HEADS * agd::WIDTH * sizeof(bf16);
    const auto at = [&](uint64_t offset, uint64_t bytes) { return cuda_model_range_ptr(map, offset, bytes, "Agnes gates"); };
    const agd::gates g = {(const bf16 *)at(w->in_a, matrix), (const bf16 *)at(w->in_b, matrix),
                          (const float *)at(w->a_log, agd::HEADS * sizeof(float)), (const float *)at(w->dt_bias, agd::HEADS * sizeof(float))};
    if (!rows || rows > DS4_AGNES_FEW || b->bytes < gates || log_decay->bytes < gates || x->bytes < rows * agd::WIDTH * sizeof(bf16) ||
        !g.in_a || !g.in_b || !g.a_log || !g.bias) {
        return 0;
    }
    agd::controls<<<agd::GATE_BLOCKS, agd::GATE_WARPS * 32, 0, ds4_current_stream()>>>((float *)b->ptr, (float *)log_decay->ptr, (const bf16 *)x->ptr, g, rows);
    return cuda_ok(cudaGetLastError(), "Agnes gates");
}

enum { AGNES_KEEP_THREADS = 256 };
static_assert(+agd::BLOCKS == DS4_AGNES_LAYERS && +agd::TILE == DS4_AGNES_TILE);

template <class F> static bool agnes_gdn_room(F *kernel) {
    static const bool ready = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(agd::room)) == cudaSuccess;
    return ready;
}

extern "C" int ds4_gpu_agnes_gdn(ds4_gpu_tensor *codes, ds4_gpu_tensor *state, ds4_gpu_tensor *past, const ds4_gpu_tensor *qkv,
                                 const ds4_gpu_tensor *z, const ds4_gpu_tensor *b, const ds4_gpu_tensor *log_decay,
                                 const void *map, uint64_t conv, uint64_t norm, const ds4_agnes_run *run, float eps,
                                 ds4_agnes_state then) {
    using agd::bf16;
    const uint32_t rows = run->rows;
    const uint64_t first = run->first, end = first + rows, taps = (uint64_t)agd::QKV * agd::TAPS, gates = end * agd::HEADS * sizeof(float);
    if (!rows || codes->bytes < ds4_agnes_codes_bytes(agd::OUT, (uint32_t)end) || z->bytes < end * agd::OUT * sizeof(bf16) ||
        qkv->bytes < end * agd::QKV * sizeof(bf16) || b->bytes < gates || log_decay->bytes < gates ||
        past->bytes < taps * sizeof(float) || state->bytes < (uint64_t)agd::HEADS * agd::KEYS * agd::COLS * sizeof(float)) {
        return 0;
    }
    const agd::input in = {(const bf16 *)qkv->ptr + first * agd::QKV, (const bf16 *)z->ptr + first * agd::OUT,
                           (const float *)b->ptr + first * agd::HEADS, (const float *)log_decay->ptr + first * agd::HEADS,
                           (const bf16 *)cuda_model_range_ptr(map, conv, taps * sizeof(bf16), "Agnes convolution"),
                           (const float *)past->ptr,
                           (const float *)cuda_model_range_ptr(map, norm, agd::COLS * sizeof(float), "Agnes output norm")};
    if (!agnes_gdn_room(agd::run) || !in.conv || !in.norm) {
        return 0;
    }
    const cudaStream_t st = ds4_current_stream();
    agd::run<<<agd::HEADS, agd::THREADS, sizeof(agd::room), st>>>((agn::stage *)codes->ptr, then == DS4_AGNES_ADVANCE ? (float *)state->ptr : nullptr,
                                                              (const float *)state->ptr, in, run->first, rows, eps);
    if (then == DS4_AGNES_ADVANCE) { agd::keep<<<agd::QKV / AGNES_KEEP_THREADS, AGNES_KEEP_THREADS, 0, st>>>((float *)past->ptr, in.qkv, rows); }
    return cuda_ok(cudaGetLastError(), "Agnes Gated DeltaNet");
}

extern "C" int ds4_gpu_agnes_advance(const ds4_agnes_recurrence *blocks, uint32_t n, const void *map, uint32_t rows) {
    using agd::bf16;
    const uint64_t taps = (uint64_t)agd::QKV * agd::TAPS, gates = (uint64_t)rows * agd::HEADS * sizeof(float);
    agd::march all = {};
    if (!rows || !n || n > DS4_AGNES_LAYERS || !agnes_gdn_room(agd::advance)) {
        return 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        const ds4_agnes_recurrence &b = blocks[i];
        const bf16 *conv = (const bf16 *)cuda_model_range_ptr(map, b.conv, taps * sizeof(bf16), "Agnes convolution");
        if (!conv || b.qkv->bytes < (uint64_t)rows * agd::QKV * sizeof(bf16) || b.b->bytes < gates || b.log_decay->bytes < gates ||
            b.past->bytes < taps * sizeof(float) || b.state->bytes < (uint64_t)agd::HEADS * agd::KEYS * agd::COLS * sizeof(float)) {
            return 0;
        }
        all.of[i] = {(float *)b.state->ptr, (float *)b.past->ptr,
                     {(const bf16 *)b.qkv->ptr, nullptr, (const float *)b.b->ptr, (const float *)b.log_decay->ptr, conv, (const float *)b.past->ptr, nullptr}};
    }
    const cudaStream_t st = ds4_current_stream();
    agd::advance<<<dim3(agd::HEADS, n), agd::THREADS, sizeof(agd::room), st>>>(all, rows);
    agd::keep_all<<<dim3(agd::QKV / AGNES_KEEP_THREADS, n), AGNES_KEEP_THREADS, 0, st>>>(all, rows);
    return cuda_ok(cudaGetLastError(), "Agnes states");
}

// DFlash 2 drafting (cuda/agnes_draft.cuh).

namespace agf {
static_assert(+TAPS == DS4_AGNES_TAPS && +LAYERS == DS4_AGNES_DRAFT_LAYERS && +BLOCK == DS4_AGNES_DRAFT_ROWS &&
              +WINDOW == DS4_AGNES_DRAFT_WINDOW && +CAP == DS4_AGNES_DRAFT_CAP && +TOP == DS4_AGNES_DRAFT_TOP);
struct proposal {
    float h[BLOCK][DIM], x[BLOCK][DIM], o[BLOCK][DIM], dyn[BLOCK][MIX];
    bf16 q[BLOCK][OUT], kv[BLOCK][2 * KEYS], gate[BLOCK][FF], up[BLOCK][FF];
    agn::stage codes[FF / agn::STAGE];            // of the widest input: gate * up
};
static_assert(sizeof(proposal) == DS4_AGNES_DRAFT_ROOM);
}

static const float *agnes_draft_at(const ds4_agnes_drafter *w, uint64_t offset, uint32_t values) {
    return (const float *)cuda_model_range_ptr(w->map, offset, values * sizeof(float), "Agnes drafter");
}
static bool agnes_draft_norms(const ds4_agnes_drafter *w, agf::key_norms *to) {
    bool ok = true;
    for (uint32_t l = 0; l < agf::LAYERS; l++) { ok = (to->of[l] = agnes_draft_at(w, w->layer[l].k_norm, agf::HEAD)) && ok; }
    return ok;
}

extern "C" int ds4_gpu_agnes_tap(ds4_gpu_tensor *codes, ds4_gpu_tensor *streams, const ds4_gpu_tensor *y, const ds4_gpu_tensor *injection,
                                 uint32_t k, uint32_t first, uint32_t rows) {
    enum { THREADS = 128 };
    const uint64_t end = (uint64_t)first + rows;
    if (!rows || k >= agf::TAPS || codes->bytes < ds4_agnes_codes_bytes(agf::TAPS * agf::DIM, rows) || streams->bytes < ds4_agnes_streams_bytes((uint32_t)end) ||
        y->bytes < end * agf::DIM * sizeof(agf::bf16) || injection->bytes < end * agf::HC * sizeof(float)) {
        return 0;
    }
    agf::tap<<<dim3(agf::DIM / 4 / THREADS, rows), THREADS, 0, ds4_current_stream()>>>(
        (agn::stage *)codes->ptr, (agh::cell *)streams->ptr, (const agf::bf16 *)y->ptr, (const float *)injection->ptr, k, first);
    return cuda_ok(cudaGetLastError(), "Agnes drafter's tap");
}

extern "C" int ds4_gpu_agnes_draft_kv(ds4_gpu_tensor *kv, ds4_gpu_tensor *room, const ds4_gpu_tensor *codes, const ds4_agnes_drafter *w, uint32_t rows) {
    const float *norm = agnes_draft_at(w, w->context_norm, agf::DIM);
    ds4_gpu_tensor x = *room;
    if (!rows || !norm || room->bytes < ds4_agnes_draft_rows_room(rows)) {
        return 0;
    }
    agn::stage *settled = (agn::stage *)((float *)room->ptr + (uint64_t)rows * agf::DIM);
    const ds4_agnes_product context = {&x, w->context}, keys = {kv, w->kv};
    if (!ds4_gpu_agnes_project(&context, 1, DS4_AGNES_F32, w->map, codes, rows)) {
        return 0;
    }
    agf::context<<<rows, agf::ROW_WARPS * 32, 0, ds4_current_stream()>>>(settled, (const float *)x.ptr, norm);
    return cuda_ok(cudaGetLastError(), "Agnes drafter's context") && agnes_project<agf::bf16>(&keys, 1, w->map, settled, rows);
}

extern "C" int ds4_gpu_agnes_remember(ds4_gpu_tensor *ring, const ds4_gpu_tensor *kv, const ds4_agnes_drafter *w, const ds4_agnes_run *run) {
    agf::key_norms norms;
    const uint64_t row = ds4_agnes_draft_kv_bytes(1);
    if (!run->rows || ring->bytes < ds4_agnes_draft_kv_bytes(agf::CAP) || kv->bytes < (run->first + (uint64_t)run->rows) * row || !agnes_draft_norms(w, &norms)) {
        return 0;
    }
    agf::remember<<<dim3(agf::LAYERS, run->rows), 2 * agf::KEY_HEADS * 32, 0, ds4_current_stream()>>>(
        (__half *)ring->ptr, (const agf::bf16 *)((const uint8_t *)kv->ptr + run->first * row), norms, 0, agf::LAYERS, run->pos0);
    return cuda_ok(cudaGetLastError(), "Agnes drafter's ring");
}

// Products of a block's rows.
template <class OUT> struct agnes_draft_product { OUT *y; const ds4_agnes_matrix *w; };
template <class OUT> static int agnes_draft_rows(const ds4_agnes_drafter *w, const agn::stage *codes, std::initializer_list<agnes_draft_product<OUT>> of) {
    agn::products<OUT> list = {};
    uint32_t n = 0, in = 0;
    for (const agnes_draft_product<OUT> &p : of) {
        const uint8_t *at = agnes_dense(w->map, p.w);
        if (!at || (n && p.w->in != in)) {
            return 0;
        }
        in = p.w->in;
        list.of[n++] = {p.y, at, p.w->out};
    }
    agn::narrow<<<list.strips(), agn::NARROW_WARPS * 32, 0, ds4_current_stream()>>>(list, codes, in, agf::BLOCK);
    return cuda_ok(cudaGetLastError(), "Agnes drafter's product");
}

extern "C" int ds4_gpu_agnes_draft(ds4_gpu_tensor *codes, ds4_gpu_tensor *selector, ds4_gpu_tensor *room, ds4_gpu_tensor *ring,
                                   const ds4_gpu_tensor *embedding, const ds4_agnes_drafter *w, uint32_t from, uint32_t pos) {
    using namespace agf;
    key_norms norms;
    if (room->bytes < sizeof(proposal) || ring->bytes < ds4_agnes_draft_kv_bytes(CAP) || codes->bytes < ds4_agnes_codes_bytes(DIM, BLOCK) ||
        selector->bytes < (uint64_t)BLOCK * DS4_AGNES_DRAFT_RANK * sizeof(float) || embedding->bytes < 2 * DIM * sizeof(bf16) ||
        from >= pos || !agnes_draft_norms(w, &norms)) {
        return 0;
    }
    const cudaStream_t st = ds4_current_stream();
    proposal &m = *(proposal *)room->ptr;
    __half *kept = (__half *)ring->ptr;
    float *h = m.h[0], *x = m.x[0], *o = m.o[0], *dyn = m.dyn[0];
    agn::stage *in = m.codes, *head = (agn::stage *)codes->ptr;
    const float *first = agnes_draft_at(w, w->layer[0].norm[0], DIM);
    if (!first) {
        return 0;
    }
    between<<<BLOCK, ROW_WARPS * 32, 0, st>>>(in, x, h, (const bf16 *)embedding->ptr, nullptr, mixing{}, first);
    for (uint32_t l = 0; l < LAYERS; l++) {
        const ds4_agnes_draft_layer &layer = w->layer[l];
        const bool last = l + 1 == LAYERS;
        // A layer's K and V are rows of the one matrix that projects all of them.
        const ds4_agnes_matrix kv = {w->kv.offset + l * agn::packed_bytes(DIM, 2 * KEYS), DIM, 2 * KEYS};
        const float *taps = (const float *)agnes_draft_at(w, layer.taps[0], 4 * DIM), *q_norm = agnes_draft_at(w, layer.q_norm, HEAD);
        const float *middle = agnes_draft_at(w, layer.norm[1], DIM), *next = agnes_draft_at(w, last ? w->norm : w->layer[l + 1].norm[0], DIM);
        mixing mix = {dyn, taps};
        if (!taps || !q_norm || !middle || !next || !agnes_draft_rows<float>(w, in, {{dyn, &layer.mix[0]}})) {
            return 0;
        }
        convolve<<<BLOCK, ROW_WARPS * 32, 0, st>>>(in, x, mix);
        if (!agnes_draft_rows<bf16>(w, in, {{m.q[0], &layer.q}, {m.kv[0], &kv}})) {
            return 0;
        }
        remember<<<dim3(1, BLOCK), 2 * KEY_HEADS * 32, 0, st>>>(kept, m.kv[0], norms, l, 1, pos);
        attend<<<dim3(KEY_HEADS, BLOCK), ATTEND_WARPS * 32, 0, st>>>(in, m.q[0], kept, q_norm, l, from, pos);
        if (!agnes_draft_rows<float>(w, in, {{o, &layer.o}})) {
            return 0;
        }
        between<<<BLOCK, ROW_WARPS * 32, 0, st>>>(in, x, h, nullptr, o, mix, middle);
        mix.base = agnes_draft_at(w, layer.taps[1], 4 * DIM);
        if (!mix.base || !agnes_draft_rows<float>(w, in, {{dyn, &layer.mix[1]}})) {
            return 0;
        }
        convolve<<<BLOCK, ROW_WARPS * 32, 0, st>>>(in, x, mix);
        if (!agnes_draft_rows<bf16>(w, in, {{m.gate[0], &layer.gate}, {m.up[0], &layer.up}}) ||
            !agnes_encode(in, agn::glu{m.gate[0], m.up[0]}, FF, BLOCK) || !agnes_draft_rows<float>(w, in, {{o, &layer.down}})) {
            return 0;
        }
        between<<<BLOCK, ROW_WARPS * 32, 0, st>>>(last ? head : in, x, h, nullptr, o, mix, next);
    }
    return cuda_ok(cudaGetLastError(), "Agnes drafter") && agnes_draft_rows<float>(w, head, {{(float *)selector->ptr, &w->selector}});
}

extern "C" int ds4_gpu_agnes_candidates(ds4_gpu_tensor *ids, ds4_gpu_tensor *values, const ds4_gpu_tensor *logits, uint32_t vocab,
                                        uint32_t first, uint32_t rows) {
    const uint64_t listed = (uint64_t)rows * agf::TOP * sizeof(float);
    if (!rows || vocab % 4 || vocab < agf::SCANNERS * 4 || ids->bytes < listed || values->bytes < listed ||
        logits->bytes < (first + (uint64_t)rows) * vocab * sizeof(float)) {
        return 0;
    }
    agf::candidates<<<rows, agf::SCANNERS, 0, ds4_current_stream()>>>((int32_t *)ids->ptr, (float *)values->ptr, (const float *)logits->ptr + (uint64_t)first * vocab, vocab);
    return cuda_ok(cudaGetLastError(), "Agnes drafter's candidates");
}
