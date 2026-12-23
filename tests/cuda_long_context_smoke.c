#include "ds4_gpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static double getenv_seconds(const char *name, double fallback) {
    const char *s = getenv(name);
    if (!s || !s[0]) return fallback;
    char *end = NULL;
    const double v = strtod(s, &end);
    return end != s && v > 0.0 ? v : fallback;
}

static int check_large_topk(uint32_t n_comp, uint32_t n_tokens,
                            uint32_t top_k, const char *limit_env) {
    const uint64_t score_count = (uint64_t)n_comp * n_tokens;
    float *scores_host = (float *)malloc((size_t)score_count * sizeof(float));
    uint32_t *selected_host = (uint32_t *)malloc((size_t)n_tokens * top_k * sizeof(uint32_t));
    if (!scores_host || !selected_host) return 1;

    for (uint32_t t = 0; t < n_tokens; t++) {
        for (uint32_t i = 0; i < n_comp; i++) {
            scores_host[(uint64_t)t * n_comp + i] = (float)i;
        }
    }

    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc(score_count * sizeof(float));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc((uint64_t)n_tokens * top_k * sizeof(uint32_t));
    int rc = 1;
    double elapsed = 0.0;
    if (scores && selected &&
        ds4_gpu_tensor_write(scores, 0, scores_host, score_count * sizeof(float))) {
        const double t0 = monotonic_seconds();
        if (ds4_gpu_indexer_topk_tensor(selected, scores, n_comp, n_tokens, top_k,
                                        0u, UINT32_MAX) &&
            ds4_gpu_synchronize()) {
            elapsed = monotonic_seconds() - t0;
            rc = ds4_gpu_tensor_read(selected, 0, selected_host,
                                     (uint64_t)n_tokens * top_k * sizeof(uint32_t)) ? 0 : 1;
        }
    }
    if (rc == 0) {
        for (uint32_t t = 0; t < n_tokens && rc == 0; t++) {
            for (uint32_t i = 0; i < top_k; i++) {
                const uint32_t expected = n_comp - 1u - i;
                const uint32_t got = selected_host[(uint64_t)t * top_k + i];
                if (got != expected) {
                    fprintf(stderr, "top-k mismatch token=%u rank=%u got=%u expected=%u\n",
                            t, i, got, expected);
                    rc = 1;
                    break;
                }
            }
        }
    }
    if (rc == 0) {
        const double max_seconds = getenv_seconds(limit_env, 2.0);
        fprintf(stderr, "cuda-regression: top-k n_comp=%u n_tokens=%u elapsed=%.3fs\n",
                n_comp, n_tokens, elapsed);
        if (elapsed > max_seconds) {
            fprintf(stderr, "top-k regression: %.3fs exceeds %.3fs\n", elapsed, max_seconds);
            rc = 1;
        }
    }

    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(scores);
    free(selected_host);
    free(scores_host);
    return rc;
}

/* Stands in for the model map.  The backend registers a map's pages and keeps
 * them, so these must never return to the heap: a later buffer there would
 * straddle a registered page, which cudaMemcpy refuses. */
static _Alignas(65536) float sinks[65536 / sizeof(float)];

static int check_decode_attention_overflow_path(void) {
    const uint32_t n_head = 8;
    const uint32_t head_dim = 512;
    const uint32_t n_raw = 128;
    const uint32_t n_comp = 8100;
    const uint64_t q_count = (uint64_t)n_head * head_dim;
    const uint64_t raw_count = (uint64_t)n_raw * head_dim;
    const uint64_t comp_count = (uint64_t)n_comp * head_dim;

    float *q_host = (float *)calloc((size_t)q_count, sizeof(float));
    float *raw_host = (float *)calloc((size_t)raw_count, sizeof(float));
    float *comp_host = (float *)calloc((size_t)comp_count, sizeof(float));
    float *heads_host = (float *)calloc((size_t)q_count, sizeof(float));
    if (!q_host || !raw_host || !comp_host || !heads_host) return 1;

    for (uint32_t c = 0; c < n_comp; c++) {
        comp_host[(uint64_t)c * head_dim] = 1.0f;
    }

    ds4_gpu_tensor *heads = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc(raw_count * sizeof(float));
    ds4_gpu_tensor *comp = ds4_gpu_tensor_alloc(comp_count * sizeof(float));
    int rc = 1;
    if (heads && q && raw && comp &&
        ds4_gpu_tensor_write(q, 0, q_host, q_count * sizeof(float)) &&
        ds4_gpu_tensor_write(raw, 0, raw_host, raw_count * sizeof(float)) &&
        ds4_gpu_tensor_write(comp, 0, comp_host, comp_count * sizeof(float)) &&
        ds4_gpu_attention_decode_heads_tensor(heads,
                                              sinks,
                                              n_head * sizeof(float),
                                              0,
                                              q,
                                              raw,
                                              n_raw,
                                              n_raw,
                                              0,
                                              comp,
                                              0,            /* comp_kv_f16: FP32 rows */
                                              n_comp,
                                              NULL,
                                              0,
                                              n_head,
                                              head_dim,
                                              NULL,         /* scalars: no substrate */
                                              UINT32_MAX,   /* il_for_decode1 */
                                              NULL,         /* comp_fp8 */
                                              NULL) &&      /* comp_scale */
        ds4_gpu_synchronize() &&
        ds4_gpu_tensor_read(heads, 0, heads_host, q_count * sizeof(float))) {
        rc = 0;
        for (uint32_t h = 0; h < n_head; h++) {
            const float v = heads_host[(uint64_t)h * head_dim];
            if (v < 0.90f) {
                fprintf(stderr, "attention fallback ignored compressed rows for head=%u value=%f\n",
                        h, (double)v);
                rc = 1;
            }
        }
    }

    ds4_gpu_tensor_free(comp);
    ds4_gpu_tensor_free(raw);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(heads);
    free(heads_host);
    free(comp_host);
    free(raw_host);
    free(q_host);
    return rc;
}

/* v0.6.3 Inc 4 (audit Finding 1): the batched decode entry past the
 * 7,936-compressed-row fixed-buffer cap WITH the capture substrate
 * present.  Pre-fix this exact call rejected outright ("score buffer too
 * small"): substrate forced the generic kernel and the deep branch
 * refused every substrate caller.  Post-fix it serves via HG or the
 * online kernel with live overrides.  The comp rows PAST the cap carry a
 * distinctive key/value so a silently truncated read fails numerically,
 * not just structurally: full attention puts well over 1.0 into element
 * 0, truncation leaves it near zero. */
static int check_decode_attention_overflow_substrate(void) {
    const uint32_t n_head = 8;
    const uint32_t head_dim = 512;
    const uint32_t ratio = 128;
    const uint32_t n_comp = 8100;              /* > 7,936 = the cap */
    const uint32_t deep_first = 7936;
    const uint32_t n_raw = 128;
    const uint32_t raw_cap = 128;
    const uint32_t pos0 = n_comp * ratio - 1;  /* qpos+1 = n_comp*ratio */
    const uint64_t q_count = (uint64_t)n_head * head_dim;
    const uint64_t raw_count = (uint64_t)raw_cap * head_dim;
    const uint64_t comp_count = (uint64_t)n_comp * head_dim;

    float *q_host = (float *)calloc((size_t)q_count, sizeof(float));
    float *raw_host = (float *)calloc((size_t)raw_count, sizeof(float));
    float *comp_host = (float *)calloc((size_t)comp_count, sizeof(float));
    float *heads_host = (float *)calloc((size_t)q_count, sizeof(float));
    if (!q_host || !raw_host || !comp_host || !heads_host) return 1;

    for (uint32_t h = 0; h < n_head; h++) q_host[(uint64_t)h * head_dim] = 8.0f;
    for (uint32_t c = deep_first; c < n_comp; c++) {
        comp_host[(uint64_t)c * head_dim] = 8.0f;
    }

    if (!ds4_gpu_decode_scalars_init()) return 1;
    ds4_gpu_decode_scalars_set(pos0, raw_cap, /*raw_window=*/n_raw, ratio,
                               n_comp, /*flags=*/0, /*token=*/0);
    if (!ds4_gpu_decode_scalars_flush()) return 1;
    const void *scalars = ds4_gpu_decode_scalars_device_ptr();
    if (!scalars) return 1;

    ds4_gpu_tensor *heads = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc(raw_count * sizeof(float));
    ds4_gpu_tensor *comp = ds4_gpu_tensor_alloc(comp_count * sizeof(float));
    int rc = 1;
    if (heads && q && raw && comp &&
        ds4_gpu_tensor_write(q, 0, q_host, q_count * sizeof(float)) &&
        ds4_gpu_tensor_write(raw, 0, raw_host, raw_count * sizeof(float)) &&
        ds4_gpu_tensor_write(comp, 0, comp_host, comp_count * sizeof(float)) &&
        ds4_gpu_attention_decode_mixed_batch_heads_tensor(heads,
                                                          sinks,
                                                          n_head * sizeof(float),
                                                          0,
                                                          q,
                                                          raw,
                                                          comp,
                                                          0,        /* comp_kv_f16 */
                                                          NULL,     /* comp_mask */
                                                          0,
                                                          1,        /* n_tokens */
                                                          pos0,
                                                          n_raw,
                                                          raw_cap,
                                                          0,        /* raw_start */
                                                          n_comp,
                                                          n_comp,   /* comp_cap */
                                                          n_raw,    /* window */
                                                          ratio,
                                                          n_head,
                                                          head_dim,
                                                          NULL,     /* comp_fp8 */
                                                          NULL,     /* comp_scale */
                                                          NULL,     /* positions */
                                                          NULL,     /* seq_id */
                                                          0,        /* allow_mseq_heads8 */
                                                          scalars,
                                                          UINT32_MAX,
                                                          UINT32_MAX) &&
        ds4_gpu_synchronize() &&
        ds4_gpu_tensor_read(heads, 0, heads_host, q_count * sizeof(float))) {
        rc = 0;
        for (uint32_t h = 0; h < n_head; h++) {
            const float v = heads_host[(uint64_t)h * head_dim];
            if (v < 1.0f) {
                fprintf(stderr, "substrate overflow path truncated deep rows head=%u value=%f\n",
                        h, (double)v);
                rc = 1;
            }
        }
    } else {
        fprintf(stderr, "substrate overflow path: call failed (pre-fix reject shape)\n");
    }

    ds4_gpu_tensor_free(comp);
    ds4_gpu_tensor_free(raw);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(heads);
    ds4_gpu_decode_scalars_cleanup();
    free(heads_host);
    free(comp_host);
    free(raw_host);
    free(q_host);
    return rc;
}

/* A chunk that outgrows the score buffer is scored in row tiles
 * (metal_graph_index_tiles): they must select what one pass selects, also
 * where a tile starts off the scorer's 16-row grid and where rows see
 * different numbers of keys. */
static int check_index_row_tiles(void) {
    enum { HEADS = 64, DIM = 128, RATIO = 4, TOP = 512, KEYS = 20001, ROWS = 130, TILE = 65 };
    const uint32_t pos0 = KEYS * RATIO - ROWS;
    const uint64_t code_bytes = 64, scale_bytes = 4 * sizeof(float), top_bytes = TOP * sizeof(uint32_t);
    const uint64_t q_count = (uint64_t)ROWS * HEADS * DIM, key_count = (uint64_t)KEYS * DIM;
    float *random = (float *)malloc((size_t)(q_count + key_count) * sizeof(float));
    uint32_t *want = (uint32_t *)malloc((size_t)(2 * ROWS * top_bytes));
    if (!random || !want) return 1;

    srand(4);
    for (uint64_t i = 0; i < q_count + key_count; i++) random[i] = (float)rand() / (float)RAND_MAX - 0.5f;

    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc(q_count * sizeof(float));
    ds4_gpu_tensor *qc = ds4_gpu_tensor_alloc(ROWS * HEADS * code_bytes);
    ds4_gpu_tensor *qs = ds4_gpu_tensor_alloc(ROWS * HEADS * scale_bytes);
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc(ROWS * HEADS * sizeof(float));
    ds4_gpu_tensor *key = ds4_gpu_tensor_alloc(key_count * sizeof(float));
    ds4_gpu_tensor *kc = ds4_gpu_tensor_alloc(KEYS * code_bytes);
    ds4_gpu_tensor *ks = ds4_gpu_tensor_alloc(KEYS * scale_bytes);
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc((uint64_t)ROWS * KEYS * sizeof(float));
    ds4_gpu_tensor *top = ds4_gpu_tensor_alloc(ROWS * top_bytes);
    int engaged = 0;
    int ok = q && qc && qs && w && key && kc && ks && scores && top &&
        ds4_gpu_tensor_write(q, 0, random, q_count * sizeof(float)) &&
        ds4_gpu_tensor_write(w, 0, random, ROWS * HEADS * sizeof(float)) &&
        ds4_gpu_tensor_write(key, 0, random + q_count, key_count * sizeof(float)) &&
        ds4_gpu_dsv4_indexer_qat_tensor(q, ROWS * HEADS, DIM, qc, qs) &&
        ds4_gpu_dsv4_indexer_qat_tensor(key, KEYS, DIM, kc, ks);

    for (uint32_t pass = 0; ok && pass < 2; pass++) {
        const uint32_t tile = pass ? TILE : ROWS;
        for (uint32_t t = 0; ok && t < ROWS; t += tile) {
            ds4_gpu_tensor *v[] = {
                ds4_gpu_tensor_view(top, t * top_bytes, tile * top_bytes),
                ds4_gpu_tensor_view(q, t * HEADS * DIM * sizeof(float), tile * HEADS * DIM * sizeof(float)),
                ds4_gpu_tensor_view(w, t * HEADS * sizeof(float), tile * HEADS * sizeof(float)),
                ds4_gpu_tensor_view(qc, t * HEADS * code_bytes, tile * HEADS * code_bytes),
                ds4_gpu_tensor_view(qs, t * HEADS * scale_bytes, tile * HEADS * scale_bytes),
            };
            ok = ds4_gpu_indexer_score_select_prefill_tensor(
                v[0], scores, v[1], v[2], KEYS, tile, pos0 + t, HEADS, DIM, RATIO, TOP, 1.0f,
                UINT32_MAX, KEYS, kc, ks, v[3], v[4], &engaged);
            for (uint32_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) ds4_gpu_tensor_free(v[i]);
        }
        ok = ok && ds4_gpu_synchronize() &&
            ds4_gpu_tensor_read(top, 0, want + pass * ROWS * TOP, ROWS * top_bytes);
    }

    ds4_gpu_tensor *all[] = {q, qc, qs, w, key, kc, ks, scores, top};
    for (uint32_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) ds4_gpu_tensor_free(all[i]);
    /* Only the tensor-core scorer runs here; other devices never engage it. */
    const int same = !engaged || memcmp(want, want + ROWS * TOP, ROWS * top_bytes) == 0;
    if (!ok || !same) fprintf(stderr, "index row tiles: %s\n", ok ? "selection differs" : "call failed");
    if (ok && !engaged) fprintf(stderr, "index row tiles: skipped, no E2M1 tensor cores\n");
    free(want);
    free(random);
    return ok && same ? 0 : 1;
}

/* Decode packs the row it emits with the one-row kernels, prefill with the
 * batch ones: the same row must give the same bytes, or the index scores one
 * kind of row above the other. */
static int check_one_row_pack(void) {
    enum { DIM = 512, ROT = 64, INDEX_DIM = 128, TARGET = 1 };
    const uint64_t kv_code = DIM - ROT + ROT * sizeof(float), kv_scale = (DIM - ROT) / 64 * sizeof(float);
    const uint64_t index_code = INDEX_DIM / 2, index_scale = INDEX_DIM / 32 * sizeof(float);
    const uint64_t bytes[] = {kv_code, kv_scale, index_code, index_scale};
    float row[DIM];
    unsigned char got[2 * (DIM + ROT * sizeof(float))];

    srand(5);
    for (uint32_t i = 0; i < DIM; i++) row[i] = (float)rand() / (float)RAND_MAX - 0.5f;

    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(sizeof(row));
    ds4_gpu_tensor *p[4];
    int ok = x != NULL && ds4_gpu_decode_layer_scalars_init();
    for (uint32_t i = 0; i < 4; i++) {
        p[i] = ds4_gpu_tensor_alloc(2 * bytes[i]);
        ok = ok && p[i];
    }
    if (ok) ds4_gpu_decode_layer_scalars_set(0, 0, 0, TARGET, TARGET);
    ok = ok && ds4_gpu_decode_layer_scalars_flush() &&
        ds4_gpu_tensor_write(x, 0, row, sizeof(row)) &&
        ds4_gpu_dsv4_fp8_kv_quantize_tensor(x, 1, DIM, ROT, p[0], p[1]) &&
        ds4_gpu_synchronize() && ds4_gpu_tensor_write(x, 0, row, sizeof(row)) &&
        ds4_gpu_dsv4_fp8_kv_quantize_row_tensor(NULL, DIM, ROT, 0, 0, 0, p[0], p[1], x) &&
        ds4_gpu_synchronize() && ds4_gpu_tensor_write(x, 0, row, sizeof(row)) &&
        ds4_gpu_dsv4_indexer_qat_tensor(x, 1, INDEX_DIM, p[2], p[3]) &&
        ds4_gpu_synchronize() && ds4_gpu_tensor_write(x, 0, row, sizeof(row)) &&
        ds4_gpu_dsv4_indexer_qat_row_tensor(NULL, INDEX_DIM, 0, 0, 0, p[2], p[3], x) &&
        ds4_gpu_synchronize();

    int same = 1;
    for (uint32_t i = 0; ok && i < 4; i++) {
        ok = ds4_gpu_tensor_read(p[i], 0, got, 2 * bytes[i]);
        if (ok && memcmp(got, got + TARGET * bytes[i], bytes[i]) != 0) {
            fprintf(stderr, "one-row pack: %s differ from the batch kernel's\n",
                    (const char *[]){"KV codes", "KV scales", "index codes", "index scales"}[i]);
            same = 0;
        }
    }
    if (!ok) fprintf(stderr, "one-row pack: call failed\n");
    for (uint32_t i = 0; i < 4; i++) ds4_gpu_tensor_free(p[i]);
    ds4_gpu_tensor_free(x);
    return ok && same ? 0 : 1;
}

int main(void) {
    if (!ds4_gpu_init()) return 1;
    int rc = check_large_topk(32768u, 32u, 512u,
                              "DS4_CUDA_TOPK_REGRESSION_SEC");
    if (check_large_topk(12288u, 4u, 2048u,
                         "DS4_CUDA_TOPK2048_REGRESSION_SEC") != 0) rc = 1;
    if (check_decode_attention_overflow_path() != 0) rc = 1;
    if (check_decode_attention_overflow_substrate() != 0) rc = 1;
    if (check_index_row_tiles() != 0) rc = 1;
    if (check_one_row_pack() != 0) rc = 1;
    ds4_gpu_cleanup();
    if (rc == 0) puts("cuda long-context regression: OK");
    return rc;
}
