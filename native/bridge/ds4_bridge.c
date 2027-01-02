#include "ds4_bridge.h"

#include "ds4.h"
#include "ds4_distributed.h"
#include "ds41_forward.h"   /* the V4.1 run surface (P5): generate + feed + switches */

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

/* Thin wrappers over the existing engine/session API.  No inference logic
 * lives here; this file exists so Rust never includes ds4.h. */

struct ds4_bridge_model {
    ds4_engine *engine;
};

struct ds4_bridge_session {
    ds4_bridge_model *model;
    ds4_session *session;
};

struct ds4_bridge_snapshot {
    ds4_session_snapshot snapshot;
};

static void set_err(char *err, size_t errlen, const char *msg)
{
    if (!err || errlen == 0) return;
    snprintf(err, errlen, "%s", msg ? msg : "unknown error");
}

static int map_backend(int bridge_backend, ds4_backend *out, char *err, size_t errlen)
{
    switch (bridge_backend) {
    case DS4_BRIDGE_BACKEND_CUDA:
        *out = DS4_BACKEND_CUDA;
        return 0;
    case DS4_BRIDGE_BACKEND_METAL:
        *out = DS4_BACKEND_METAL;
        return 0;
    case DS4_BRIDGE_BACKEND_CPU:
        *out = DS4_BACKEND_CPU;
        return 0;
    default:
        set_err(err, errlen, "unknown backend");
        return 1;
    }
}

int ds4_bridge_bind_plan_check(const ds4_bridge_bind_plan *plan,
                               char *err, size_t errlen)
{
    uint32_t i;

    if (!plan) {
        set_err(err, errlen, "plan-null");
        return 1;
    }
    if (plan->n_slots > 0 && !plan->slots) {
        set_err(err, errlen, "slots-null");
        return 1;
    }
    if (plan->n_shards > 0 && !plan->shards) {
        set_err(err, errlen, "shards-null");
        return 1;
    }
    for (i = 0; i < plan->n_slots; i++) {
        const ds4_bridge_bind_slot *s = &plan->slots[i];
        if (!s->name || !s->name[0]) {
            set_err(err, errlen, "name-empty");
            return 1;
        }
        if (s->required && !s->found) {
            if (err && errlen) snprintf(err, errlen, "missing %s", s->name);
            return 1;
        }
        if (s->found && (s->ndim == 0 || s->ndim > DS4_BRIDGE_MAX_DIMS)) {
            set_err(err, errlen, "bad-ndim");
            return 1;
        }
    }
    return 0;
}

static int map_distributed_options(
        const ds4_bridge_distributed_options *src,
        ds4_dist_options *dst,
        char *err,
        size_t errlen)
{
    if (!src || !dst) {
        set_err(err, errlen, "distributed options are NULL");
        return 1;
    }
    memset(dst, 0, sizeof(*dst));
    switch (src->role) {
    case DS4_BRIDGE_DISTRIBUTED_NONE:
        dst->role = DS4_DISTRIBUTED_NONE;
        break;
    case DS4_BRIDGE_DISTRIBUTED_COORDINATOR:
        dst->role = DS4_DISTRIBUTED_COORDINATOR;
        break;
    case DS4_BRIDGE_DISTRIBUTED_WORKER:
        dst->role = DS4_DISTRIBUTED_WORKER;
        break;
    default:
        set_err(err, errlen, "invalid distributed role");
        return 1;
    }
    dst->layers.start = src->layer_start;
    dst->layers.end = src->layer_end;
    dst->layers.has_output = src->has_output != 0;
    dst->layers.set = src->role != DS4_BRIDGE_DISTRIBUTED_NONE;
    dst->listen_host = src->listen_host;
    dst->listen_port = src->listen_port;
    dst->coordinator_host = src->coordinator_host;
    dst->coordinator_port = src->coordinator_port;
    dst->prefill_chunk = src->prefill_chunk;
    dst->prefill_window = src->prefill_window;
    dst->activation_bits = src->activation_bits;
    dst->debug = src->debug != 0;
    return 0;
}

static int model_open_impl(ds4_bridge_model **out,
                           const ds4_bridge_model_open_options *opt,
                           const ds4_bridge_distributed_options *distributed,
                           char *err, size_t errlen)
{
    ds4_engine_options eopt;
    ds4_dist_options dist;
    ds4_engine *engine = NULL;
    ds4_bridge_model *m;
    int rc;

    if (out) *out = NULL;
    if (!out) {
        set_err(err, errlen, "out is NULL");
        return 1;
    }
    if (!opt || !opt->model_path || !opt->model_path[0]) {
        set_err(err, errlen, "model_path is required");
        return 1;
    }
    if (opt->plan && ds4_bridge_bind_plan_check(opt->plan, err, errlen) != 0) {
        return 1;
    }

    memset(&eopt, 0, sizeof(eopt));
    eopt.model_path = opt->model_path;
    eopt.vision_path = opt->vision_path;
    eopt.n_threads = opt->n_threads;
    eopt.defer_boot_prewarm = opt->defer_boot_prewarm != 0;
    eopt.host_policy = true; /* ds4-core Model::open owns process policy */
    eopt.audio_path = opt->audio_path;
    eopt.hy4 = opt->hy4;
    eopt.expert_usage = opt->expert_usage;
    eopt.power_percent = opt->power_percent;
    eopt.warm_weights = opt->warm_weights != 0;
    eopt.quality = opt->quality != 0;
    eopt.ssd_streaming = opt->ssd_streaming != 0;
    eopt.ssd_streaming_cold = opt->ssd_streaming_cold != 0;
    eopt.ssd_streaming_cache_experts = opt->ssd_streaming_cache_experts;
    eopt.ssd_streaming_cache_bytes = opt->ssd_streaming_cache_bytes;
    eopt.mtp_path = opt->mtp_path;
    eopt.dspark_path = opt->dspark_path;
    eopt.mtp_draft_tokens = opt->mtp_draft_tokens > 0 ? opt->mtp_draft_tokens : 1;
    eopt.mtp_margin = opt->mtp_margin;
    eopt.directional_steering_file = opt->directional_steering_file;
    eopt.directional_steering_attn = opt->directional_steering_attn;
    eopt.directional_steering_ffn = opt->directional_steering_ffn;
    if (map_backend(opt->backend, &eopt.backend, err, errlen) != 0) return 1;
    if (distributed) {
        if (map_distributed_options(distributed, &dist, err, errlen) != 0 ||
            ds4_dist_prepare_engine_options(&dist, &eopt, err, errlen) != 0) {
            return 1;
        }
    }

    if (opt->tensors) ds4_host_tensor_dir_install(opt->tensors);
    if (opt->shape) ds4_host_shape_install(opt->shape);
    if (opt->vocab) ds4_host_vocab_install(opt->vocab);
    if (opt->bind) ds4_host_bind_map_install(opt->bind);
    if (opt->ple) ds4_host_ple_install(opt->ple);
    if (opt->mem) ds4_host_mem_policy_install(opt->mem);
    ds4_host_sidecar_dirs_install(opt->vision_tensors, opt->audio_tensors,
                                  opt->mtp_tensors, opt->dspark_tensors);
    /* Sibling maps index the sibling's own tensor dir; only meaningful
     * when the matching path rides the same open. */
    if (opt->mtp_bind && opt->mtp_path && opt->mtp_path[0])
        ds4_host_mtp_bind_map_install(opt->mtp_bind);
    if (opt->dspark_bind && opt->dspark_path && opt->dspark_path[0])
        ds4_host_dspark_bind_map_install(opt->dspark_bind);
    rc = ds4_engine_open(&engine, &eopt);
    ds4_host_sidecar_dirs_clear();
    ds4_host_ple_clear();
    ds4_host_dspark_bind_map_clear();
    ds4_host_mtp_bind_map_clear();
    ds4_host_bind_map_clear();
    ds4_host_vocab_clear();
    ds4_host_shape_clear();
    ds4_host_tensor_dir_clear();
    if (rc != 0 || !engine) {
        set_err(err, errlen, "ds4_engine_open failed");
        return rc != 0 ? rc : 1;
    }

    m = calloc(1, sizeof(*m));
    if (!m) {
        ds4_engine_close(engine);
        set_err(err, errlen, "out of memory");
        return 1;
    }
    m->engine = engine;
    *out = m;
    return 0;
}

int ds4_bridge_model_open(ds4_bridge_model **out,
                          const ds4_bridge_model_open_options *opt,
                          char *err, size_t errlen)
{
    return model_open_impl(out, opt, NULL, err, errlen);
}

int ds4_bridge_model_open_distributed(
        ds4_bridge_model **out,
        const ds4_bridge_model_open_options *opt,
        const ds4_bridge_distributed_options *distributed,
        char *err, size_t errlen)
{
    return model_open_impl(out, opt, distributed, err, errlen);
}

int ds4_bridge_drafter_shared(ds4_bridge_model *m)
{
    return m && ds4_engine_drafter_shared(m->engine);
}

void ds4_bridge_model_boot_prewarm(ds4_bridge_model *m)
{
    if (!m) return;
    ds4_engine_boot_prewarm(m->engine);
}

void ds4_bridge_model_free(ds4_bridge_model *m)
{
    if (!m) return;
    ds4_engine_close(m->engine);
    free(m);
}

int ds4_bridge_session_create(ds4_bridge_session **out,
                              ds4_bridge_model *m,
                              int ctx_size,
                              char *err, size_t errlen)
{
    ds4_session *session = NULL;
    ds4_bridge_session *s;
    int rc;

    if (out) *out = NULL;
    if (!out) {
        set_err(err, errlen, "out is NULL");
        return 1;
    }
    if (!m || !m->engine) {
        set_err(err, errlen, "model is NULL");
        return 1;
    }
    if (ctx_size <= 0) {
        set_err(err, errlen, "ctx_size must be positive");
        return 1;
    }

    rc = ds4_session_create(&session, m->engine, ctx_size);
    if (rc != 0 || !session) {
        set_err(err, errlen, "ds4_session_create failed");
        return rc != 0 ? rc : 1;
    }

    s = calloc(1, sizeof(*s));
    if (!s) {
        ds4_session_free(session);
        set_err(err, errlen, "out of memory");
        return 1;
    }
    s->model = m;
    s->session = session;
    *out = s;
    return 0;
}

void ds4_bridge_session_free(ds4_bridge_session *s)
{
    if (!s) return;
    ds4_session_free(s->session);
    free(s);
}

typedef struct {
    ds4_bridge_prefill_fn progress;
    void *ud;
} sync_tramp;

static void sync_tramp_progress(void *ud, const char *event,
                                int current, int total)
{
    sync_tramp *t = ud;

    if (!t || !t->progress || !event) {
        return;
    }
    if (strcmp(event, "prefill_chunk") != 0) {
        return;
    }
    t->progress(t->ud, (int32_t)current, (int32_t)total);
}

static int session_sync(ds4_bridge_session *s,
                        const int32_t *tokens, int n_tokens,
                        ds4_bridge_prefill_fn progress, void *ud,
                        char *err, size_t errlen)
{
    ds4_tokens prompt;
    sync_tramp t;
    int rc;

    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (n_tokens < 0) {
        set_err(err, errlen, "n_tokens is negative");
        return 1;
    }
    if (n_tokens > 0 && !tokens) {
        set_err(err, errlen, "tokens is NULL");
        return 1;
    }

    memset(&prompt, 0, sizeof(prompt));
    /* Borrowed view: ds4_session_sync must not retain prompt.v. */
    prompt.v = (int *)(void *)tokens;
    prompt.len = n_tokens;
    prompt.cap = n_tokens;
    if (!progress) {
        return ds4_session_sync(s->session, &prompt, err, errlen);
    }

    t.progress = progress;
    t.ud = ud;
    ds4_session_set_progress(s->session, sync_tramp_progress, &t);
    rc = ds4_session_sync(s->session, &prompt, err, errlen);
    ds4_session_set_progress(s->session, NULL, NULL);
    return rc;
}

int ds4_bridge_session_sync(ds4_bridge_session *s,
                            const int32_t *tokens, int n_tokens,
                            char *err, size_t errlen)
{
    return session_sync(s, tokens, n_tokens, NULL, NULL, err, errlen);
}

int ds4_bridge_sync_glm_embeddings(ds4_bridge_session *s, const int32_t *tokens, int n_tokens,
                                   const float *rows, char *err, size_t errlen)
{
    if (!s || !s->session) { set_err(err, errlen, "missing GLM session"); return 1; }
    ds4_tokens prompt = {.v = (int *)(void *)tokens, .len = n_tokens, .cap = n_tokens};
    return ds4_session_sync_glm_embeddings(s->session, &prompt, rows, err, errlen);
}

int ds4_bridge_session_sync_vision(ds4_bridge_session *s,
                                   const int32_t *tokens, int n_tokens,
                                   const ds4_bridge_vision_input *images,
                                   uint32_t image_count,
                                   char *err, size_t errlen)
{
    ds4_tokens prompt;
    ds4_vision_span spans[4] = {0};
    int rc = 1;

    if (!s || !s->session || !s->model || !s->model->engine ||
        !tokens || n_tokens <= 0 || !images || image_count == 0u ||
        image_count > 4u) {
        set_err(err, errlen, "invalid vision sync input");
        return 1;
    }
    prompt.v = (int *)(void *)tokens;
    prompt.len = n_tokens;
    prompt.cap = n_tokens;
    /* Ling encodes inside the session so its projected rows stay on device;
     * GLM materializes an embedding per image on the host first. */
    const int id = ds4_engine_model_id(s->model->engine);
    if (id == DS4_MODEL_ID_LING30_FLASH_VL || id == DS4_MODEL_ID_NEMOCHONK_VQ || id == DS4_MODEL_ID_GLM54_VQ) {
        ds4_ling3vl_image_input native[4] = {0};
        for (uint32_t i = 0; i < image_count; i++) {
            if (!images[i].patches && (!images[i].data || images[i].data_len == 0u)) {
                set_err(err, errlen, "invalid Ling image payload");
                return 1;
            }
            native[i].data = images[i].data;
            native[i].data_len = images[i].data_len;
            native[i].token_offset = images[i].token_offset;
            native[i].patches = images[i].patches;
            native[i].grid_h = images[i].grid_h;
            native[i].grid_w = images[i].grid_w;
        }
        if (id == DS4_MODEL_ID_NEMOCHONK_VQ)
            return ds4_session_sync_nemo(s->session, &prompt, native, image_count, err, errlen);
        if (id == DS4_MODEL_ID_GLM54_VQ) {
            return ds4_session_sync_glm54(s->session, &prompt, native, image_count, err, errlen);
        }
        return ds4_session_sync_ling3vl(s->session, &prompt, native, image_count,
                                        err, errlen);
    }
    for (uint32_t i = 0; i < image_count; i++) {
        const int ok = images[i].patches
            ? ds4_engine_vision_encode_patches(
                  s->model->engine, images[i].patches, images[i].grid_h,
                  images[i].grid_w, &spans[i].embedding, err, errlen)
            : images[i].data && images[i].data_len != 0u &&
              ds4_engine_vision_encode_memory(
                  s->model->engine, images[i].data, images[i].data_len,
                  &spans[i].embedding, err, errlen);
        if (!ok) goto cleanup;
        spans[i].token_start = images[i].token_offset;
    }
    rc = ds4_session_sync_multimodal(
        s->session, &prompt, spans, image_count, err, errlen);

cleanup:
    for (uint32_t i = 0; i < image_count; i++)
        ds4_vision_embedding_free(&spans[i].embedding);
    return rc;
}

int ds4_bridge_sync_step37(ds4_bridge_session *s,
                            const int32_t *tokens, int n_tokens,
                            const ds4_bridge_step37_pixels *crops, uint32_t crop_count,
                            char *err, size_t errlen) {
    enum { MAX_CROPS = 8192 / 81 };
    if (!s || !s->session || !tokens || n_tokens <= 0 || !crops ||
        !crop_count || crop_count > MAX_CROPS) {
        set_err(err, errlen, "invalid Step crop sync input");
        return 1;
    }
    ds4_step37_pixels native_crops[MAX_CROPS];
    for (uint32_t i = 0; i < crop_count; i++) {
        native_crops[i] = (ds4_step37_pixels){.pixels = crops[i].pixels,
            .pixel_count = crops[i].pixel_count, .token_offset = crops[i].token_offset,
            .token_count = crops[i].token_count, .edge = crops[i].edge};
    }
    const ds4_tokens prompt = {.v = (int *)(void *)tokens, .len = n_tokens, .cap = n_tokens};
    return ds4_session_sync_step37(s->session, &prompt, native_crops, crop_count, err, errlen);
}

int ds4_bridge_sync_ling32(ds4_bridge_session *s,
                           const int32_t *tokens, int n_tokens,
                           const ds4_bridge_ling32_span *spans, uint32_t count,
                           uint32_t *kept, char *err, size_t errlen) {
    enum { MAX_SPANS = 256 };
    if (!s || !s->session || !tokens || n_tokens <= 0 || !spans || !count || count > MAX_SPANS) {
        set_err(err, errlen, "invalid Ling-3.2 media sync input");
        return 1;
    }
    ds4_ling32_span native_spans[MAX_SPANS];
    for (uint32_t i = 0; i < count; i++) {
        native_spans[i] = (ds4_ling32_span){.first = spans[i].first, .second = spans[i].second,
            .norm = spans[i].norm, .id = spans[i].id, .token_offset = spans[i].token_offset, .grid_h = spans[i].grid_h,
            .grid_w = spans[i].grid_w};
    }
    const ds4_tokens prompt = {.v = (int *)(void *)tokens, .len = n_tokens, .cap = n_tokens};
    return ds4_session_sync_ling32(s->session, &prompt, native_spans, count, kept, err, errlen);
}

int ds4_bridge_sync_inkling(ds4_bridge_session *s,
                             const int32_t *tokens, int n_tokens,
                             const ds4_bridge_inkling_pixels *images, uint32_t image_count,
                             const ds4_bridge_inkling_audio *audios, uint32_t audio_count,
                             char *err, size_t errlen) {
    enum { MEDIA_LIMIT = 4 };
    if (!s || !s->session || !tokens || n_tokens <= 0 ||
        (image_count && !images) || (audio_count && !audios) ||
        image_count > MEDIA_LIMIT || audio_count > MEDIA_LIMIT ||
        image_count + audio_count == 0 || image_count + audio_count > MEDIA_LIMIT) {
        set_err(err, errlen, "invalid Inkling media sync input");
        return 1;
    }
    ds4_inkling_pixels native_images[MEDIA_LIMIT] = {0};
    ds4_inkling_audio native_audios[MEDIA_LIMIT] = {0};
    for (uint32_t i = 0; i < image_count; i++) {
        native_images[i].pixels = images[i].pixels;
        native_images[i].pixel_count = images[i].pixel_count;
        native_images[i].token_offset = images[i].token_offset;
        native_images[i].token_count = images[i].token_count;
    }
    for (uint32_t i = 0; i < audio_count; i++) {
        native_audios[i].codes = audios[i].codes;
        native_audios[i].code_count = audios[i].code_count;
        native_audios[i].token_offset = audios[i].token_offset;
        native_audios[i].token_count = audios[i].token_count;
    }
    const ds4_tokens prompt = {.v = (int *)(void *)tokens, .len = n_tokens, .cap = n_tokens};
    return ds4_session_sync_inkling(s->session, &prompt, native_images, image_count,
                                    native_audios, audio_count, err, errlen);
}

int ds4_bridge_session_sync_cb(ds4_bridge_session *s,
                               const int32_t *tokens, int n_tokens,
                               ds4_bridge_prefill_fn progress, void *ud,
                               char *err, size_t errlen)
{
    return session_sync(s, tokens, n_tokens, progress, ud, err, errlen);
}

int ds4_bridge_eval(ds4_bridge_session *s, int32_t token,
                    char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_eval(s->session, (int)token, err, errlen);
}

int ds4_bridge_session_eval_layer_slice(ds4_bridge_session *s,
                                        const int32_t *tokens,
                                        uint32_t n_tokens,
                                        uint32_t pos0,
                                        uint32_t layer_start,
                                        uint32_t layer_end,
                                        const float *input_hc,
                                        float *output_hc,
                                        int32_t output_logits,
                                        float *logits,
                                        char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (!tokens && n_tokens != 0) {
        set_err(err, errlen, "tokens is NULL");
        return 1;
    }
    return ds4_session_eval_layer_slice(s->session,
                                        tokens,
                                        n_tokens,
                                        pos0,
                                        layer_start,
                                        layer_end,
                                        input_hc,
                                        output_hc,
                                        output_logits != 0,
                                        logits,
                                        err,
                                        errlen);
}

int ds4_bridge_session_layer_slice_reset(ds4_bridge_session *s,
                                         char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_layer_slice_reset(s->session, err, errlen);
}

int ds4_bridge_inkling_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                              int32_t *tokens, int32_t *target, int32_t cap,
                              char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_inkling_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_inkling_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_inkling_commit(s->session, keep, err, errlen);
}

int ds4_bridge_glm53_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                           int32_t *tokens, int32_t *target, int32_t cap,
                           char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_glm53_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_glm53_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_glm53_commit(s->session, keep, err, errlen);
}

int ds4_bridge_ling31_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                            int32_t *tokens, int32_t *target, int32_t cap,
                            char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_ling31_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_ling31_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_ling31_commit(s->session, keep, err, errlen);
}

int ds4_bridge_ling33_propose(ds4_bridge_session *s, int32_t first, float *confidence, int32_t cap,
                              char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_ling33_propose(s->session, first, confidence, cap, err, errlen);
}

int ds4_bridge_gemma4_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
        int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_host_gemma4_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_gemma4_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_host_gemma4_commit(s->session, keep, err, errlen);
}

int ds4_bridge_hy4_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                              int32_t *tokens, int32_t *target, int32_t cap,
                              char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_hy4_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_hy4_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_hy4_commit(s->session, keep, err, errlen);
}

int ds4_bridge_step37_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                              int32_t *tokens, int32_t *target, int32_t cap,
                              char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_step37_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_step37_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_step37_commit(s->session, keep, err, errlen);
}

int ds4_bridge_naive_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                            int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_naive_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_naive_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_naive_commit(s->session, keep, err, errlen);
}

int ds4_bridge_beam_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                          int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_beam_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_beam_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_beam_commit(s->session, keep, err, errlen);
}

int ds4_bridge_agnes_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                           int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_agnes_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_agnes_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_agnes_commit(s->session, keep, err, errlen);
}

int ds4_bridge_minimax_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                             int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_minimax_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_minimax_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_minimax_commit(s->session, keep, err, errlen);
}

int ds4_bridge_xing41_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                              int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_xing41_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_ernie_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                              int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_ernie_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_nemo_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                              int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_nemo_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_glm54_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                              int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_glm54_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_xing41_mtp_logits(ds4_bridge_session *s, float *out, int32_t count)
{
    return s && s->session ? ds4_session_xing41_mtp_logits(s->session,out,count) : 0;
}

int ds4_bridge_xing41_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_xing41_commit(s->session, keep, err, errlen);
}

int ds4_bridge_ernie_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_ernie_commit(s->session, keep, err, errlen);
}

int ds4_bridge_nemo_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_nemo_commit(s->session, keep, err, errlen);
}

int ds4_bridge_glm54_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_glm54_commit(s->session, keep, err, errlen);
}

int ds4_bridge_inkling2_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                              int32_t *tokens, int32_t *target, int32_t cap, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_inkling2_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_inkling2_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_inkling2_commit(s->session, keep, err, errlen);
}

int ds4_bridge_inkling2_encode_vision(ds4_bridge_session *s, const float *pixels, uint32_t rows, uint32_t cols,
                                      float *out, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_inkling2_encode_vision(s->session, pixels, rows, cols, out, err, errlen);
}

int ds4_bridge_inkling2_media_keep(ds4_bridge_session *s, const int32_t *tokens, int n_tokens,
                                   const uint32_t *starts, const uint32_t *counts, const uint64_t *tags,
                                   uint32_t nspans)
{
    if (!s || !s->session) {
        return -1;
    }
    return ds4_session_inkling2_media_keep(s->session, tokens, n_tokens, starts, counts, tags, nspans);
}

int ds4_bridge_inkling2_sync_media(ds4_bridge_session *s, const int32_t *tokens, int n_tokens,
                                   const uint32_t *starts, const uint32_t *counts, const uint64_t *tags,
                                   const float *const *rows, uint32_t nspans, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_inkling2_sync_media(s->session, tokens, n_tokens, starts, counts, tags, rows, nspans,
                                           err, errlen);
}

int ds4_bridge_iquest_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                           int32_t *tokens, int32_t *target, int32_t cap,
                           char *err, size_t errlen)
{
    if (!s || !s->session) { set_err(err, errlen, "session is NULL"); return -1; }
    return ds4_session_iquest_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_iquest_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) { set_err(err, errlen, "session is NULL"); return 1; }
    return ds4_session_iquest_commit(s->session, keep, err, errlen);
}

int ds4_bridge_mimo2_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                           int32_t *tokens, int32_t *target, int32_t cap,
                           char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_mimo2_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_mimo2_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_mimo2_commit(s->session, keep, err, errlen);
}

int ds4_bridge_session_sync_keep(ds4_bridge_session *s, const int32_t *tokens, int32_t n_tokens)
{
    if (!s || !s->session) {
        return -1;
    }
    return ds4_session_sync_keep(s->session, tokens, n_tokens);
}

int ds4_bridge_mimo2_encode_vision(ds4_bridge_session *s, const float *patches,
                                   uint32_t n_patches, uint32_t grid_h, uint32_t grid_w,
                                   float *out, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_mimo2_encode_vision(s->session, patches, n_patches, grid_h, grid_w,
                                           out, err, errlen);
}

int ds4_bridge_mimo2_encode_audio(ds4_bridge_session *s, const float *mel, uint32_t frames,
                                  float *out, uint32_t cap, uint32_t *rows,
                                  char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_mimo2_encode_audio(s->session, mel, frames, out, cap, rows, err, errlen);
}

int ds4_bridge_mimo2_sync_media(ds4_bridge_session *s, const int32_t *tokens, int n_tokens,
                                const uint32_t *starts, const uint32_t *counts,
                                const float *const *rows, uint32_t nspans, uint64_t tag,
                                char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_mimo2_sync_media(s->session, tokens, n_tokens, starts, counts, rows,
                                        nspans, tag, err, errlen);
}

int ds4_bridge_minimax_encode_vision(ds4_bridge_session *s, const float *patches, uint32_t grid_t,
                                     uint32_t grid_h, uint32_t grid_w, float *out, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_minimax_encode_vision(s->session, patches, grid_t, grid_h, grid_w, out, err, errlen);
}

int ds4_bridge_hy4_encode_vision(ds4_bridge_session *s, const float *pixels, uint32_t gh, uint32_t gw,
                                 float *rows, char *err, size_t len)
{
    if (!s || !s->session) {
        set_err(err, len, "session is NULL");
        return 1;
    }
    return ds4_session_hy4_encode_vision(s->session, pixels, gh, gw, rows, err, len);
}
int ds4_bridge_hy4_sync_media(ds4_bridge_session *s, const int32_t *tokens, int32_t n,
                              const ds4_hy4_span *spans, uint32_t count, uint64_t tag,
                              char *err, size_t len)
{
    if (!s || !s->session) {
        set_err(err, len, "session is NULL");
        return 1;
    }
    return ds4_session_hy4_sync_media(s->session, tokens, n, spans, count, tag, err, len);
}
int ds4_bridge_minimax_sync_media(ds4_bridge_session *s, const int32_t *tokens, int n_tokens,
                                  const uint32_t *starts, const uint32_t *counts,
                                  const float *const *rows, uint32_t nspans, uint64_t tag,
                                  char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_minimax_sync_media(s->session, tokens, n_tokens, starts, counts, rows, nspans, tag,
                                          err, errlen);
}

int ds4_bridge_dots3_enabled(ds4_bridge_session *s)
{
    return s && s->session && ds4_session_dots3_mtp(s->session);
}

int ds4_bridge_dots3_trial(ds4_bridge_session *s, int32_t first, int32_t max_tokens,
                              int32_t *tokens, int32_t *target, int32_t cap,
                              char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_dots3_trial(s->session, first, max_tokens, tokens, target, cap, err, errlen);
}

int ds4_bridge_dots3_commit(ds4_bridge_session *s, int32_t keep, char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    return ds4_session_dots3_commit(s->session, keep, err, errlen);
}

int ds4_bridge_eval_speculative_argmax(ds4_bridge_session *s,
                                       int32_t first_token,
                                       int32_t max_tokens,
                                       int32_t eos_token,
                                       int32_t *accepted,
                                       int32_t accepted_cap,
                                       char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    if (!accepted && accepted_cap != 0) {
        set_err(err, errlen, "accepted is NULL");
        return -1;
    }
    return ds4_session_eval_speculative_argmax(s->session,
                                               (int)first_token,
                                               (int)max_tokens,
                                               (int)eos_token,
                                               accepted,
                                               (int)accepted_cap,
                                               err,
                                               errlen);
}

/* ---- V4.1 (ds41) run surface (P5; ds4_bridge.h) --------------------------
 * One-shot generate with the engine's two callbacks + the three switches.
 * The rows provider is optional: NULL keeps the caller-pre-filled feed
 * protocol unused, and the native forward then refuses by name when the
 * model carries engram layers and no rows exist. */

void ds4_bridge_v41_set_dspark(int mode) { ds4_engine_v41_set_dspark(mode); }
void ds4_bridge_v41_set_graph(int on) { ds4_engine_v41_set_graph(on); }
void ds4_bridge_v41_set_emit_trace(int on) { ds4_engine_v41_set_emit_trace(on); }
void ds4_bridge_v41_set_prof(int on) { ds4_engine_v41_set_prof(on); }
void ds4_bridge_v41_kvreuse_set(int on) { ds4_engine_v41_set_kv_reuse(on); }
int ds4_bridge_v41_kvreuse_last_reused(void) { return ds4_engine_v41_last_reused(); }
uint32_t ds4_bridge_v41_kvreuse_peek(const int32_t *prompt, int n, const uint64_t *sig) {
    if (!prompt || n < 1) return 0;
    return v41_kvreuse_peek(prompt, (uint32_t)n, sig);
}
void ds4_bridge_v41_kvreuse_note_mount(int has_mount, uint64_t hash) {
    v41_kvreuse_note_mount(has_mount, hash);
}
uint32_t ds4_bridge_v41_kvreuse_turn_key(int32_t *out, uint32_t cap) {
    return v41_kvreuse_turn_key(out, cap);
}
int ds4_bridge_v41_kvreuse_export(const char *path, int cls) { return v41_kvreuse_export(path, cls); }
int ds4_bridge_v41_kvreuse_import(const char *path, uint64_t offset, uint64_t bytes,
                                  const int32_t *tokens, uint32_t n) {
    return v41_kvreuse_import(path, offset, bytes, tokens, n);
}
void ds4_bridge_v41_last_spec_stats(int *rounds, int *offered, int *accepted) {
    ds4_engine_v41_last_spec_stats(rounds, offered, accepted);
}

void ds4_bridge_v41_set_sampling(const ds4_bridge_v41_sampling *sp) {
    if (!sp) {
        ds4_engine_set_decode_sampling(NULL);   /* the engine's NULL: back to the all-zero face = bare argmax */
        return;
    }
    const ds4_decode_sampling face = {
        .temperature = sp->temperature, .top_p = sp->top_p, .min_p = sp->min_p,
        .top_k = sp->top_k, .seed = sp->seed,
        .freq_penalty = sp->freq_penalty, .presence_penalty = sp->presence_penalty,
        .dry_multiplier = sp->dry_multiplier, .dry_base = sp->dry_base, .dry_allowed_length = sp->dry_allowed_length,
        .greedy_fn = sp->greedy_fn, .greedy_ud = sp->greedy_ud,
    };
    ds4_engine_set_decode_sampling(&face);
}


int ds4_bridge_v41_zchain_gr_set(ds4_bridge_model *m, uint32_t il, const float *data, uint32_t n_expert, uint32_t n_embd) {
    if (!m || !m->engine) return 0;
    return ds4_v41_zchain_gr_set(m->engine, il, data, n_expert, n_embd);
}

int ds4_bridge_v41_zchain_rb_set(ds4_bridge_model *m, uint32_t il, const float *delta, uint32_t n_expert) {
    if (!m || !m->engine) return 0;
    return ds4_v41_zchain_rb_set(m->engine, il, delta, n_expert);
}

void ds4_bridge_v41_zchain_rb_clear(void) {
    ds4_v41_zchain_rb_clear();
}

/* Assemble the native image set from the Rust-preprocessed patches
 * (ds41_forward.h ds4_v41_images_build).  NULL on allocation failure or an
 * empty set; the caller only builds when images->n > 0. */
static struct ds4_v41_images *v41_bridge_images_build(const ds4_bridge_v41_images *images) {
    if (!images || images->n <= 0 || !images->img || !images->row_of || !images->sig_of ||
        (uint64_t)images->n > SIZE_MAX / sizeof(ds4_v41_image_src)) { return NULL; }
    ds4_v41_image_src *src = malloc((size_t)images->n * sizeof *src);
    if (!src) return NULL;
    for (int i = 0; i < images->n; i++) {
        src[i].patches = images->img[i].patches;
        src[i].patches_len = images->img[i].patches_len;
        src[i].n_vit_h = images->img[i].n_vit_h;
        src[i].n_vit_w = images->img[i].n_vit_w;
        src[i].n_llm_h = images->img[i].n_llm_h;
        src[i].n_llm_w = images->img[i].n_llm_w;
    }
    struct ds4_v41_images *S = ds4_v41_images_build(src, images->n, images->row_of, images->np, images->n_rows, images->sig_of);
    free(src);
    return S;
}

/* The serving admission's byte account (server_sched_v41.c:58): the prefill
 * peak for a prompt plus the image set's own peak, both engine-side formulas.
 * images_bytes builds the native set only to measure it and frees it again. */
uint64_t ds4_bridge_v41_prefill_bytes(ds4_bridge_model *m, int n_prompt) {
    if (!m || !m->engine) return 0;
    return ds4_v41_prefill_bytes(m->engine, n_prompt);
}

uint64_t ds4_bridge_v41_images_bytes(const ds4_bridge_v41_images *images) {
    if (!images || images->n <= 0) return 0;
    struct ds4_v41_images *S = v41_bridge_images_build(images);
    if (!S) return 0;
    const uint64_t bytes = ds4_v41_images_bytes(S);
    ds4_v41_images_free(S);
    return bytes;
}

int ds4_bridge_v41_trim_vision(void) { return ds4_v41_trim_vision(); }

/* The golden gate's tower entry (core_v41_vision_gate.c:45/80): has_vision is
 * the loaded tower's presence; vision_run is one patch set through the tower,
 * rows malloc'd native-side (see ds4_bridge.h). */
int ds4_bridge_v41_has_vision(ds4_bridge_model *m) {
    if (!m || !m->engine) return 0;
    return ds4_v41_has_vision(m->engine);
}

float *ds4_bridge_v41_vision_run(ds4_bridge_model *m, const float *patches,
                                 uint64_t patches_len,
                                 uint32_t n_vit_h, uint32_t n_vit_w,
                                 uint32_t *n_llm_h, uint32_t *n_llm_w) {
    if (!m || !m->engine || !patches) return NULL;
    return v41_vision_run(m->engine, patches, patches_len, n_vit_h, n_vit_w, n_llm_h, n_llm_w);
}

void ds4_bridge_v41_vision_rows_free(float *rows) {
    free(rows);
}

int ds4_bridge_v41_generate(ds4_bridge_model *m,
                            const int32_t *prompt, int n_prompt, int n_predict,
                            int no_engram, int verify_k,
                            const ds4_bridge_v41_images *images,
                            ds4_bridge_v41_rows_fn rows, void *rows_ud,
                            ds4_bridge_v41_wait_fn wait,
                            ds4_bridge_v41_next_fn next,
                            ds4_bridge_v41_drain_fn drain,
                            ds4_bridge_v41_emit_fn emit, void *emit_ud,
                            ds4_bridge_v41_progress_fn progress, void *progress_ud,
                            char *err, size_t errlen)
{
    ds4_v41_feed *feed = NULL;

    if (!m || !m->engine) {
        set_err(err, errlen, "model is NULL");
        return 1;
    }
    if (!prompt || n_prompt < 1) {
        set_err(err, errlen, "prompt is NULL or empty");
        return 1;
    }
    if (n_predict < 0) {
        set_err(err, errlen, "n_predict is negative");
        return 1;
    }
    if (images && (images->n <= 0 || images->np != (uint32_t)n_prompt)) {
        set_err(err, errlen, "invalid V4.1 image count or prompt length");
        return 1;
    }
    if ((rows || wait || next) && !drain) {
        set_err(err, errlen, "V4.1 engram provider requires a drain hook");
        return 1;
    }
    /* The pinned buffers exist only when the model has engram layers; a model
     * without them takes the NULL feed and never consults the provider. */
    if (!no_engram && ds4_v41_engram_count(m->engine) > 0) {
        feed = ds4_v41_feed_open(m->engine, n_prompt, rows, rows_ud, wait, rows_ud, next, rows_ud);
        if (!feed) {
            set_err(err, errlen, "V4.1 engram feed allocation failed");
            return 1;
        }
    }
    ds4_engine_v41_set_progress(progress, progress_ud);
    /* Vision: assemble the native image set from the Rust-preprocessed patches;
     * a text request passes images == NULL and stays byte-identical. */
    struct ds4_v41_images *imgs = NULL;
    if (images && images->n > 0) {
        imgs = v41_bridge_images_build(images);
        if (!imgs) {
            ds4_engine_v41_set_progress(NULL, NULL);
            if (feed && drain) { (void)drain(rows_ud); }
            ds4_v41_feed_close(feed);
            set_err(err, errlen, "V4.1 image set build failed");
            return 1;
        }
    }
    const int rc = ds4_v41_generate_argmax(m->engine, prompt, n_prompt, n_predict,
                                           no_engram, verify_k, imgs,
                                           ds4_v41_feed_handle(feed), emit, emit_ud);
    ds4_v41_images_free(imgs);
    ds4_engine_v41_set_progress(NULL, NULL);
    /* A failed layer wait can return while the host still fills pinned rows.
     * Drain on every result while those destinations remain alive. */
    const int drain_rc = feed && drain ? drain(rows_ud) : 0;
    ds4_v41_feed_close(feed);
    if (rc != 0) {
        set_err(err, errlen, "V4.1 generate failed");
        return rc;
    }
    if (drain_rc != 0) {
        set_err(err, errlen, "V4.1 engram provider drain failed");
        return drain_rc;
    }
    return 0;
}

int ds4_bridge_session_argmax(ds4_bridge_session *s)
{
    if (!s || !s->session) return -1;
    return ds4_session_argmax(s->session);
}int ds4_bridge_session_argmax_excluding(ds4_bridge_session *s,
                                        int32_t excluded_id)
{
    if (!s || !s->session) return -1;
    return ds4_session_argmax_excluding(s->session, (int)excluded_id);
}

int ds4_bridge_session_ctx(ds4_bridge_session *s)
{
    if (!s || !s->session) return -1;
    return ds4_session_ctx(s->session);
}

int ds4_bridge_session_graph_pending(ds4_bridge_session *s)
{
    if (!s || !s->session) return 0;
    return ds4_session_graph_pending(s->session);
}

int ds4_bridge_session_power(ds4_bridge_session *s)
{
    if (!s || !s->session) return 100;
    return ds4_session_power(s->session);
}

int ds4_bridge_session_set_power(ds4_bridge_session *s, int power_percent)
{
    if (!s || !s->session) return 1;
    return ds4_session_set_power(s->session, power_percent);
}

void ds4_bridge_session_rewind(ds4_bridge_session *s, int pos)
{
    if (!s || !s->session) return;
    ds4_session_rewind(s->session, pos);
}

void ds4_bridge_session_invalidate(ds4_bridge_session *s)
{
    if (!s || !s->session) return;
    ds4_session_invalidate(s->session);
}

uint64_t ds4_bridge_session_generation(ds4_bridge_session *s)
{
    if (!s || !s->session) return 0;
    return ds4_session_generation(s->session);
}

int ds4_bridge_session_prefill_cap(ds4_bridge_session *s)
{
    if (!s || !s->session) return 0;
    return ds4_session_prefill_cap(s->session);
}

int ds4_bridge_session_distributed_route_ready(ds4_bridge_session *s,
                                               char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return -1;
    }
    return ds4_session_distributed_route_ready(s->session, err, errlen);
}

void ds4_bridge_set_host_sampler(ds4_bridge_host_sample_fn fn)
{
    ds4_set_host_sampler(fn);
}

int ds4_bridge_session_set_spec_sampler(ds4_bridge_session *s,
                                        ds4_bridge_spec_verify_fn verify, void *ud)
{
    if (!s || !s->session) return -1;
    ds4_session_set_spec_sampler(s->session, verify, ud);
    return 0;
}

int ds4_bridge_session_sample_excluding(ds4_bridge_session *s,
                                        float temperature, int top_k,
                                        float top_p, float min_p,
                                        uint64_t *rng, int excluded_id)
{
    if (!s || !s->session) { return -1; }
    return ds4_session_sample_excluding(s->session, temperature, top_k,
                                        top_p, min_p, rng, excluded_id);
}

int ds4_bridge_session_save_payload(ds4_bridge_session *s, const char *path,
                                    char *err, size_t errlen)
{
    FILE *fp;
    int rc;

    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (!path || !path[0]) {
        set_err(err, errlen, "payload path is required");
        return 1;
    }
    fp = fopen(path, "wb");
    if (!fp) {
        set_err(err, errlen, "failed to open session payload for write");
        return 1;
    }
    rc = ds4_session_save_payload(s->session, fp, err, errlen);
    if (fclose(fp) != 0 && rc == 0) {
        set_err(err, errlen, "failed to close session payload");
        return 1;
    }
    return rc;
}

int ds4_bridge_session_load_payload(ds4_bridge_session *s, const char *path,
                                    char *err, size_t errlen)
{
    FILE *fp;
    int rc;
    off_t sz;
    uint64_t payload_bytes;

    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (!path || !path[0]) {
        set_err(err, errlen, "payload path is required");
        return 1;
    }
    fp = fopen(path, "rb");
    if (!fp) {
        set_err(err, errlen, "failed to open session payload for read");
        return 1;
    }
    if (fseeko(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        set_err(err, errlen, "failed to measure session payload");
        return 1;
    }
    sz = ftello(fp);
    if (sz < 0) {
        fclose(fp);
        set_err(err, errlen, "failed to measure session payload");
        return 1;
    }
    payload_bytes = (uint64_t)sz;
    if (fseeko(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        set_err(err, errlen, "failed to rewind session payload");
        return 1;
    }
    rc = ds4_session_load_payload(s->session, fp, payload_bytes, err, errlen);
    if (fclose(fp) != 0 && rc == 0) {
        set_err(err, errlen, "failed to close session payload");
        return 1;
    }
    return rc;
}

int ds4_bridge_session_load_payload_range(ds4_bridge_session *s, const char *path,
                                          uint64_t offset, uint64_t length,
                                          char *err, size_t errlen)
{
    FILE *fp;
    int rc;
    off_t sz;
    uint64_t file_bytes;

    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (!path || !path[0]) {
        set_err(err, errlen, "payload path is required");
        return 1;
    }
    if (offset > UINT64_MAX - length) {
        set_err(err, errlen, "session payload range overflows");
        return 1;
    }
    fp = fopen(path, "rb");
    if (!fp) {
        set_err(err, errlen, "failed to open session payload for read");
        return 1;
    }
    if (fseeko(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        set_err(err, errlen, "failed to measure session payload");
        return 1;
    }
    sz = ftello(fp);
    if (sz < 0) {
        fclose(fp);
        set_err(err, errlen, "failed to measure session payload");
        return 1;
    }
    file_bytes = (uint64_t)sz;
    if (offset > file_bytes || length > file_bytes - offset) {
        fclose(fp);
        set_err(err, errlen, "truncated session payload range");
        return 1;
    }
    if (fseeko(fp, (off_t)offset, SEEK_SET) != 0) {
        fclose(fp);
        set_err(err, errlen, "failed to seek session payload range");
        return 1;
    }
    rc = ds4_session_load_payload(s->session, fp, length, err, errlen);
    if (fclose(fp) != 0 && rc == 0) {
        set_err(err, errlen, "failed to close session payload");
        return 1;
    }
    return rc;
}

int ds4_bridge_session_save_layer_payload(ds4_bridge_session *s, const char *path,
                                          uint32_t layer_start, uint32_t layer_end,
                                          char *err, size_t errlen)
{
    FILE *fp;
    int rc;

    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (!path || !path[0]) {
        set_err(err, errlen, "payload path is required");
        return 1;
    }
    fp = fopen(path, "wb");
    if (!fp) {
        set_err(err, errlen, "failed to open session payload for write");
        return 1;
    }
    rc = ds4_session_save_layer_payload(s->session, fp, layer_start, layer_end,
                                        err, errlen);
    if (fclose(fp) != 0 && rc == 0) {
        set_err(err, errlen, "failed to close session payload");
        return 1;
    }
    return rc;
}

int ds4_bridge_session_load_layer_payload(ds4_bridge_session *s, const char *path,
                                          uint64_t payload_bytes,
                                          const int32_t *tokens, uint32_t n_tokens,
                                          uint32_t layer_start, uint32_t layer_end,
                                          char *err, size_t errlen)
{
    FILE *fp;
    int rc;

    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (!path || !path[0]) {
        set_err(err, errlen, "payload path is required");
        return 1;
    }
    if (!tokens && n_tokens != 0) {
        set_err(err, errlen, "tokens is NULL");
        return 1;
    }
    fp = fopen(path, "rb");
    if (!fp) {
        set_err(err, errlen, "failed to open session payload for read");
        return 1;
    }
    rc = ds4_session_load_layer_payload(s->session, fp, payload_bytes, tokens,
                                        n_tokens, layer_start, layer_end,
                                        err, errlen);
    if (fclose(fp) != 0 && rc == 0) {
        set_err(err, errlen, "failed to close session payload");
        return 1;
    }
    return rc;
}

int ds4_bridge_snapshot_create(ds4_bridge_snapshot **out,
                               char *err, size_t errlen)
{
    ds4_bridge_snapshot *snap;

    if (out) *out = NULL;
    if (!out) {
        set_err(err, errlen, "out is NULL");
        return 1;
    }
    snap = calloc(1, sizeof(*snap));
    if (!snap) {
        set_err(err, errlen, "out of memory");
        return 1;
    }
    *out = snap;
    return 0;
}

void ds4_bridge_snapshot_free(ds4_bridge_snapshot *snap)
{
    if (!snap) return;
    ds4_session_snapshot_free(&snap->snapshot);
    free(snap);
}

uint64_t ds4_bridge_snapshot_len(const ds4_bridge_snapshot *snap)
{
    return snap ? snap->snapshot.len : 0;
}

uint64_t ds4_bridge_session_payload_bytes(ds4_bridge_session *s)
{
    return s && s->session ? ds4_session_payload_bytes(s->session) : 0;
}

int ds4_bridge_session_save_snapshot(ds4_bridge_session *s,
                                     ds4_bridge_snapshot *snap,
                                     char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (!snap) {
        set_err(err, errlen, "snapshot is NULL");
        return 1;
    }
    return ds4_session_save_snapshot(s->session, &snap->snapshot, err, errlen);
}

int ds4_bridge_session_load_snapshot(ds4_bridge_session *s,
                                     const ds4_bridge_snapshot *snap,
                                     char *err, size_t errlen)
{
    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (!snap) {
        set_err(err, errlen, "snapshot is NULL");
        return 1;
    }
    return ds4_session_load_snapshot(s->session, &snap->snapshot, err, errlen);
}

int ds4_bridge_session_graph_fit_quote(ds4_bridge_model *m, int ctx_size,
                                       ds4_bridge_graph_fit_quote *q)
{
    ds4_session_graph_fit_quote native;
    int fits;

    if (!q) return 0;
    memset(q, 0, sizeof(*q));
    if (!m || !m->engine || ctx_size <= 0) return 0;
    fits = ds4_engine_session_graph_fit_quote(m->engine, ctx_size, &native);
    q->fits = native.fits;
    q->fail_open = native.fail_open;
    q->need_bytes = native.need_bytes;
    q->headroom_bytes = native.headroom_bytes;
    q->avail_bytes = native.avail_bytes;
    q->deficit_bytes = native.deficit_bytes;
    return fits;
}

int ds4_bridge_session_top_logprobs(ds4_bridge_session *s,
                                    ds4_bridge_token_score *out, int k)
{
    enum { SCORE_CAP = 128 };   /* matches the C CLI clamp */
    ds4_token_score scores[SCORE_CAP];
    int n, i;

    if (!s || !s->session || !out || k <= 0) return -1;
    if (k > SCORE_CAP) k = SCORE_CAP;
    n = ds4_session_top_logprobs(s->session, scores, k);
    if (n < 0) return -1;
    if (n > k) n = k;

    for (i = 0; i < n; i++) {
        out[i].id = scores[i].id;
        out[i].logit = scores[i].logit;
        out[i].logprob = scores[i].logprob;
    }
    return n;
}

int ds4_bridge_session_copy_logits(ds4_bridge_session *s, float *out, int cap)
{
    if (!s || !s->session || !out || cap <= 0) return -1;
    return ds4_session_copy_logits(s->session, out, cap);
}

int ds4_bridge_session_output_head_bench(ds4_bridge_session *s,
                                         int iters, const char *path,
                                         char *err, size_t errlen)
{
    FILE *fp;
    int rc;

    if (!s || !s->session) {
        set_err(err, errlen, "session is NULL");
        return 1;
    }
    if (iters <= 0) {
        set_err(err, errlen, "output-head bench iters must be positive");
        return 1;
    }
    if (!path || !path[0]) {
        fp = stdout;
    } else {
        fp = fopen(path, "wb");
        if (!fp) {
            set_err(err, errlen, "failed to open output-head bench path");
            return 1;
        }
    }
    rc = ds4_session_output_head_bench(s->session, iters, fp, err, errlen);
    if (fp != stdout && fclose(fp) != 0 && rc == 0) {
        set_err(err, errlen, "failed to close output-head bench path");
        return 1;
    }
    return rc;
}

/* Declared in ds4_gpu.h; the bridge does not include that header. */
uint64_t ds4_gpu_substrate_outstanding(void);

void ds4_bridge_spec_snapshot(ds4_bridge_spec_metrics *out)
{
    if (!out) { return; }
    const ds4_metrics *m = ds4_metrics_get();
    /* Read hits first to reduce skew against concurrent trial updates. */
    out->hits = ds4_metric_read(&m->spec_hits);
    out->drafts = ds4_metric_read(&m->spec_drafts);
    out->quench = ds4_metric_read(&m->spec_quench);
}

/* Seqlock snapshot + last-stable cache, copied from ds4_server.c
 * mem_census_snapshot.  Do not include ds4_mem_census.h from Rust. */
typedef char ds4_bridge_memc_count_ok[
    (DS4_MEMC__COUNT == DS4_BRIDGE_MEMC_COUNT) ? 1 : -1];
typedef char ds4_bridge_memd_count_ok[
    (DS4_MEMD__COUNT == DS4_BRIDGE_MEMD_COUNT) ? 1 : -1];

static pthread_mutex_t mem_census_snap_mu = PTHREAD_MUTEX_INITIALIZER;
static ds4_bridge_mem_census mem_census_last_stable;
static int mem_census_last_stable_valid;
static uint64_t mem_census_torn_fallbacks;

static void copy_mem_cell(ds4_bridge_mem_cell *dst, const ds4_mem_cell *src)
{
    dst->requested = src->requested;
    dst->committed = src->committed;
    dst->freed_requested = src->freed_requested;
    dst->freed_committed = src->freed_committed;
    dst->alloc_calls = src->alloc_calls;
    dst->free_calls = src->free_calls;
}

int ds4_bridge_mem_census_snap(ds4_bridge_mem_census *out)
{
    int c, d, attempt;

    if (!out) return 1;
    memset(out, 0, sizeof(*out));
    for (attempt = 0; attempt < 8; attempt++) {
        const uint64_t began = ds4_gpu_mem_census_epoch_begin();
        if (began & 1u)
            continue;
        for (c = 0; c < DS4_BRIDGE_MEMC_COUNT; c++) {
            for (d = 0; d < DS4_BRIDGE_MEMD_COUNT; d++) {
                ds4_mem_cell cell;
                memset(&cell, 0, sizeof(cell));
                if (ds4_gpu_mem_census_read(c, d, &cell) != 0)
                    return 0;      /* backend keeps no census: supported=0 */
                copy_mem_cell(&out->cells[c][d], &cell);
            }
        }
        out->faults = ds4_gpu_mem_census_faults();
        if (ds4_gpu_mem_census_epoch_verify(began)) {
            out->epoch = began;
            out->supported = 1;
            pthread_mutex_lock(&mem_census_snap_mu);
            mem_census_last_stable = *out;
            mem_census_last_stable_valid = 1;
            out->torn_fallbacks = mem_census_torn_fallbacks;
            pthread_mutex_unlock(&mem_census_snap_mu);
            return 0;
        }
    }
    pthread_mutex_lock(&mem_census_snap_mu);
    mem_census_torn_fallbacks++;
    if (mem_census_last_stable_valid)
        *out = mem_census_last_stable;
    out->torn_fallbacks = mem_census_torn_fallbacks;
    pthread_mutex_unlock(&mem_census_snap_mu);
    return 0;
}

int ds4_bridge_mem_observe_snap(ds4_bridge_mem_observe *out)
{
    ds4_mem_observation o;

    if (!out) return 1;
    memset(&o, 0, sizeof(o));
    o.status = DS4_MEMOBS_UNSUPPORTED;
    (void)ds4_gpu_mem_observe(&o);
    if (o.status < 0 || o.status > DS4_MEMOBS_QUERY_ERROR)
        o.status = DS4_MEMOBS_QUERY_ERROR;
    if (o.source < 0 || o.source > DS4_MEMOBS_SRC_MEMINFO_AVAILABLE)
        o.source = DS4_MEMOBS_SRC_NONE;
    out->status = (int32_t)o.status;
    out->source = (int32_t)o.source;
    out->free_bytes = o.free_bytes;
    out->total_bytes = o.total_bytes;
    out->cuda_free_bytes = o.cuda_free_bytes;
    out->meminfo_avail_bytes = o.meminfo_avail_bytes;
    return 0;
}

uint64_t ds4_bridge_mem_substrate_outstanding(void)
{
    return ds4_gpu_substrate_outstanding();
}


struct ds4_bridge_batch_ctx {
    ds4_batch_ctx *ctx;
};

int ds4_bridge_batch_ctx_create_fit(ds4_bridge_model *m, int ctx_size,
                                    int max_seq, int max_total_tokens,
                                    ds4_bridge_batch_ctx **out,
                                    char *err, size_t errlen)
{
    ds4_batch_ctx *ctx = NULL;
    ds4_bridge_batch_ctx *c;
    int rc;

    if (out) *out = NULL;
    if (!out) {
        set_err(err, errlen, "out is NULL");
        return 1;
    }
    if (!m || !m->engine) {
        set_err(err, errlen, "model is NULL");
        return 1;
    }
    rc = ds4_batch_ctx_create_fit(m->engine, ctx_size, max_seq,
                                  max_total_tokens, &ctx, err, errlen);
    if (rc != 0 || !ctx) return rc != 0 ? rc : 1;
    c = calloc(1, sizeof(*c));
    if (!c) {
        ds4_batch_ctx_destroy(ctx);
        set_err(err, errlen, "out of memory");
        return 1;
    }
    c->ctx = ctx;
    *out = c;
    return 0;
}

void ds4_bridge_batch_ctx_destroy(ds4_bridge_batch_ctx *c)
{
    if (!c) return;
    ds4_batch_ctx_destroy(c->ctx);
    free(c);
}

int ds4_bridge_batch_ctx_max_seq(ds4_bridge_batch_ctx *c)
{
    if (!c || !c->ctx) return 0;
    return ds4_batch_ctx_max_seq(c->ctx);
}

int ds4_bridge_batch_ctx_raw_cap(ds4_bridge_batch_ctx *c)
{
    if (!c || !c->ctx) return 0;
    return ds4_batch_ctx_raw_cap(c->ctx);
}

int ds4_bridge_batch_ctx_seq_cap(ds4_bridge_batch_ctx *c)
{
    if (!c || !c->ctx) return 0;
    return ds4_batch_ctx_seq_cap(c->ctx);
}

int ds4_bridge_batch_ctx_supports_partial_reuse(ds4_bridge_batch_ctx *c)
{
    if (!c || !c->ctx) return 0;
    return ds4_batch_ctx_supports_partial_reuse(c->ctx);
}

int ds4_bridge_batch_ctx_partial_keep(ds4_bridge_batch_ctx *c, int bank, int cut, int prompt)
{
    if (!c || !c->ctx) return 0;
    return ds4_batch_ctx_partial_keep(c->ctx, bank, cut, prompt);
}

uint64_t ds4_bridge_batch_ctx_trim_free(ds4_bridge_batch_ctx *c, uint64_t want_bytes)
{
    if (!c || !c->ctx || want_bytes == 0) return 0;
    return ds4_batch_ctx_trim_free(c->ctx, want_bytes);
}

int ds4_bridge_batch_ctx_generate_static(
        ds4_bridge_batch_ctx *c,
        const int32_t *const *prompt_tokens,
        const int32_t *prompt_lengths,
        const int32_t *max_new_tokens,
        const int32_t *eos_ids,
        int32_t n,
        int32_t *out_tokens,
        int32_t out_tokens_cap,
        int32_t *out_lengths,
        int32_t *out_finish,
        char *err, size_t errlen)
{
    ds4_tokens *prompts = NULL;
    ds4_batch_gen_result *results = NULL;
    size_t total = 0;
    int rc = 1;

    if (!c || !c->ctx) {
        set_err(err, errlen, "static batch ctx is NULL");
        return 1;
    }
    if (n <= 0 || n > ds4_batch_ctx_max_seq(c->ctx)) {
        set_err(err, errlen, "static batch request count is out of range");
        return 1;
    }
    if (out_lengths)
        memset(out_lengths, 0, (size_t)n * sizeof(*out_lengths));
    if (out_finish)
        memset(out_finish, 0, (size_t)n * sizeof(*out_finish));
    if (!prompt_tokens || !prompt_lengths || !max_new_tokens || !eos_ids) {
        set_err(err, errlen, "static batch request arrays are NULL");
        return 1;
    }
    if (!out_lengths || !out_finish || out_tokens_cap < 0 ||
        (out_tokens_cap > 0 && !out_tokens)) {
        set_err(err, errlen, "static batch output is invalid");
        return 1;
    }

    prompts = calloc((size_t)n, sizeof(*prompts));
    results = calloc((size_t)n, sizeof(*results));
    if (!prompts || !results) {
        set_err(err, errlen, "out of memory");
        goto done;
    }
    for (int32_t i = 0; i < n; i++) {
        if (prompt_lengths[i] > 0 && !prompt_tokens[i]) {
            set_err(err, errlen, "static batch prompt tokens are NULL");
            goto done;
        }
        prompts[i].v = (int *)prompt_tokens[i];
        prompts[i].len = prompt_lengths[i];
        prompts[i].cap = prompt_lengths[i];
    }

    rc = ds4_engine_batched_generate_ctx(c->ctx, prompts, n,
                                         max_new_tokens, eos_ids,
                                         results, err, errlen);
    if (rc != 0) goto done;

    for (int32_t i = 0; i < n; i++) {
        const int32_t len = results[i].n_tokens;
        const int32_t limit = max_new_tokens[i] > 0 ? max_new_tokens[i] : 1;
        if (len < 0 || (len > 0 && !results[i].tokens) ||
            len > limit ||
            (results[i].finish != 0 && results[i].finish != 1)) {
            set_err(err, errlen, "static batch native result is invalid");
            rc = 1;
            goto done;
        }
        if ((size_t)len > (size_t)out_tokens_cap - total) {
            set_err(err, errlen, "static batch output buffer is too small");
            rc = 1;
            goto done;
        }
        total += (size_t)len;
    }

    total = 0;
    for (int32_t i = 0; i < n; i++) {
        const int32_t len = results[i].n_tokens;
        if (len > 0) {
            memcpy(out_tokens + total, results[i].tokens,
                   (size_t)len * sizeof(*out_tokens));
        }
        out_lengths[i] = len;
        out_finish[i] = results[i].finish;
        total += (size_t)len;
    }
    rc = 0;

done:
    if (results) {
        for (int32_t i = 0; i < n; i++) free(results[i].tokens);
    }
    free(results);
    free(prompts);
    return rc;
}

int ds4_bridge_batch_ctx_bank_snapshot(ds4_bridge_batch_ctx *c, int32_t bank,
                                       int32_t *tokens, int32_t cap,
                                       int32_t *n_tokens,
                                       uint64_t *generation,
                                       char *err, size_t errlen)
{
    const int *committed = NULL;
    int n;

    if (n_tokens) *n_tokens = 0;
    if (generation) *generation = 0;
    if (!c || !c->ctx) {
        set_err(err, errlen, "batch ctx is NULL");
        return 1;
    }
    if (!n_tokens) {
        set_err(err, errlen, "bank snapshot output is NULL");
        return 1;
    }
    if (bank < 0 || bank >= ds4_batch_ctx_max_seq(c->ctx)) {
        set_err(err, errlen, "bank is out of range");
        return 1;
    }
    n = ds4_batch_ctx_bank_committed(c->ctx, bank, &committed);
    if (generation)
        *generation = ds4_batch_ctx_bank_generation(c->ctx, bank);
    *n_tokens = n;
    if (n <= 0) return 0;
    if (!committed || !tokens || cap < n) {
        set_err(err, errlen, "bank snapshot buffer is too small");
        return 1;
    }
    memcpy(tokens, committed, (size_t)n * sizeof(*tokens));
    return 0;
}

int ds4_bridge_batch_ctx_bank_save_payload(ds4_bridge_batch_ctx *c,
                                           int32_t bank, const char *path,
                                           char *err, size_t errlen)
{
    char *tmp;
    FILE *fp;
    int fd;
    int rc;
    size_t path_len;

    if (!c || !c->ctx) {
        set_err(err, errlen, "batch ctx is NULL");
        return 1;
    }
    if (bank < 0 || bank >= ds4_batch_ctx_max_seq(c->ctx)) {
        set_err(err, errlen, "bank is out of range");
        return 1;
    }
    if (!path || !path[0]) {
        set_err(err, errlen, "payload path is required");
        return 1;
    }
    path_len = strlen(path);
    if (path_len > SIZE_MAX - sizeof(".tmp.XXXXXX")) {
        set_err(err, errlen, "bank payload path is too long");
        return 1;
    }
    tmp = malloc(path_len + sizeof(".tmp.XXXXXX"));
    if (!tmp) {
        set_err(err, errlen, "failed to allocate bank payload path");
        return 1;
    }
    snprintf(tmp, path_len + sizeof(".tmp.XXXXXX"), "%s.tmp.XXXXXX", path);
    fd = mkstemp(tmp);
    if (fd < 0) {
        free(tmp);
        set_err(err, errlen, "failed to create bank payload staging file");
        return 1;
    }
    fp = fdopen(fd, "wb");
    if (!fp) {
        close(fd);
        unlink(tmp);
        free(tmp);
        set_err(err, errlen, "failed to open bank payload staging file");
        return 1;
    }
    rc = ds4_cont_bank_save_payload(c->ctx, (uint32_t)bank, fp, err, errlen);
    if (fclose(fp) != 0 && rc == 0) {
        set_err(err, errlen, "failed to close bank payload");
        rc = 1;
    }
    if (rc == 0 && rename(tmp, path) != 0) {
        set_err(err, errlen, "failed to install bank payload");
        rc = 1;
    }
    if (rc != 0) unlink(tmp);
    free(tmp);
    return rc;
}

int ds4_bridge_batch_ctx_bank_load_payload_range(ds4_bridge_batch_ctx *c,
                                                 int32_t bank,
                                                 const char *path,
                                                 uint64_t offset,
                                                 uint64_t length,
                                                 char *err, size_t errlen)
{
    FILE *fp;
    int rc;
    off_t sz;
    uint64_t file_bytes;

    if (!c || !c->ctx) {
        set_err(err, errlen, "batch ctx is NULL");
        return 1;
    }
    if (bank < 0 || bank >= ds4_batch_ctx_max_seq(c->ctx)) {
        set_err(err, errlen, "bank is out of range");
        return 1;
    }
    if (!path || !path[0]) {
        set_err(err, errlen, "payload path is required");
        return 1;
    }
    if (offset > UINT64_MAX - length) {
        set_err(err, errlen, "bank payload range overflows");
        return 1;
    }
    fp = fopen(path, "rb");
    if (!fp) {
        set_err(err, errlen, "failed to open bank payload for read");
        return 1;
    }
    if (fseeko(fp, 0, SEEK_END) != 0 || (sz = ftello(fp)) < 0) {
        fclose(fp);
        set_err(err, errlen, "failed to measure bank payload");
        return 1;
    }
    file_bytes = (uint64_t)sz;
    if (offset > file_bytes || length > file_bytes - offset) {
        fclose(fp);
        set_err(err, errlen, "truncated bank payload range");
        return 1;
    }
    if (fseeko(fp, (off_t)offset, SEEK_SET) != 0) {
        fclose(fp);
        set_err(err, errlen, "failed to seek bank payload range");
        return 1;
    }
    rc = ds4_cont_bank_restore_payload(c->ctx, (uint32_t)bank, fp, length,
                                       err, errlen);
    if (fclose(fp) != 0 && rc == 0) {
        set_err(err, errlen, "failed to close bank payload");
        return 1;
    }
    return rc;
}

/* Trampolines: the engine receives bridge-owned callbacks whose ud is this
 * frame struct, and every caller-visible callback is forwarded with the
 * caller's own ud.  Per-request callbacks are one shared set (the caller
 * dispatches per `user`), installed only when the caller set them. */
typedef struct {
    int (*admit)(void *ud, ds4_bridge_cont_request *req);
    int (*on_token)(void *ud, void *user, int32_t token);
    void (*on_done)(void *ud, void *user, const int32_t *tokens, int32_t n,
                    int32_t finish, const ds4_bridge_cont_stats *stats);
    int (*sample_override)(void *ud, void *user);
    int (*sample_exclude)(void *ud, void *user);
    int (*alive)(void *ud, void *user);
    int (*on_admitted)(void *ud, void *user, int n_cached, int n_computed,
                       int bank);
    void (*on_checkpoint)(void *ud, void *user, int bank, int current);
    ds4_batch_ctx *ctx;
    void *ud;
} cont_tramp;

static int cont_tramp_sample_override(void *ud, void *user)
{
    cont_tramp *t = ud;
    return t->sample_override ? t->sample_override(t->ud, user) : 0;
}

static int cont_tramp_sample_exclude(void *ud, void *user)
{
    cont_tramp *t = ud;
    return t->sample_exclude ? t->sample_exclude(t->ud, user) : -1;
}

static int cont_tramp_alive(void *ud, void *user)
{
    cont_tramp *t = ud;
    return t->alive ? t->alive(t->ud, user) : 1;
}

static int cont_tramp_on_admitted(void *ud, void *user, int n_cached,
                                  int n_computed, int bank)
{
    cont_tramp *t = ud;
    return t->on_admitted ? t->on_admitted(t->ud, user, n_cached,
                                           n_computed, bank)
                          : 1;
}

static void cont_tramp_checkpoint(void *ud, void *user, int bank, int current)
{
    cont_tramp *t = ud;
    if (t->on_checkpoint) { t->on_checkpoint(t->ud, user, bank, current); }
}

static int cont_tramp_admit(void *ud, ds4_cont_request *req)
{
    cont_tramp *t = ud;
    ds4_bridge_cont_request br;

    memset(&br, 0, sizeof(br));
    if (!t->admit || t->admit(t->ud, &br) == 0) return 0;
    memset(req, 0, sizeof(*req));
    req->tokens = br.tokens;
    req->n = br.n;
    if (br.image_count > 4u) return 0;
    for (uint32_t i = 0; i < br.image_count; i++) {
        req->images[i].data = br.images[i].data;
        req->images[i].data_len = br.images[i].data_len;
        req->images[i].token_offset = br.images[i].token_offset;
        req->images[i].grid_h = br.images[i].grid_h;
        req->images[i].grid_w = br.images[i].grid_w;
        req->images[i].pack = br.images[i].pack;
        req->images[i].pack_ud = br.images[i].pack_ud;
    }
    req->image_count = br.image_count;
    req->max_new = br.max_new;
    req->eos = br.eos;
    req->user = br.user;
    req->temperature = br.temperature;
    req->top_k = br.top_k;
    req->top_p = br.top_p;
    req->min_p = br.min_p;
    req->seed = br.seed;
    req->step_accept = br.step_accept;
    /* The engine calls these with ITS ud (this frame), so the request
     * carries the shared trampolines; the per-call fns land in t->*. */
    t->sample_override = br.sample_override;
    /* Older active rows still use this trampoline when a later admission
     * has no exclusion callback.  All Rust rows share the same dispatcher. */
    if (br.sample_exclude) { t->sample_exclude = br.sample_exclude; }
    t->alive = br.alive;
    t->on_admitted = br.on_admitted;
    t->on_checkpoint = br.on_checkpoint;
    if (br.sample_override) req->sample_override = cont_tramp_sample_override;
    if (br.sample_exclude) req->sample_exclude = cont_tramp_sample_exclude;
    if (br.alive) req->alive = cont_tramp_alive;
    if (br.on_admitted) req->on_admitted = cont_tramp_on_admitted;
    req->place_bank = br.place_bank;
    req->n_cached = br.n_cached;
    req->bank_used = br.bank_used;
    req->fork_bank = br.fork_bank;
    req->checkpoint_at = br.checkpoint_at;
    if (br.on_checkpoint) { req->on_checkpoint = cont_tramp_checkpoint; }
    return 1;
}

static int cont_tramp_on_token(void *ud, void *user, int token)
{
    cont_tramp *t = ud;
    return t->on_token ? t->on_token(t->ud, user, (int32_t)token) : 1;
}

static void cont_tramp_on_done(void *ud, void *user, const int *tokens,
                               int n, int finish)
{
    cont_tramp *t = ud;
    ds4_bridge_cont_stats stats = {0};
    ds4_cont_seq_stats native;

    if (tokens && ds4_cont_last_done_stats(t->ctx, &native)) {
        stats.decode_ms = (native.done_sec - native.first_token_sec) * 1e3;
        stats.decode_tokens = native.decode_tokens;
        stats.decode_steps = native.decode_steps;
        stats.spec_drafts = native.spec_drafts;
    }
    if (t->on_done) {
        t->on_done(t->ud, user, (const int32_t *)tokens, (int32_t)n,
                   (int32_t)finish, &stats);
    }
}

int ds4_bridge_continuous_generate(
    ds4_bridge_batch_ctx *c,
    int (*admit)(void *ud, ds4_bridge_cont_request *req),
    int (*on_token)(void *ud, void *user, int32_t token),
    void (*on_done)(void *ud, void *user, const int32_t *tokens, int32_t n,
                    int32_t finish, const ds4_bridge_cont_stats *stats),
    void *ud, char *err, size_t errlen)
{
    cont_tramp t;

    if (!c || !c->ctx) {
        set_err(err, errlen, "batch ctx is NULL");
        return 1;
    }
    if (!admit) {
        set_err(err, errlen, "admit is NULL");
        return 1;
    }
    memset(&t, 0, sizeof(t));
    t.admit = admit;
    t.on_token = on_token;
    t.on_done = on_done;
    t.ctx = c->ctx;
    t.ud = ud;
    return ds4_engine_continuous_generate(c->ctx, cont_tramp_admit,
                                          on_token ? cont_tramp_on_token : NULL,
                                          cont_tramp_on_done, &t, err, errlen);
}
