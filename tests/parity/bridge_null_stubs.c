/* Link stubs so tests/parity/bridge_null_oracle can use ds4_bridge.o
 * without the CUDA engine. NULL-handle tests never reach these. */

#include "ds4.h"
#include "ds4_distributed.h"
#include "native/bridge/ds4_host_load.h"
#include "ds41_forward.h"   /* the V4.1 run surface (P5): the bridge references it */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STUB(name) \
    do { \
        fprintf(stderr, "bridge_null_oracle stub called: %s\n", name); \
        abort(); \
    } while (0)

unsigned bridge_payload_load_calls;
int64_t bridge_payload_load_offset;
uint64_t bridge_payload_load_bytes;
unsigned bridge_boot_prewarm_calls;
int bridge_drafter_shared;
int bridge_sync_rc;
unsigned bridge_sync_calls;
unsigned bridge_progress_sets;
unsigned bridge_progress_clears;
int bridge_progress_active;
int bridge_batch_max_seq;
int bridge_static_batch_calls;
int bridge_static_batch_n;
int bridge_static_batch_prompt_lens[8];
int bridge_static_batch_max_new[8];
int bridge_static_batch_eos[8];
int bridge_bank_committed;
int bridge_bank_tokens[8];
uint64_t bridge_bank_generation;
unsigned bridge_bank_save_calls;
int bridge_bank_save_result;
unsigned bridge_bank_load_calls;
int64_t bridge_bank_load_offset;
uint64_t bridge_bank_load_bytes;
int bridge_cont_run;
ds4_cont_seq_stats bridge_cont_stats;
int bridge_dist_open_enabled;
int bridge_dist_prepare_calls;
int bridge_dist_route_ready;
ds4_engine_options bridge_dist_engine_options;

static ds4_session_progress_fn bridge_progress;
static void *bridge_progress_ud;

ds4_metrics *ds4_metrics_get(void) {
    static ds4_metrics metrics;
    return &metrics;
}

void ds4_host_tensor_dir_install(const ds4_host_tensor_dir *d) { (void)d; }
void ds4_host_tensor_dir_clear(void) {}
void ds4_host_shape_install(const ds4_host_shape *s) { (void)s; }
void ds4_host_shape_clear(void) {}
void ds4_host_vocab_install(const ds4_host_vocab *v) { (void)v; }
void ds4_host_vocab_clear(void) {}
void ds4_host_bind_map_install(const ds4_host_bind_map *m) { (void)m; }
void ds4_host_ple_install(const ds4_host_ple *p) { (void)p; }
void ds4_host_ple_clear(void) {}
void ds4_host_sidecar_dirs_install(const ds4_host_tensor_dir *vision,
                                   const ds4_host_tensor_dir *audio,
                                   const ds4_host_tensor_dir *mtp,
                                   const ds4_host_tensor_dir *dspark) {
    (void)vision; (void)audio; (void)mtp; (void)dspark;
}
void ds4_host_sidecar_dirs_clear(void) {}
void ds4_host_mem_policy_install(const ds4_host_mem_policy *p) { (void)p; }
void ds4_host_bind_map_clear(void) {}
void ds4_host_mtp_bind_map_install(const ds4_host_bind_map *m) { (void)m; }
void ds4_host_mtp_bind_map_clear(void) {}
void ds4_host_dspark_bind_map_install(const ds4_host_bind_map *m) { (void)m; }
void ds4_host_dspark_bind_map_clear(void) {}

int ds4_engine_open(ds4_engine **out, const ds4_engine_options *opt) {
    if (!bridge_dist_open_enabled || !out || !opt) {
        STUB("ds4_engine_open");
    }
    bridge_dist_engine_options = *opt;
    *out = malloc(1);
    return *out ? 0 : 1;
}
void ds4_engine_close(ds4_engine *e) {
    if (!bridge_dist_open_enabled || !e) {
        STUB("ds4_engine_close");
    }
    free(e);
}
void ds4_engine_boot_prewarm(ds4_engine *e) {
    if (!e) STUB("ds4_engine_boot_prewarm");
    bridge_boot_prewarm_calls++;
}
bool ds4_engine_drafter_shared(ds4_engine *e) {
    return e && bridge_drafter_shared;
}
int ds4_engine_model_id(ds4_engine *e) { (void)e; STUB("ds4_engine_model_id"); }
int ds4_engine_session_graph_fit_quote(ds4_engine *e, int ctx_size,
                                       ds4_session_graph_fit_quote *q) {
    (void)e; (void)ctx_size; (void)q;
    STUB("ds4_engine_session_graph_fit_quote");
}
int ds4_session_create(ds4_session **out, ds4_engine *e, int ctx_size) {
    (void)out; (void)e; (void)ctx_size; STUB("ds4_session_create");
}
void ds4_session_free(ds4_session *s) { (void)s; STUB("ds4_session_free"); }
int ds4_session_power(ds4_session *s) {
    (void)s; STUB("ds4_session_power");
}
int ds4_session_set_power(ds4_session *s, int power_percent) {
    (void)s; (void)power_percent; STUB("ds4_session_set_power");
}
int ds4_session_sync(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    (void)s; (void)err; (void)errlen;
    bridge_sync_calls++;
    if (bridge_progress) {
        bridge_progress(bridge_progress_ud, "prefill_display", 1024, prompt->len);
        bridge_progress(bridge_progress_ud, "prefill_chunk", 0, prompt->len);
        bridge_progress(bridge_progress_ud, "prefill_chunk", 4096, prompt->len);
        bridge_progress(bridge_progress_ud, "prefill_chunk", prompt->len, prompt->len);
    }
    return bridge_sync_rc;
}
int ds4_engine_vision_probe(ds4_engine *e,
                            const uint8_t *encoded, size_t encoded_len,
                            ds4_vision_image_info *out,
                            char *err, size_t errlen) {
    (void)e; (void)encoded; (void)encoded_len; (void)out; (void)err; (void)errlen;
    STUB("ds4_engine_vision_probe");
}
int ds4_engine_vision_encode_memory(ds4_engine *e,
                                    const uint8_t *encoded, size_t encoded_len,
                                    ds4_vision_embedding *out,
                                    char *err, size_t errlen) {
    (void)e; (void)encoded; (void)encoded_len; (void)out; (void)err; (void)errlen;
    STUB("ds4_engine_vision_encode_memory");
}
int ds4_engine_vision_encode_patches(ds4_engine *e, const float *patches,
                                     uint32_t grid_h, uint32_t grid_w,
                                     ds4_vision_embedding *out,
                                     char *err, size_t errlen) {
    (void)e; (void)patches; (void)grid_h; (void)grid_w; (void)out; (void)err; (void)errlen;
    STUB("ds4_engine_vision_encode_patches");
}
void ds4_vision_embedding_free(ds4_vision_embedding *embedding) {
    (void)embedding;
    STUB("ds4_vision_embedding_free");
}
int ds4_session_sync_multimodal(ds4_session *s,
                                const ds4_tokens *prompt,
                                const ds4_vision_span *spans,
                                uint32_t span_count,
                                char *err, size_t errlen) {
    (void)s; (void)prompt; (void)spans; (void)span_count; (void)err; (void)errlen;
    STUB("ds4_session_sync_multimodal");
}
int ds4_session_sync_glm_embeddings(ds4_session *s, const ds4_tokens *prompt,
                                    const float *rows, char *err, size_t errlen) {
    (void)s; (void)prompt; (void)rows; (void)err; (void)errlen;
    STUB("ds4_session_sync_glm_embeddings");
}
int ds4_session_sync_inkling(ds4_session *s, const ds4_tokens *prompt,
                              const ds4_inkling_pixels *images, uint32_t image_count,
                              const ds4_inkling_audio *audios, uint32_t audio_count,
                              char *err, size_t errlen) {
    (void)s; (void)prompt; (void)images; (void)image_count; (void)audios; (void)audio_count;
    (void)err; (void)errlen;
    STUB("ds4_session_sync_inkling");
}
int ds4_session_sync_nemo(ds4_session *s, const ds4_tokens *prompt,
                             const ds4_ling3vl_image_input *images,
                             uint32_t image_count, char *err, size_t errlen) {
    (void)s; (void)prompt; (void)images; (void)image_count; (void)err; (void)errlen;
    STUB("ds4_session_sync_nemo");
}
int ds4_session_sync_glm54(ds4_session *s, const ds4_tokens *prompt,
                             const ds4_ling3vl_image_input *images,
                             uint32_t image_count, char *err, size_t errlen) {
    (void)s; (void)prompt; (void)images; (void)image_count; (void)err; (void)errlen;
    STUB("ds4_session_sync_glm54");
}
int ds4_session_sync_ling3vl(ds4_session *s, const ds4_tokens *prompt,
                             const ds4_ling3vl_image_input *images,
                             uint32_t image_count, char *err, size_t errlen) {
    (void)s; (void)prompt; (void)images; (void)image_count; (void)err; (void)errlen;
    STUB("ds4_session_sync_ling3vl");
}
int ds4_session_sync_ling32(ds4_session *s, const ds4_tokens *prompt,
                            const ds4_ling32_span *spans, uint32_t count,
                            uint32_t *kept, char *err, size_t errlen) {
    (void)s; (void)prompt; (void)spans; (void)count; (void)kept; (void)err; (void)errlen;
    STUB("ds4_session_sync_ling32");
}
int ds4_session_sync_step37(ds4_session *s, const ds4_tokens *prompt,
                             const ds4_step37_pixels *crops, uint32_t crop_count,
                             char *err, size_t errlen) {
    (void)s; (void)prompt; (void)crops; (void)crop_count; (void)err; (void)errlen;
    STUB("ds4_session_sync_step37");
}
void ds4_session_set_progress(ds4_session *s, ds4_session_progress_fn fn, void *ud) {
    (void)s;
    bridge_progress = fn;
    bridge_progress_ud = ud;
    bridge_progress_active = fn != NULL;
    if (fn) {
        bridge_progress_sets++;
    } else {
        bridge_progress_clears++;
    }
}
int ds4_session_eval(ds4_session *s, int token, char *err, size_t errlen) {
    (void)s; (void)token; (void)err; (void)errlen; STUB("ds4_session_eval");
}
int ds4_session_inkling_trial(ds4_session *s, int first, int max_tokens,
                               int *tokens, int *target, int cap,
                               char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target;
    (void)cap; (void)err; (void)errlen;
    STUB("ds4_session_inkling_trial");
}
int ds4_session_inkling_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_inkling_commit");
}
int ds4_session_step37_trial(ds4_session *s, int first, int max_tokens,
                               int *tokens, int *target, int cap,
                               char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target;
    (void)cap; (void)err; (void)errlen;
    STUB("ds4_session_step37_trial");
}
int ds4_host_gemma4_trial(ds4_session *s, int first, int max_tokens,
        int *tokens, int *target, int cap, char *err, size_t len) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)len;
    STUB("ds4_host_gemma4_trial");
}
int ds4_host_gemma4_commit(ds4_session *s, int keep, char *err, size_t len) {
    (void)s; (void)keep; (void)err; (void)len;
    STUB("ds4_host_gemma4_commit");
}
int ds4_session_step37_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_step37_commit");
}
bool ds4_session_dots3_mtp(ds4_session *s) {
    (void)s;
    STUB("ds4_session_dots3_mtp");
}
int ds4_session_naive_trial(ds4_session *s, int first, int max_tokens,
                             int *tokens, int *target, int cap, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)errlen;
    STUB("ds4_session_naive_trial");
}
int ds4_session_naive_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_naive_commit");
}
int ds4_session_beam_trial(ds4_session *s, int first, int max_tokens,
                           int *tokens, int *target, int cap, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)errlen;
    STUB("ds4_session_beam_trial");
}
int ds4_session_beam_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_beam_commit");
}
int ds4_session_agnes_trial(ds4_session *s, int first, int max_tokens,
                            int *tokens, int *target, int cap, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)errlen;
    STUB("ds4_session_agnes_trial");
}
int ds4_session_agnes_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_agnes_commit");
}
int ds4_session_iquest_trial(ds4_session *s, int first, int max_tokens,
        int *tokens, int *target, int capacity, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target;
    (void)capacity; (void)err; (void)errlen;
    STUB("ds4_session_iquest_trial");
}
int ds4_session_iquest_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_iquest_commit");
}

int ds4_session_mimo2_trial(ds4_session *s, int first, int max_tokens,
                           int *tokens, int *target, int cap,
                           char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target;
    (void)cap; (void)err; (void)errlen;
    STUB("ds4_session_mimo2_trial");
}

int ds4_session_glm53_trial(ds4_session *s, int first, int max_tokens,
        int *tokens, int *target, int cap, char *err, size_t len) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)len;
    STUB("ds4_session_glm53_trial");
}

int ds4_session_glm53_commit(ds4_session *s, int keep, char *err, size_t len) {
    (void)s; (void)keep; (void)err; (void)len;
    STUB("ds4_session_glm53_commit");
}

int ds4_session_ling31_trial(ds4_session *s, int first, int max_tokens,
        int *tokens, int *target, int cap, char *err, size_t len) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)len;
    STUB("ds4_session_ling31_trial");
}

int ds4_session_ling31_commit(ds4_session *s, int keep, char *err, size_t len) {
    (void)s; (void)keep; (void)err; (void)len;
    STUB("ds4_session_ling31_commit");
}

int ds4_session_ling33_propose(ds4_session *s, int first, float *confidence, int cap, char *err, size_t len) {
    (void)s; (void)first; (void)confidence; (void)cap; (void)err; (void)len;
    STUB("ds4_session_ling33_propose");
}
int ds4_session_hy4_trial(ds4_session *s, int first, int max_tokens,
                          int *tokens, int *target, int cap, char *err, size_t len) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)len;
    STUB("ds4_session_hy4_trial");
}
int ds4_session_hy4_commit(ds4_session *s, int keep, char *err, size_t len) {
    (void)s; (void)keep; (void)err; (void)len;
    STUB("ds4_session_hy4_commit");
}
int ds4_session_hy4_encode_vision(ds4_session *s, const float *pixels, uint32_t gh, uint32_t gw,
                                  float *rows, char *err, size_t len) {
    (void)s; (void)pixels; (void)gh; (void)gw; (void)rows; (void)err; (void)len;
    STUB("ds4_session_hy4_encode_vision");
}
int ds4_session_hy4_sync_media(ds4_session *s, const int32_t *tokens, int32_t n,
                               const struct ds4_hy4_span *spans, uint32_t count,
                               uint64_t tag, char *err, size_t len) {
    (void)s; (void)tokens; (void)n; (void)spans; (void)count; (void)tag; (void)err; (void)len;
    STUB("ds4_session_hy4_sync_media");
}
int ds4_session_mimo2_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_mimo2_commit");
}
int ds4_session_sync_keep(ds4_session *s, const int *tokens, int n_tokens) {
    (void)s; (void)tokens; (void)n_tokens;
    STUB("ds4_session_sync_keep");
}
int ds4_session_mimo2_encode_vision(ds4_session *s, const float *patches,
                                    unsigned n_patches, unsigned grid_h, unsigned grid_w,
                                    float *out, char *err, size_t errlen) {
    (void)s; (void)patches; (void)n_patches; (void)grid_h; (void)grid_w; (void)out;
    (void)err; (void)errlen;
    STUB("ds4_session_mimo2_encode_vision");
}
int ds4_session_mimo2_encode_audio(ds4_session *s, const float *mel, unsigned frames,
                                   float *out, unsigned cap, unsigned *rows,
                                   char *err, size_t errlen) {
    (void)s; (void)mel; (void)frames; (void)out; (void)cap; (void)rows;
    (void)err; (void)errlen;
    STUB("ds4_session_mimo2_encode_audio");
}
int ds4_session_mimo2_sync_media(ds4_session *s, const int *tokens, int n_tokens,
                                 const unsigned *starts, const unsigned *counts,
                                 const float *const *rows, unsigned nspans,
                                 uint64_t tag, char *err, size_t errlen) {
    (void)s; (void)tokens; (void)n_tokens; (void)starts; (void)counts;
    (void)rows; (void)nspans; (void)tag; (void)err; (void)errlen;
    STUB("ds4_session_mimo2_sync_media");
}
int ds4_session_minimax_trial(ds4_session *s, int first, int max_tokens,
                              int *tokens, int *target, int cap, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)errlen;
    STUB("ds4_session_minimax_trial");
}
int ds4_session_minimax_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_minimax_commit");
}
int ds4_session_minimax_encode_vision(ds4_session *s, const float *patches, unsigned grid_t,
                                      unsigned grid_h, unsigned grid_w, float *out,
                                      char *err, size_t errlen) {
    (void)s; (void)patches; (void)grid_t; (void)grid_h; (void)grid_w; (void)out;
    (void)err; (void)errlen;
    STUB("ds4_session_minimax_encode_vision");
}
int ds4_session_minimax_sync_media(ds4_session *s, const int *tokens, int n_tokens,
                                   const unsigned *starts, const unsigned *counts,
                                   const float *const *rows, unsigned nspans,
                                   uint64_t tag, char *err, size_t errlen) {
    (void)s; (void)tokens; (void)n_tokens; (void)starts; (void)counts;
    (void)rows; (void)nspans; (void)tag; (void)err; (void)errlen;
    STUB("ds4_session_minimax_sync_media");
}
int ds4_session_xing41_mtp_logits(ds4_session *s, float *out, int count) {
    (void)s; (void)out; (void)count;
    STUB("ds4_session_xing41_mtp_logits");
}

int ds4_session_xing41_trial(ds4_session *s, int first, int max_tokens,
                               int *tokens, int *target, int cap, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)errlen;
    STUB("ds4_session_xing41_trial");
}

int ds4_session_nemo_trial(ds4_session *s, int first, int max_tokens,
                               int *tokens, int *target, int cap, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)errlen;
    STUB("ds4_session_nemo_trial");
}
int ds4_session_glm54_trial(ds4_session *s, int first, int max_tokens,
                               int *tokens, int *target, int cap, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)errlen;
    STUB("ds4_session_glm54_trial");
}
int ds4_session_ernie_trial(ds4_session *s, int first, int max_tokens,
                               int *tokens, int *target, int cap, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)errlen;
    STUB("ds4_session_ernie_trial");
}
int ds4_session_xing41_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_xing41_commit");
}

int ds4_session_nemo_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_nemo_commit");
}
int ds4_session_glm54_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_glm54_commit");
}
int ds4_session_ernie_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_ernie_commit");
}
int ds4_session_inkling2_trial(ds4_session *s, int first, int max_tokens,
                               int *tokens, int *target, int cap, char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target; (void)cap;
    (void)err; (void)errlen;
    STUB("ds4_session_inkling2_trial");
}
int ds4_session_inkling2_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_inkling2_commit");
}
int ds4_session_inkling2_encode_vision(ds4_session *s, const float *pixels, unsigned rows, unsigned cols,
                                       float *out, char *err, size_t errlen) {
    (void)s; (void)pixels; (void)rows; (void)cols; (void)out; (void)err; (void)errlen;
    STUB("ds4_session_inkling2_encode_vision");
}
int ds4_session_inkling2_media_keep(ds4_session *s, const int *tokens, int n_tokens,
                                    const unsigned *starts, const unsigned *counts,
                                    const uint64_t *tags, unsigned nspans) {
    (void)s; (void)tokens; (void)n_tokens; (void)starts; (void)counts; (void)tags; (void)nspans;
    STUB("ds4_session_inkling2_media_keep");
}
int ds4_session_inkling2_sync_media(ds4_session *s, const int *tokens, int n_tokens,
                                    const unsigned *starts, const unsigned *counts,
                                    const uint64_t *tags, const float *const *rows,
                                    unsigned nspans, char *err, size_t errlen) {
    (void)s; (void)tokens; (void)n_tokens; (void)starts; (void)counts;
    (void)tags; (void)rows; (void)nspans; (void)err; (void)errlen;
    STUB("ds4_session_inkling2_sync_media");
}
int ds4_session_dots3_trial(ds4_session *s, int first, int max_tokens,
                           int *tokens, int *target, int cap,
                           char *err, size_t errlen) {
    (void)s; (void)first; (void)max_tokens; (void)tokens; (void)target;
    (void)cap; (void)err; (void)errlen;
    STUB("ds4_session_dots3_trial");
}
int ds4_session_dots3_commit(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)keep; (void)err; (void)errlen;
    STUB("ds4_session_dots3_commit");
}
int ds4_session_eval_speculative_argmax(ds4_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen) {
    (void)s; (void)first_token; (void)max_tokens; (void)eos_token;
    (void)accepted; (void)accepted_cap; (void)err; (void)errlen;
    STUB("ds4_session_eval_speculative_argmax");
}
int ds4_session_layer_slice_reset(ds4_session *s, char *err, size_t errlen) {
    (void)s; (void)err; (void)errlen;
    STUB("ds4_session_layer_slice_reset");
}
int ds4_session_eval_layer_slice(ds4_session *s,
                                 const int *tokens,
                                 uint32_t n_tokens,
                                 uint32_t pos0,
                                 uint32_t layer_start,
                                 uint32_t layer_end,
                                 const float *input_hc,
                                 float *output_hc,
                                 bool output_logits,
                                 float *logits,
                                 char *err,
                                 size_t errlen) {
    (void)s; (void)tokens; (void)n_tokens; (void)pos0;
    (void)layer_start; (void)layer_end; (void)input_hc; (void)output_hc;
    (void)output_logits; (void)logits; (void)err; (void)errlen;
    STUB("ds4_session_eval_layer_slice");
}
int ds4_session_argmax(ds4_session *s) { (void)s; STUB("ds4_session_argmax"); }
int ds4_session_argmax_excluding(ds4_session *s, int excluded_id) {
    (void)s; (void)excluded_id; STUB("ds4_session_argmax_excluding");
}
int ds4_session_ctx(ds4_session *s) { (void)s; STUB("ds4_session_ctx"); }
int ds4_session_graph_pending(const ds4_session *s) {
    (void)s; STUB("ds4_session_graph_pending");
}
void ds4_session_rewind(ds4_session *s, int pos) {
    (void)s; (void)pos; STUB("ds4_session_rewind");
}
void ds4_session_invalidate(ds4_session *s) { (void)s; STUB("ds4_session_invalidate"); }
uint64_t ds4_session_generation(const ds4_session *s) {
    (void)s; STUB("ds4_session_generation");
}
int ds4_session_prefill_cap(ds4_session *s) { (void)s; STUB("ds4_session_prefill_cap"); }
uint64_t ds4_session_payload_bytes(ds4_session *s) { (void)s; STUB("ds4_session_payload_bytes"); }
int ds4_session_distributed_route_ready(ds4_session *s, char *err, size_t errlen) {
    (void)err; (void)errlen;
    if (!s) {
        STUB("ds4_session_distributed_route_ready");
    }
    return bridge_dist_route_ready;
}
void ds4_set_host_sampler(ds4_host_sample_fn fn) {
    (void)fn;
    STUB("ds4_set_host_sampler");
}
void ds4_set_agnes_rows(ds4_agnes_rows_fn fn) {
    (void)fn;
    STUB("ds4_set_agnes_rows");
}
void ds4_session_set_spec_sampler(ds4_session *s, ds4_spec_verify_fn verify, void *ud) {
    (void)s; (void)verify; (void)ud;
    STUB("ds4_session_set_spec_sampler");
}
int ds4_session_sample_excluding(ds4_session *s, float temperature,
                                 int top_k, float top_p, float min_p,
                                 uint64_t *rng, int excluded_id) {
    (void)s; (void)temperature; (void)top_k; (void)top_p;
    (void)min_p; (void)rng; (void)excluded_id;
    STUB("ds4_session_sample_excluding");
}
int ds4_session_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    (void)s; (void)fp; (void)err; (void)errlen; STUB("ds4_session_save_payload");
}
int ds4_session_save_layer_payload(ds4_session *s, FILE *fp,
                                   uint32_t layer_start, uint32_t layer_end,
                                   char *err, size_t errlen) {
    (void)s; (void)fp; (void)layer_start; (void)layer_end;
    (void)err; (void)errlen;
    STUB("ds4_session_save_layer_payload");
}
int ds4_session_load_layer_payload(ds4_session *s, FILE *fp,
                                   uint64_t payload_bytes,
                                   const int *tokens, uint32_t n_tokens,
                                   uint32_t layer_start, uint32_t layer_end,
                                   char *err, size_t errlen) {
    (void)s; (void)fp; (void)payload_bytes; (void)tokens; (void)n_tokens;
    (void)layer_start; (void)layer_end; (void)err; (void)errlen;
    STUB("ds4_session_load_layer_payload");
}
int ds4_session_load_payload(ds4_session *s, FILE *fp, uint64_t payload_bytes,
                             char *err, size_t errlen) {
    (void)s; (void)err; (void)errlen;
    bridge_payload_load_calls++;
    bridge_payload_load_offset = (int64_t)ftello(fp);
    bridge_payload_load_bytes = payload_bytes;
    return 0;
}
int ds4_session_save_snapshot(ds4_session *s, ds4_session_snapshot *snap,
                              char *err, size_t errlen) {
    (void)s; (void)snap; (void)err; (void)errlen;
    STUB("ds4_session_save_snapshot");
}
int ds4_session_load_snapshot(ds4_session *s, const ds4_session_snapshot *snap,
                              char *err, size_t errlen) {
    (void)s; (void)snap; (void)err; (void)errlen;
    STUB("ds4_session_load_snapshot");
}
void ds4_session_snapshot_free(ds4_session_snapshot *snap) { (void)snap; }
int ds4_session_top_logprobs(ds4_session *s, ds4_token_score *out, int k) {
    (void)s; (void)out; (void)k; STUB("ds4_session_top_logprobs");
}
int ds4_session_copy_logits(ds4_session *s, float *out, int cap) {
    (void)s; (void)out; (void)cap; STUB("ds4_session_copy_logits");
}
int ds4_session_output_head_bench(ds4_session *s, int iters, FILE *fp,
                                  char *err, size_t errlen) {
    (void)s; (void)iters; (void)fp; (void)err; (void)errlen;
    STUB("ds4_session_output_head_bench");
}

int ds4_batch_ctx_create_fit(ds4_engine *e, int ctx_size, int max_seq,
                             int max_total_tokens, ds4_batch_ctx **out,
                             char *err, size_t errlen) {
    (void)e; (void)ctx_size; (void)max_seq; (void)max_total_tokens;
    (void)out; (void)err; (void)errlen;
    STUB("ds4_batch_ctx_create_fit");
}
void ds4_batch_ctx_destroy(ds4_batch_ctx *ctx) { (void)ctx; }
int ds4_batch_ctx_max_seq(const ds4_batch_ctx *ctx) {
    (void)ctx;
    return bridge_batch_max_seq;
}
int ds4_batch_ctx_raw_cap(const ds4_batch_ctx *ctx) { (void)ctx; return 0; }
int ds4_batch_ctx_seq_cap(const ds4_batch_ctx *ctx) { (void)ctx; return 0; }
bool ds4_batch_ctx_supports_partial_reuse(const ds4_batch_ctx *ctx) {
    (void)ctx;
    return false;
}
int ds4_batch_ctx_partial_keep(ds4_batch_ctx *ctx, int bank, int cut, int prompt) {
    (void)ctx; (void)bank; (void)cut; (void)prompt;
    return 0;
}
uint64_t ds4_batch_ctx_trim_free(ds4_batch_ctx *ctx, uint64_t want_bytes) {
    (void)ctx;
    (void)want_bytes;
    return 0;
}
int ds4_engine_batched_generate_ctx(ds4_batch_ctx *ctx,
                                    const ds4_tokens *prompts, int n,
                                    const int *max_new_tokens,
                                    const int *eos_ids,
                                    ds4_batch_gen_result *out,
                                    char *err, size_t errlen) {
    (void)ctx; (void)err; (void)errlen;
    bridge_static_batch_calls++;
    bridge_static_batch_n = n;
    for (int i = 0; i < n; i++) {
        bridge_static_batch_prompt_lens[i] = prompts[i].len;
        bridge_static_batch_max_new[i] = max_new_tokens[i];
        bridge_static_batch_eos[i] = eos_ids[i];
    }
    out[0].tokens = malloc(2 * sizeof(*out[0].tokens));
    out[1].tokens = malloc(3 * sizeof(*out[1].tokens));
    if (!out[0].tokens || !out[1].tokens) {
        free(out[0].tokens);
        free(out[1].tokens);
        out[0].tokens = NULL;
        out[1].tokens = NULL;
        return 1;
    }
    out[0].tokens[0] = 101;
    out[0].tokens[1] = 102;
    out[0].n_tokens = 2;
    out[0].finish = 1;
    out[1].tokens[0] = 201;
    out[1].tokens[1] = 202;
    out[1].tokens[2] = 203;
    out[1].n_tokens = 3;
    out[1].finish = 0;
    return 0;
}
int ds4_batch_ctx_bank_committed(const ds4_batch_ctx *ctx, int bank,
                                 const int **tokens) {
    (void)ctx;
    if (bank < 0 || bank >= bridge_batch_max_seq) {
        if (tokens) *tokens = NULL;
        return 0;
    }
    if (tokens) {
        *tokens = bridge_bank_committed > 0 ? bridge_bank_tokens : NULL;
    }
    return bridge_bank_committed;
}
uint64_t ds4_batch_ctx_bank_generation(const ds4_batch_ctx *ctx, int bank) {
    (void)ctx;
    return bank >= 0 && bank < bridge_batch_max_seq ? bridge_bank_generation : 0;
}
int ds4_cont_bank_save_payload(ds4_batch_ctx *ctx, uint32_t bank, FILE *fp,
                               char *err, size_t errlen) {
    (void)ctx; (void)bank;
    bridge_bank_save_calls++;
    if (bridge_bank_save_result != 0) {
        if (err && errlen) snprintf(err, errlen, "bank save failed");
        return fwrite("HALF", 1, 4, fp) == 4 ? bridge_bank_save_result : -1;
    }
    return fwrite("BANK", 1, 4, fp) == 4 ? 0 : 1;
}
int ds4_cont_bank_restore_payload(ds4_batch_ctx *ctx, uint32_t bank, FILE *fp,
                                  uint64_t payload_bytes,
                                  char *err, size_t errlen) {
    (void)ctx; (void)bank; (void)err; (void)errlen;
    bridge_bank_load_calls++;
    bridge_bank_load_offset = (int64_t)ftello(fp);
    bridge_bank_load_bytes = payload_bytes;
    return 0;
}
int ds4_engine_continuous_generate(ds4_batch_ctx *ctx,
                                   int (*admit)(void *ud, ds4_cont_request *req),
                                   int (*on_token)(void *ud, void *user, int token),
                                   void (*on_done)(void *ud, void *user,
                                                   const int *tokens, int n, int finish),
                                   void *ud, char *err, size_t errlen) {
    (void)ctx; (void)on_token;
    (void)err; (void)errlen;
    if (bridge_cont_run == 2) {
        ds4_cont_request first = {0};
        ds4_cont_request second = {0};
        if (!admit(ud, &first) || !admit(ud, &second) ||
            !first.sample_exclude || second.sample_exclude ||
            first.sample_exclude(ud, first.user) != 71) {
            return 1;
        }
        return 0;
    }
    if (bridge_cont_run) {
        static const int tokens[] = {1, 2, 3, 4, 5};
        on_done(ud, (void *)42, tokens, 5, 1);
        return 0;
    }
    STUB("ds4_engine_continuous_generate");
}

int ds4_cont_last_done_stats(const ds4_batch_ctx *ctx,
                             ds4_cont_seq_stats *out) {
    (void)ctx;
    if (!bridge_cont_run || !out) {
        return 0;
    }
    *out = bridge_cont_stats;
    return 1;
}

int ds4_qwen_image_probe(const uint8_t *data, size_t data_len,
                         ds4_qwen_image_info *info,
                         char *err, size_t errlen) {
    if (!data || data_len != 3 || !info) {
        if (err && errlen) snprintf(err, errlen, "bad image probe");
        return 1;
    }
    *info = (ds4_qwen_image_info){
        .source_width = 1,
        .source_height = 2,
        .resized_width = 256,
        .resized_height = 512,
        .grid_h = 32,
        .grid_w = 16,
        .token_count = 128,
    };
    return 0;
}

int ds4_qwen_image_pixel_hash(const uint8_t *data, size_t data_len,
                              uint64_t *hash,
                              char *err, size_t errlen) {
    if (!data || data_len != 3 || !hash) {
        if (err && errlen) snprintf(err, errlen, "bad image hash");
        return 1;
    }
    *hash = UINT64_C(0x0123456789abcdef);
    return 0;
}

int ds4_gpu_mem_census_read(int consumer_class, int domain, ds4_mem_cell *out) {
    (void)consumer_class; (void)domain; (void)out;
    return 1;
}
uint64_t ds4_gpu_mem_census_faults(void) { return 0; }
uint64_t ds4_gpu_mem_census_epoch_begin(void) { return 0; }
int ds4_gpu_mem_census_epoch_verify(uint64_t began) { return began == 0; }
int ds4_gpu_mem_observe(ds4_mem_observation *out) {
    if (out) {
        memset(out, 0, sizeof(*out));
        out->status = DS4_MEMOBS_UNSUPPORTED;
        out->source = DS4_MEMOBS_SRC_NONE;
    }
    return 1;
}
uint64_t ds4_gpu_substrate_outstanding(void) { return 0; }

int ds4_dist_prepare_engine_options(const ds4_dist_options *opt,
                                    ds4_engine_options *engine,
                                    char *err, size_t errlen) {
    (void)err; (void)errlen;
    if (!opt || !engine) {
        STUB("ds4_dist_prepare_engine_options");
    }
    bridge_dist_prepare_calls++;
    engine->distributed = *opt;
    if (opt->role != DS4_DISTRIBUTED_NONE) {
        engine->load_slice = true;
        engine->load_layer_start = opt->layers.start;
        engine->load_layer_end = opt->layers.has_output ? UINT32_MAX : opt->layers.end;
        engine->load_output = opt->layers.has_output ||
                              opt->role == DS4_DISTRIBUTED_COORDINATOR;
    }
    return 0;
}

/* ---- V4.1 (ds41) run surface (ds41_forward.h) -----------------------------
 * The bridge's ds4_bridge_v41_* entries reference these (unit F onward:
 * the switches, the sampling face, the feed, the zchain mount).  The null
 * oracle never calls a ds4_bridge_v41_* entry, so the stubs only need to
 * link; they stay inert if a future oracle does call one (the generate
 * entry returns its failure code, the feed opens to NULL). */

void ds4_engine_v41_set_dspark(int mode) { (void)mode; }
void ds4_engine_v41_set_graph(int on) { (void)on; }
void ds4_engine_v41_set_emit_trace(int on) { (void)on; }
void ds4_engine_v41_set_prof(int on) { (void)on; }
void ds4_engine_v41_last_spec_stats(int *rounds, int *offered, int *accepted) {
    if (rounds) *rounds = 0;
    if (offered) *offered = 0;
    if (accepted) *accepted = 0;
}
void ds4_engine_set_decode_sampling(const ds4_decode_sampling *sp) { (void)sp; }
void ds4_engine_v41_set_progress(int (*cb)(void *ud, const char *event, int current, int total),
                                 void *ud) {
    (void)cb; (void)ud;
}
int ds4_v41_engram_count(void *engine) { (void)engine; return 0; }
ds4_v41_feed *ds4_v41_feed_open(void *engine, int n_prompt, ds4_v41_rows_fn fn, void *ud,
                                ds4_v41_wait_fn wait, void *wait_ud,
                                ds4_v41_next_fn next, void *next_ud) {
    (void)engine; (void)n_prompt; (void)fn; (void)ud; (void)wait; (void)wait_ud;
    (void)next; (void)next_ud;
    return NULL;
}
void ds4_v41_feed_close(ds4_v41_feed *f) { (void)f; }
const ds41_engram_feed *ds4_v41_feed_handle(const ds4_v41_feed *f) {
    (void)f;
    return NULL;
}
int ds4_v41_generate_argmax(void *engine, const int *prompt, int n_prompt, int n_predict,
                            int no_engram, int verify_k, struct ds4_v41_images *imgs,
                            const ds41_engram_feed *feed,
                            int (*emit)(int token, void *ud), void *ud) {
    (void)engine; (void)prompt; (void)n_prompt; (void)n_predict; (void)no_engram;
    (void)verify_k; (void)imgs; (void)feed; (void)emit; (void)ud;
    return 1;
}
/* The vision image set: the null engine takes no images, so build refuses and
 * the others are inert (the real GPU-side definitions live in
 * ds4_ds41_vision.inc). */
struct ds4_v41_images *ds4_v41_images_build(const ds4_v41_image_src *in, int n,
                                            const int32_t *row_of, uint32_t np, uint32_t n_rows, const uint64_t *sig_of) {
    (void)in; (void)n; (void)row_of; (void)np; (void)n_rows; (void)sig_of;
    return NULL;
}
void ds4_v41_images_free(struct ds4_v41_images *S) { (void)S; }
uint64_t ds4_v41_images_bytes(const struct ds4_v41_images *S) { (void)S; return 0; }
int ds4_v41_trim_vision(void) { return 0; }
uint64_t ds4_v41_prefill_bytes(void *engine, int n_prompt) { (void)engine; (void)n_prompt; return 0; }
/* The golden gate's tower entry (the real GPU-side definitions live in
 * ds4_ds41_vision.inc): the null engine carries no tower. */
int ds4_v41_has_vision(void *engine) { (void)engine; return 0; }
float *v41_vision_run(void *engine, const float *patches, uint64_t patches_len,
                      uint32_t n_vit_h, uint32_t n_vit_w,
                      uint32_t *n_llm_h, uint32_t *n_llm_w) {
    (void)engine; (void)patches; (void)patches_len; (void)n_vit_h; (void)n_vit_w; (void)n_llm_h; (void)n_llm_w;
    return NULL;
}
void ds4_engine_v41_set_kv_reuse(int on) { (void)on; }
int ds4_engine_v41_last_reused(void) { return 0; }
uint32_t v41_kvreuse_peek(const int32_t *prompt, uint32_t np, const uint64_t *sig) { (void)prompt; (void)np; (void)sig; return 0; }
void v41_kvreuse_note_mount(int has_mount, uint64_t hash) { (void)has_mount; (void)hash; }
uint32_t v41_kvreuse_turn_key(int32_t *out, uint32_t cap) {
    (void)out; (void)cap; return 0u;
}
/* The disk half (item 4): the null engine owns no checkpoint, so export has
 * nothing to write and import is a miss -- the real early returns at
 * ds4_ds41_kvreuse.inc:301 and :340. */
int v41_kvreuse_export(const char *path, int cls) { (void)path; (void)cls; return 0; }
int v41_kvreuse_import(const char *path, uint64_t offset, uint64_t bytes,
                       const int32_t *tokens, uint32_t n) {
    (void)path; (void)offset; (void)bytes; (void)tokens; (void)n;
    return 0;
}
int ds4_v41_zchain_gr_set(void *engine, uint32_t il, const float *data, uint32_t n_expert,
                          uint32_t n_embd) {
    (void)engine; (void)il; (void)data; (void)n_expert; (void)n_embd;
    return 0;
}
int ds4_v41_zchain_rb_set(void *engine, uint32_t il, const float *delta, uint32_t n_expert) {
    (void)engine; (void)il; (void)delta; (void)n_expert;
    return 0;
}
void ds4_v41_zchain_rb_clear(void) {}
