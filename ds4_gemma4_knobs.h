#ifndef DS4_GEMMA4_KNOBS_H
#define DS4_GEMMA4_KNOBS_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Gemma-4 switches are DS4_GEMMA4_* environment variables read where they
 * are used, as every family's kernel switches are (docs/models/gemma4-vq.md,
 * Diagnostic switches). A switch is on for 1, true or on. */
static inline int ds4_gemma4_knob_bool(const char *env) {
    const char *v = getenv(env);
    return v && (strcmp(v, "1") == 0 || strcmp(v, "true") == 0 || strcmp(v, "on") == 0);
}

/* A default-on path is off only for 0, false or off. */
static inline int ds4_gemma4_knob_off(const char *env) {
    const char *v = getenv(env);
    return v && (strcmp(v, "0") == 0 || strcmp(v, "false") == 0 || strcmp(v, "off") == 0);
}

/* Copy the drafter to device memory at MTP create. Opt-in: the 4070 SUPER
 * win comes from a PCIe read per projection, which a unified-memory GB10
 * does not establish. Unset keeps the part's host map. */
static inline int ds4_gemma4_knob_drafter_device(void) {
    return ds4_gemma4_knob_bool("DS4_GEMMA4_DRAFTER_DEVICE");
}

static inline uint64_t gemma4_drafter_device_bytes(uint64_t map_size) {
    return ds4_gemma4_knob_drafter_device() ? map_size : 0;
}

/* Keys per split-K CTA: 64 by default (the GB10 span sweep), 16..4096. */
static inline uint32_t ds4_gemma4_knob_split_span(void) {
    const char *v = getenv("DS4_GEMMA4_ATTN_SPLIT_SPAN");
    long span = v ? strtol(v, NULL, 10) : 0;
    if (span <= 0) { span = 64; }
    if (span < 16) { span = 16; }
    if (span > 4096) { span = 4096; }
    return (uint32_t)span;
}

/* Host expert pool width: 20 threads by default, never more than the online
 * CPUs (the workers spin between sweeps) and at most 64. */
static inline uint32_t ds4_gemma4_knob_cpu_threads(void) {
    const char *v = getenv("DS4_GEMMA4_CPU_MOE_THREADS");
    long threads = v ? strtol(v, NULL, 10) : 0;
    if (threads <= 0) { threads = 20; }
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus > 0 && threads > cpus) { threads = cpus; }
    if (threads > 64) { threads = 64; }
    return (uint32_t)threads;
}

/* Cache-miss policy: DS4_GEMMA4_MOE_MISS=cpu computes the route on the host;
 * anything else evicts a resident slot. */
static inline int ds4_gemma4_knob_miss_cpu(void) {
    const char *v = getenv("DS4_GEMMA4_MOE_MISS");
    return v && strcmp(v, "cpu") == 0;
}

/* Full-layer KV: DS4_GEMMA4_FULL_KV=fp8 keeps E4M3 rows, otherwise BF16. */
static inline int ds4_gemma4_knob_full_kv_fp8(void) {
    const char *v = getenv("DS4_GEMMA4_FULL_KV");
    return v && strcmp(v, "fp8") == 0;
}

/* Prefill rows per forward; 0 keeps the bind's min(ctx, 512) default. */
static inline uint32_t ds4_gemma4_knob_prefill_chunk(void) {
    const char *v = getenv("DS4_GEMMA4_PREFILL_CHUNK");
    if (!v || !*v) { return 0; }
    char *end = NULL;
    const unsigned long parsed = strtoul(v, &end, 10);
    if (end == v || *end || parsed == 0ul || parsed > UINT32_MAX) { return 0; }
    return (uint32_t)parsed;
}

/* Eagerly read and scan the full 262,144-float logits vector after every
 * forward (DS4_GEMMA4_READ_LOGITS=1 or DS4_GEMMA4_DEBUG=1). Off by default:
 * greedy decode reads only the 4-byte device argmax and materializes host
 * logits lazily when a sampler, logprob query or snapshot asks for them. */
static inline int ds4_gemma4_knob_read_logits(void) {
    return ds4_gemma4_knob_bool("DS4_GEMMA4_READ_LOGITS") ||
           ds4_gemma4_knob_bool("DS4_GEMMA4_DEBUG");
}

/* DS4_GEMMA4_NO_GRAPH=1 runs every decode step by direct dispatch. The
 * capture is the default once it is adopted, so the switch names the escape,
 * not the feature; the graph gate runs both arms against it. */
static inline int ds4_gemma4_knob_no_graph(void) {
    return ds4_gemma4_knob_bool("DS4_GEMMA4_NO_GRAPH");
}

#endif
