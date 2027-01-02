#!/usr/bin/env python3
"""Compile family_cont_spec's accepted-prefix loop and commit over stub sessions.

A request that finishes inside the accepted prefix must leave its last token
pending, as ordinary decode does: the server keys the bank by every generated
token but the last. Every accepted draft still counts as a hit. A static row
(no token listener) also finishes at the host's stop set; a streaming row
leaves stops to the host. A token the host forces ends the prefix and is asked
for once: the host counts it as handed out."""
import subprocess, tempfile
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
s = (repo / 'ds4.c').read_text()
fn = s.index('static int family_cont_spec(')
a = s.index('    int emitted = 1;', fn)
last = '    if (rows < emitted) { ds4_metric_add(&ds4_metrics_get()->spec_hits, 1u); }'
b = s.index(last, a) + len(last)
f = s.index('static bool cont_spec_forced(')
forced = s[f:s.index('\n}\n', f) + 3]
h = s.index('static int family_cont_override(')
override = s[h:s.index('\n}\n', h) + 3]
code = r'''
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#define DS4_SAMPLE_OVERRIDE_NONE (-1)
#define DS4_SAMPLE_OVERRIDE_GREEDY (-2)
#define DS4_SAMPLE_OVERRIDE_IS_TOKEN(v) ((v) >= 0)
FORCED
typedef struct { uint64_t tokens_decoded, spec_hits; } metrics_t;
static metrics_t metrics;
static metrics_t *ds4_metrics_get(void) { return &metrics; }
static void ds4_metric_add(uint64_t *v, uint64_t n) { *v += n; }
static void ds4_metrics_window_add(int a, int b, int c) { (void)a; (void)b; (void)c; }
typedef struct { int unused; } ds4_session;
static int landed;
/* Every family commit lands `keep` trial rows and counts keep - 1 hits. */
static int land(ds4_session *s, int keep, char *err, size_t errlen) {
    (void)s; (void)err; (void)errlen;
    landed = keep;
    if (keep > 1) { ds4_metric_add(&metrics.spec_hits, (uint64_t)keep - 1u); }
    return 0;
}
#define ds4_session_agnes_commit land
#define ds4_session_glm53_commit land
#define ds4_session_hy4_commit land
#define ds4_session_iquest_commit land
#define ds4_session_ling31_commit land
#define ds4_session_naive_commit land
#define ds4_session_step37_commit land
typedef struct {
    int (*sample_exclude)(void *, void *);
    int (*sample_override)(void *, void *);
    int due;
    uint32_t due_at;
    void *user;
    int *generated;
    uint32_t generated_len, max_new;
    int current, eos;
    float temperature;
} ds4_family_cont_bank;
typedef ds4_family_cont_bank bank_t;
OVERRIDE
static int abort_at, greedy_after, host_stop, force_after;
enum { FORCED_TOKEN = 99 };
/* host_static_stop with a one-token host stop set. */
static bool host_static_stop(const void *ctx, int (*on_token)(void *, void *, int), int token) {
    (void)ctx;
    return !on_token && token == host_stop;
}
static int deliver(void *ud, void *user, int token) { (void)ud; (void)user; return token != abort_at; }
/* Tool syntax: the position after `greedy_after` takes the argmax, the one
 * after `force_after` a token that is handed out once. */
static int override_at(void *ud, void *user) {
    (void)ud;
    if (((bank_t *)user)->current == force_after) {
        force_after = -1;
        return FORCED_TOKEN;
    }
    return ((bank_t *)user)->current == greedy_after ? DS4_SAMPLE_OVERRIDE_GREEDY
                                                     : DS4_SAMPLE_OVERRIDE_NONE;
}

/* Trial [10, 11, 12, 13] after 10 was emitted; returns the rows landed. */
static int step(int keep, uint32_t max_new, int eos, int abort_token, float temperature,
                int greedy_token, int stop_token, int force_token, bool streaming, uint64_t *hits,
                int *next) {
    int generated[8] = {10};
    bank_t bank = {.generated = generated, .generated_len = 1, .max_new = max_new, .current = 10,
                   .eos = eos, .temperature = temperature, .sample_override = override_at};
    bank.user = &bank;
    bank_t *cb = &bank;
    const int tokens[4] = {10, 11, 12, 13};
    int graph = 0;
    void *hr = &graph, *gr = NULL, *ir = NULL, *lr = NULL, *nr = NULL, *qr = NULL, *ud = NULL;
    int (*on_token)(void *, void *, int) = streaming ? deliver : NULL;
    const void *ctx = NULL;
    ds4_session s = {0};
    char err[16];
    const size_t errlen = sizeof(err);
    abort_at = abort_token;
    greedy_after = greedy_token;
    host_stop = stop_token;
    force_after = force_token;
    metrics.spec_hits = 0;
    landed = 0;
BODY
    *next = finished ? DS4_SAMPLE_OVERRIDE_NONE : family_cont_override(cb, ud);
    *hits = metrics.spec_hits;
    return landed;
fail:
    return -1;
}

int main(void) {
    static const struct {
        const char *name; int keep; uint32_t max_new; int eos, abort_token; float temperature;
        int greedy_token, stop_token, force_token; bool streaming; int rows; uint64_t hits; int next;
    } cases[] = {
        {"length_inside", 3, 3, -1, -1, 0.0f, -1, -1, -1, true, 2, 2, DS4_SAMPLE_OVERRIDE_NONE},
        {"eos_inside", 3, 8, 12, -1, 0.0f, -1, -1, -1, true, 2, 2, DS4_SAMPLE_OVERRIDE_NONE},
        {"abort_inside", 3, 8, -1, 11, 0.0f, -1, -1, -1, true, 1, 1, DS4_SAMPLE_OVERRIDE_NONE},
        {"running", 3, 8, -1, -1, 0.0f, -1, -1, -1, true, 3, 2, DS4_SAMPLE_OVERRIDE_NONE},
        /* A sampling bank stops before a greedy position; argmax drafts pass it. */
        {"greedy_sampled", 3, 8, -1, -1, 1.0f, 11, -1, -1, true, 2, 1, DS4_SAMPLE_OVERRIDE_GREEDY},
        {"greedy_argmax", 3, 8, -1, -1, 0.0f, 11, -1, -1, true, 3, 2, DS4_SAMPLE_OVERRIDE_NONE},
        /* A forced token ends the prefix, greedy or not, and is the next one. */
        {"forced_inside", 3, 8, -1, -1, 0.0f, -1, -1, 11, true, 2, 1, FORCED_TOKEN},
        {"forced_first", 3, 8, -1, -1, 1.0f, -1, -1, 10, true, 1, 0, FORCED_TOKEN},
        /* A host stop ends a static row like EOS; a streaming row runs on. */
        {"stop_static", 3, 8, -1, -1, 0.0f, -1, 12, -1, false, 2, 2, DS4_SAMPLE_OVERRIDE_NONE},
        {"stop_streaming", 3, 8, -1, -1, 0.0f, -1, 12, -1, true, 3, 2, DS4_SAMPLE_OVERRIDE_NONE},
    };
    int ok = 1;
    printf("{");
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        uint64_t hits = 0;
        int next = 0;
        const int rows = step(cases[i].keep, cases[i].max_new, cases[i].eos, cases[i].abort_token,
                              cases[i].temperature, cases[i].greedy_token, cases[i].stop_token,
                              cases[i].force_token, cases[i].streaming, &hits, &next);
        const int pass = rows == cases[i].rows && hits == cases[i].hits && next == cases[i].next;
        ok &= pass;
        printf("%s\"%s\":{\"rows\":%d,\"hits\":%llu,\"pass\":%s}", i ? "," : "", cases[i].name, rows,
               (unsigned long long)hits, pass ? "true" : "false");
    }
    printf("}\n");
    return ok ? 0 : 1;
}
'''.replace('BODY', s[a:b]).replace('FORCED\n', forced).replace('OVERRIDE\n', override, 1)
with tempfile.TemporaryDirectory() as t:
    p = Path(t)
    (p / 'finish.c').write_text(code)
    subprocess.run(['cc', '-std=gnu11', '-O2', '-Wall', '-Werror', str(p / 'finish.c'), '-o', str(p / 'finish')], check=True)
    raise SystemExit(subprocess.run([str(p / 'finish')]).returncode)
