#include "ds4_xing41_io.h"

static bool xing_restore_ring(xing_gpu_graph *g, uint32_t keep) {
    for (unsigned il = 0; il < XING_LAYERS + (g->mtp_work != NULL); il++) {
        uint32_t old = g->position - (il == XING_LAYERS);
        if (!xing_rewind_ring(g, il, old, keep)) { return false; }
    }
    g->position = keep;
    g->mtp_frontier = 0;
    g->resume_mtp = g->mtp_work != NULL;
    return true;
}

static int xing_sync_keep(ds4_session *s, const ds4_tokens *p) {
    if (!s->xing || !s->checkpoint_valid || s->xing->position != (uint32_t)s->checkpoint.len) {
        return 0;
    }
    uint32_t keep = session_keep_prefix(s, p);
    // Replay the last common target row to reconstruct the predictor's hidden input.
    // Its predictor KV row was committed already and is kept during the replay.
    if (s->xing->mtp_work && keep && keep < s->xing->position) { keep--; }
    return (int)keep;
}

static int xing_run(ds4_session *s, int token, int pos, bool read_logits, char *err, size_t errlen) {
#if defined(__APPLE__)
    payload_set_err(err, errlen, "Xing requires CUDA");
    return 1;
#else
    const ds4_weights *w = &s->engine->weights;
    const uint8_t *emb = s->engine->model.map + w->token_embd->abs_offset + (size_t)token * 8192;
    bool ok = ds4_gpu_xing41_token(s->xing, w->xing->device, (uint32_t)pos, emb, read_logits ? s->logits : NULL);
    for (unsigned j = 0; ok && read_logits && j < XING_VOCAB; ++j)
        ok = isfinite(s->logits[j]);
    if (ok)
        return 0;
    ds4_session_invalidate(s);
    payload_set_err(err, errlen, "Xing CUDA forward, SSD row transfer or logits readback failed");
    return 1;
#endif
}
static int xing_session_sync(ds4_session *s, const ds4_tokens *p, char *err, size_t errlen) {
    if (!p || p->len <= 0 || p->len > s->ctx_size) {
        payload_set_err(err, errlen, "Xing requires a nonempty prompt within the context");
        return 1;
    }
    for (int i = 0; i < p->len; ++i) {
        if ((unsigned)p->v[i] >= XING_VOCAB) {
            payload_set_err(err, errlen, "Xing prompt contains an invalid token");
            return 1;
        }
    }
    if (ds4_session_ensure_graph(s, err, errlen))
        return 1;
    int keep = xing_sync_keep(s, p);
    if (keep == p->len)
        return 0;
    if (!keep) {
        ds4_session_invalidate(s);
    } else if ((uint32_t)keep < s->xing->position) {
        if (!xing_restore_ring(s->xing, (uint32_t)keep)) {
            ds4_session_invalidate(s);
            payload_set_err(err, errlen, "Xing prefix cache read failed");
            return 1;
        }
        session_rewound(s, (uint32_t)keep);
    }
    for (int i = keep; i < p->len;) {
        uint32_t rows = (uint32_t)(p->len - i);
        if (rows > s->xing->cap) { rows = s->xing->cap; }
        bool last = i + (int)rows == p->len;
#ifndef __APPLE__
        if (rows > 1) {
            const ds4_weights *w = &s->engine->weights;
            const uint16_t *embed = (const uint16_t *)(s->engine->model.map + w->token_embd->abs_offset);
            if (!ds4_gpu_xing41_prefill(s->xing, w->xing->device, (uint32_t)i, p->v + i, rows, embed,
                                        last ? s->logits : NULL) || (last && !xing_finite_row(s->logits))) {
                ds4_session_invalidate(s);
                payload_set_err(err, errlen, "Xing prefill or cache transfer failed");
                return 1;
            }
        } else
#endif
        if (xing_run(s, p->v[i], i, last, err, errlen)) { return 1; }
        i += (int)rows;
        if (s->progress) { s->progress(s->progress_ud, "prefill_chunk", i, p->len); }
    }
    ds4_tokens_copy(&s->checkpoint, p);
    s->checkpoint_valid = true;
    return 0;
}
static int xing_session_eval(ds4_session *s, int token, char *err, size_t errlen) {
    if (!s->checkpoint_valid || !s->xing || s->xing->position != (unsigned)s->checkpoint.len || (unsigned)token >= XING_VOCAB || s->checkpoint.len >= s->ctx_size) {
        payload_set_err(err, errlen, "Xing decode requires a valid token and a live checkpoint");
        return 1;
    }
    if (xing_run(s, token, s->checkpoint.len, true, err, errlen))
        return 1;
    token_vec_push(&s->checkpoint, token);
    return 0;
}
