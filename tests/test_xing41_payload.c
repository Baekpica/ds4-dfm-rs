/* Exercise the native codec with different cache capacities on each side. */
#include "../ds4.c"
#include <assert.h>

struct ds4_gpu_tensor { uint8_t *data; uint64_t bytes; };
uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *t) { return t->bytes; }
int ds4_gpu_synchronize(void) { return 1; }
int ds4_gpu_tensor_read(const ds4_gpu_tensor *t, uint64_t off, void *dst, uint64_t n) {
    assert(off <= t->bytes && n <= t->bytes - off);
    memcpy(dst, t->data + off, n);
    return 1;
}
int ds4_gpu_tensor_write(ds4_gpu_tensor *t, uint64_t off, const void *src, uint64_t n) {
    assert(off <= t->bytes && n <= t->bytes - off);
    memcpy(t->data + off, src, n);
    return 1;
}
int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t to, const ds4_gpu_tensor *src, uint64_t off, uint64_t n) {
    assert(off <= src->bytes && n <= src->bytes - off);
    return ds4_gpu_tensor_write(dst, to, src->data + off, n);
}
static ds4_gpu_tensor *tensor(uint64_t bytes) {
    ds4_gpu_tensor *t = xmalloc(sizeof(*t));
    t->data = xcalloc(bytes, 1);
    t->bytes = bytes;
    return t;
}
static void release(ds4_gpu_tensor *t) {
    if (t) { free(t->data); free(t); }
}

static xing_gpu_graph *graph(unsigned hot, int fd) {
    xing_gpu_graph *g = xcalloc(1, sizeof(*g));
    g->ctx = 11;
    g->hot = hot;
    g->fd = fd;
    g->keys = tensor(XING_ALL_LAYERS * g->ctx * XING_KEY);
    g->pool = tensor(XING_ALL_LAYERS * hot * XING_LATENT);
    g->mtp_work = tensor(XING_H * sizeof(float));
    g->mtp_logits = xcalloc(XING_VOCAB, sizeof(float));
    return g;
}
static void finish(xing_gpu_graph *g) {
    release(g->keys); release(g->pool); release(g->mtp_work);
    free(g->mtp_logits); free(g);
}

static void roundtrip(unsigned src_hot, unsigned dst_hot, unsigned n) {
    FILE *sf = tmpfile(), *df = tmpfile(), *fp = tmpfile();
    assert(sf && df && fp);
    xing_gpu_graph *src = graph(src_hot, fileno(sf)), *dst = graph(dst_hot, fileno(df));
    uint8_t row[XING_LATENT], got[XING_LATENT];
    for (unsigned l = 0; l < XING_ALL_LAYERS; l++) {
        unsigned rows = n - (l == XING_LAYERS);
        for (unsigned p = 0; p < rows; p++) {
            for (unsigned j = 0; j < sizeof(row); j++) { row[j] = l * 37 + p * 11 + j; }
            memcpy(src->keys->data + (l * src->ctx + p) * XING_KEY, row, XING_KEY);
            if (p + src_hot < rows) {
                assert(xing_io(src->fd, XING_FILE_WRITE, row, sizeof(row), (l * src->ctx + p) * XING_LATENT));
            } else {
                memcpy(src->pool->data + (l * src_hot + p % src_hot) * XING_LATENT, row, sizeof(row));
            }
        }
    }
    float *logits = xmalloc(XING_VOCAB * sizeof(float)), *out = xmalloc(XING_VOCAB * sizeof(float));
    int tokens[11], *ids = NULL;
    for (unsigned j = 0; j < n; j++) { tokens[j] = j + 7; }
    for (unsigned j = 0; j < XING_VOCAB; j++) { logits[j] = j; src->mtp_logits[j] = -(float)j; }
    memset(src->mtp_work->data, 0x45, src->mtp_work->bytes);
    src->position = n;
    src->mtp_frontier = n > 1 ? n : 0;
    char err[192];
    assert(!xing_payload_save(src, tokens, n, logits, fp, err, sizeof(err)));
    uint64_t left = ftello(fp);
    assert(left == xing_payload_bytes(src, n));
    rewind(fp);
    uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS];
    for (unsigned i = 0; i < DS4_SESSION_PAYLOAD_U32_FIELDS; i++) {
        assert(!payload_read_u32(fp, &h[i], &left, err, sizeof(err)));
    }
    assert(!xing_payload_restore(dst, fp, &left, h, &ids, out, err, sizeof(err)));
    assert(!left && dst->position == n && dst->mtp_frontier == src->mtp_frontier);
    assert(!memcmp(tokens, ids, n * sizeof(int)) && !memcmp(logits, out, XING_VOCAB * sizeof(float)));
    assert(!memcmp(src->mtp_work->data, dst->mtp_work->data, XING_H * sizeof(float)));
    assert(n == 1 || !memcmp(src->mtp_logits, dst->mtp_logits, XING_VOCAB * sizeof(float)));
    free(ids);
    for (unsigned l = 0; l < XING_ALL_LAYERS; l++) {
        unsigned rows = n - (l == XING_LAYERS);
        for (unsigned p = 0; p < rows; p++) {
            if (p + dst_hot < rows) {
                assert(xing_io(dst->fd, XING_FILE_READ, got, sizeof(got), (l * dst->ctx + p) * XING_LATENT));
            } else {
                memcpy(got, dst->pool->data + (l * dst_hot + p % dst_hot) * XING_LATENT, sizeof(got));
            }
            for (unsigned j = 0; j < sizeof(got); j++) { assert(got[j] == (uint8_t)(l * 37 + p * 11 + j)); }
            assert(!memcmp(got, dst->keys->data + (l * dst->ctx + p) * XING_KEY, XING_KEY));
        }
    }
    if (src_hot == 3) {
        // A fork to seven rows from nine has four cold rows on the destination.
        // Rows four and five return to the hot tier, six copies device-to-device.
        xing_gpu_graph *fork = graph(src_hot, fileno(df));
        for (unsigned l = 0; l < XING_LAYERS; l++) {
            assert(xing_copy_layer(fork, src, l, 7));
            for (unsigned p = 0; p < 7; p++) {
                if (p < 4) {
                    assert(xing_io(fork->fd, XING_FILE_READ, got, sizeof(got), (l * fork->ctx + p) * XING_LATENT));
                } else {
                    memcpy(got, fork->pool->data + (l * src_hot + p % src_hot) * XING_LATENT, sizeof(got));
                }
                for (unsigned j = 0; j < sizeof(got); j++) { assert(got[j] == (uint8_t)(l * 37 + p * 11 + j)); }
            }
        }
        finish(fork);
    }
    // A malformed or truncated payload cannot expose the prior live checkpoint.
    assert(xing_payload_restore(dst, fp, &left, h, &ids, out, err, sizeof(err)));
    assert(!dst->position && !dst->mtp_frontier && !ids);
    free(logits); free(out);
    finish(src); finish(dst);
    fclose(fp); fclose(sf); fclose(df);
}
int main(void) {
    roundtrip(3, 5, 9);
    roundtrip(11, 2, 8);
    roundtrip(2, 11, 1);
    puts("Xing logical KV, MTP frontier and cross-tier snapshot PASS");
    return 0;
}
