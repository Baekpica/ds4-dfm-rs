typedef enum { KV_STATE_SAVE, KV_STATE_RESTORE, KV_STATE_COPY } kv_state_op;
typedef struct {
    kv_state_op op;
    FILE *fp;
    uint64_t *left;
    uint8_t *buf;
    char *err;
    size_t len;
} kv_state_io;

static int kv_state_span(kv_state_io *io, ds4_gpu_tensor *src, uint64_t off, ds4_gpu_tensor *dst, uint64_t to,
                    uint64_t n) {
    if (!n) {
        return 0;
    }
    if (io->op == KV_STATE_COPY) {
        return !ds4_gpu_tensor_copy(dst, to, src, off, n);
    }
    if (io->op == KV_STATE_RESTORE) {
        return payload_read_tensor_span(io->fp, dst, to, n, io->buf, DS4_SESSION_IO_CHUNK, io->left,
                                        io->err, io->len);
    }
    return payload_write_tensor_span(io->fp, src, off, n, io->buf, DS4_SESSION_IO_CHUNK, io->err, io->len);
}
