#ifndef DS4_XING41_IO_H
#define DS4_XING41_IO_H
#include "ds4_xing41.h"
#include <errno.h>
#include <unistd.h>

typedef enum { XING_FILE_READ, XING_FILE_WRITE } xing_file_mode;

static inline bool xing_io(int fd, xing_file_mode mode, uint8_t *dst, size_t bytes, off_t offset) {
    while (bytes) {
        ssize_t n = mode == XING_FILE_WRITE ? pwrite(fd, dst, bytes, offset) : pread(fd, dst, bytes, offset);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        dst += n;
        bytes -= n;
        offset += n;
    }
    return true;
}

/* All keys and old latents survive on the SSD. Refill only the hot rows
 * evicted since the requested prefix, keeping their original ring slots. */
static inline bool xing_rewind_ring(xing_gpu_graph *g, uint32_t il, uint32_t old, uint32_t keep) {
    uint32_t start = keep > g->hot ? keep - g->hot : 0;
    uint32_t end = old > g->hot ? old - g->hot : 0;
    if (end > keep) { end = keep; }
    while (start < end) {
        uint32_t slot = start % g->hot;
        uint32_t n = g->hot - slot;
        if (n > end - start) { n = end - start; }
        if (n > XING_TOPK) { n = XING_TOPK; }
        size_t bytes = (size_t)n * XING_LATENT;
        off_t file = ((off_t)il * g->ctx + start) * XING_LATENT;
        uint64_t device = ((uint64_t)il * g->hot + slot) * XING_LATENT;
        if (!xing_io(g->fd, XING_FILE_READ, g->packed, bytes, file) ||
            !ds4_gpu_tensor_write(g->pool, device, g->packed, bytes)) {
            return false;
        }
        start += n;
    }
    return true;
}

#endif
