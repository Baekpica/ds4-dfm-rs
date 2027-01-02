#ifndef DS4_PAYLOAD_FILE_H
#define DS4_PAYLOAD_FILE_H

/* A payload's part of a file as a stream around the page cache. A record of a
 * long conversation has gigabytes: cached writes stop at 2 GB/s on a GB10 and
 * push other files out of memory.
 *
 *   caller <-> buf[side]   full or drained: swap   buf[!side] <-> drive
 *
 * The drive works on one buffer while the caller fills or drains the other. */

#include <stdint.h>
#include <stdio.h>
#include <sys/types.h>
#include <unistd.h>

#ifdef __linux__
#include <aio.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { PAYLOAD_IO = 8 << 20, PAYLOAD_BLOCK = 4096 };

typedef struct {
    int fd;
    bool writes, busy, failed;
    unsigned side;
    uint8_t *buf[2];
    struct aiocb io;      /* buf[!side]'s transfer, while busy */
    off_t place;          /* the caller's, in the file */
    off_t next;           /* the next transfer's, on a block */
    size_t used, filled;  /* the caller's place in buf[side]; its bytes, reading */
    size_t skip;          /* bytes before the payload in the first block read */
} payload_file;

static bool payload_file_start(payload_file *f, uint8_t *buf, size_t bytes) {
    f->io = (struct aiocb){.aio_fildes = f->fd, .aio_buf = buf, .aio_nbytes = bytes, .aio_offset = f->next};
    f->next += (off_t)bytes;
    f->busy = (f->writes ? aio_write(&f->io) : aio_read(&f->io)) == 0;
    return f->busy;
}

/* The running transfer's bytes, 0 if there is none, -1 if it failed. */
static ssize_t payload_file_wait(payload_file *f) {
    while (f->busy) {
        const struct aiocb *const io = &f->io;
        const int error = aio_error(io);
        if (error == EINPROGRESS) {
            (void)aio_suspend(&io, 1, NULL);
            continue;
        }
        f->busy = false;
        const ssize_t bytes = aio_return(&f->io);
        const int flags = fcntl(f->fd, F_GETFL);
        if (error != EINVAL || !(flags & O_DIRECT)) { return bytes; }
        /* The file system wants other blocks: through the page cache then. */
        if (fcntl(f->fd, F_SETFL, flags & ~O_DIRECT) != 0) { return -1; }
        f->next = f->io.aio_offset;
        if (!payload_file_start(f, (uint8_t *)f->io.aio_buf, f->io.aio_nbytes)) { return -1; }
    }
    return 0;
}

static bool payload_file_written(payload_file *f) {
    const size_t sent = f->busy ? f->io.aio_nbytes : 0;
    return payload_file_wait(f) == (ssize_t)sent;
}

static ssize_t payload_file_put(void *cookie, const char *bytes, size_t size) {
    payload_file *f = cookie;
    for (size_t done = 0; done < size;) {
        const size_t room = PAYLOAD_IO - f->used, n = size - done < room ? size - done : room;
        memcpy(f->buf[f->side] + f->used, bytes + done, n);
        f->used += n;
        done += n;
        if (f->used < PAYLOAD_IO) { continue; }
        if (!payload_file_written(f) || !payload_file_start(f, f->buf[f->side], PAYLOAD_IO)) {
            f->failed = true;
            return 0;
        }
        f->side ^= 1u;
        f->used = 0;
    }
    f->place += (off_t)size;
    return (ssize_t)size;
}

static ssize_t payload_file_get(void *cookie, char *bytes, size_t size) {
    payload_file *f = cookie;
    size_t done = 0;
    while (done < size) {
        if (f->used == f->filled) {
            const ssize_t got = payload_file_wait(f);
            if (got < 0) { return -1; }
            if ((size_t)got <= f->skip) { break; }
            f->side ^= 1u;
            f->used = f->skip;
            f->filled = (size_t)got;
            f->skip = 0;
            if (got == PAYLOAD_IO && !payload_file_start(f, f->buf[!f->side], PAYLOAD_IO)) { return -1; }
        }
        const size_t left = f->filled - f->used, n = size - done < left ? size - done : left;
        memcpy(bytes + done, f->buf[f->side] + f->used, n);
        f->used += n;
        done += n;
    }
    f->place += (off_t)done;
    return (ssize_t)done;
}

/* Answers ftello; nothing seeks. */
static int payload_file_place(void *cookie, off64_t *offset, int whence) {
    if (whence != SEEK_CUR || *offset != 0) { return -1; }
    *offset = ((const payload_file *)cookie)->place;
    return 0;
}

static int payload_file_close(void *cookie) {
    payload_file *f = cookie;
    bool ok = (f->writes ? payload_file_written(f) : payload_file_wait(f) >= 0) && !f->failed;
    if (f->writes && ok && f->used) {
        /* The drive takes whole blocks; the cut removes the last one's zeros. */
        const off_t end = f->next + (off_t)f->used;
        const size_t whole = (f->used + PAYLOAD_BLOCK - 1) / PAYLOAD_BLOCK * PAYLOAD_BLOCK;
        memset(f->buf[f->side] + f->used, 0, whole - f->used);
        ok = payload_file_start(f, f->buf[f->side], whole) && payload_file_written(f) && ftruncate(f->fd, end) == 0;
    }
    ok = close(f->fd) == 0 && ok;
    free(f->buf[0]);
    free(f->buf[1]);
    free(f);
    return ok ? 0 : EOF;
}

static FILE *payload_file_open(const char *path, bool writes, uint64_t offset, uint64_t *size) {
    payload_file *f = calloc(1, sizeof(*f));
    if (!f) { return NULL; }
    f->writes = writes;
    f->fd = writes ? open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0600) : open(path, O_RDONLY | O_CLOEXEC);
    struct stat st;
    bool ok = f->fd >= 0 && fstat(f->fd, &st) == 0 && posix_memalign((void **)&f->buf[0], PAYLOAD_BLOCK, PAYLOAD_IO) == 0 &&
        posix_memalign((void **)&f->buf[1], PAYLOAD_BLOCK, PAYLOAD_IO) == 0;
    if (ok && writes) { ok = (uint64_t)st.st_size == offset || ftruncate(f->fd, (off_t)offset) == 0; }
    if (ok) {
        if (!writes) { *size = (uint64_t)st.st_size; }
        const size_t part = offset % PAYLOAD_BLOCK;
        f->place = (off_t)offset;
        f->next = (off_t)(offset - part);
        /* A write starts with the block that the payload's start lies in. */
        if (writes) {
            f->used = part;
            ok = pread(f->fd, f->buf[0], part, f->next) == (ssize_t)part;
        } else {
            f->skip = part;
        }
        (void)fcntl(f->fd, F_SETFL, O_DIRECT);
        if (ok && !writes) { ok = payload_file_start(f, f->buf[1], PAYLOAD_IO); }
    }
    FILE *fp = !ok ? NULL : fopencookie(f, writes ? "w" : "r", (cookie_io_functions_t){
        .read = payload_file_get, .write = payload_file_put, .seek = payload_file_place, .close = payload_file_close});
    if (!fp) {
        (void)payload_file_wait(f);
        if (f->fd >= 0) { close(f->fd); }
        free(f->buf[0]);
        free(f->buf[1]);
        free(f);
    }
    return fp;
}

/* Writes from `offset` on, in place of whatever the file holds there. */
static FILE *payload_file_write(const char *path, uint64_t offset) {
    return payload_file_open(path, true, offset, NULL);
}

/* Reads start at `offset` of a file of `*size` bytes. */
static FILE *payload_file_read(const char *path, uint64_t offset, uint64_t *size) {
    return payload_file_open(path, false, offset, size);
}
#else
static FILE *payload_file_write(const char *path, uint64_t offset) {
    FILE *fp = fopen(path, "ab");
    if (fp && (ftruncate(fileno(fp), (off_t)offset) != 0 || fseeko(fp, 0, SEEK_END) != 0)) {
        fclose(fp);
        return NULL;
    }
    return fp;
}

static FILE *payload_file_read(const char *path, uint64_t offset, uint64_t *size) {
    FILE *fp = fopen(path, "rb");
    off_t end = -1;
    if (fp && (fseeko(fp, 0, SEEK_END) != 0 || (end = ftello(fp)) < 0 || fseeko(fp, (off_t)offset, SEEK_SET) != 0)) {
        fclose(fp);
        return NULL;
    }
    *size = (uint64_t)end;
    return fp;
}
#endif
#endif
