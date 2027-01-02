#ifndef DS4_PLE_RING_H
#define DS4_PLE_RING_H

/* Reads through Linux's io_uring, without liburing. One thread keeps as many
 * in flight as the drive serves at once; blocking reads take a thread each. */

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#define DS4_PLE_HAS_RING 1
#endif
#endif

#ifdef DS4_PLE_HAS_RING
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef struct {
    int fd;
    uint32_t pushed;                              /* reads the kernel has not seen yet */
    struct io_uring_sqe *entries;
    struct io_uring_cqe *results;
    uint32_t *order, *tail, *done_head, *done_tail;
    uint32_t mask, done_mask;
    void *queues;
    size_t queue_bytes, entry_bytes;
} ple_ring;

static void ple_ring_close(ple_ring *ring) {
    if (ring->entries) { munmap(ring->entries, ring->entry_bytes); }
    if (ring->queues) { munmap(ring->queues, ring->queue_bytes); }
    close(ring->fd);
}

static void *ple_ring_map(int fd, size_t bytes, uint64_t at) {
    void *to = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE, fd, (off_t)at);
    return to == MAP_FAILED ? NULL : to;
}

/* False where the kernel or a sandbox does not offer it. */
static bool ple_ring_open(ple_ring *ring, uint32_t depth) {
    struct io_uring_params p = {0};
    memset(ring, 0, sizeof(*ring));
    ring->fd = (int)syscall(__NR_io_uring_setup, depth, &p);
    if (ring->fd < 0) { return false; }

    const size_t order = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    const size_t results = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    ring->queue_bytes = order > results ? order : results;
    ring->entry_bytes = p.sq_entries * sizeof(struct io_uring_sqe);
    // Linux 5.6, which brought IORING_OP_READ.
    if ((p.features & IORING_FEAT_SINGLE_MMAP) && (p.features & IORING_FEAT_RW_CUR_POS)) {
        ring->queues = ple_ring_map(ring->fd, ring->queue_bytes, IORING_OFF_SQ_RING);
        ring->entries = ple_ring_map(ring->fd, ring->entry_bytes, IORING_OFF_SQES);
    }
    if (!ring->queues || !ring->entries) {
        ple_ring_close(ring);
        return false;
    }

    char *q = ring->queues;
    ring->order = (uint32_t *)(q + p.sq_off.array);
    ring->tail = (uint32_t *)(q + p.sq_off.tail);
    ring->mask = *(uint32_t *)(q + p.sq_off.ring_mask);
    ring->done_head = (uint32_t *)(q + p.cq_off.head);
    ring->done_tail = (uint32_t *)(q + p.cq_off.tail);
    ring->done_mask = *(uint32_t *)(q + p.cq_off.ring_mask);
    ring->results = (struct io_uring_cqe *)(q + p.cq_off.cqes);
    return true;
}

/* At most `depth` may be in flight; `tag` comes back with the result. */
static void ple_ring_push(ple_ring *ring, int fd, void *to, uint32_t bytes,
                          uint64_t at, uint32_t tag) {
    const uint32_t tail = *ring->tail, i = tail & ring->mask;
    struct io_uring_sqe *e = &ring->entries[i];
    memset(e, 0, sizeof(*e));
    e->opcode = IORING_OP_READ;
    e->fd = fd;
    e->addr = (uint64_t)(uintptr_t)to;
    e->len = bytes;
    e->off = at;
    e->user_data = tag;
    ring->order[i] = i;
    __atomic_store_n(ring->tail, tail + 1u, __ATOMIC_RELEASE);
    ring->pushed++;
}

/* Hands over what was pushed and sleeps until `least` reads have results. */
static bool ple_ring_wait(ple_ring *ring, uint32_t least) {
    do {
        const long n = syscall(__NR_io_uring_enter, ring->fd, ring->pushed, least,
                               IORING_ENTER_GETEVENTS, NULL, 0);
        if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) { return false; }
        if (n > 0) { ring->pushed -= (uint32_t)n; }
    } while (ring->pushed);
    return true;
}

/* The next result: bytes read or a negative errno. */
static bool ple_ring_pop(ple_ring *ring, uint32_t *tag, int *result) {
    const uint32_t head = *ring->done_head;
    if (head == __atomic_load_n(ring->done_tail, __ATOMIC_ACQUIRE)) { return false; }
    const struct io_uring_cqe *e = &ring->results[head & ring->done_mask];
    *tag = (uint32_t)e->user_data;
    *result = e->res;
    __atomic_store_n(ring->done_head, head + 1u, __ATOMIC_RELEASE);
    return true;
}
#endif
#endif
