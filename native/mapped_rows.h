#ifndef DS4_MAPPED_ROWS_H
#define DS4_MAPPED_ROWS_H

#include <stdint.h>
#include <sys/mman.h>
#include <unistd.h>

// Queue the mapped rows before the CPU gather faults on their pages one at a time.
static inline void ds4_prefetch_rows(const void *table, uint32_t stride, uint32_t vocab,
                                     const int *tokens, uint32_t rows) {
    const long size = sysconf(_SC_PAGESIZE);
    if (size <= 0) { return; }
    const uintptr_t page = (uintptr_t)size;
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t token = (uint32_t)tokens[r];
        if (token >= vocab) { continue; }
        const uintptr_t at = (uintptr_t)table + (uintptr_t)token * stride;
        const uintptr_t first = at / page * page, last = (at + stride + page - 1) / page * page;
        (void)madvise((void *)first, last - first, MADV_WILLNEED);
    }
}

#endif
