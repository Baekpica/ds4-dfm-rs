/* Payload streams against plain files: every cut of head, payload and call size. */
#include "native/bridge/ds4_payload_file.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { BUFFER = 8 << 20, LARGEST = 3 * BUFFER };

static uint32_t state = 1;
static uint32_t draw(uint32_t n) {
    state = state * 1664525u + 1013904223u;
    return (uint32_t)(((uint64_t)state * n) >> 32);
}

/* Native writers mix single words with spans of up to 8 MiB. */
static size_t call(size_t left) {
    const size_t n = draw(4) ? 1 + draw(64) : 1 + draw(BUFFER + 8192);
    return n < left ? n : left;
}

static void round_trip(const char *path, const uint8_t *data, uint8_t *got, size_t head, size_t payload) {
    /* The head, and sometimes an older payload that gives way. */
    const size_t old = draw(2) ? draw(100000) : 0;
    FILE *plain = fopen(path, "wb");
    assert(plain && fwrite(data, 1, head + old, plain) == head + old && fclose(plain) == 0);

    uint64_t size = 0;
    FILE *fp = payload_file_write(path, head);
    assert(fp && ftello(fp) == (off_t)head);
    for (size_t done = 0; done < payload;) {
        const size_t n = call(payload - done);
        assert(fwrite(data + head + done, 1, n, fp) == n);
        done += n;
        if (!draw(16)) { assert(ftello(fp) == (off_t)(head + done)); }
    }
    assert(fclose(fp) == 0);

    /* The trailer and the header go through the page cache. */
    plain = fopen(path, "r+b");
    assert(plain && fseeko(plain, 0, SEEK_END) == 0 && ftello(plain) == (off_t)(head + payload));
    assert(fwrite("trailer", 1, 7, plain) == 7 && fclose(plain) == 0);

    fp = payload_file_read(path, head, &size);
    assert(fp && size == head + payload + 7);
    assert(ftello(fp) == (off_t)head);
    memset(got, 0, payload + 7);
    for (size_t done = 0; done < payload + 7;) {
        const size_t n = call(payload + 7 - done);
        assert(fread(got + done, 1, n, fp) == n);
        done += n;
        if (!draw(16)) { assert(ftello(fp) == (off_t)(head + done)); }
    }
    assert(fgetc(fp) == EOF && !ferror(fp) && fclose(fp) == 0);
    assert(memcmp(got, data + head, payload) == 0 && memcmp(got + payload, "trailer", 7) == 0);
}

int main(void) {
    char path[] = "/tmp/ds4-payload-file-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0 && close(fd) == 0);
    uint8_t *data = malloc(LARGEST + 65536), *got = malloc(LARGEST + 7);
    assert(data && got);
    for (size_t i = 0; i < LARGEST + 65536; i++) { data[i] = (uint8_t)draw(256); }

    const size_t heads[] = {0, 1, 52, 4095, 4096, 4097, 65536};
    const size_t payloads[] = {0, 1, 4096, 100000, BUFFER - 52, BUFFER - 51, BUFFER, 2 * BUFFER, LARGEST};
    for (size_t h = 0; h < sizeof(heads) / sizeof(heads[0]); h++) {
        for (size_t p = 0; p < sizeof(payloads) / sizeof(payloads[0]); p++) {
            round_trip(path, data, got, heads[h], payloads[p]);
        }
    }

    uint64_t size = 0;
    FILE *fp = payload_file_read(path, 1u << 30, &size);  /* past the end */
    assert(fp && fgetc(fp) == EOF && fclose(fp) == 0);
    assert(unlink(path) == 0 && !payload_file_read(path, 0, &size));
    assert(!payload_file_write("/tmp", 0));
#ifdef __linux__
    fp = payload_file_write("/dev/full", 0);              /* a full drive */
    assert(fp);
    bool ok = true;
    for (int i = 0; ok && i < 4; i++) { ok = fwrite(data, 1, BUFFER, fp) == BUFFER; }
    assert(fclose(fp) != 0 || !ok);
#endif
    free(data);
    free(got);
    puts("payload files ok");
    return 0;
}
