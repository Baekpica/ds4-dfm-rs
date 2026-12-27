#ifndef DS4_LING33_KV_H
#define DS4_LING33_KV_H

/* Ling-3.3 rows of a context longer than the ring (ds4_ling33_kv.inc). */
enum { L33_LATENTS, L33_EXPONENTS, L33_ROPES, L33_PLANES };
enum {
    L33_STREAM_ROWS = 256, // a chunk this wide stages every older row
    L33_AIO_DEPTH = 1024,
};

typedef struct {
    uint8_t *to;
    uint64_t at, bytes;
} l33_read;

typedef struct {
    uint32_t ring;             // resident rows of a layer; 0: no tier
    uint32_t rows, older;      // the context in whole blocks, and what the ring leaves of it
    uint32_t stage_at;         // the stage's first row in the address range, `span` rows a plane
    uint64_t span;
    uint32_t high;             // rows ever written since the last rewind
    uint32_t live;             // rows below are not in the ring, whatever `high` says
    uint32_t filed, cold;      // rows below: in the file; staged for this forward
    ds4_gpu_tensor *range;
    uint8_t *stage[L33_PLANES];
    int8_t *exps;              // [attention layer][row], rows in the file
    // The stage as a cache: block -> stage block, and per stage block its owner and last call.
    bool cached;
    int32_t *slot;             // pinned [attention layer][block]
    ds4_gpu_tensor *slot_gpu, *slots[LING31_MLA_LAYERS];
    uint32_t *owner, *used, hand, call;
    bool *again;
    int32_t *picks;
    l33_read *reads;
    uint32_t queued;
    int fd;
    unsigned long aio;
} l33_kv;

#endif
