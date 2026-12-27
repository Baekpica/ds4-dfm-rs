/* Ling-3.3 rows of a context longer than the ring (DS4_LING33_RING_ROWS).
 *
 *   keys   [layer][block]       every block: the index scores them all
 *   ring   [layer][row % ring]  each layer's newest rows, device memory
 *   stage  the older rows an attention reads, pinned host memory
 *   file   [layer][row]         complete blocks, written as they leave the
 *                               ring; unlinked, in DS4_KV_OFFLOAD_DIR
 *
 * Ring and stage share one address range, so a kernel reaches either by a
 * row index from its layer's first ring row. A wide chunk stages its layer's
 * every older row: that read runs beside the seven KDA layers launched before
 * it. Narrow calls read the picked blocks that the stage lacks, which then
 * caches blocks of all layers. */

static const uint32_t l33_row_bytes[L33_PLANES] = {
    [L33_LATENTS] = L31_KV_LORA, [L33_EXPONENTS] = 1u, [L33_ROPES] = L31_ROPE * sizeof(uint16_t)};

// Row `row` of a plane in the address range.
static uint64_t l33_at(const l33_kv *kv, uint32_t plane, uint64_t row) {
    const uint64_t before = plane == L33_LATENTS ? 0u : plane == L33_EXPONENTS ? L31_KV_LORA : L31_KV_LORA + 1u;
    return kv->span * before + row * l33_row_bytes[plane];
}

// The file holds a layer's latents, then its rotary keys; exponents stay in memory.
static uint64_t l33_file_at(const l33_kv *kv, uint32_t layer, uint32_t plane, uint32_t row) {
    const uint64_t rows = kv->rows, all = l33_row_bytes[L33_LATENTS] + l33_row_bytes[L33_ROPES];
    return layer * rows * all + (plane == L33_ROPES ? rows * l33_row_bytes[L33_LATENTS] : 0u) +
        (uint64_t)row * l33_row_bytes[plane];
}

/* The exponents of attention layer `a` lie this many latent rows after its
 * first ring row: the `cap` of its FP8 layout. */
static uint32_t l33_layout(const l33_kv *kv, uint32_t a) {
    return kv->span + a * (kv->ring / L31_KV_LORA) - a * kv->ring;
}

typedef enum { L33_READ, L33_WRITE } l33_dir;

static bool l33_io(const l33_kv *kv, l33_dir dir, uint8_t *at, uint64_t bytes, uint64_t offset) {
    enum { MOST = 1 << 30 };
    while (bytes) {
        const size_t want = bytes < MOST ? bytes : MOST;
        const ssize_t n = dir == L33_WRITE ? pwrite(kv->fd, at, want, (off_t)offset) : pread(kv->fd, at, want, (off_t)offset);
        if (n < 0 && errno == EINTR) { continue; }
        if (n <= 0) {
            fprintf(stderr, "ds4: Ling-3.3 row file %s failed: %s\n", dir == L33_WRITE ? "write" : "read",
                n < 0 ? strerror(errno) : "short transfer");
            return false;
        }
        at += n;
        offset += (uint64_t)n;
        bytes -= (uint64_t)n;
    }
    return true;
}

static void l33_kv_close(l33_kv *kv) {
    if (!kv->ring) { return; }
    if (kv->aio) { (void)syscall(__NR_io_destroy, kv->aio); }
    if (kv->fd >= 0) { close(kv->fd); }
    for (uint32_t a = 0; a < LING31_MLA_LAYERS; a++) { ds4_gpu_tensor_free(kv->slots[a]); }
    ds4_gpu_minimax_host_free(kv->slot, kv->slot_gpu);
    ds4_gpu_tensor_free(kv->range);
    free(kv->exps);
    free(kv->owner);
    free(kv->used);
    free(kv->again);
    free(kv->picks);
    free(kv->reads);
    memset(kv, 0, sizeof(*kv));
}

static bool l33_kv_file(l33_kv *kv) {
    char dir[PATH_MAX];
    const uint64_t bytes = l33_file_at(kv, LING31_MLA_LAYERS, L33_LATENTS, 0u);
    if (minimax_kv_dir(dir, sizeof(dir))) { return false; }
    // Reserve all of it now: a full disk fails here, not inside a request.
    kv->fd = open(dir, O_TMPFILE | O_RDWR | O_DIRECT | O_CLOEXEC, 0600);
    if (kv->fd < 0 || fallocate(kv->fd, 0, 0, (off_t)bytes) != 0) {
        fprintf(stderr, "ds4: Ling-3.3 row file in %s (%.2f GiB) failed: %s (DS4_KV_OFFLOAD_DIR sets the directory)\n",
            dir, (double)bytes / 1073741824.0, strerror(errno));
        return false;
    }
    fprintf(stderr, "ds4: Ling-3.3 rows past %u on SSD: %s, %.2f GiB file\n", kv->ring, dir, (double)bytes / 1073741824.0);
    return true;
}

static bool l33_kv_open(l33_kv *kv, uint32_t ctx) {
    memset(kv, 0, sizeof(*kv));
    const uint32_t ring = ling33_ring_rows(ctx);
    if (!ring) { return true; }
    const uint64_t page = ds4_gpu_vmm_demand_page();
    if (!page || page > UINT32_MAX) { return false; }
    kv->fd = -1;
    kv->ring = ring;
    kv->rows = (ctx + DS4_L33_POOL - 1u) / DS4_L33_POOL * DS4_L33_POOL;
    kv->older = kv->rows - ring;
    // The exponent plane has a byte per row: whole pages of rows.
    const uint32_t rings = LING31_MLA_LAYERS * ring, staged = kv->older + L33_FILE_ROWS;
    kv->stage_at = (uint32_t)((rings + page - 1u) / page * page);
    kv->span = (kv->stage_at + staged + page - 1u) / page * page;
    // l33_layout reaches up to a page past the last plane.
    kv->range = ds4_gpu_tensor_reserve(l33_at(kv, L33_ROPES, kv->span) + page);
    bool ok = kv->range != NULL;
    for (uint32_t p = 0; ok && p < L33_PLANES; p++) {
        ok = ds4_gpu_tensor_ensure(kv->range, l33_at(kv, p, 0u), (uint64_t)rings * l33_row_bytes[p]) &&
            ds4_gpu_tensor_ensure_host(kv->range, l33_at(kv, p, kv->stage_at), (uint64_t)staged * l33_row_bytes[p]);
        kv->stage[p] = (uint8_t *)ds4_gpu_tensor_ptr(kv->range) + l33_at(kv, p, kv->stage_at);
    }

    const uint32_t blocks = kv->rows / DS4_L33_POOL, slots = kv->older / DS4_L33_POOL;
    kv->slot = ds4_gpu_minimax_host_alloc((uint64_t)LING31_MLA_LAYERS * blocks * sizeof(*kv->slot), &kv->slot_gpu);
    kv->exps = malloc((size_t)LING31_MLA_LAYERS * kv->rows);
    kv->owner = malloc(slots * sizeof(*kv->owner));
    kv->used = calloc(slots, sizeof(*kv->used));
    kv->again = malloc(slots);
    kv->picks = malloc((size_t)L33_STREAM_ROWS * DS4_L33_TOP * sizeof(*kv->picks));
    kv->reads = malloc(L33_AIO_DEPTH * sizeof(*kv->reads));
    ok = ok && kv->slot && kv->exps && kv->owner && kv->used && kv->again && kv->picks && kv->reads;
    for (uint32_t a = 0; ok && a < LING31_MLA_LAYERS; a++) {
        kv->slots[a] = ds4_gpu_tensor_view(kv->slot_gpu, (uint64_t)a * blocks * sizeof(*kv->slot), blocks * sizeof(*kv->slot));
        ok = kv->slots[a] != NULL;
    }
    // Kernels read exponents of masked rows: every one is finite from the start.
    ds4_gpu_tensor *exps = ok ? ds4_gpu_tensor_view(kv->range, l33_at(kv, L33_EXPONENTS, 0u), rings) : NULL;
    ok = exps && ds4_gpu_tensor_fill_f32(exps, 0.0f, rings / sizeof(float));
    ds4_gpu_tensor_free(exps);
    if (ok) { memset(kv->stage[L33_EXPONENTS], 0, staged); }
    // Without AIO the picked blocks are read one by one.
    if (ok && syscall(__NR_io_setup, L33_AIO_DEPTH, &kv->aio) != 0) { kv->aio = 0; }
    if (!ok || !l33_kv_file(kv)) {
        fprintf(stderr, "ds4: Ling-3.3 row tier allocation failed\n");
        l33_kv_close(kv);
        return false;
    }
    return true;
}

static void l33_kv_reset(l33_kv *kv) {
    kv->high = kv->live = kv->filed = kv->cold = 0u;
    kv->cached = false;
}

// Copies `n` rows between ring row `row` of layer `a` and the bounce rows behind the stage.
static bool l33_bounce(const l33_kv *kv, uint32_t a, uint32_t row, uint32_t n, l33_dir dir) {
    bool ok = true;
    for (uint32_t p = 0; ok && p < L33_PLANES; p++) {
        const uint64_t ring = l33_at(kv, p, (uint64_t)a * kv->ring + (row & (kv->ring - 1u)));
        const uint64_t here = l33_at(kv, p, (uint64_t)kv->stage_at + kv->older);
        ok = ds4_gpu_tensor_copy(kv->range, dir == L33_WRITE ? ring : here, kv->range, dir == L33_WRITE ? here : ring,
            (uint64_t)n * l33_row_bytes[p]) != 0;
    }
    return ok && ds4_gpu_synchronize();
}

// Rows from `row` that one bounce takes: up to `end`, not across the ring's seam.
static uint32_t l33_run(const l33_kv *kv, uint32_t row, uint32_t end) {
    const uint32_t seam = kv->ring - (row & (kv->ring - 1u)), n = end - row < L33_FILE_ROWS ? end - row : L33_FILE_ROWS;
    return n < seam ? n : seam;
}

/* Before rows [pos, pos + rows) are written: the blocks they push out of the
 * ring go to the file, L33_FILE_ROWS at a time when decode advances by rows. */
static bool l33_kv_begin(l33_kv *kv, uint32_t rows, uint32_t pos) {
    if (!kv->ring) { return true; }
    if (pos + rows > kv->high) { kv->high = pos + rows; }
    kv->cold = kv->high > kv->ring ? (kv->high - kv->ring + DS4_L33_POOL - 1u) / DS4_L33_POOL * DS4_L33_POOL : 0u;
    if (kv->cold <= kv->filed) { return true; }
    const uint32_t full = pos / DS4_L33_POOL * DS4_L33_POOL;
    if (kv->cold > full) { return false; }
    while (kv->filed < kv->cold) {
        const uint32_t n = l33_run(kv, kv->filed, full);
        for (uint32_t a = 0; a < LING31_MLA_LAYERS; a++) {
            if (!l33_bounce(kv, a, kv->filed, n, L33_READ)) { return false; }
            for (uint32_t p = 0; p < L33_PLANES; p++) {
                uint8_t *here = kv->stage[p] + (uint64_t)kv->older * l33_row_bytes[p];
                if (p == L33_EXPONENTS) {
                    memcpy(kv->exps + (size_t)a * kv->rows + kv->filed, here, n);
                } else if (!l33_io(kv, L33_WRITE, here, (uint64_t)n * l33_row_bytes[p], l33_file_at(kv, a, p, kv->filed))) {
                    return false;
                }
            }
        }
        kv->filed += n;
    }
    return true;
}

// A layer's every older row, in row order.
static bool l33_stage_rows(l33_kv *kv, uint32_t a) {
    kv->cached = false;
    if (!ds4_gpu_minimax_mark_wait()) { return false; } // the previous layer's attention read the stage
    memcpy(kv->stage[L33_EXPONENTS], kv->exps + (size_t)a * kv->rows, kv->cold);
    return l33_io(kv, L33_READ, kv->stage[L33_LATENTS], (uint64_t)kv->cold * l33_row_bytes[L33_LATENTS],
            l33_file_at(kv, a, L33_LATENTS, 0u)) &&
        l33_io(kv, L33_READ, kv->stage[L33_ROPES], (uint64_t)kv->cold * l33_row_bytes[L33_ROPES],
            l33_file_at(kv, a, L33_ROPES, 0u));
}

/* The queued reads, submitted at once. A read that AIO refuses or cuts short
 * runs again synchronously. */
static bool l33_read_queued(l33_kv *kv) {
    static struct iocb cb[L33_AIO_DEPTH], *cbs[L33_AIO_DEPTH];
    static struct io_event ev[L33_AIO_DEPTH];
    static bool done[L33_AIO_DEPTH];
    const uint32_t n = kv->queued;
    kv->queued = 0u;
    memset(done, 0, n * sizeof(*done));
    uint32_t sent = 0, got = 0;
    if (kv->aio) {
        for (uint32_t i = 0; i < n; i++) {
            cb[i] = (struct iocb){.aio_data = i, .aio_lio_opcode = IOCB_CMD_PREAD, .aio_fildes = (uint32_t)kv->fd,
                .aio_buf = (uint64_t)(uintptr_t)kv->reads[i].to, .aio_nbytes = kv->reads[i].bytes,
                .aio_offset = (int64_t)kv->reads[i].at};
            cbs[i] = &cb[i];
        }
        while (sent < n) {
            const long r = syscall(__NR_io_submit, kv->aio, (long)(n - sent), cbs + sent);
            if (r > 0) { sent += (uint32_t)r; }
            else if (!(r < 0 && errno == EINTR)) { break; }
        }
    }
    // Poll for two milliseconds, then sleep: a slow drive must not spin the host.
    const struct timespec now = {0};
    for (const double t0 = now_sec(); got < sent;) {
        const bool poll = now_sec() - t0 < 0.002;
        const long r = syscall(__NR_io_getevents, kv->aio, poll ? 0L : 1L, (long)(sent - got), ev, poll ? &now : NULL);
        if (r < 0 && errno != EINTR) { return false; }
        for (long e = 0; e < r; e++) { done[ev[e].data] = ev[e].res == (int64_t)kv->reads[ev[e].data].bytes; }
        got += r > 0 ? (uint32_t)r : 0u;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (!done[i] && !l33_io(kv, L33_READ, kv->reads[i].to, kv->reads[i].bytes, kv->reads[i].at)) { return false; }
    }
    return true;
}

// Block `block` of layer `a` into stage block `s`; neighbours on both sides join one read.
static bool l33_queue(l33_kv *kv, uint32_t a, uint32_t block, uint32_t s) {
    const uint32_t row = block * DS4_L33_POOL;
    memcpy(kv->stage[L33_EXPONENTS] + (size_t)s * DS4_L33_POOL, kv->exps + (size_t)a * kv->rows + row, DS4_L33_POOL);
    l33_read next[2];
    const uint32_t planes[2] = {L33_LATENTS, L33_ROPES};
    for (uint32_t i = 0; i < 2u; i++) {
        const uint64_t bytes = DS4_L33_POOL * l33_row_bytes[planes[i]];
        next[i] = (l33_read){kv->stage[planes[i]] + s * bytes, l33_file_at(kv, a, planes[i], row), bytes};
    }
    l33_read *last = kv->queued ? &kv->reads[kv->queued - 2u] : NULL;
    if (last && last[0].to + last[0].bytes == next[0].to && last[0].at + last[0].bytes == next[0].at) {
        last[0].bytes += next[0].bytes;
        last[1].bytes += next[1].bytes;
        return true;
    }
    if (kv->queued == L33_AIO_DEPTH && !l33_read_queued(kv)) { return false; }
    memcpy(&kv->reads[kv->queued], next, sizeof(next));
    kv->queued += 2u;
    return true;
}

/* A stage block for new rows: the next one that this call does not read and
 * that was not read again since the hand last passed. */
static uint32_t l33_take(l33_kv *kv) {
    for (;;) {
        const uint32_t s = kv->hand;
        kv->hand = (s + 1u) % (kv->older / DS4_L33_POOL);
        if (kv->used[s] == kv->call) { continue; }
        if (kv->again[s]) { kv->again[s] = false; continue; }
        if (kv->owner[s] != UINT32_MAX) { kv->slot[kv->owner[s]] = -1; }
        return s;
    }
}

// The older blocks that `rows` rows of layer `a` picked.
static bool l33_stage_blocks(l33_kv *kv, uint32_t a, const ds4_gpu_tensor *picked, uint32_t rows) {
    const uint32_t count = rows * DS4_L33_TOP, blocks = kv->rows / DS4_L33_POOL, slots = kv->older / DS4_L33_POOL;
    // The readback also waits for the attention that last read the stage.
    if (!ds4_gpu_tensor_read(picked, 0u, kv->picks, (uint64_t)count * sizeof(*kv->picks))) { return false; }
    if (!kv->cached) {
        for (uint64_t i = 0; i < (uint64_t)LING31_MLA_LAYERS * blocks; i++) { kv->slot[i] = -1; }
        for (uint32_t s = 0; s < slots; s++) { kv->owner[s] = UINT32_MAX; }
        memset(kv->again, 0, slots);
        kv->hand = 0u;
        kv->cached = true;
    }
    kv->call++;
    int32_t *slot = kv->slot + (size_t)a * blocks;
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t block = (uint32_t)kv->picks[i];
        if (block >= kv->cold / DS4_L33_POOL) { continue; }
        if (slot[block] >= 0) {
            kv->again[slot[block]] |= kv->used[slot[block]] != kv->call;
            kv->used[slot[block]] = kv->call;
            continue;
        }
        const uint32_t s = l33_take(kv);
        kv->owner[s] = a * blocks + block;
        kv->used[s] = kv->call;
        slot[block] = (int32_t)s;
        if (!l33_queue(kv, a, block, s)) { return false; }
    }
    return l33_read_queued(kv);
}

/* The newest row is now keep - 1. Ring rows that the dropped ones overwrote
 * come back from the file, in whole blocks from the first that the next
 * forward can read there: rows of an earlier block share their places with
 * the newest rows kept. */
static bool l33_kv_rewind(l33_kv *kv, uint32_t keep) {
    if (!kv->ring || keep >= kv->high) { return true; }
    const uint32_t over = kv->high > kv->ring ? kv->high - kv->ring : 0u, lost = over > kv->live ? over : kv->live;
    const uint32_t end = lost < keep ? lost : keep, stop = (end + DS4_L33_POOL - 1u) / DS4_L33_POOL * DS4_L33_POOL;
    const uint32_t need = keep + 1u > kv->ring ? keep + 1u - kv->ring : 0u;
    uint32_t row = (need + DS4_L33_POOL - 1u) / DS4_L33_POOL * DS4_L33_POOL;
    kv->live = row < lost ? row : lost;
    if (row < stop && !ds4_gpu_synchronize()) { return false; }
    while (row < stop) {
        const uint32_t n = l33_run(kv, row, stop);
        for (uint32_t a = 0; a < LING31_MLA_LAYERS; a++) {
            for (uint32_t p = 0; p < L33_PLANES; p++) {
                uint8_t *here = kv->stage[p] + (uint64_t)kv->older * l33_row_bytes[p];
                if (p == L33_EXPONENTS) {
                    memcpy(here, kv->exps + (size_t)a * kv->rows + row, n);
                } else if (!l33_io(kv, L33_READ, here, (uint64_t)n * l33_row_bytes[p], l33_file_at(kv, a, p, row))) {
                    return false;
                }
            }
            if (!l33_bounce(kv, a, row, n, L33_WRITE)) { return false; }
        }
        row += n;
    }
    const uint32_t full = keep / DS4_L33_POOL * DS4_L33_POOL;
    kv->high = keep;
    kv->filed = kv->filed < full ? kv->filed : full;
    kv->cached = false;
    return true;
}
