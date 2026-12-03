#pragma once

// Evict consecutive canonical rows before filling their ring slots with this append.
static bool xing_store_ring(xing_gpu_graph *g, unsigned il, unsigned pos, unsigned n,
                            uint8_t *ring, const float *kv, cudaStream_t st) {
    while (n) {
        const unsigned slot = pos % g->hot;
        const unsigned rows = std::min({n, g->hot - slot, (unsigned)XING_TOPK});
        uint8_t *dst = ring + (size_t)slot * XING_LATENT;
        if (pos >= g->hot) {
            const size_t bytes = (size_t)rows * XING_LATENT;
            const off_t off = ((off_t)il * g->ctx + pos - g->hot) * XING_LATENT;
            if (cudaMemcpyAsync(g->packed, dst, bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess || !xing_io(g->fd, XING_FILE_WRITE, g->packed, bytes, off)) {
                return false;
            }
            g->evicted_rows += rows;
        }
        xing41::latent_pack<<<dim3(4, rows), 128, 0, st>>>(dst, kv);
        if (cudaGetLastError() != cudaSuccess) { return false; }
        kv += (size_t)rows * 576;
        pos += rows;
        n -= rows;
    }
    return true;
}

// Each bit covers 32 adjacent SSD rows. Wide queries often request the same pages.
static constexpr unsigned XING_SPILL_ROWS = 32;
__global__ static void xing_spill_bits(uint32_t *bits, const uint32_t *selected, unsigned count, unsigned oldest) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const unsigned key = selected[i];
    if (key < oldest) {
        const unsigned page = key / XING_SPILL_ROWS;
        atomicOr(bits + page / 32, 1u << (page % 32));
    }
}

static bool xing_load_cold(xing_gpu_graph *g, unsigned il, unsigned oldest, unsigned n,
                           uint8_t *cold, uint32_t *bits, const uint32_t *ids, cudaStream_t st) {
    const unsigned pages = (oldest + XING_SPILL_ROWS - 1) / XING_SPILL_ROWS;
    const unsigned words = (pages + 31) / 32;
    const unsigned count = n * XING_TOPK;
    uint32_t host[(XING_CTX + 32 * XING_SPILL_ROWS - 1) / (32 * XING_SPILL_ROWS)];
    if (words > sizeof(host) / sizeof(*host) || cudaMemsetAsync(bits, 0, words * sizeof(*bits), st) != cudaSuccess) {
        return false;
    }
    xing_spill_bits<<<(count + 255) / 256, 256, 0, st>>>(bits, ids, count, oldest);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(host, bits, words * sizeof(*host), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) { return false; }

    auto used = [&](unsigned page) { return host[page / 32] & (1u << (page % 32)); };
    for (unsigned p = 0; p < pages;) {
        if (!used(p)) { ++p; continue; }
        const unsigned first = p++;
        while (p < pages && p - first < XING_TOPK / XING_SPILL_ROWS && used(p)) { ++p; }
        const unsigned row = first * XING_SPILL_ROWS;
        const size_t bytes = (size_t)(std::min(oldest, p * XING_SPILL_ROWS) - row) * XING_LATENT;
        const off_t offset = ((off_t)il * g->ctx + row) * XING_LATENT;
        if (!xing_io(g->fd, XING_FILE_READ, g->packed, bytes, offset) ||
            cudaMemcpyAsync(cold + (size_t)row * XING_LATENT, g->packed, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) { return false; }
        ++g->cold_reads;
        g->cold_bytes += bytes;
    }
    return true;
}
