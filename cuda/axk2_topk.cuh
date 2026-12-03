#ifndef DS4_AXK2_TOPK_CUH
#define DS4_AXK2_TOPK_CUH

#include <cuda_runtime.h>
#include <stdint.h>

/* Exact top-K of each row's scores by radix select, one 1,024-thread block
 * per row. Four 8-bit digit passes (per-warp histograms, so no bin takes
 * every atomic) find the K-th largest key; a writing pass then places the
 * keys above it and, lowest index first, the ties at it. Each warp's bins
 * above the chosen digit count its keys above the K-th as the passes go,
 * so no counting pass re-reads the row. Warp w owns a contiguous row slice
 * and walks it 32 keys at a time, so every pass reads coalesced. Each class
 * is written in index order.
 *
 *   key(x) = monotone u32 of the float: larger score, larger key
 *   pass:  hist of digit (key >> shift) & 255 among keys matching `prefix`
 *          -> digit d with  #(> d) < need <= #(>= d);  need -= #(> d)
 *
 * The DeepSeek indexer kernels sort (score, index) pairs per chunk and
 * merge; a decode row of 8K keys spent ~0.2 ms per layer there. */
enum { AXK2_TOPK_THREADS = 1024, AXK2_TOPK_WARPS = AXK2_TOPK_THREADS / 32, AXK2_TOPK_BINS = 256 };

__device__ __forceinline__ uint32_t axk2_topk_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// Inclusive warp scan; lane 31 holds the total.
__device__ __forceinline__ uint32_t axk2_warp_scan(uint32_t v, uint32_t lane) {
    #pragma unroll
    for (uint32_t s = 1; s < 32; s <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, v, s);
        if (lane >= s) { v += up; }
    }
    return v;
}

template <uint32_t K, bool PHYSICAL_ORDER = false>
__global__ void __launch_bounds__(AXK2_TOPK_THREADS) axk2_topk_kernel(uint32_t *selected, const float *scores,
        uint32_t n, uint32_t stride) {
    __shared__ uint32_t hist[AXK2_TOPK_WARPS][AXK2_TOPK_BINS], total[AXK2_TOPK_BINS];
    __shared__ uint32_t above[AXK2_TOPK_WARPS], equal[AXK2_TOPK_WARPS];
    __shared__ uint32_t chosen_prefix, chosen_need;
    const uint32_t t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const float *row = scores + (uint64_t)blockIdx.x * stride;
    uint32_t *out = selected + (uint64_t)blockIdx.x * K;
    const uint32_t slice = (n + AXK2_TOPK_WARPS - 1) / AXK2_TOPK_WARPS;
    const uint32_t lo = min(n, warp * slice), hi = min(n, lo + slice);

    uint32_t prefix = 0, mask = 0, need = K, gt = 0, eq = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint32_t b = lane; b < AXK2_TOPK_BINS; b += 32) { hist[warp][b] = 0; }
        __syncwarp();
        for (uint32_t i = lo + lane; i < hi; i += 32) {
            const uint32_t key = axk2_topk_key(row[i]);
            if ((key & mask) == prefix) { atomicAdd(&hist[warp][(key >> shift) & 255u], 1u); }
        }
        __syncthreads();
        if (t < AXK2_TOPK_BINS) {
            uint32_t c = 0;
            for (uint32_t w = 0; w < AXK2_TOPK_WARPS; w++) { c += hist[w][t]; }
            total[t] = c;
        }
        __syncthreads();
        // Warp 0: bins from the top, eight per lane.
        if (warp == 0) {
            uint32_t count[8], local = 0;
            #pragma unroll
            for (uint32_t j = 0; j < 8; j++) {
                count[j] = total[AXK2_TOPK_BINS - 1u - (lane * 8u + j)];
                local += count[j];
            }
            const uint32_t incl = axk2_warp_scan(local, lane), excl = incl - local;
            if (excl < need && need <= incl) {
                uint32_t run = excl;
                #pragma unroll
                for (uint32_t j = 0; j < 8; j++) {
                    if (run + count[j] >= need) {
                        chosen_prefix = prefix | ((AXK2_TOPK_BINS - 1u - (lane * 8u + j)) << shift);
                        chosen_need = need - run;
                        break;
                    }
                    run += count[j];
                }
            }
        }
        __syncthreads();
        prefix = chosen_prefix;
        need = chosen_need;
        mask |= 255u << shift;
        // This warp's keys on the prefix with a larger digit sit above the
        // K-th; after the last digit its bin holds the keys equal to it.
        const uint32_t digit = (prefix >> shift) & 255u;
        for (uint32_t b = digit + 1u + lane; b < AXK2_TOPK_BINS; b += 32) { gt += hist[warp][b]; }
        if (!shift && !lane) { eq = hist[warp][digit]; }
        __syncwarp();
    }

    // `prefix` is the K-th largest key; `need` of the keys equal to it go in.
    for (uint32_t s = 16; s; s >>= 1) { gt += __shfl_xor_sync(0xffffffffu, gt, s); }
    if (!lane) { above[warp] = gt; equal[warp] = eq; }
    __syncthreads();
    uint32_t gt_at = 0, eq_at = 0;
    for (uint32_t w = 0; w < warp; w++) { gt_at += above[w]; eq_at += equal[w]; }
    const uint32_t ties_at = K - need;
    for (uint32_t base = lo; base < hi; base += 32) {
        const uint32_t i = base + lane;
        const uint32_t key = i < hi ? axk2_topk_key(row[i]) : 0u;
        const bool g = i < hi && key > prefix, e = i < hi && key == prefix;
        const uint32_t gb = __ballot_sync(0xffffffffu, g), eb = __ballot_sync(0xffffffffu, e);
        const uint32_t below = (1u << lane) - 1u;
        if constexpr (PHYSICAL_ORDER) {
            // A second selection must break its ties by original key ID.
            const uint32_t greater = gt_at + __popc(gb & below), tie = eq_at + __popc(eb & below);
            if (g || (e && tie < need)) { out[greater + min(tie, need)] = i; }
        } else {
            if (g) { out[gt_at + __popc(gb & below)] = i; }
            if (e) {
                const uint32_t rank = eq_at + __popc(eb & below);
                if (rank < need) { out[ties_at + rank] = i; }
            }
        }
        gt_at += __popc(gb);
        eq_at += __popc(eb);
    }
}

/* Rows too few to fill the GPU split over `parts` CTAs each. The passes are
 * the one-CTA kernel's, each a launch: a CTA adds its histogram to the row's
 * in global memory, and the last CTA of the pass (an atomic ticket) chooses
 * the digit and counts each CTA's keys above it. The final launch places a
 * CTA's keys after those of the CTAs before it, so the output equals the
 * one-CTA kernel's, order included. A row's scratch, axk2_topk_wide_words
 * u32, is zeroed by the launcher:
 *   hist[4][256] | ticket[4] | gt[parts] | eq[parts] | prefix need mask | cta[parts][256] */
enum { AXK2_TOPK_WIDE_THREADS = 256, AXK2_TOPK_WIDE_WARPS = AXK2_TOPK_WIDE_THREADS / 32,
       AXK2_TOPK_WIDE_HEAD = 4 * AXK2_TOPK_BINS + 4 };

static constexpr __host__ __device__ uint32_t axk2_topk_wide_words(uint32_t parts) {
    return AXK2_TOPK_WIDE_HEAD + 2 * parts + 3 + parts * AXK2_TOPK_BINS;
}

// A CTA's contiguous slice of the row, then its warp's slice of that.
__device__ __forceinline__ void axk2_topk_wide_slice(uint32_t n, uint32_t parts, uint32_t part, uint32_t warp,
                                                     uint32_t *lo, uint32_t *hi) {
    const uint32_t slice = (n + parts - 1) / parts, first = min(n, part * slice), end = min(n, first + slice);
    const uint32_t sub = (end - first + AXK2_TOPK_WIDE_WARPS - 1) / AXK2_TOPK_WIDE_WARPS;
    *lo = min(end, first + warp * sub);
    *hi = min(end, *lo + sub);
}

template <uint32_t K>
__global__ void __launch_bounds__(AXK2_TOPK_WIDE_THREADS)
    axk2_topk_wide_pass(const float *scores, uint32_t n, uint32_t stride, uint32_t *scratch, int shift) {
    __shared__ uint32_t hist[AXK2_TOPK_WIDE_WARPS][AXK2_TOPK_BINS], total[AXK2_TOPK_BINS];
    __shared__ uint32_t chosen_prefix, chosen_need;
    __shared__ bool last;
    const uint32_t parts = gridDim.x, part = blockIdx.x, t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const uint32_t level = (24u - shift) / 8u;
    uint32_t *s = scratch + (uint64_t)blockIdx.y * axk2_topk_wide_words(parts);
    uint32_t *row_hist = s + level * AXK2_TOPK_BINS, *gt = s + AXK2_TOPK_WIDE_HEAD, *eq = gt + parts;
    uint32_t *state = eq + parts, *cta = state + 3;
    const uint32_t prefix = level ? __ldcg(state) : 0u, mask = level ? __ldcg(state + 2) : 0u;
    const float *row = scores + (uint64_t)blockIdx.y * stride;
    uint32_t lo, hi;
    axk2_topk_wide_slice(n, parts, part, warp, &lo, &hi);

    for (uint32_t b = lane; b < AXK2_TOPK_BINS; b += 32) { hist[warp][b] = 0; }
    __syncwarp();
    for (uint32_t i = lo + lane; i < hi; i += 32) {
        const uint32_t key = axk2_topk_key(row[i]);
        if ((key & mask) == prefix) { atomicAdd(&hist[warp][(key >> shift) & 255u], 1u); }
    }
    __syncthreads();
    if (t < AXK2_TOPK_BINS) {
        uint32_t c = 0;
        for (uint32_t w = 0; w < AXK2_TOPK_WIDE_WARPS; w++) { c += hist[w][t]; }
        cta[part * AXK2_TOPK_BINS + t] = c;
        if (c) { atomicAdd(row_hist + t, c); }
    }
    __threadfence();
    __syncthreads();
    if (!t) { last = atomicAdd(s + 4 * AXK2_TOPK_BINS + level, 1u) == parts - 1; }
    __syncthreads();
    if (!last) { return; }

    // The last CTA: the row's digit, chosen as the one-CTA kernel's warp 0 does.
    __threadfence();
    if (t < AXK2_TOPK_BINS) { total[t] = __ldcg(row_hist + t); }
    __syncthreads();
    if (warp == 0) {
        const uint32_t need = level ? __ldcg(state + 1) : K;
        uint32_t count[8], local = 0;
        #pragma unroll
        for (uint32_t j = 0; j < 8; j++) {
            count[j] = total[AXK2_TOPK_BINS - 1u - (lane * 8u + j)];
            local += count[j];
        }
        const uint32_t incl = axk2_warp_scan(local, lane), excl = incl - local;
        if (excl < need && need <= incl) {
            uint32_t run = excl;
            #pragma unroll
            for (uint32_t j = 0; j < 8; j++) {
                if (run + count[j] >= need) {
                    chosen_prefix = prefix | ((AXK2_TOPK_BINS - 1u - (lane * 8u + j)) << shift);
                    chosen_need = need - run;
                    break;
                }
                run += count[j];
            }
        }
    }
    __syncthreads();
    if (!t) {
        state[0] = chosen_prefix;
        state[1] = chosen_need;
        state[2] = mask | 255u << shift;
    }
    // Each CTA's keys on the prefix with a larger digit sit above the K-th;
    // after the last digit its bin holds the keys equal to it.
    const uint32_t digit = (chosen_prefix >> shift) & 255u;
    for (uint32_t c = warp; c < parts; c += AXK2_TOPK_WIDE_WARPS) {
        const uint32_t *h = cta + c * AXK2_TOPK_BINS;
        uint32_t above = 0;
        for (uint32_t b = digit + 1u + lane; b < AXK2_TOPK_BINS; b += 32) { above += __ldcg(h + b); }
        for (uint32_t d = 16; d; d >>= 1) { above += __shfl_xor_sync(0xffffffffu, above, d); }
        if (!lane) {
            gt[c] += above;
            if (!shift) { eq[c] = __ldcg(h + digit); }
        }
    }
}

template <uint32_t K>
__global__ void __launch_bounds__(AXK2_TOPK_WIDE_THREADS)
    axk2_topk_wide_write(uint32_t *selected, const float *scores, uint32_t n, uint32_t stride,
                         const uint32_t *scratch) {
    __shared__ uint32_t above[AXK2_TOPK_WIDE_WARPS], equal[AXK2_TOPK_WIDE_WARPS], base[2];
    const uint32_t parts = gridDim.x, part = blockIdx.x, t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const uint32_t *s = scratch + (uint64_t)blockIdx.y * axk2_topk_wide_words(parts);
    const uint32_t *gt = s + AXK2_TOPK_WIDE_HEAD, *eq = gt + parts, *state = eq + parts;
    const uint32_t prefix = state[0], need = state[1];
    const float *row = scores + (uint64_t)blockIdx.y * stride;
    uint32_t *out = selected + (uint64_t)blockIdx.y * K;
    uint32_t lo, hi;
    axk2_topk_wide_slice(n, parts, part, warp, &lo, &hi);

    // Keys above / equal to the K-th in the CTAs before this one.
    if (warp == 0) {
        uint32_t g = 0, e = 0;
        for (uint32_t c = lane; c < part; c += 32) { g += gt[c]; e += eq[c]; }
        for (uint32_t d = 16; d; d >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, d);
            e += __shfl_xor_sync(0xffffffffu, e, d);
        }
        if (!lane) { base[0] = g; base[1] = e; }
    }
    uint32_t g = 0, e = 0;
    for (uint32_t i = lo + lane; i < hi; i += 32) {
        const uint32_t key = axk2_topk_key(row[i]);
        g += key > prefix;
        e += key == prefix;
    }
    for (uint32_t d = 16; d; d >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, d);
        e += __shfl_xor_sync(0xffffffffu, e, d);
    }
    if (!lane) { above[warp] = g; equal[warp] = e; }
    __syncthreads();
    uint32_t gt_at = base[0], eq_at = base[1];
    for (uint32_t w = 0; w < warp; w++) { gt_at += above[w]; eq_at += equal[w]; }
    const uint32_t ties_at = K - need;
    for (uint32_t first = lo; first < hi; first += 32) {
        const uint32_t i = first + lane;
        const uint32_t key = i < hi ? axk2_topk_key(row[i]) : 0u;
        const bool big = i < hi && key > prefix, tie = i < hi && key == prefix;
        const uint32_t gb = __ballot_sync(0xffffffffu, big), eb = __ballot_sync(0xffffffffu, tie);
        const uint32_t below = (1u << lane) - 1u;
        if (big) { out[gt_at + __popc(gb & below)] = i; }
        if (tie) {
            const uint32_t rank = eq_at + __popc(eb & below);
            if (rank < need) { out[ties_at + rank] = i; }
        }
        gt_at += __popc(gb);
        eq_at += __popc(eb);
    }
}

// The wide top-K of `rows` rows, `parts` CTAs each; `scratch` holds
// rows * axk2_topk_wide_words(parts) u32.
template <uint32_t K>
static cudaError_t axk2_topk_wide(uint32_t *selected, const float *scores, uint32_t rows, uint32_t n,
                                  uint32_t stride, uint32_t *scratch, uint32_t parts, cudaStream_t stream) {
    cudaError_t err = cudaMemsetAsync(scratch, 0, (size_t)rows * axk2_topk_wide_words(parts) * 4, stream);
    for (int shift = 24; shift >= 0 && err == cudaSuccess; shift -= 8) {
        axk2_topk_wide_pass<K><<<dim3(parts, rows), AXK2_TOPK_WIDE_THREADS, 0, stream>>>(scores, n, stride, scratch,
                                                                                       shift);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        axk2_topk_wide_write<K><<<dim3(parts, rows), AXK2_TOPK_WIDE_THREADS, 0, stream>>>(selected, scores, n, stride,
                                                                                         scratch);
        err = cudaGetLastError();
    }
    return err;
}

#endif
