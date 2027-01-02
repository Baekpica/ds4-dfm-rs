# Per-layer embedding (PLE) reads from SSD

## Applicability and state

Qwen3.8 gathers sparse embedding rows from a sidecar into a bounded page cache. Identify physical row width, page size, format and source scale. Its BF16 and FP8 sidecars have 320- and 160-byte rows respectively. Cache the stored representation. Both paths deliver BF16 rows downstream.

## Prefill and decode

During prefill the next chunk's tokens are already known. Prefetch its pages while the current chunk's decoder layers run. Choose cache capacity and associativity for all active streams. During generation the next token depends on sampling, so separately measure miss latency, demand reads and the smaller FP8 working set.

## Validated and rejected techniques

With first-fit eviction, increasing Qwen's workers from 16 to 64 cut 32K prefill from 597 to 339 tok/s. A true LRU victim and next-chunk lookahead protected prefetched pages. In the full September 4 round, 65K cold gather wait fell from 59.5 to 3.8 s. A separate base-Q5 incremental 2K–64K sweep on commit 84d183c measured BF16 → FP8 at 1,245.1 → 1,323.1 prefill and 28.59 → 28.93 decode tok/s.

Random 4 KiB reads want queue depth, not threads. 64 blocking readers fetched 470K pages a second and 128 no more; two threads over io_uring fetch 740K of the 790K the drive serves for a third of the CPU time. Lone 2,048-row chunks of Agnes-3.1-Pro gained 2.4%, a 32K prompt 1%. Blocking readers stay for kernels and sandboxes without a ring and for `DS4_PLE_IO_URING=0`. Once the reads are fast, a short opening chunk that overlaps them only costs: 3,902 tok/s for an 8K prompt without one, 3,727 with 4,096 rows. Gather a pass's rows at once behind the first block, and queue the next chunk's reads a few blocks later. [Ring](../../../ds4_ple_ring.h) · [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#the-n-gram-table)

## Numerical constraints and performance bound

Use the sidecar's BF16-rounded scaled E4M3 values and verify the gather against its source. Snapshot identity must include the effective format. For random I/O, measure distinct 4 KiB page misses per chunk and achieved IOPS on the actual corpus. Only the wait exposed after GPU overlap contributes to wall time.

## Implementation and evidence

[PLE cache](../../../ds4_ple.c) · [CUDA gather](../../../cuda/qwen38_ple.cu) · [Format fixture](../../../tests/test_ple_fp8.py) · [Cache and prefetch campaign](../../evidence/campaigns/2026-09/qwen38-long-context-prefill-2026-09-04.md) · [Paired FP8 sweep](../../models/qwen38-ple-fp8.md)

Cold 2K gathering drops from 723 major faults to zero. [Xing mapped embedding row prefetch](../../evidence/campaigns/2026-12/xing41-optimization.md#mapped-embedding-row-prefetch)

Ling-3.1-1019 and Ling-3.2 read their 8,192-byte BF16 embedding rows from SSD per chunk: queuing a cold 2,048-row chunk with the shared helper cut its wait from 50–220 to 5–12 ms, 1,006.5 → 1,028.8 prefill tok/s at 2K–64K. [Ling-3.2 campaign](../../evidence/campaigns/2026-12/ling32-optimization.md#ssd-embedding-row-prefetch)
