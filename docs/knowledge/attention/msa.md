# Block-selected sparse attention (MiniMax MSA)

## Applicability and state

This tiering scheme needs separate index keys that can select attention blocks without reading their K/V. MiniMax-M3.1 uses four index queries and one shared 128-wide NVFP4 index key per token and layer. Keep the 72-byte index row resident. Across 60 layers it costs 4.22 GiB at 1M. Store the much larger K/V in 128-token blocks (73,728 bytes per layer and block). When its configured context capacity exceeds 131,072 tokens, each bank reserves its own unlinked direct-I/O file at creation. [MiniMax tier and layout](../../models/minimax-vq.md)

## Prefill and decode

Score all visible blocks from resident index keys, force the query's own block, then attend to up to 16 selected blocks per KV head in ascending order. Pin writable blocks, read a partial old block before appending, and write dirty victims before recycling slots. Wide appends select much of history, so start a contiguous layer read while the preceding layer finishes. Decode and narrow verify submit only selected misses using batched asynchronous reads. This is an active attention tier. Disk checkpoints serialize reusable session state separately.

## Validated and rejected techniques

At the 256K code frontier, selective Linux AIO raised MiniMax decode from 10.5 to 14.7 tok/s. The tier saw about 350 misses per token and 13 ms of reads. At 940K, selective resolution of a wide 4,096-row append had read roughly 65% of blocks while idling the GPU. For scoring, the October 29 run retained a two-component FP4 query. A single-component trial passed the primitive gate but moved 64K NLL by +0.02907 against +0.00817 for the accepted reference change. [Tier measurements](../../models/minimax-vq.md) · [Scorer and rejected trials](../../evidence/campaigns/2026-10/minimax-vq-optimization-2026-10-29.md)

## Numerical constraints and performance bound

The 2,048-row/64K baseline scorer needs about 137 GFLOP, or 1.27 ms at 108 BF16 TFLOP/s. SSD decode has a separate latency floor per miss batch. Profile misses and read time as well as GPU kernels. Gate selection under causal tails and test evictions plus continuation against resident K/V. Measure changed query precision at a frontier where selection actually prunes blocks.

## Implementation and evidence

[Per-bank file and slot pool](../../../ds4_minimax_kv.inc) · [CUDA scoring and attention](../../../ds4_minimax_gpu.cuh) · [Payload tests](../../../tests/test_minimax_payload.c) · [Rust contract](../../../crates/ds4-core/src/minimax_vq.rs) · [P1 at c1991b96](../../evidence/campaigns/2026-10/minimax-vq-optimization-2026-10-29.md)
