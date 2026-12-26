# SSD-backed Engram lookups

## Applicability and state

Hy4 hashes each token with its two predecessors. At four layers, it reads 16 selected records per token. Each record has 96 E4M3 values and a BF16 scale. A 4 KiB page contains 41 records. Hy4.1 stores the 96 values in BF16: 192 bytes a record, 21 per page, normalized once on the GPU. Take the record size from the release. Preserve the vocabulary mapping and preceding tokens across chunk and turn boundaries.

## Prefill and decode

Deduplicate reads across prompt rows and submit aligned I/O at depth. At a fresh GPU frontier, fetch tables near the consuming layers so later reads overlap earlier GPU work. When a previous chunk is still executing, its GPU work can hide a bulk read. For decode, measure the shorter dependency chain separately.

## Validated and rejected techniques

Four isolated Hy4 tables needed 373–390 ms for 2,048-token batches. Reading each table at its layer improved appends but hurt cold prefill in both initial pairs. The final schedule restored cold throughput and improved 2K append by 13.9% vs bulk on the final binary. Four rings on four threads did not improve one table's full-queue time (104 vs 100 ms).

Time the input embedding and Engram separately. On Hy4.1, 646 major faults in a 2K host gather came from row-read embeddings. Queuing page-aligned Linux hints for the requested rows before copying reduced the pre-embed gap from 213 to 45 ms on GB10, leaving the first Engram wait near 100 ms. Cold streamed TTFT fell 8.7% with matching logits, cached counts and continuations. [Input row measurements](../../evidence/campaigns/2026-12/hy41-optimization.md#cold-input-and-first-response)

## Numerical constraints and performance bound

Changing read order must preserve mapped IDs, exact sidecar bytes, logit rows and continuation. All seven matched runs agreed on the measured frontier logits and eight greedy IDs. Bound queue throughput with the production rotation of files. A warm reread in 45 ms understated the cost of streaming four tables on the DRAM-less Phison E27T.

## Implementation and evidence

[Hy4 Engram reader](../../../crates/ds4-core/src/hy4/engram.rs) · [Release and row tests](../../../crates/ds4-core/tests/hy4.rs) · [Table layout](../../models/hy4-flash-mxq.md) · [Scheduling campaign](../../evidence/campaigns/2026-11/hy4-optimization-2026-11-19.md) · [Per-run timings](../../benchmarks/hy4-flash-mxq-2026-11-19/engram-reads.csv)
