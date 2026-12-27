# Kimi Delta Attention (KDA)

## Applicability and state

Identify the matrix recurrence, head count and width, convolution history and rollback payload. Q/K/V/O projections have their own precision and bandwidth budget. Ling-3.1 and GLM VQ share selected KDA kernels, with distinct dispatch for verify. [Ling contract](../../models/ling31-flash-vq.md) · [GLM contract](../../models/glm53-vq.md)

## Prefill and decode

For chunked recurrence, size the local preparation grid to the triangular dot tasks. Ling had 544 tasks and 512 threads. A seventeenth warp executes the tail while preserving the reduction order. In three-row verify, retaining one state column per thread amortizes state reads but competes for registers with q/k/decay. Reloading the vectors from shared memory removed a 160-byte spill frame. Single-row decode has a different tradeoff.

## Validated and rejected techniques

Ling's 4,096-row, 64-head local replay fell from 4.848 to 4.638 ms. The warmed 8K prefill median rose 0.52% across three pairs. Ordinary decode variation persisted on the old binary. The three-row verify replay fell from 76.676 to 71.039 µs with matching state, output and snapshots. For GLM, quantizing 136 KDA projections raised median decode from 7.345 to 8.89 tok/s on the recorded 1,984 + 32 workload. That artifact was selected as a speed baseline despite Korean output regressions. Restricting Q4 to V/O also failed independent answer-quality cases. [Ling kernel experiments](../../evidence/campaigns/2026-10/ling31-optimization-2026-10-28-followup.md) · [GLM speed baseline](../../evidence/experiments/glm53-vq-kda-q4-speed-2026-10-16.md) · [GLM quality cases](../../evidence/experiments/glm53-vq-kda-q4-2026-10-16.md)

The chunk scan reads its records at DRAM speed, so their size is its time.
Storing U in F16 like the other operands cut 4,096 rows' records from 371 to 304
MB and the scan from 2.57 to 2.28 ms; the state error against the row-by-row
recurrence rose from 2.1e-4 to 2.9e-4, under the outputs' BF16 rounding.
Prefetching a unit's q, k, v and decay rows together, instead of waiting for each
in turn, took the local kernel from 4.54 to 4.29 ms bit for bit. Ling-3.3 prefill
rose 0.6–2.0% at a frontier KL of 0.0126 against 0.0129 for a chunk change. Passing the
records through a small L2-resident buffer, keeping blocks resident and splitting
the scan into chained spans did not help.
[Rounds](../../evidence/campaigns/2026-12/ling33-gb10.md#prefill-rounds)

## Numerical constraints and performance bound

Ling's local preparation moves at least 640 MB, a 2.72 ms floor at 235 GB/s. The three-row verify payload alone costs about 8 µs if fully served by L2. Hash carried state for scheduling-only changes. For mixed-quant projections evaluate held-out answers and long-context NLL alongside logical bytes per token.

## Implementation and evidence

[Shared CUDA KDA](../../../cuda/glm_vq_kda.cuh) · [KDA fixture](../../../tests/test_glm_vq_kda.cu) · [GLM precision-selection tests](../../../tests/test_glm_vq_select_q4.py) · [Checkpoint and replay](state-management.md)

One-row decode leaves each layer's 4.19 MB F32 state dirty in L2; the next DRAM-bound kernel pays its write-back (15–22 µs per Ling-3.2 layer, in the expert gate/up or the following Q4 projections). Streaming, `evict_first` and write-through store hints did not move it. [Ling-3.2 decode](../../evidence/campaigns/2026-12/ling32-optimization.md#decode)
