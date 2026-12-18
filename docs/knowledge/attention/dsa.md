# DSA index scoring and selection

## Applicability and state

Separate selector state from the latent KV rows consumed by attention. ERNIE uses 64 index heads, a 132-byte index row and up to 2,048 older positions plus recent keys. GLM and A.X-K2 share radix selection with different K values. Check the layout, causal cutoff, tie order and recent window before sharing a selector. [ERNIE](../../models/ernie55-vq.md) · [A.X-K2](../../models/axk2-vq.md)

## Prefill and decode

Wide appends reuse index keys across many queries. Stride the temporary score matrix by live candidate count and tile query rows so top-k can still find its inputs in L2. At long contexts where even small tiles exceed L2, widen again to amortize streamed keys. For one to eight queries, split a long radix histogram over CTAs and place winners in the original order.

## Validated and rejected techniques

For full 2,048-row lists, one resident FP8 K/V pair per index and 32
query heads, expand the selected rows in shared memory and merge four
partial softmax results per head. On GB10 this took 180 ms across 1,152
tiles versus 1,793 ms through a global gather and two products. The
4K–16K prefill gain was 13–28%. Frontier KL stayed below the measured
chunk control. Keep a gather for partial lists and evicted rows.
See `cuda/nemochonk_flash.cuh`, `make gate-nemochonk` and the
[NemoChonk sweep](../../evidence/campaigns/2026-12/nemochonk-optimization.md#fused-sparse-attention).

At 64 queries × 131,072 candidates, ERNIE's FP8 score tile (`b410bc9c`) used packed codes directly and applied the power-of-two scales after the dot. Replay fell from 3.52 to 0.82 ms. Allowing score tiles to fill all available scratch instead lowered a real 270K append from 745.70 to 728.03 tok/s. At 270,208 candidates, shortening the reproducer tile from 155 to 16 rows raised the selector L2 hit rate from 7.7% to 80.4%. At 1M candidates split selection reduced one row from 494.6 to 64.6 µs. [Long-context score and select campaign](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md)

Xing’s 64 FP8 index heads rank every causal key including the current position. It has no reserved recent band or attention sinks. Its 32-real-query layer-zero replay at 64K reproduced all 65,536 selected IDs with the shared score kernel. [Xing score and selection](../../evidence/campaigns/2026-12/xing41-gb10.md#sparse-mla-and-index-scoring)

## Numerical constraints and performance bound

FP8 scoring reached 168 TFLOP/s, about 78% of this host's measured-clock FP8 peak. Compare the resulting model at lengths where sparse scoring runs. At 32K/64K, FP8 scoring moved paired absolute NLL by 0.080/0.152 vs 0.131/0.166 for the accepted projection switch. Independently compare ordered IDs with a CPU selector on ties, padding and masked candidates when changing only scheduling. [Controls and shared K=512/2048 checks](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md)

## Implementation and evidence

[Scoring and attention](../../../cuda/ernie55_attn.cuh) · [Attention fixture](../../../tests/test_ernie55_attention.cu) · [GLM scoring fixture](../../../tests/test_glm_vq_index.cu) · [CPU comparison for ordered top-k](../../../tests/test_axk2_topk.cu) · [Consumer of selected latents](mla.md)

For Xing’s 64 index heads and top-2,048 keys, compare the complete shortlist and exact rescore with the full FP8 selector at each live candidate count. The 4,096-key FP4 shortlist took 2.38 ms more per layer at 16K and 2.12 ms less at 64K. Over 512 real queries at 64K it retained 98.72% of selected FP8 keys. [Crossover and teacher receipts](../../evidence/campaigns/2026-12/xing41-optimization.md#index-score-and-selection-crossover)

A four-query tile rounds its largest causal prefix up to 16 keys for each participating warp. Count the one-query, 4,096-slot E4M3 rescore separately. In Xing’s 64K append the NVFP4 scoring pass took 280.56 ms per 2,048 new queries. An isolated 48-query tile reached 81.40% load/store-pipe utilization and 44.26% tensor-pipe utilization. [Xing arithmetic and counters](../../evidence/campaigns/2026-12/xing41-optimization.md#sparse-mla-and-index-work-at-64k)

At 45,056 keys on Xing, an NVFP4 screen followed by exact FP8 rescoring of 4,096 candidates recovered 14–19 ms per 2,048 newly appended rows at 64K. [GB10 measurements](../../evidence/campaigns/2026-12/xing41-optimization.md#release-prefill-paths)
