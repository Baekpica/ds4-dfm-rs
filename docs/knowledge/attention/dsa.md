# DSA index scoring and selection

## Applicability and state

Separate selector state from the latent KV rows consumed by attention. ERNIE uses 64 index heads, a 132-byte index row and up to 2,048 older positions plus recent keys. GLM and A.X-K2 share radix selection with different K values. Check the layout, causal cutoff, tie order and recent window before sharing a selector. [ERNIE](../../models/ernie55-vq.md) · [A.X-K2](../../models/axk2-vq.md)

## Prefill and decode

Wide appends reuse index keys across many queries. Stride the temporary score matrix by live candidate count and tile query rows so top-k can still find its inputs in L2. At long contexts where even small tiles exceed L2, widen again to amortize streamed keys. For one to eight queries, split a long radix histogram over CTAs and place winners in the original order.

## Validated and rejected techniques

When there are enough queries, hold them in registers across the key tiles. Hy4.1 uses GLM's walk with 16 heads, no query or weight rescaling and only complete groups visible. Mask every unused entry before selection. The GB10 crossover was below 512 rows. Score time fell from 370 to 208 ms on 4K appends after 128K. Check the tail in both `index_top` and the GLM walk test. [Hy4.1 GB10](../../evidence/campaigns/2026-12/hy41-optimization.md#reuse-indexpool-queries)

When the old top K is sorted, strict newcomers above its cutoff can be ranked directly. Hy4.1 tries up to 32 per slice after 16,384 groups, then falls back without changing the old row. Earlier groups win ties. Check ties, masked rows and overflow in `index_top`. Selection fell from 164 to 141 ms per 4K append at 128K–160K. [Hy4.1 GB10](../../evidence/campaigns/2026-12/hy41-optimization.md#update-a-short-list-of-winners)

For one to eight queries, fit the entire score row and split histogram in idle prefill buffers. Hy4.1 uses the A.X-K2 wide selector from 8,192 groups. Sort its 512 results stably by score before using 511 as attention and draft indices. Test partial groups and ties in `index_top`. At 128K–160K the index kernels took 166 → 69 ms per 32 generated tokens. [Hy4.1 GB10](../../evidence/campaigns/2026-12/hy41-optimization.md#select-once-for-decode)

For full 2,048-row lists, one resident FP8 K/V pair per index and 32
query heads, expand the selected rows in shared memory and merge four
partial softmax results per head. On GB10 this took 180 ms across 1,152
tiles versus 1,793 ms through a global gather and two products. The
4K–16K prefill gain was 13–28%. Frontier KL stayed below the measured
chunk control. Keep a gather for partial lists and evicted rows.
See `cuda/nemochonk_flash.cuh`, `make gate-nemochonk` and the
[NemoChonk sweep](../../evidence/campaigns/2026-12/nemochonk-optimization.md#fused-sparse-attention).

Past L2 the score rows cost more than the scores. At 258K keys NemoChonk's
radix select took 989 ms per 4,096-row chunk against 504 ms of scoring.
For appends of at least 128 queries over at least 32,768 keys, score one
key in 32, take each query's 128th sampled score as a floor, rescore every
key and keep the (score, key) pairs at or above it, then select exactly
among about 4,100 pairs. A row keeping fewer than 2,048 or more than 8,192
pairs returns its layer-chunk to the full select. The IDs keep the full
selector's order. Take the append in 32,768-key stripes so every query
block meets a stripe while it is in L2. Score and select fell to 255 ms.
See `nemo_pick`, `pick_select` and `DS4_NEMOCHONK_PICK`.

Store a block's query codes by 32-dim step and then lane: a warp's MMA
operand becomes 256 contiguous shared-memory bytes. Head-major rows put
eight lanes on one bank and held E4M3 scoring near 56 TFLOP/s. With that
layout and 16 queries per block reusing the keys in registers, the same
work took 223 instead of 481 ms, about 120 TFLOP/s.

DeepSeek V4 Flash's index, 64 heads under relu and a top 512, picks
without score rows from 64 queries, at any key count. Three choices make it hold
everywhere. Rank by one 64-bit word, the score and then the key: in a text
of one repeated token every key ties, and a floor on the score alone keeps
them all. Keep the arithmetic exact: E2M1 codes at powers of two make MXF4
products exact, so the second pass finds the sampled scores again. Let a
query whose pairs do not fit compute its scores inside the selection
instead of asking the host. The 56th of one key in 32 leaves about 1,800
pairs. Head weights carry a sign, so no partial sum bounds a score and all
heads run. For 4,096 queries: 114.5 to 52.6 ms at 262,144 keys, 31.9 to
13.7 at 65,536, 4.7 to 1.5 at 4,096. From 65,536 keys that is 1.3 times
the products alone. Picks come out in key order. The path serves every V4
Flash artifact with packed index rows. [INTELLECT-4 round 7](../../evidence/campaigns/2026-12/intellect4-optimization.md#7-index-picks-without-score-rows)
· [Kernels](../../../cuda/flash_index.cuh) · [Test](../../../tests/test_flash_index.cu) · `DS4_FLASH_INDEX=0`

A decoded token's score and selection wait for memory, not for arithmetic.
Hold the query's heads in registers as MMA rows and stream the keys past
them; load 16 scores a thread at once where the selection compares them with
a sampled floor, and take slots with one atomic a warp. One block then ranks
what is left and a bitmap puts the picks in key order. On V4 Flash 2,048 keys
fell from 48–62 to 7.4 µs a layer, 16,384 from about 350 to 15. The first
version loaded one value a thread and lost to the radix kernel it replaced.
[INTELLECT-4 round 8](../../evidence/campaigns/2026-12/intellect4-optimization.md#8-a-decoded-tokens-rows-in-spans)

Where prefill and decode pack a cache in different kernels, compare the bytes
both write for one row. V4's one-row kernel left out the Hadamard transform's
1/√128, so a generated row's key was 11.3 times too large and outscored the
prompt. Contexts under 2,048 tokens hide this: there a layer attends to every
row. Over 4,096 tokens decoded after a 4,096-token prompt, agreement with the
reference rose from 95.7% to 96.4%, in the last 512 from 92.7% to 94.7%. See
`check_one_row_pack` in `tests/cuda_long_context_smoke.c` and
[INTELLECT-4 on GB10](../../evidence/campaigns/2026-12/intellect4-gb10.md#what-the-flash-graph-needed).

Index selection has little recency bias: 26% of a 131K–262K append's
choices fell outside a 131,072-row ring. Reading each chosen spilled row
held that append at 247 tok/s. For a wide append, read the layer's whole
spill once, in order, into device memory and address ring and staged rows
in the fused kernel. A one-row decode keeps per-row reads.
[Long-context round](../../evidence/campaigns/2026-12/nemochonk-optimization.md#long-context-prefill).

At 64 queries × 131,072 candidates, ERNIE's FP8 score tile (`b410bc9c`) used packed codes directly and applied the power-of-two scales after the dot. Replay fell from 3.52 to 0.82 ms. Allowing score tiles to fill all available scratch instead lowered a real 270K append from 745.70 to 728.03 tok/s. At 270,208 candidates, shortening the reproducer tile from 155 to 16 rows raised the selector L2 hit rate from 7.7% to 80.4%. At 1M candidates split selection reduced one row from 494.6 to 64.6 µs. [Long-context score and select campaign](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md)

The floor carries over to 32 E4M3 heads and a top 2,048. GLM-5.4 ranks one
key in 32, keeps the pairs above the 120th sample (about 3,800 a row) and
selects from those. Once the score rows leave L2, near 128K keys, ranking
them costs more than scoring: 69 against 42 ms for 2,048 rows over 393K keys.
With the floor both take 47 ms, with the same picks. The 128K → 256K step rose
from 411 to 466 tok/s and 256K → 512K from 306 to 402. Rows whose floor kept
too few pairs or too many go back to score rows. [Rounds](../../evidence/campaigns/2026-12/glm54-gb10.md#rounds) ·
[Kernel](../../../cuda/index_floor.cuh) · `DS4_GLM54_FLOOR=0`

Where picks are blocks of rows, let a query's block own its row list. Ling-3.3
attends 512 blocks of four FP8 rows with 64 heads. Its first tile widened every
latent to BF16 and fetched block ids and exponents a tile at a time. Putting a
row's 512 ids and exponents in shared memory first, staging tiles two ahead and
multiplying the stored bytes on E4M3 MMA took 4,096 rows of a layer from 27.5 to
11.4 ms and prefill up 6%, at a KL of 0.0091 against 0.0074 for a chunk change.
[Rounds](../../evidence/campaigns/2026-12/ling33-gb10.md#prefill-rounds) · [Kernel](../../../cuda/l33_fa8.cuh) ·
[Test](../../../tests/test_ling33_csa.cu) · `DS4_LING33_FA8=0`

A resident ring of the newest rows costs decode the same at any length once the
context passes it: at 200K tokens Ling-3.3 decodes 18.1 tok/s with 131,072 rows,
18.3 with 65,536 and 19.2 with all resident. The cost is one readback of the
picks per sparse layer, not the blocks read. When memory is short, shorten the
ring before the prefill chunk. When a rewind brings overwritten ring rows back
from the file, start at the first whole block that the next forward reads there:
earlier rows share their places with the newest rows kept. Remember that start,
or a second rewind before any forward trusts rows that nothing restored.
[Test](../../../tests/test_ling33_kv.c) · [Ring measurements](../../evidence/campaigns/2026-12/ling33-gb10.md#rows-past-the-ring) ·
[Row tier](../../../ds4_ling33_kv.inc)

Xing’s 64 FP8 index heads rank every causal key including the current position. It has no reserved recent band or attention sinks. Its 32-real-query layer-zero replay at 64K reproduced all 65,536 selected IDs with the shared score kernel. [Xing score and selection](../../evidence/campaigns/2026-12/xing41-gb10.md#sparse-mla-and-index-scoring)

## Numerical constraints and performance bound

FP8 scoring reached 168 TFLOP/s, about 78% of this host's measured-clock FP8 peak. Compare the resulting model at lengths where sparse scoring runs. At 32K/64K, FP8 scoring moved paired absolute NLL by 0.080/0.152 vs 0.131/0.166 for the accepted projection switch. Independently compare ordered IDs with a CPU selector on ties, padding and masked candidates when changing only scheduling. [Controls and shared K=512/2048 checks](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md)

## Implementation and evidence

[Scoring and attention](../../../cuda/ernie55_attn.cuh) · [Attention fixture](../../../tests/test_ernie55_attention.cu) · [GLM scoring fixture](../../../tests/test_glm_vq_index.cu) · [CPU comparison for ordered top-k](../../../tests/test_axk2_topk.cu) · [Consumer of selected latents](mla.md)

For Xing’s 64 index heads and top-2,048 keys, compare the complete shortlist and exact rescore with the full FP8 selector at each live candidate count. The 4,096-key FP4 shortlist took 2.38 ms more per layer at 16K and 2.12 ms less at 64K. Over 512 real queries at 64K it retained 98.72% of selected FP8 keys. [Crossover and teacher receipts](../../evidence/campaigns/2026-12/xing41-optimization.md#index-score-and-selection-crossover)

A four-query tile rounds its largest causal prefix up to 16 keys for each participating warp. Count the one-query, 4,096-slot E4M3 rescore separately. In Xing’s 64K append the NVFP4 scoring pass took 280.56 ms per 2,048 new queries. An isolated 48-query tile reached 81.40% load/store-pipe utilization and 44.26% tensor-pipe utilization. [Xing arithmetic and counters](../../evidence/campaigns/2026-12/xing41-optimization.md#sparse-mla-and-index-work-at-64k)

At 45,056 keys on Xing, an NVFP4 screen followed by exact FP8 rescoring of 4,096 candidates recovered 14–19 ms per 2,048 newly appended rows at 64K. [GB10 measurements](../../evidence/campaigns/2026-12/xing41-optimization.md#release-prefill-paths)
