# Grouped-query attention (GQA)

## Applicability and state

Count query heads per KV head, head dimension and visible keys. A group shares one key/value stream. The query rows can therefore form the M dimension of a matrix tile even for a single generated token. Gemma-4 VQ full layers have two KV heads with eight queries each and D = 512. Its sliding layers use a different geometry. [Gemma contract](../../models/gemma4-vq.md)

## Prefill and decode

For wide causal appends, tile over query rows, KV groups and keys. For short verify blocks, batch the query rows in one grid. For single-token decode, two CTAs for two KV heads leave most of GB10's 48 SMs idle. Split the visible keys and combine the partial maximum, exponential sum and unnormalized output for each head.

## Validated and rejected techniques

Step 3.7's paired-head kernel verified two to four rows per launch. On its 2K + 64 fixture with three drafts, median decode went from 21.40 to 22.43 tok/s with matching outputs. A serial loop over those rows measured 20.47. On Gemma-4, a 64-key split span reached 35.72 tok/s at 13,447 tokens versus 33.96 for span 128 and 33.30 for span 16. Extra splits eventually cost more than the parallelism saves. [Step verify campaign](../../evidence/campaigns/2026-09/step37-optimization-2026-09-13-r2.md) · [Gemma split-K sweep](../../evidence/campaigns/2026-11/gemma4-vq-optimization-2026-11-05.md)

## Numerical constraints and performance bound

Count K/V bytes once per shared group for the streaming floor. For a wide append also price the QK and PV FLOPs at the tile's precision. Gemma's alternate combine order moved the last of 24 greedy tokens at a near tie. Its BF16 probability tile measured maximum error 5e-6 against the F32 fixture. Recheck masks, tails and long-context continuations for each layout. [GB10 ceilings](../../hardware/gb10.md)

## Implementation and evidence

[Full-layer split MMA](../../../cuda/gemma4_attn_split_mma.cuh) · [Step geometry and ring fixtures](../../../tests/test_exaone_kernels.c) · [Step Rust family selection](../../../crates/ds4-core/src/step37.rs) · [Sliding windows](swa.md)
