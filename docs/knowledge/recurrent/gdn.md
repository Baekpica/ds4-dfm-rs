# Gated DeltaNet (GDN)

## Applicability and state

Use this path for layers that update one carried delta-rule matrix per value head at each token. Record the key width, value columns, convolution tails and precision before choosing a lane mapping. Qwen3.8 uses 36 GDN layers alongside sparse attention. Its per-layer state has 48 matrices of 128 × 128 values and a four-slot convolution cache. The kernel specializes the 128-wide key dimension. [Qwen GDN campaign](../../evidence/campaigns/2026-09/qwen38-long-context-prefill-2026-09-04.md)

## Prefill and decode

Parallelize independent state columns while traversing tokens in order. Keep the same column's state in registers across the chunk. Assign a warp eight columns, distribute the key rows across four eight-lane groups, reduce with shuffles and prepare the next token's operands and decay one iteration ahead. Compare decode and verify separately since they have little or no token loop to amortize setup.

## Validated and rejected techniques

For three delta updates per token and 40 independent 64 × 128 states,
two rows per warp expose independent dot products while sharing each key
load. Eight warps per CTA reduced 8K prefill recurrence time from 1,530 to
602 ms on GB10. The 4K–16K sweep gained 9.1–10.3% with equal logits.
Use the one-row path for short launches and speculative state cuts.
See `gdp_pair` in `cuda/nemochonk_kernels.cuh`, `make gate-nemochonk`
and the [NemoChonk measurements](../../evidence/campaigns/2026-12/nemochonk-optimization.md#paired-gdp-rows).

When the convolution and gate round their projection rows to BF16, let
the projection write BF16. A 4,096-row chunk's rows (503 → 252 MB) do not
fit L2. NemoChonk's 2K–32K prefill gained 1.0–2.1% with equal logits.
See `proj_type` and `DS4_NEMOCHONK_GDP_BF16` in the
[same record](../../evidence/campaigns/2026-12/nemochonk-optimization.md#stream-and-projection-rows).

When the recurrence is the only reader of the convolved rows, convolve
them in its kernel. NemoChonk's separate pass wrote a 4,096-row chunk's
q, k and v as F32 (461 MB) for the recurrence to read back: 10.4 ms per
layer. `gdp_fused` gives each head a CTA. Four warps convolve the next
16 rows into shared memory while eight run the current ones. The isolated
layer took 3.10 ms at 4,096 rows and 0.435 ms at 512 with equal bits.
The 2K–64K sweep gained 7.3–10.8% with identical logits. Verify cuts and
chunks under 16 rows keep two passes. See `DS4_NEMOCHONK_GDP_FUSE`, the
`fused` CUDA test and the
[record](../../evidence/campaigns/2026-12/nemochonk-optimization.md#fused-gdp-recurrence).

Keeping 32 state rows per thread in registers halved an 8,025-row replay from 33.1 to 16.7 ms (`9829286f`). Replacing block-wide barriers with warp-local reductions cut the next comparison from 16.55 to 7.12 ms. Cold 65,536-token Qwen MQ-Q5 prefill rose from 1,204.8–1,207.0 to 1,269.6–1,274.4 tok/s. Decode stayed at 24.0 tok/s on that frontier. Two columns per lane was an untested idea in this campaign.

Take sixteen tokens a step where chunks are long. With P the decay from a tile's start, the state enters a tile through two products (K S and Q S) and changes in a third, S ← P S + Kᵀ(R e); what the tokens of a tile do to each other needs only their keys, a 16 × 16 triangle. The state stays F32 in the registers of eight warps, which are the accumulators of the third product; the same registers, rounded to FP16, are the left operand of the first two. Three warps convolve the tile to come and one normalizes the tile behind. Agnes-3.1-Pro's recurrence, convolution and output norm took 0.95 ms a layer for 4,096 rows instead of 6.5, 0.66 ms of it DRAM. [Kernel](../../../cuda/agnes_gdn.cuh) · [Test](../../../tests/test_agnes_cuda.cu) · [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#gated-deltanet)

To verify drafts, let the pass read the state and leave it, keep the rows' projections, and advance all layers by the kept rows in one launch: 42 states in 1.4 ms, where a block's loads cover another's arithmetic. No copy of the state, no second pass. [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#dflash-2)

## Numerical constraints and performance bound

Hiding state traffic exposed the serial instruction path, about 230 instructions per lane and 0.9 µs per token in the replay. Once the state is resident in registers, extrapolating from peak DRAM bandwidth misses this dependency. The new reduction order gave fixture maximum error 1.5e-8 against CPU. Test chunk boundaries, split/unsplit state, and two-row verify plus rollback.

## Implementation and evidence

[`qwen4exp_gdn_recurrent_kernel`](../../../ds4_cuda.cu) · [State, convolution and CPU comparisons](../../../tests/test_qwen4exp_gdn.c) · [Verify state gate](../../../tests/test_qwen4exp_verify.c) · [Round 4 results](../../evidence/campaigns/2026-09/qwen38-long-context-prefill-2026-09-04.md) · [State management](state-management.md)
