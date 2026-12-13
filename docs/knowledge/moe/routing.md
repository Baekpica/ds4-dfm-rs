# MoE routing and top-k

## Applicability and state

Record expert count, activation, selection bias, group mask, tie order, shared experts and the normalization applied to the final weights. Ling-3.0 scores 512 experts with sigmoid, ranks groups by the sum of their best two *biased* scores, keeps four of eight groups, then renormalizes the eight selected *unbiased* weights and scales by 2.5. Mistaking the selection score for the mixture weight changes every downstream projection. [Ling routing contract](../../models/ling3-flash-vl.md)

## Prefill and decode

At prefill width, GEMM forms many logit rows. Compute IDs and weights on device and feed the same worklist into all expert stages. At one row, streaming router weights dominates large GEMVs and launch latency matters for the small top-k reduction. Compare the routed assignment histogram on real prompts before sizing tiles.

## Validated and rejected techniques

Where the router's inputs and weights already have a BF16 boundary, Ling-3.1's BF16 tensor-core GEMM avoids a widened weight copy. The BF16 norm and router round (`806abba3`) raised 8K prefill from 1,147 to 1,171 tok/s. On Sage hVQ, a TF32 router cut the 4,096-row kernel from 1.02 to 0.56 ms but yielded only 0.4% at 8K and a 61K NLL change outside its chunk reference. That campaign rejected the switch. ERNIE's top-10 of 512 on one warp per row (sixteen experts per lane, shuffle selection) replaced ten block-wide argmax rounds of 7.9 µs per layer but slowed decode 1.1%: one warp ran the 2,448-instruction selection serially. [ERNIE rejection](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md#rejected-rounds) · [Ling adoption](../../evidence/campaigns/2026-10/ling31-optimization-2026-10-28.md) · [Sage rejection](../../evidence/campaigns/2026-11/glm53-vq-optimization-2026-11-18.md)

For ERNIE, keep one lane per expert and reduce the 16 warp maxima
in parallel. Ballots on order-preserving keys choose the lowest expert
ID on ties. Normalize unbiased scores in the original order.
`ernie_pick_warp` raised GB10 decode 0.41% at both 64K and 68K.
`test_ernie55_routes` checks IDs and weights including negative and tied
ranks. [Dual-router measurements](../../evidence/campaigns/2026-12/ernie55-long-context.md#parallel-top-ten-for-the-dual-router)

## Numerical constraints and performance bound

Small logit changes near the top-k boundary can change expert traffic and output. Check IDs and weights against the family oracle, then teacher-forced loss and top-1 at real frontiers. Beam's one-row F32 router GEMV streamed 5.24 MB per layer at 229 GB/s against 246 GB/s on that host. Count bytes before projecting a decode gain from a wide-GEMM result. [Beam kernel measurements](../../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md)

## Implementation and evidence

[Ling routing](../../../cuda/ling3vl_primitives.cuh) · [Routing primitive tests](../../../tests/test_ling3vl_primitives.cu) · [ERNIE assignment worklists](../../../cuda/ernie55_moe.cuh) · [Expert batching](expert-batching.md)

Preserve the lower-ID tie break and original sigmoid weights. [Xing bias-corrected expert ranking](../../evidence/campaigns/2026-12/xing41-optimization.md#bias-corrected-expert-ranking)

One warp can rank each group of 64 sigmoid experts independently when only its eight strongest can reach the final eight. On GB10 Ling-3.2's 68-layer router took 7.86 → 2.73 ms over 16 plain decode steps. The 4K same-owner median gained 0.85% with exact IDs, weights and end logits. [Tests and throughput](../../evidence/campaigns/2026-12/ling32-followup.md#grouped-expert-selection)
