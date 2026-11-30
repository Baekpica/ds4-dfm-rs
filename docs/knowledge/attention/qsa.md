# Qwen sparse attention (QSA)

## Applicability and state

Qwen3.8 has 24 query heads over two KV heads (D = 256). Four 128-dimensional index heads score pooled blocks of four tokens. Top-512 blocks and a partial tail can expose 2,051 token slots. Use a prefix past 2,048 tokens to exercise selection. [Production geometry and CPU oracle](../../../tests/test_qwen4exp_qsa.c)

## Prefill and decode

Score blocks in parallel over queries, then gather the selected keys and values for a per-query online softmax. Reuse K across its 12 query heads. During prefill, a fused 32-slot walk removes the intermediate rows × heads × slots scores. Decode and verify at up to eight rows retain their split reduction. The scorer grows with visible blocks even when the attention budget is fixed.

## Validated and rejected techniques

Eliminating prefill's score scratch saved about 1.6 GB per 8K bank. At 8,025 synthetic rows and 2,051 slots the split kernels took 104.1 + 63.6 ms and the fused kernel 67.2 ms. A subsequent shared-memory swizzle and fewer barriers reached 61.9 ms from 65.5 ms on the follow-up probe (`30826d6`). Bypassing L1 allocation for gathers to protect Q instead increased probe time from 62.5 to 84.0 ms. [Initial fusion and block scoring](../../evidence/campaigns/2026-09/qwen38-long-context-prefill-2026-09-04.md) · [Rejected L1 experiment](../../evidence/campaigns/2026-09/qwen38-prefill-2026-09-07.md)

## Numerical constraints and performance bound

The initial fused and split attention outputs differed by up to 1.3e-7 in the fixture. Check ordered selected IDs, causal tails and output as separate comparisons. At the 64K frontier the original study estimated about 68 GB of gather traffic per layer, partly supplied by L2. In the follow-up replay the shared/L1 pipe reached 71% busy and the FMA pipes 24%. A compute ceiling alone overstates the benefit of faster dot products.

## Implementation and evidence

[`qwen4exp_qsa_attention_fused_gqa12_kernel`](../../../ds4_cuda.cu) · [QSA forward test](../../../tests/test_qwen4exp_qsa_forward.c) · [Qwen benchmark protocols](../../benchmarks/qwen38-benchmark-reference.md)
