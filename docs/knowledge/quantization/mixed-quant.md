# Mixed tensor precision

## Applicability and state

Choose precision by tensor role. Record the source revision, original type, shape and selected names. Keep hashes for tensors outside the conversion. A recipe can change only nonexpert projections while retaining the routed experts and their shared books.

## Prefill and decode

Compute bytes touched per decoded token for the selected matrices. Then inspect both dispatches. GLM's KDA Q/K/V/O conversion used a direct Q4_K dot for one row and Q4_K × Q8_1 MMQ for wide batches. The latter also changes activation precision.

## Validated and rejected techniques

On GLM VQ, converting 136 KDA matrices cut their logical reads from 9.13 to 2.57 GB/token. For 1,984 prompt and 32 forced decode tokens, two fresh Q4 runs raised median decode from 7.35 to 8.89 tok/s. Prefill remained within variation. The initial quality review rejected the recipe after a Korean summary invented a date and echoed the prompt. It later became a speed baseline by explicit decision.

A layer-major Q8_0 body can reuse one compressed matrix across prompt rows while its hVQ experts remain independently routed. On Xing the 64-row output projection fell from 38.51 to 0.448 ms. Whole prefill rose from 8.13–8.14 to 15.80–15.85 tok/s at that frontier. The MMQ activation quantizer changes logits. Compare it to the released weights at identical tokens and retain a row-wise floating-point control for the layer schedule. [Xing measurements](../../evidence/campaigns/2026-12/xing41-gb10.md#scalar-execution-and-q8_0-batching) · [Projection dispatch](../../../ds4_xing41_prefill.cuh)

## Numerical constraints and performance bound

Use paired teacher-forced positions and inspect task outputs. Here mean target NLL rose just 0.00556 nat over 106 positions despite the summary failure. Divide selected bytes by measured streaming bandwidth for a lower time bound on those matrices. Routing, KV and the remaining weights still contribute to a token.

## Implementation and evidence

[Selection test](../../../tests/test_glm_vq_select_q4.py) · [Native Q4 gates](../../../tests/test_glm_vq_q4.c) · [Quality assessment](../../evidence/experiments/glm53-vq-kda-q4-2026-10-16.md) · [Measured speed baseline and manifest](../../evidence/experiments/glm53-vq-kda-q4-speed-2026-10-16.md)

The body changes 28 of 256 top picks. Mean NLL is 2.0143 to 1.9452. [Xing q4_k body](../../evidence/campaigns/2026-12/xing41-optimization.md#q4_k-body)
