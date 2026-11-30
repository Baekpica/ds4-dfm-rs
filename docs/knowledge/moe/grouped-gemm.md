# Grouped GEMM for routed experts

## Applicability and state

Each expert's gate, up and down weights are reused by all tokens routed to it. Group assignments by expert while retaining an inverse map to the original token and slot. Check codebook size, quantization group, K alignment, activation layout and tokens per expert. Beam's optimized GVQ1 path covers its 12-bit layers. The larger 13-bit books leave less shared memory for staging.

## Prefill and decode

For wide groups, let producer warps stage indices and activation fragments while consumers execute tensor-core matrix products. Place the codeword on the MMA operand whose register layout matches its bytes. Beam uses tokens × weightsᵀ so an eight-byte codeword feeds a B fragment directly. For one generated token each selected expert normally sees just one row. The corresponding byte floor favors direct streamed dots. [Beam format and dispatch](../../models/beam-vq.md)

## Validated and rejected techniques

Beam commit `a5ca7007` reused the same staged weight rows for up to 128 tokens. Cold 8K prefill rose from 1,209.4 to 1,385.2 tok/s. A fused gate+up candidate used 240 KB per unit and re-read hot blocks on 64-token items. It measured 9.6–10.8 ms versus 8.6 ms for the separate pair. Global tile-major order mixed hot and cold experts and cost another 20% in its test. [Real-route replay, accepted and rejected kernels](../../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md)

## Numerical constraints and performance bound

For each projection use the slower of its touched-weight streaming floor and its FP8 MMA floor. On Beam's 2,048-row chunk these were 2.57 ms and 2.0–2.2 ms. Uniform full-size work items attained 81% of the FP8 peak but real routes contained many short units. Beam checked p512 NLL against its reference. Ling's 12-bit layers subsequently reused the kernel at 4,096 rows, taking 8K prefill from 1,039 to 1,123 tok/s with KL 0.0103 vs a 0.0101 chunk reference. [Ling transfer at 2f7cd355](../../evidence/campaigns/2026-10/ling31-optimization-2026-10-28.md)

## Implementation and evidence

[Warp-specialized kernel](../../../cuda/beam_mma8w.cuh) · [Family dispatch](../../../ds4_beam_gpu.cuh) · [Reference VQ MMA fixture](../../../tests/test_glm_vq_mma.cu) · [Choosing worklist width](expert-batching.md)
