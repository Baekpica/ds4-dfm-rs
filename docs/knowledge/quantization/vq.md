# Shared-codebook vector quantization

## Applicability and state

A routed matrix row has one gain and packed indices into a book of eight-weight vectors. Check index width, high planes, residual books and whether gate/up/down share a book. A 13-bit E4M3 book is 64 KiB. Its fit in each persistent CTA constrains how much shared memory remains for activations.

## Prefill and decode

For many routed rows per expert, group them and reuse the decoded fragments across tokens. At one row, fuse codeword lookup with the dot and read only selected experts. Restoring a whole expert to global BF16 memory writes and rereads the entire matrix.

## Validated and rejected techniques

GLM's grouped register MMA reached 401.26 vs 121.26 prefill tok/s on the original VQ artifact at 1,984 + 32 tokens with direct decode enabled in both arms. Its separate one-row fixture measured 2.627 → 0.192 ms for eight experts. A later one-row tensor-core variant achieved 97 GB/s against 212 GB/s for SIMT, with per-lane gathers and spills.

## Numerical constraints and performance bound

Preserve gain placement and each BF16 rounding boundary, or measure their effect. The October 15 wide kernel used BF16 MMA with an E4M3 *stored* book. An E4M3 input path has a different arithmetic contract. Estimate both projection FLOPs and the minimum bytes for the distinct experts in a real route.

## Implementation and evidence

[Native GLM dispatch](../../../ds4_glmvq_gpu.cuh) · [MMA fixture](../../../tests/test_glm_vq_mma.cu) · [Direct decode fixture](../../../tests/test_glm_vq_decode.cu) · [Register MMA campaign](../../evidence/experiments/glm53-vq-mma-2026-10-15.md) · [Direct decode](../../evidence/experiments/glm53-vq-decode-2026-10-16.md) · [Rejected kernels](../../models/glm53-vq.md) · [Calibration](calibration.md)
