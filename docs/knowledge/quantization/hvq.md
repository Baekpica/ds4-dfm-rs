# Hessian-aware vector quantization (hVQ)

## Applicability and state

Given iVQ books and per-expert input correlations, assign eight columns at a time and feed the block rounding error into later columns. Books stay frozen. Indices and row gains carry the resulting correction into the artifact.

## Prefill and decode

Dispatch on packed layout and width. ERNIE 5.5 batched ten expert assignments per token into worklists and reused E4M3 codewords on FP8 tensor cores. At one row, compare the bytes of the selected experts with a direct fused lookup and dot. The [VQ guide](vq.md) and [MMA guide](../kernels/tensor-core-mma.md) cover these runtime paths.

## Validated and rejected techniques

ERNIE's two 2,048-token GB10 runs moved from 73.00–73.21 to 206.49–207.37 prefill tok/s with expert batching alone. Decode stayed at 15.08–15.16 tok/s. On the separate DeepSeek-1017 conversion, feedback at zero strength reproduced an iVQ layer byte for byte. No independent held-out set tested the pilot choice of feedback strength there.

INTELLECT-4 (DeepSeek V4 Flash's shape, 256 experts top-6) compared R13+8 with the mixed quants that family uses, on 199,838 held-out tokens with the source's inputs and routes. In layers 3 and 6 the routed output error was 0.122 / 0.102 for IQ2_XXS gate/up with Q2_K down, 0.096 / 0.081 for Q2_K and 0.035 / 0.027 for R13+8 at Q2_K's 2.625 bits. Fitting the 8-bit word to the finished 13-bit pass gave 0.048 / 0.037; choosing both words of a block together, eight candidates deep, gave 0.036 / 0.028. Refitting the books for the chosen words and doubling the candidates took off another 4%. [Pilot](../../evidence/campaigns/2026-12/intellect4-gb10.md#expert-format-pilot)

## Numerical constraints and performance bound

Measure both agreement with the teacher and loss on the actual text. In the 26-case H200 evaluation, hVQ reduced generated-position KL vs iVQ from 0.2899 to 0.2408 while NLL rose from 1.3466 to 1.3589. Conversion can be memory-limited even on an accelerator sized for serving. Layer 0 peaked at 96.8 GiB device memory during conversion on this H200.

Two Gemma recipes share the version-1 tensor layout. Require each GGUF recipe and format version to match the enclosing manifest during header inspection and binding. The version-2 R13+8 release carries residual tensors. [Gemma hVQ integration](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

## Implementation and evidence

[Feedback implementation](../../../tools/vq_calib/ds41_hvq.py) · [Converter arithmetic tests](../../../tools/vq_calib/tests/test_ds41_hvq.py) · [Calibration methods](calibration.md) · [Pinned conversion and held-out evaluation](../../evidence/experiments/deepseek41-hvq-evaluation-2026-11-11.md) · [ERNIE grouped-expert campaign](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md)
