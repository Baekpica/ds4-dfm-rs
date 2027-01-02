# Hessian-aware vector quantization (hVQ)

## Applicability and state

Given iVQ books and per-expert input correlations, assign eight columns at a time and feed the block rounding error into later columns. Books stay frozen. Indices and row gains carry the resulting correction into the artifact.

## Prefill and decode

Dispatch on packed layout and width. ERNIE 5.5 batched ten expert assignments per token into worklists and reused E4M3 codewords on FP8 tensor cores. At one row, compare the bytes of the selected experts with a direct fused lookup and dot. The [VQ guide](vq.md) and [MMA guide](../kernels/tensor-core-mma.md) cover these runtime paths.

## Validated and rejected techniques

ERNIE's two 2,048-token GB10 runs moved from 73.00–73.21 to 206.49–207.37 prefill tok/s with expert batching alone. Decode stayed at 15.08–15.16 tok/s. On the separate DeepSeek-1017 conversion, feedback at zero strength reproduced an iVQ layer byte for byte. No independent held-out set tested the pilot choice of feedback strength there.

INTELLECT-4 (DeepSeek V4 Flash's shape, 256 experts top-6) compared R13+8 with the mixed quants that family uses, on 199,838 held-out tokens with the source's inputs and routes. In layers 3 and 6 the routed output error was 0.122 / 0.102 for IQ2_XXS gate/up with Q2_K down, 0.096 / 0.081 for Q2_K and 0.035 / 0.027 for R13+8 at Q2_K's 2.625 bits. Fitting the 8-bit word to the finished 13-bit pass gave 0.048 / 0.037; choosing both words of a block together, eight candidates deep, gave 0.036 / 0.028. Refitting the books for the chosen words and doubling the candidates took off another 4%. [Pilot](../../evidence/campaigns/2026-12/intellect4-gb10.md#expert-format-pilot)

Hy4.1-flash's sign-split code spends 5.125 bits a weight: per four weights a 12-bit index into a book of magnitudes, four sign bits and a 4-bit residual index, with one F16 gain per 128 columns. Its books stay E4M3 in shared memory (16.5 KiB a projection). A producer warp XORs the four sign bits into the codeword's bytes, converts two byte pairs to FP16 register pairs, adds the residual codeword and multiplies with the gain; Hy4's FP16 tile consumes the fragments unchanged. FP16 books would take 32.9 KiB a projection, and the fused gate and up tile needs two beside its stages in a block's 99 KiB. On a released layer with skewed routes 2,048 tokens took 14.8 ms for gate, up and down. With fresh experts each repeat one token took 0.40 ms a layer (184 GB/s) and eight took 2.28 ms (255 GB/s): the tile pipeline costs a single row 0.11 ms a layer, and a direct lookup-and-dot kernel is the untested alternative there. Against the conversion's FP32 expert outputs the relative error is 0.4%: 0.05% from FP16 weights and operands, the rest from Hy4's BF16 SwiGLU boundaries. [Hy4.1-flash on GB10](../../evidence/campaigns/2026-12/hy41-flash-gb10.md)

For square HSS4 experts (1,536 columns and rows), specialize the tensor-core producer's strides and tile divisions. This cut 2K expert time from 672.63 to 628.94 ms over 41 layers and raised 2K–8K plain prefill 2.21% on GB10. A wider tile spilled and lost. Check the FP64 formula and cross-width rows with `tests/test_hy4_cuda`, then compare full frontier logits and cycles. [Hy4.1-flash A/B](../../evidence/campaigns/2026-12/hy41-optimization.md#hss4-matrix-dimensions)

For token batches of at least 64, the same producer hints the routed activation's 128-byte cache line two stages ahead. The full HSS4 time fell another 4.83%, prefill rose 1.37%, and 63/64-row tests and frontier logits matched. At one row the hints cost instructions without a clear gain. [Activation lookahead](../../evidence/campaigns/2026-12/hy41-optimization.md#activation-lookahead)

`HSS4` version 3 has 64 residual codewords for version 1's 16: 5.625 bits a weight. As S8 the two books add without a carry when magnitudes are stored as half-integer units, where a sign flip is a NOT, and residuals as integers. The unit that minimizes the error lies at 0.7 of the one that covers the largest codeword: 1.5–1.8% rounding instead of 2.1–2.4%. Agnes-3.1-Pro's held-out NLL moved by −0.0033 ± 0.0025 against FP16 products. [Kernel](../../../cuda/agnes_experts.cuh) · [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#experts)

## Numerical constraints and performance bound

Measure both agreement with the teacher and loss on the actual text. In the 26-case H200 evaluation, hVQ reduced generated-position KL vs iVQ from 0.2899 to 0.2408 while NLL rose from 1.3466 to 1.3589. Conversion can be memory-limited even on an accelerator sized for serving. Layer 0 peaked at 96.8 GiB device memory during conversion on this H200.

Two Gemma recipes share the version-1 tensor layout. Require each GGUF recipe and format version to match the enclosing manifest during header inspection and binding. The version-2 R13+8 release carries residual tensors. [Gemma hVQ integration](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

## Implementation and evidence

[Sign-split producer](../../../cuda/hy4_moe.cuh) · [Kernel test](../../../tests/test_hy4_cuda.cu) · [Feedback implementation](../../../tools/vq_calib/ds41_hvq.py) · [Converter arithmetic tests](../../../tools/vq_calib/tests/test_ds41_hvq.py) · [Calibration methods](calibration.md) · [Pinned conversion and held-out evaluation](../../evidence/experiments/deepseek41-hvq-evaluation-2026-11-11.md) · [ERNIE grouped-expert campaign](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md)
