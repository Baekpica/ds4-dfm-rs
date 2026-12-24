# Multi-token prediction (MTP)

## Applicability and state

Use when the artifact supplies prediction blocks and the selected lane supports them. Record which target hidden row and token each block consumes, its attention window, positions and cache lifetime. On MiMo VQ, each depth consumes target rows and an offset token. GLM, Ling and separate Step/Inkling predictors have their own contracts. [Lane and family coverage](../../serving/speculative-sampling.md#coverage)

## Prefill and decode

A draft block trained with context needs its prompt history. MiMo retains the last 256 trunk rows and tokens and fills each block's missing 128-position window. During decode, propose from an anchor, run the target on the candidate rows and commit the matching prefix. Track the next pending token through a stop, rejection or snapshot. [MiMo VQ campaign](../../evidence/campaigns/2026-10/mimo2-vq-optimization-2026-10-31.md)

## Validated and rejected techniques

A recursive predictor can keep its own cache current by appending
(target hidden at t, embedding at t+1) pairs during prefill and verify.
Only project the predictor's K/V and index keys for those pairs. Draft
queries require the full block. On NemoChonk, two proposals raised
profiled 4K decode from 17.61 to 31.49 tok/s. The 228-position comparison
changed nine top choices versus ten for the arithmetic control.
See `cuda/nemochonk_mtp.cuh`, `ds4 --serving-check` and the
[GB10 results](../../evidence/campaigns/2026-12/nemochonk-optimization.md#decode-quality-and-acceptance).

On the UNCENSORED release, two drafts and 512 greedy tokens, supplying the window raised the code case from 2.667 to 2.813 tokens per cycle and 34.26 to 35.96 tok/s. Changing the tap to the final-normalized hidden row lowered acceptance on all four tested workloads. The corpus and starting frontier affect whether faster verification pays. [Prompt, release and measurements](../../evidence/campaigns/2026-10/mimo2-vq-optimization-2026-10-31.md)

Xing’s single future-token head combines the current embedding with the **preceding** normalized target hidden row. Its layer cache is one position behind the target cache. A rejection must restore that hidden row, the predictor frontier and the target frontier. Test an accepted two-token block, a cut after its first token and sampled replay at the same temperature. [Xing predictor gate](../../evidence/campaigns/2026-12/xing41-gb10.md#embedded-predictor)

Price a verified row before choosing a depth. GLM-5.4 reads each routed expert from host memory or the SSD, so a row costs over half a token's time and two fixed drafts decoded slower than none (4.89 against 5.62 tok/s, 2K–64K). Two changes turned that into 6.79 against 5.68. The verify runs the one-row kernels row by row, which also makes its greedy output equal ordinary decode's. And the predictor stops drafting once the product of its own top probabilities falls below 0.65, near the break-even; with no draft left the step is an ordinary one. The gate only reads the predictor, so sampled output keeps its distribution. [Measurements](../../evidence/campaigns/2026-12/glm54-gb10.md#mtp) · [Gate](../../../ds4_glm54_gpu.cuh)

## Numerical constraints and performance bound

Match proposals to target draws under the request sampler. Spend the trial draws and test stop/control cuts and the following continuation. Compare verifier arithmetic at matched width when batched reductions differ. For mean kept tokens per trial `k`, drafting pays when total trial time divided by `k` is below ordinary step time. Measure draft, target verify, sampling and commit separately. [Policy and distribution checks](../../serving/speculative-sampling.md)

Gate the verifier against a matched-width floor, not a fixed logit tie. On Ling-3.2 (two drafts, 1,434 tokens) one emitted token sat 1.0 below the one-row decode's top logit, against 0.5 for the same tokens prefilled three rows at a time, yet the verify's worst per-step KL (0.111) stayed below that prefill's (0.149). [Ling MTP gate](../../../crates/ds4-cli/examples/ling31_mtp_gate.rs) · [Ling-3.2 contract](../../models/ling32-flash-vq.md#mtp)

For a Gemma assistant trial, apply the request cut before the native commit. Compare RNG and target rows at the actual offered width, rebuild the dropped hidden input after snapshot restore, then check a continuation against a live fork at the same cut. [Gemma hVQ integration](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

## Implementation and evidence

[MiMo native MTP](../../../ds4_mimo2_mtp.inc) · [Rust sampler](../../../crates/ds4-core/src/sample.rs) · [Ling MTP gate](../../../crates/ds4-cli/examples/ling31_mtp_gate.rs) · [MiMo campaign, baseline 446951cc](../../evidence/campaigns/2026-10/mimo2-vq-optimization-2026-10-31.md)

The real Q4_K checklist covers sampled draws and both prefix lengths. [Xing two-row target verification](../../evidence/campaigns/2026-12/xing41-optimization.md#two-row-target-verification)
