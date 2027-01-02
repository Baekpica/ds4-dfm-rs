# DFlash block drafting

## Applicability and state

Match the sidecar to the target's hidden taps, projection layout, vocabulary, mask token and position scheme. Beam DFlash2 projects five target layers into one FP16 context ring per draft layer. MiMo DFlash has a separate implementation. Use the artifact contract for accepted widths and lanes. [Beam DFlash2](../../models/beam-vq.md#dflash2-speculative-decoding) · [MiMo VQ](../../models/mimo2-vq.md)

## Prefill and decode

Populate the tapped context during target forwards. Beam embeds the anchor and masks, attends bidirectionally within the block and to recent context, then verifies the proposed prefix in the target. Uncommitted ring rows above Beam's frontier are overwritten before a read. Preserve stop/control boundaries and check continuation after every possible cut.

## Validated and rejected techniques

Beam's selector margin can shorten an expensive verify. In 521 ungated trials, proposals below margin 1 were accepted 33% of the time, above margin 6 at 98%. On five chat prompts at `391b0bf1`, draft 7 with margin 2 reached 32.03 tok/s against 26.23 without the drafter. Misses clustered too weakly for a back-off policy, which lost 7% on chat. Raw prose also gave a different tradeoff. [Measurements and limits](../../models/beam-vq.md)

Price a verify row in weight bytes before raising depth. Hy4.1's DFly2.1 accepted 2.20 of seven drafts per trial on held-out text, yet depth two decoded fastest: 19.85 tok/s against 19.03 at three, 16.37 at four and 17.91 without the drafter. Each verify row streams its own 16 experts per layer, 2.98 GB. [Hy4.1-flash on GB10](../../evidence/campaigns/2026-12/hy41-flash-gb10.md#dfly21)

A learned score can prune a costly verification tail. Hy4.1 Q8_0 DFly2.1 at depth two scores each draft before proposing the next one. The five taps write full-context sparse KV and leave IndexPool untouched. A shorter target pass cannot evict an older window row. On GB10 the adaptive prefix cut expert time from 30.57 to 23.40 ms per trial. Generated decode rose 12.47% on 10K–16K prompts held out of calibration. The 387-position top-1 changes matched the existing depth control. [Score test and verification](../../evidence/campaigns/2026-12/hy41-optimization.md#dfly21-confidence)

Fit the verify width to what proposals are worth. Agnes-3.1-Pro's DFlash 2 drafter proposes seven tokens in 4.9 ms; a target pass takes 35.2 ms plus 6.9 a row. A logistic fit of 5,926 trials gives the chance that proposal i is kept from the selector's margin m and i, σ(0.41 ln(1 + m) + 0.45 min(m, 12) − 0.07 i − 1.19), and the pass takes proposals while the product stays at 0.25 or more. A simulation over recorded trials put the best fixed depth at 41.0 tok/s, a margin gate at 44.1 and this rule at 45.6. Measured on sixteen chat prompts: 40.7 tok/s greedy and 36.8 sampled at temperature 1, 26.9 without drafts. Fit on sampled trials too: the model's own temperature is the default. Rejected: correcting the fit while serving (no gain), a low-rank copy of the output head for the drafter's candidates (saves 2.3 of 56 ms, loses up to 7% of first choices on unseen text), and the MTP block of the target's sibling model (as good on the first draft, 2.9 GB against 0.76, one draft a pass). [Kernels](../../../cuda/agnes_draft.cuh) · [Policy](../../../ds4_agnes_session.inc) · [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#dflash-2) Ask the policy after each pick: choosing all seven tokens first read more of the mapped selector tables and cost 0.8 % of decode.

The drafter's window goes into session and bank records (20 KB a token, at most 2,048 tokens of use). Without it a restored session decoded its first tokens without drafts.

## Numerical constraints and performance bound

Compare committed tokens against target rows at the same width, then score the generated sequence with a teacher-forced one-row target against its own measured numerical variability. Measure the extra tap cost during prefill. At `dab8bd75`, Beam's 12–15 ms draft plus 70–130 ms verify had to amortize against an ordinary ~44 ms step. Verify cost rises with the union of routed experts. [Beam gate and timing](../../models/beam-vq.md)

## Implementation and evidence

[Beam draft layout](../../../crates/ds4-core/src/beam_vq/dflash2.rs) · [Beam gate](../../../crates/ds4-cli/examples/beam_mtp_gate.rs) · [MiMo draft forward](../../../ds4_mimo2_dflash.inc) · [MiMo attention test](../../../tests/mimo2_dflash_attn.cu) · [Sampled coverage](../../serving/speculative-sampling.md#validation)
