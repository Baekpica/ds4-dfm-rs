# DSpark block drafting

## Applicability and state

Identify the artifact's taps, projected context, anchor convention, draft layers, proposal head and supported lane. MiniMax-M3.1 uses five context taps, a 4,096-position BF16 ring per draft layer and a rank-256 Markov head. ERNIE bundles three draft blocks. Select depth from the actual workload. [MiniMax](../../models/minimax-vq.md#dspark-drafting) · [ERNIE](../../models/ernie55-vq.md) · [Inkling-2](../../models/inkling2-vq.md#dspark-drafting)

## Prefill and decode

Fill context from target hidden states. Run the anchor and mask positions through the draft tower, score proposals in their trained row order, and verify together in the target. For MiniMax, row i predicts position p+i+1. The in-place row offset used by a different DFlash layout cost a third of accepted tokens here. [MiniMax drafting](../../models/minimax-vq.md#dspark-drafting)

## Validated and rejected techniques

Charge each candidate depth for its target verify width. ERNIE `bc70e39a` computed just the requested query block, improving a 2K/64 three-proposal run from 17.21 to 17.53 tok/s. Inkling-2's two gated drafts improved the five-request sampled mean from 32.60 to 33.98 tok/s, yet slowed the prose continuation from 32.02 to 29.65. Wider raw-prose trials kept few additional tokens. ERNIE's two-proposal cycle spent 89% verifying three rows; its Q8_0 GEMVs lost 9% of their one-row bandwidth to MMVQ's two-row CTAs, and one row per CTA raised DSpark-2 decode 1.5–2.9% bit-identically. Staging the Markov head's 272-byte rows cut it from 0.74 to 0.49 ms per cycle. Host gaps around each proposal add 0.94 ms per cycle; in nine of 32 cycles the host spent about 1.7 ms gathering the verify rows' BF16 embeddings from the mapped file. A resident 1.65 GB copy, made after the CUDA weights, raised cold DSpark-2 decode 0.96%. [Resident embedding](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r4.md#resident-input-embedding-ds4_ernie55_embed_resident) [ERNIE DSpark rounds](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md#dspark-rounds) · [ERNIE campaigns](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md) · [Inkling-2 comparisons](../../evidence/campaigns/2026-11/inkling2-optimization-2026-11-25.md)

## Numerical constraints and performance bound

Replay identical anchor text at each depth to separate proposal agreement from throughput. Check committed positions, sampled rows and restored state at matched width. In Inkling-2's measured two-draft case, estimates of 9.9 GB per trial and 5.45 GB per plain token put the bandwidth break-even at 1.81 kept tokens at equal bandwidth. Measure actual trial time and acceptance on each prompt. [Byte accounting](../../evidence/campaigns/2026-11/inkling2-optimization-2026-11-25.md) · [Target sampling](../../serving/speculative-sampling.md)

## Implementation and evidence

[MiniMax rate gate and tests](../../../crates/ds4-core/src/minimax_mtp.rs) · [Inkling-2 draft execution](../../../ds4_inkling2_draft.inc) · [Serving checks](../../../crates/ds4-core/src/serving_check.rs) · [MiniMax DSpark sweep](../../benchmarks/minimax-vq-spark-64k-2026-10-27/README.md)
