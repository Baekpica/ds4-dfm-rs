# Partial prefix reuse

## Applicability and state

Compute the longest common token prefix and ask the state owner which positions remain resumable. Full KV rows can outlive overwritten sliding windows. Recurrent layers require the state at the cut. A drafter may need its own recent hidden rows. A text match alone cannot supply these bytes.

## Prefill and decode

A checkpoint at or below the shared prefix restores otherwise lost state. Replay from that checkpoint to the requested frontier. During decode, retain enough history for a re-rendered follow-up or record a restorable cut before ring displacement. Track the newest row written, including rows produced before any rewind.

## Validated and rejected techniques

Motif-3 stored only the 39 SWA layers' 128-row windows (5.48 MiB per slot) and copied full-attention prefix rows from the source bank on fork. Its wrapped-window test compared restored results with cold generation. MiMo's extend-only serial path missed re-rendered answers. It now rebuilds drafter state below the reusable frontier while the live SWA window permits it.

Xing's DSA index keys retain every position. A fork copies the retained key prefix and the corresponding 656-byte latent rows. If the destination's hot window begins earlier than the source's, it refills those rows from the source spill file. A two-bank scalar gate kept 21 rows and reproduced 16 of 16 cold tokens on warm, fork and partial-fork admissions. [Bank implementation](../../../ds4_xing41_batch.inc) · [GB10 run](../../evidence/campaigns/2026-12/xing41-gb10.md)

## Numerical constraints and performance bound

Compare reused and cold next-token results, restore payloads and cached/computed token counts. Test identical resends and actual client continuations. A recurrent snapshot containing only its final state can accelerate a prompt extending that history. Bound net TTFT savings by skipped prefill minus restore, copy and replay time.

A prefix ending inside a Gemma WMMA prefill chunk changes the GEMM widths. At 175 kept rows of a 351-token prompt, warm, fork and disk banks agreed with all 16 tokens from an independent serial session prefilled at the same split. The one-shot reference agreed for six tokens. Compare at the actual kept boundary and report both streams. [Gemma hVQ integration](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

An empty disk search leaves the live session available. On a changed suffix, ask native how many common tokens it can keep and pass that count to prefill checkpointing. Gemma's serial HTTP lane reported zero before this check. It reused 204 of 218 tokens below the disk threshold and 754 of 768 above it. [Serial sync and regression](../../../crates/ds4-server/src/generate.rs) · [GB10 requests](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

## Implementation and evidence

[Serial sync regression](../../../tests/test_mimo2_sync_keep.py) · [MiMo session](../../../ds4_mimo2_session.inc) · [Motif fork test](../../../tests/test_motif3_batch.c) · [Motif campaign at cf817c7](../../evidence/campaigns/2026-08/motif3-partial-reuse-2026-08-22.md) · [MiMo reuse limits](../../models/mimo2-vq.md) · [Serving contract](../../serving/contract.md)
