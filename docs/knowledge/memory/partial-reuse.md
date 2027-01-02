# Partial prefix reuse

## Applicability and state

Compute the longest common token prefix and ask the state owner which positions remain resumable. Full KV rows can outlive overwritten sliding windows. Recurrent layers require the state at the cut. A drafter may need its own recent hidden rows. A text match alone cannot supply these bytes.

## Prefill and decode

A checkpoint at or below the shared prefix restores otherwise lost state. Replay from that checkpoint to the requested frontier. During decode, retain enough history for a re-rendered follow-up or record a restorable cut before ring displacement. Track the newest row written, including rows produced before any rewind.

## Validated and rejected techniques

Motif-3 stored only the 39 SWA layers' 128-row windows (5.48 MiB per slot) and copied full-attention prefix rows from the source bank on fork. Its wrapped-window test compared restored results with cold generation. MiMo's extend-only serial path missed re-rendered answers. It now rebuilds drafter state below the reusable frontier while the live SWA window permits it.

Xing's DSA index keys retain every position. A fork copies the retained key prefix and the corresponding 656-byte latent rows. If the destination's hot window begins earlier than the source's, it refills those rows from the source spill file. A two-bank scalar gate kept 21 rows and reproduced 16 of 16 cold tokens on warm, fork and partial-fork admissions. [Bank implementation](../../../ds4_xing41_batch.inc) · [GB10 run](../../evidence/campaigns/2026-12/xing41-gb10.md)

DeepSeek V4 keeps every compressed row, but the groups its compressors are still filling exist only at the newest position. A cut replays from the last multiple of 128 that leaves four shared tokens. The first replayed chunk builds the ratio-4 row that straddles the cut from stale inputs, so the engine keeps that row and writes it back. The write-back may end only with the last layer: a replay that ends inside a group of four emits rows one by one, and ending it at the first layer that passed the row left the others stale. [Rewind test](../../../tests/test_v4_rewind.c) · [INTELLECT-4 on GB10](../../evidence/campaigns/2026-12/intellect4-gb10.md#prefix-reuse)

A wrapped raw ring holds the window under a cut only until later rows displace it. V4's bank check compared the cut with the branch's current length. It missed the rows of a longer branch abandoned earlier, and banks restored from disk with only their last 128 raw rows. `ring_holds` takes the newest row ever written and the restored position. A record that keeps only that window cannot serve a cut, so the server does not read one for a changed prompt.

Put a recurrent checkpoint where the next prompt will part from this one. Agnes' template renders a prompt's last tokens anew once an answer follows, so a copy of the state at the prompt's end never matched, and copies every 4,096 tokens or more missed short conversations altogether. The last pass over a prompt now copies each block's state at the last multiple of sixteen rows, a boundary of the recurrence's tiles, where a cut changes no bit. A copy at any other row moves the tiles and with them the rounding: the first version cut one row before the end, and a resumed bank gave other tokens than the cold run. The next turn of a 12K conversation starts after 0.20 s instead of 3.4. [`ds4_agnes_mark`](../../../ds4_agnes.h) · [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#reuse)

## Numerical constraints and performance bound

Compare reused and cold next-token results, restore payloads and cached/computed token counts. Test identical resends and actual client continuations. A recurrent snapshot containing only its final state can accelerate a prompt extending that history. Bound net TTFT savings by skipped prefill minus restore, copy and replay time.

A prefix ending inside a Gemma WMMA prefill chunk changes the GEMM widths. At 175 kept rows of a 351-token prompt, warm, fork and disk banks agreed with all 16 tokens from an independent serial session prefilled at the same split. The one-shot reference agreed for six tokens. Compare at the actual kept boundary and report both streams. [Gemma hVQ integration](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

An empty disk search leaves the live session available. On a changed suffix, ask native how many common tokens it can keep and pass that count to prefill checkpointing. Gemma's serial HTTP lane reported zero before this check. It reused 204 of 218 tokens below the disk threshold and 754 of 768 above it. [Serial sync and regression](../../../crates/ds4-server/src/generate.rs) · [GB10 requests](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

## Implementation and evidence

[Serial sync regression](../../../tests/test_mimo2_sync_keep.py) · [MiMo session](../../../ds4_mimo2_session.inc) · [Motif fork test](../../../tests/test_motif3_batch.c) · [Motif campaign at cf817c7](../../evidence/campaigns/2026-08/motif3-partial-reuse-2026-08-22.md) · [MiMo reuse limits](../../models/mimo2-vq.md) · [Serving contract](../../serving/contract.md)
