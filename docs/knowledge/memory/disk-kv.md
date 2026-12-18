# Disk KV checkpoints and active SSD pages

## Applicability and state

Identify the lifetime of the bytes. A persistent checkpoint stores a reusable history and its native payload across requests or restarts. A live SSD tier moves parts of an active bank between memory and an operator-selected scratch file during inference. They have separate capacity limits and eligibility rules.

## Prefill and decode

For sparse MiniMax MSA, keep index keys resident (4.22 GiB at 1M). Store K/V pages by layer and block in a preallocated unlinked file for the SSD tier. During decode read selected missing blocks into a bounded pool. During long prefill, when selection touches much of a layer, read that layer ahead while the previous layer computes.

## Validated and rejected techniques

The selective 4,096-row prefill at 940K read about 65% of blocks and left the GPU idle for about 4 s of a 14.5 s chunk. For persistent reuse, Gemma-4's previous checkpoint anchor cut inside a tokenization boundary. At 31,909 prompt tokens on a 4070, a valid checkpoint cut follow-up time from 26.79 to 0.74 s but increased the first turn from 26.29 to 28.64 s.

Xing's XG41 payload stores logical DSA and MLA rows in position order. The reader repartitions them across its own hot ring and spill file, so a restore can change hot capacity. The cache fixture crosses both boundaries, and the model's two-bank disk gate kept 21 rows and reproduced the cold 16-token stream. [Payload test](../../../tests/test_xing41_payload.c) · [GB10 run](../../evidence/campaigns/2026-12/xing41-gb10.md)

For a 196,608-row hot ring, Xing retains all index keys in memory and fetches older 656-byte MLA rows in 32-row pages for wide prefill. On one 1,048,480-token local Q4_K request, the 786K–918K interval needed 2.67 MiB of process reads per new row. Later positions reached 2.99 MiB per row. The model reproduced the middle archive sentence including the code, which failed the requested code-only match. [Cold HTTP receipt and I/O windows](../../evidence/campaigns/2026-12/xing41-optimization.md#cold-1m-http)

A record is found by its text, which must equal the rendered prompt's bytes. NemoChonk controls decode to nothing, so no record matched until the key text spelled them; `--serving-check` restores payloads directly and passed throughout. A record no deeper than the live rewind is skipped: a NemoChonk turn kept 8,531 live rows against 8,192 on disk. Gate a family with a next turn after a restart. [Restart check](../../evidence/campaigns/2026-12/nemochonk-optimization.md#disk-checkpoints)

## Numerical constraints and performance bound

Check payload identity and cached token boundaries against cold continuation. MiniMax measured identical resident/SSD logits, tokens and cycles at 64K. Bound I/O by selected bytes, device throughput, queue depth and uncovered latency. Account for pinned memory and dirty writeback.

## Implementation and evidence

[Checkpoint identity](../../../crates/ds4-kv/src/identity.rs) · [Store and tests](../../../crates/ds4-kv/src/store.rs) · [MiniMax tiers](../../models/minimax-vq.md) · [Gemma-4 parking experiment](../../evidence/campaigns/2026-11/gemma4-vq-optimization-2026-11-05.md) · [Serving contract](../../serving/contract.md)

On 512 distinct Xing queries, coalescing selected cold rows into contiguous 32-row pages reduced 340,246 reads to 31 while preserving every selected latent word. [GB10 measurements](../../evidence/campaigns/2026-12/xing41-optimization.md#release-prefill-paths)
