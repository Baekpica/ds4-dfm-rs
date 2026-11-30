# Disk KV checkpoints and active SSD pages

## Applicability and state

Identify the lifetime of the bytes. A persistent checkpoint stores a reusable history and its native payload across requests or restarts. A live SSD tier moves parts of an active bank between memory and an operator-selected scratch file during inference. They have separate capacity limits and eligibility rules.

## Prefill and decode

For sparse MiniMax MSA, keep index keys resident (4.22 GiB at 1M). Store K/V pages by layer and block in a preallocated unlinked file for the SSD tier. During decode read selected missing blocks into a bounded pool. During long prefill, when selection touches much of a layer, read that layer ahead while the previous layer computes.

## Validated and rejected techniques

The selective 4,096-row prefill at 940K read about 65% of blocks and left the GPU idle for about 4 s of a 14.5 s chunk. For persistent reuse, Gemma-4's previous checkpoint anchor cut inside a tokenization boundary. At 31,909 prompt tokens on a 4070, a valid checkpoint cut follow-up time from 26.79 to 0.74 s but increased the first turn from 26.29 to 28.64 s.

## Numerical constraints and performance bound

Check payload identity and cached token boundaries against cold continuation. MiniMax measured identical resident/SSD logits, tokens and cycles at 64K. Bound I/O by selected bytes, device throughput, queue depth and uncovered latency. Account for pinned memory and dirty writeback.

## Implementation and evidence

[Checkpoint identity](../../../crates/ds4-kv/src/identity.rs) · [Store and tests](../../../crates/ds4-kv/src/store.rs) · [MiniMax tiers](../../models/minimax-vq.md) · [Gemma-4 parking experiment](../../evidence/campaigns/2026-11/gemma4-vq-optimization-2026-11-05.md) · [Serving contract](../../serving/contract.md)
