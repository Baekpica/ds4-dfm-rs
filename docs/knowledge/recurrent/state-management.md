# Recurrent state, forks and rollback

## Applicability and state

A carried recurrence describes a specific token history. Editing an earlier token invalidates subsequent matrix and convolution state. Match weights, payload format, token prefix and cache regime. A mixed KDA/attention payload can also include latent keys, complete index pools and an unfinished pool tail.

## Prefill and decode

A GDP cut includes every matrix, three pre-convolution projection rows
and, for recursive speculation, the last target hidden row. NemoChonk
saves these in the verify pass. Its 257-row test compares each of three
cuts against serial updates. For an identical resend after generation,
a single-chunk prompt has no earlier chunk to replay from. Store its
terminal logits alongside the recurrent state and mark only prompt ends
valid for exact resends. Intermediate cuts still require a suffix.
[GB10 checks](../../evidence/campaigns/2026-12/nemochonk-optimization.md#serial-resends)

Capture a recurrent checkpoint at a useful prompt boundary. To fork, restore the latest compatible checkpoint at or before the common prefix, copy the attention rows it requires and replay the suffix. On speculative decode, save trial state for the legal accepted prefixes and restore the selected one. A disk-restore test must send a prompt extending the stored history. [Solar checkpoint design](../../evidence/campaigns/2026-08/solar-partial-reuse-2026-08-21.md) · [GLM bank payload](../../evidence/experiments/glm53-vq-state-2026-10-16.md)

## Validated and rejected techniques

Solar used a shared, bounded set of 32 demand-mapped checkpoints, each 157.5 MiB of virtual KDA state. In its 65,536-context, four-bank comparison, restoring 4,096 rows of a 6,079-token edited prompt cut TTFT from 5.32 to 1.87 s. GLM restored a 4,097-row checkpoint within a four-token pool and preserved the source bank after it advanced. A dense-only 2K payload was rejected on import into an 8K sparse session, leaving position and logits unchanged.

Copy the state inside the pass that computes it. Running a pass up to the cut, copying, and running the rest costs an extra launch of every layer; Agnes-3.1-Pro's recurrence takes the rows ahead of the mark and the rest as two runs of one kernel, with the copy between them on the same stream. Cut at a boundary of the kernel's token tiles. [Partial reuse](../memory/partial-reuse.md) · [`agnes_gdn`](../../../ds4_agnes_graph.inc)

## Numerical constraints and performance bound

The storage and copy floor scales with live checkpoints × recurrent bytes, plus any attention rows and logits required for replay. The TTFT break-even also includes checkpoint capture and suffix recomputation. Compare payload and continuation byte-for-byte for equal widths. For different chunk widths record arithmetic variation independently. Solar's partial-only gate passed while an earlier cold/warm assertion in the broader session test failed on that imported artifact. [Original gates and limits](../../evidence/campaigns/2026-08/solar-partial-reuse-2026-08-21.md)

## Implementation and evidence

[GLM payload codec](../../../ds4_glm53_payload.inc) · [Rust VQ state gate](../../../crates/ds4-cli/examples/glm_vq_state.rs) · [Solar branch gate](../../../tests/test_solar_session.c) · [GLM evidence and build identity](../../evidence/experiments/glm53-vq-state-2026-10-16.md)
