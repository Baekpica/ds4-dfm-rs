# Audio encoding for text inference

## Applicability and state

Identify waveform preprocessing, segment lengths, codec/feature rows and how they enter the target prompt. MiMo VQ supplies an audio tokenizer encoder, RVQ books and a patch encoder. Inkling uses its own audio frontend. MiniMax-H3's audio generation has a separate diffusion contract. [MiMo VQ](../../models/mimo2-vq.md) · [Inkling Small](../../models/inkling-small.md) · [H3](../../models/minimax-h3/README.md)

## Prefill and decode

Profile the encoder and audio prompt rows on the same clip bytes. Record waveform duration, encoded row count, TTFT and post-prefill text decode. In MiMo causal codec attention, cache a query's eligible key scores once and accumulate each output in registers.

## Validated and rejected techniques

On GB10 with MiMo RL mixed quant and the BF16 projector, caching scores cut isolated median latency from 34.175 to 1.907 ms. Three fresh HTTP comparisons per fixture reduced TTFT by 31.43% (11.125 s speech) and 36.02% (14.530 s). Earlier model checks exposed a shared-memory LayerNorm race; qualification used the repaired baseline `8fcc1574`, which inserts a barrier before reuse. [Audio evidence](../../benchmarks/mimo2-media-2026-09-26/audio-score-cache/README.md) · [Race and fix](../../benchmarks/mimo2-media-2026-09-26/layernorm-race/README.md)

## Numerical constraints and performance bound

The score cache cost 2,492 B per CTA at 557 rows. Price the per-row shared allocation at the largest supported length and retain a fitting path. The codec speedup affects the measured encoder fraction of TTFT. Text decode stayed at 27.1 and 27.0 tok/s. All 152,576 logits matched across the corrected cases. One baseline transcript differed from the reference, so transcript accuracy needs a separate corpus and metric. [Resource costs and model proof](../../benchmarks/mimo2-media-2026-09-26/audio-score-cache/README.md)

## Implementation and evidence

[MiMo dispatch](../../../ds4_mimo2_gpu.cuh) · [Media kernels](../../../cuda/mimo2_media.cuh) · [Causal attention test](../../../tests/mimo2_audio_attn.cu) · [Inkling audio frontend](../../../crates/ds4-core/src/inkling_audio.rs) · [MiMo campaign](../../benchmarks/mimo2-media-2026-09-26/README.md)
