# FP8 KV rows and latent caches

## Applicability and state

Fingerprint K, V, rotary dimensions, scale granularity and cache consumers. Ling-3.1 MLA stores 512 E4M3 latent values with one power-of-two scale and 64 BF16 rotary values. A row occupies 641 bytes per layer and token, down from 1,152. Beam's full-attention KV rows have a different layout.

## Prefill and decode

First simulate quantize/dequantize on each write in the old layout. Compare actual packed storage to the simulation to isolate reader and addressing defects. Stage compressed tiles at the point of use. Beam loaded the next raw FP8 tile into registers during prefill because two raw and two expanded tiles exceeded shared memory.

## Validated and rejected techniques

On Ling-3.1, actual FP8 storage matched the simulation at 32K, 64K, 96K and 128K. At 262K keys, decode attention took 804 vs 1,355 µs per layer. On Gemma-4 the scalar FP8 prefill reader consumed 95% of GPU time at 64K. Budget the reader when selecting a compressed cache.

Agnes-3.1-Pro stores K and V of its sparse attention as E4M3 bytes with one power of two a head and token, 14.8 KB a token over 14 layers with S8 index keys; F32 rows would take 53 GiB at 1,000,000 tokens. Against F32 rows in the same loop the NLL of two public texts of 65,536 tokens moved by −0.0010 ± 0.0008. [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#long-context)

## Numerical constraints and performance bound

E4M3 times a power of two can be represented exactly at Ling's BF16 boundary. Quantizing the original latent remains lossy. At 96K its frontier KL of 0.0106 exceeded the chunk-size reference of 0.0076. Recheck long frontiers and teacher-forced targets for each recipe. For streamed decode, divide visible row bytes by usable DRAM bandwidth.

Gemma’s assistant reads trunk KV. Its FP8 attention must take the same split and scalar fallback policy as the trunk. Include the shared split workspace once and any private assistant weights once per active graph in admission. [Gemma hVQ integration](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

## Implementation and evidence

[Ling latent format](../../../cuda/l31_latent.cuh) · [Flash fixture](../../../tests/test_ling31_flash.cu) · [Ling long-context comparisons](../../models/ling31-flash-vq.md) · [Beam R8](../../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md) · [Gemma-4 FP8 reader](../../evidence/campaigns/2026-11/gemma4-vq-optimization-2026-11-05.md)
