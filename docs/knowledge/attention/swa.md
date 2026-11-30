# Sliding-window attention (SWA)

## Applicability and state

Determine the left boundary per query, window size, head sharing and rotary convention. A chunked append needs the old visible window while new rows enter the ring. Beam stores F16 K/V for 43 sliding layers with window 512 plus one prefill chunk. Its nine full layers use NoPE and a separate FP8 layout. [Beam contract](../../models/beam-vq.md)

## Prefill and decode

Step 3.7's 96 query heads, eight KV heads and D = 128 admit pairs within each 12-query group. The tiled prefill already implements the window mask and modulo KV addressing. Beam moves repeated rotary trigonometry into one per-position table per forward. Decode splits a head's visible keys, with six query heads sharing each Beam KV tile.

## Validated and rejected techniques

On Step MQ83's 2K + 64 campaign, enabling the masked HMMA path for sliding layers raised median prefill from 698.88 to 917.55 tok/s. Plain decode was 19.49 and 19.70. Draft-3 decode fell from 21.32 to 17.60 as acceptance changed. Beam's shared rotary table (commit `30c071e7`) raised cold 8K prefill from 907.5 to 1,140.1 tok/s and preserved the frontier and 64 IDs. For the narrow verify case, Step rejected a serial per-row loop. [Step campaign and width controls](../../evidence/campaigns/2026-09/step37-optimization-2026-09-13-r2.md) · [Beam R1–R3](../../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md)

## Numerical constraints and performance bound

Test ring wrap, the oldest legal key and partial chunks. Step's F16 MMA vs F32 warp fixture had relative RMS 1.463e-4. For long prompts the sliding layer's attention work per row saturates at the window. Short windows can be launch-limited. Beam measured about 123 GB/s at 17 µs per sliding call against 241–246 GB/s streaming on that host.

## Implementation and evidence

[Beam CUDA dispatch](../../../ds4_beam_gpu.cuh) · [Step window fixture](../../../tests/test_exaone_kernels.c) · [Grouped-query geometry](gqa.md) · [Beam profile](../../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md)
