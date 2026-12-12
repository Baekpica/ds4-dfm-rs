# Ling-3.2 Flash VQ long prefill and media on GB10

Base `2b348cc8`, [release](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF)
`ling32-hvq8-all12-q4k-visbf16-embssd-v1`, release.json SHA-256
`e57f32d7feab56f90f5e2239672acbf4814d7496f476c113c352e3516373c973`.
One GB10, driver 620.70.10, CUDA 13.5.79, sm_121a, cuBLAS 13.11.0.59,
boot `bd9b2e59-46c4-4905-a6c3-c20c5a63d080`, operator range 300–2200 MHz.
Serial fresh processes on cores 5–9 and 15–19 with 2 GiB reserve and
trip threshold. Each round compares its own switch off (A) and on (B)
in order AB BA AB. Gains compare medians of three runs. Nsight Systems
time is separate. Nsight Compute used synthetic operands at the measured
shapes in isolation with clock and cache control disabled.

## Long prefill

Rust `ds4-bench-perf` on `speed-bench/promessi_sposi.txt`, FP8 latents,
4,096-row chunks, MTP off. Start at 65,536 tokens, restore the prompt
snapshot after generation, then append 2,048 four times through 73,728.
16 greedy steps per frontier. Append and decode rates below average
four and five rates per run respectively, in tok/s. Profiles stop at
67,584 with eight steps. The base profile used the runtime from
`f2ad9eb3`, unchanged on main.

### Shared rotary keys

The 64K prefill took 56,921 ms, including 11,814 ms for expanded attention
and 203 ms duplicating each 64-element rotary row across 64 heads.
The first append spent 769 and 24.7 ms of 2,446 ms there. A 2,048 × 6,784
prefix merge took 8.50 ms against a 5.28 ms BF16 floor at 107.8 TFLOP/s.
K/V staging accounted for 69.5M of 73.8M excess sectors. Packed rescaling
and vector merge stores stayed within noise (8.37–8.43 ms).

Store just 128 BF16 K coordinates per head. The pipelined kernel fetches
rotary coordinates directly from the cache, preserving arithmetic, scratch
capacity and segment lengths. The isolated merge took 8.43 ms. In model,
the rotary copies disappeared. Attention took 11,746 and 760 ms. Combined
expansion and attention fell from 13,839 to 13,556 ms cold and 1,016 to
978 ms on append. Set `DS4_LING32_SHARED_ROPE=0` for full keys.

| Metric | A | B | Change |
|---|---|---|---:|
| Cold | 1154.82, 1147.88, 1152.12 | 1159.34, 1156.94, 1159.47 | +0.63% |
| Append | 823.97, 820.20, 820.42 | 834.69, 833.59, 834.87 | +1.74% |
| Decode | 18.274, 18.496, 18.370 | 18.304, 18.114, 18.240 | −0.71% |

All pairs gained on cold and append. Decode was mixed, with identical
launch counts and no expanded prefill kernels in either decode trace.
Busy clocks 2177–2190 MHz, minimum available 7.0 GiB, no full PSI.
All 15 frontier logits and generated sequences matched. CUDA tests
`test_ling31_prefill_attn`, `test_ling3vl_mla_expand` and
`test_xing41_cuda` passed, including the joined-key path.
