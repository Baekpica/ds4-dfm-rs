# Ling-3.2 Flash VQ long prefill and media on GB10

December 12, 2026. Base `2b348cc8`, [release](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF)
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

`72aee57c`. The 64K prefill took 56,921 ms, including 11,814 ms for expanded attention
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

### Single K projection

`712a4da7`. With compact K, expanding 64 heads by strided batches took 1,042 ms cold
and 125.0 ms on append, versus 741 and 89.7 ms for V. At 6,784 × 512
by 8,192 outputs the BF16 floor is 0.528 ms. The strided kernel took
1.42 ms at 37.7% SM throughput, using 255 registers per thread. One GEMM
over the same latent rows took 1.02 ms at 53.4% with 222 registers.

Transpose K weights once per layer per query chunk into the idle 8 MiB
absorbed output buffer. Reuse them across segments. With transpose
charged on every segment, isolated CUDA event medians went from 1.37 to
1.06 ms at 6,784 keys and 0.420 to 0.347 ms at 2,048. At 1,024 they rose
from 0.215 to 0.222 ms. Keep strided batches below 2,048 total keys,
with full keys or with `DS4_LING32_FLAT_K=0`. K projection including
transpose now took 735.7 ms cold and 89.2 ms on append.

| Metric | A | B | Change |
|---|---|---|---:|
| Cold | 1160.27, 1155.37, 1158.98 | 1160.46, 1162.99, 1162.31 | +0.29% |
| Append | 836.41, 833.72, 833.72 | 843.13, 850.01, 844.47 | +1.29% |
| Decode | 17.694, 17.604, 18.414 | 18.608, 18.644, 18.586 | +5.17% |

No decode gain attributed. Its launch counts were unchanged and the
eight-step profile moved the other way (433 to 440 ms cold). The low
A samples remain unexplained. All processes ran at 2177–2190 MHz busy
with ≥7.02 GiB available, no full PSI, same plans and tokens. All 15
logits arrays and sequences matched. `test_ling3vl_mla_expand` checks
per-head basis columns, offset segments and undersized scratch.

### Wider key segments

`bd954b0d`. Expanded attention still took 11,705 of 56,285 ms cold and 755 of 2,375 ms
on append. Every extra segment merges the running output and log-sum-exp.
For 2K queries, 6,784 and 10,240 keys took 8.37 and 12.15 ms (63.3% and
65.7% SM throughput). With synthetic operands reused across segments, the
four prefixes took 335.44 ms in 42 calls at 6,784 keys, 328.94 ms in 35 at
8,192, and 325.01 ms in 28 at 10,240 per layer, excluding causal tails.

Size K from its compact stride, take the segment count from V's capacity,
and dequantize into the idle KDA gate buffer. At 4,096 queries this fits
10,240 keys without extra allocation. `DS4_LING32_WIDE_K=0` restores the
6,784-key budget. Cold and append attention calls fell from 873 and 99
to 630 and 72, taking 11,373 and 740 ms respectively. The native
`test_ling31_prefill_attn` matched the reference on the wide prefix and
a 200-row causal tail.

| Metric | A | B | Change |
|---|---|---|---:|
| Cold | 1162.61, 1162.93, 1163.19 | 1168.57, 1170.23, 1168.89 | +0.51% |
| Append | 846.94, 844.50, 844.72 | 848.79, 852.78, 853.27 | +0.96% |
| Decode | 18.544, 17.584, 18.572 | 18.556, 18.560, 18.580 | +0.09% |

Busy clocks 2177–2190 MHz, minimum available 7.01 GiB, no full PSI.
Decode launch counts matched. One control ran slower despite identical
tokens across the three control processes.

Changing the online softmax merge order moves logits. The 64K baseline
tied IDs 1355 and 2293, while the candidate favored 2293 by 0.25.
Four of five top choices matched. Only one of five 16-token continuations
matched completely (54/80 IDs). Each smaller-chunk control matched four
top choices and two continuations (48 and 46 IDs). Compare KL from A
and fixed-history negative log likelihood in nats/token.

| Key budget / chunk | Mean / max KL | Assistant NLL | Corpus NLL | Top-1 agreement with A, assistant / corpus |
|---|---:|---:|---:|---:|
| A / 4096 | 0 / 0 | 0.71390 | 1.97218 | 195 / 128 |
| B / 4096 | 0.01892 / 0.04804 | 0.71538 | 1.97752 | 191 / 119 |
| A / 2048 | 0.01717 / 0.04282 | 0.70890 | 1.97756 | 191 / 125 |
| A / 1024 | 0.02234 / 0.05380 | 0.70547 | 1.95866 | 191 / 124 |

Prepend 12K, 16K and 24K corpus tokens to the Korean, code and math
fixtures. At 195 fixed assistant positions target hits rose from 165 to
167, tying both controls. On the next 128 actual corpus tokens after 64K,
agreement with A dropped more than on either control, but actual target
hits held at 71 (controls 71 and 72). Mean absolute NLL shifts were
0.03943 and 0.07780 respectively, within the 0.04801 and 0.09525 maxima
of the controls. These bounded results support the change despite the
different greedy continuations.

### All three changes on the release binary

At `11fcbd0d`, six fresh `ds4-bench` processes repeated the long test.
A disabled shared rotary keys and therefore also the flat projection and
wider key budget. B used defaults. Each row gives three run rates in tok/s.

| Metric | A | B | Median change |
|---|---|---|---:|
| Cold 64K | 1149.99, 1148.38, 1148.24 | 1170.57, 1165.83, 1171.42 | +1.93% |
| Four 2K appends | 820.505, 820.493, 819.268 | 852.410, 849.600, 852.315 | +3.88% |
| Five frontiers | 886.402, 886.070, 885.062 | 916.042, 912.846, 916.136 | +3.38% |
| Decode | 17.616, 18.680, 18.058 | 18.582, 18.048, 17.942 | −0.06% |

Each pair improved both prefill rates. Decode varied in both directions.
All logits, IDs and cycles reproduced the first control and final candidate
respectively. Busy clocks 2177–2190 MHz, minimum available 6.93 GiB,
no full PSI. In a separate [2K–64K sweep](../../../benchmarks/ling32-flash-vq-spark-64k-2026-12-12/README.md)
with 128 generated tokens per frontier, prefill / decode reached
1,089.4 / 19.06 tok/s with MTP off and 1,081.7 / 24.66 with two drafts.
The 1M workload was outside this campaign.

## Multimodal input

Rust model and session APIs, 16K context, MTP off, 16 greedy non-EOS
steps. TTFT measures in-memory file bytes through image or video
processing, prompt rendering, tower, trunk and first argmax. It excludes
process startup, weight loading at open, network and file reads by the
client. The first small image includes lazy allocation and demand paging.
Each request encodes all media and prefills from zero. The six warm
requests use a document, a four-frame video, a screen twice, a changed
screen and both screens together. The screen and changed screen have
identical prompt IDs and distinct logits. The repeat matched the original.

### Tensor-core vision attention

`90691b37`. The F32 tile spent 2,175 of 3,680 ms on a 6,144-patch invoice and 1,099 of
2,570 ms on two 3,072-patch video pairs. One isolated call took 80.41 and
20.21 ms at 95% load/store utilization. At 107.8 TFLOP/s, the BF16
floors for QK and PV together are 1.61 and 0.40 ms.

Reuse the 16-head Inkling tile with a ninth eight-column group and
zero the unused half of the last Q fragment. On GB10 a Ling-3.2 frame
pair packs post-RoPE Q and KV as BF16 into idle projector and layer
output buffers. Accumulation and online softmax stay F32, with BF16
probabilities and output. No new allocation or quadratic score matrix.
`DS4_LING32_VIT_FLASH=0` restores F32 attention. The isolated tile took
3.17 and 0.85 ms. Per request, attention including packing took 104.4 ms
for the invoice and 60.3 ms for video.

| Metric | A | B | Change |
|---|---|---|---:|
| Six warm TTFTs, s | 13.340, 13.294, 13.322 | 7.612, 7.612, 7.606 | −42.86% |
| Sync through argmax, s | 13.140, 13.089, 13.122 | 7.408, 7.392, 7.407 | −43.55% |
| Decode, 96 tokens, tok/s | 18.133, 18.982, 19.150 | 18.812, 19.165, 18.830 | −0.80% |
| First small TTFT, s | 1.996, 2.092, 2.324 | 2.868, 2.867, 2.302 | variable |

All warm TTFT pairs improved. Cold TTFT worsened twice, then reversed in
the third and in the teacher run (3.14 to 2.57 s). First-use weight reads
dominated. The new attention and pack took 0.55 ms of the 1,941 ms cold
tower. Neither ran in decode. Busy clocks 2177–2190 MHz, minimum available
8.02 GiB, no full PSI.

`test_inkling2_vit_attn` passed F64 checks at both widths, including
partial tiles, offsets and output guards. `ling32_goldens` matched all
three pixel grids and four prompt layouts. Text, photo and video shared
17, 18 and 16 of the converter's top 20 tokens (max gaps 1.25, 1.4375,
1.50). The five unique warm prompts kept their first choices. Mean / max
frontier KL was 0.00117 / 0.00545, versus 0.00162 / 0.00531 and 0.00925 /
0.04258 for F32 attention with 512- and 256-row chunks. Across 68 fixed
answer tokens, all top choices matched with 58 target hits. NLL changed
from 0.86853 by +0.01367 nats/token (controls −0.02773 and −0.01229).
Mean absolute change was 0.09097 (controls 0.09212 and 0.10500).

Greedy continuations differed on the document and original screen.
Both paths read the $385 total and the changed count of 9. Both missed
the 3 → 9 → 3 video transition. The timing set does not establish video
understanding.

### Read ahead on first media use

`11fcbd0d`. After tensor-core attention the first 256 × 256 image still took 2,468 ms
from sync to argmax. Its tower took 1,941 ms. Three groups of cuBLAS
kernels alone accounted for 1,580 ms. On GB10 CUDA reads the 0.85 GiB
mapped vision GGUF through host page tables.

An isolated read of this file used 108 sequential GPU scans, replacing
the projections with coalesced loads. The cold sequential floor is about
145 ms at 6.3 GB/s from NVMe, or 3.7 ms resident at 245 GB/s. Starting
with zero resident pages, on-demand scans took 1.85–1.94 s, versus 5.55 ms
on repeat. One whole-map WILLNEED hint cost 2.30–2.44 s including the
scan. POPULATE_READ took 0.93–0.99 s. With 512 KiB hints, only 111,426 of
222,850 pages were resident before the GPU read. Using the host's 128 KiB
readahead window covered all pages and took 485–508 ms including hints.

Issue bounded WILLNEED hints once per graph at the first validated
Ling-3.2 media encode on Linux GB10. This avoids the measured 4.9 ms
repeat hint cost. Pages remain reclaimable. Errors leave ordinary
demand paging in place. Text-only requests never touch the sidecar
through this path. Set `DS4_LING32_VIT_PREFETCH=0` to disable it.
In model the cold tower fell to 724 ms and sync including hints to
1,243 ms. These cold times depend on SSD and page residency.

| Metric | A | B | Change |
|---|---|---|---:|
| First small TTFT, s | 2.601, 2.499, 2.067 | 1.248, 1.285, 1.329 | −48.58% |
| Six warm TTFTs, s | 7.600, 7.626, 7.610 | 7.631, 7.604, 7.620 | +0.13% |
| Warm sync through argmax, s | 7.398, 7.423, 7.408 | 7.421, 7.408, 7.407 | flat |
| Decode, 96 tokens, tok/s | 18.431, 19.161, 18.478 | 19.128, 18.117, 19.270 | +3.52% |

All three cold pairs improved. Warm and decode changes were mixed.
Busy clocks 2177–2190 MHz, minimum available 8.01 GiB, no full PSI.
Both endpoint F32 vectors, IDs and tokens matched for all 21 request
pairs. Converter golden results were unchanged. The media regression
also checks a same-pixel replay and different pixels at identical IDs.

One further process completed a 2,048 × 2,048 still (16,384 patches,
4,125 prompt tokens, 4.19 s to first token) and a single-frame 4,096 ×
2,304 clip (36,864 patches, 9,251 tokens, 11.21 s). These are warmed
boundary checks with different prompts from the original campaign.

### Serving smoke

On `11fcbd0d`, `ds4-server --cuda -m "$MODEL" -c 16384 --max-seqs 1 --mem-floor-gb 2 --mtp-mode off`
returned HTTP 200 on all six local chat requests. It read the $385.00
invoice, the original screen twice (12/7/3), the changed screen (12/7/9)
and the two images together (3 → 9). The four-frame stream was valid
UTF-8 through `[DONE]` but reported 3 twice, missing the transition.
This checks the request path at 16K. No new serving limits are claimed.

[Raw samples and plots](../../../benchmarks/ling32-flash-vq-spark-64k-2026-12-12/README.md) · [Reproduce the comparisons](../../../benchmarks/ling32-flash-vq-spark-64k-2026-12-12/reproduce/README.md)
