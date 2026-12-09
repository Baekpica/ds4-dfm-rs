# Ling-3.2-flash VQ bring-up and optimization on GB10

The release at
[`Baekpica/Ling-3.2-flash-VQ-GGUF`](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF)
(recipe `ling32-hvq8-all12-q4k-visbf16-embssd-v1`, source
`e3042e5f03c61d012b1574a0956bb03b16f464fc`) on one GB10: CUDA 13.5.79, driver
620.70.10, `nvidia-clocks.service` at 300–2200 MHz, busy SM clocks
2,184–2,190 MHz. Rounds ran on the working tree before the port's commits;
each is one fresh `ds4-bench` process: `speed-bench/promessi_sposi.txt`
appended through 2K–64K in 2,048-token steps, 128 greedy tokens per
frontier, MTP off. The final sweep is in the [model contract](../../../models/ling32-flash-vq.md#performance).

| Round | 2K–64K prefill tok/s | 64K | Decode tok/s |
|---|---:|---:|---:|
| Port (Ling-3.1-1019 kernels) | 887.5 | 714.8 | 18.89 |
| Q4_K on E4M3 tensor cores | 992.3 | 783.5 | 18.86 |
| MLA prefill merge prefetch and unmasked tiles | 1,006.5 | 801.8 | 18.85 |
| SSD embedding row prefetch | 1,028.8 | 808.2 | 18.69 |

Decode is unchanged by all three; its single-process means vary by ±1%.

## Q4_K on E4M3 tensor cores

In a 2K–8K trace of the port, q4p, the FP16 tensor-core Q4_K GEMM (KDA and
MLA projections, dense and shared gate/up/down), took 3.09 s of 10.8 s of
kernel time, the largest share. GB10's FP8
MMA runs at twice the FP16 rate, and an E4M3 byte `0x0q` equals `q/512` for
every nibble `q` (eight subnormals, then the first binade at the same step),
so a masked Q4_K `qs` word is already the A operand. Activations take one
E4M3 scale per token, as the routed experts read them; the sub-block scale
stays F32 in one FFMA per accumulator, and the minimum term is an FP16 MMA
over sub-block sums every 16 sub-blocks. Copy warps hand registers to the MMA
warps with `setmaxnreg` (216 against 72): at 168 the 64 accumulators spilled.
`setmaxnreg` needs an arch-specific target, so only `sm_121a` builds run
the kernel; others keep FP16.

The 2K–32K frontier KL against the FP16 path, beside chunk-size noise
(1,024- and 512-row chunks against 2,048, 16 frontiers):

| Variant | Mean KL | Max | Top-1 |
|---|---:|---:|---:|
| 1,024-row chunks | 0.0081 | 0.030 | 14/16 |
| 512-row chunks | 0.0093 | 0.062 | 14/16 |
| E4M3, every projection | 0.0138 | 0.070 | 14/16 |
| E4M3, SwiGLU-fed down projections FP16 | 0.0104 | 0.038 | 13/16 |
| E4M3 with a scale per 64 values | 0.0117 | 0.090 | 16/16 |

Keeping the SwiGLU-prepared FP16 input of the down projections leaves the
mean 12% above the 512-row noise and the maximum below both noise rows; the
E4M3 GEMM and those FP16 projections then took 2.16 s of the same trace. A scale per 64 values
cut the operand error threefold but not the KL, for a 13% slower kernel, and
was rejected. Adopted: 887.5 → 992.3 tok/s. `DS4_LING31_Q4F8=0` restores
FP16; [tests/test_glm_vq_q4f8.cu](../../../../tests/test_glm_vq_q4f8.cu)
compares the kernel with a dequantized reference.

## MLA prefill attention

`ling31_fattn_pipe_kernel` folds each key segment into running heads through
their log-sum-exp. The merge's loads of those heads were 11% of a 4,096-key
segment; the last K/V tile now prefetches them into L2. A full tile at or
below a warp's first query has no masked score, so it runs a mask-free body
(prefix segments: every tile but the last). Bit-identical on the operator fixture and the Xing CUDA checks
(they share the file); 992.3 → 1,006.5. A 32-key softmax block (from 64)
gained nothing and was rejected.

## SSD embedding row prefetch

Each 2,048-row chunk widened its BF16 rows from the mapped SSD part one page
fault at a time: 220, 114, 77 and 50 ms of gaps before the first four chunks'
GPU work. Queuing every row with `madvise(MADV_WILLNEED)` first (the shared
`ds4_prefetch_rows`) cut them to 12, 6, 6 and 5 ms; 1,006.5 → 1,028.8, the
2K frontier 1,012 → 1,137. Ling-3.1-1019 runs the same path.

## Decode

Per token the backend reads about 10.64 GB: KDA projections 7.13 GB, routed
experts 1.61 GB, shared experts 0.60, MLA 0.39, head 0.36, router 0.29,
dense FFN 0.28. At 241–246 GB/s that is a 43–44 ms floor; decode takes
53.5 ms. Findings, none adopted:

- Each KDA layer leaves its 4.19 MB F32 state dirty in L2. The next
  DRAM-bound kernel pays the write-back: 15–22 µs more in `glmvq_decode_gu`
  on KDA layers, in the q4m and small Q4 kernels after MLA. Streaming,
  `evict_first` and write-through store hints did not move it.
- Prefetching the down projection's row gains into L1 one row ahead cut the
  harness down kernel by 4% (0.13 ms per token), bit-identical; below the
  process-to-process decode spread and shared by every GVQ family, so not
  adopted.
- Ling-3.1's rejections still apply: expert L2 prefetch, task-level register
  prefetch, two down rows in flight.

In the final 2K–64K sweep plain decode averaged 18.58 tok/s and two
MTP drafts 23.49 ([record](../../../benchmarks/ling32-flash-vq-spark-64k-2026-12-09/README.md)).

## 1M context

The first `-c 1048576` boot failed: Ling-3.2 reserved the serial media graph
(one more 5.9 GiB bank, the tower and 16,384 feature rows) beside the text
bank, more than the 11.84 GiB left after load. Above the native context the
server now serves text only (`media_text_only`).

Under the default 4 GiB floor the 1M bank needs 5 GiB of headroom beside it
and does not fit in the 11.61 GiB free, so the server runs the serial lane;
its quote halves the chunk until rows, workspace, floor and a first-request
allowance fit. With Ling-3.1's 640 MiB allowance it chose 1,024 rows. A
332,945-token prompt prefilled in 1,059.5 s (314 tok/s; thinking took the 48
answer tokens) and the next request got 503: CUDA free memory had fallen
below the floor. The first long request grew 0.92 GiB past the graph, and
the SSD embedding rows' page cache, which GB10 counts against device memory,
took up to 0.41 GiB more (a cache drop returned it).

Ling-3.2's allowance is 1 GiB in both the serial quote and the bank fit's
boot burst (`LING32_FIT_BURST_MB`, `LING32_BURST_MB`). The quote then picks
512-row chunks at 11.61 GiB free: a 133,765-token needle (an Italian
password at half depth) was found in 387.5 s (345 tok/s), the follow-up
reused 133,775 tokens in 1.2 s, later requests were admitted and free memory
stayed 4.0–4.4 GiB (the guard's MemAvailable minimum 3.87 GiB, PSI 0). With
12.02 GiB free after another load it picks 1,024 rows: the same password at
half depth in 3,050,000 characters of the novel, repeated (1,016,938
tokens), was found in 7,756.5 s (131 tok/s), the follow-up reused 1,016,948
tokens in 3.0 s and an unrelated request was then answered in 0.4 s. CUDA
free memory read 3.71 GiB after; MemAvailable stayed at least 4.08 GiB (PSI
0.9). An allowance of 1,280 MiB left no serial plan: the host quote reads
MemAvailable, 11.49 GiB after load, and rejected the boot.

`--mem-floor-gb 2` fits one bank with two checkpoint slots at 4,096-row
chunks (0.60 GiB spare). The same 1,016,938-token prompt was found after
4,187.5 s (243 tok/s), and the follow-up reused 1,016,948 tokens in
3.1 s. MemAvailable stayed at least 2.22 GiB (PSI 0), but the server's CUDA
free memory read 1.82 GiB after the two turns, under its 2 GiB floor: later
requests on this profile were not measured.
