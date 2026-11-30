# ERNIE 5.5 Flash Preview hVQ on GB10 at long context

This campaign runs from main `82628256` to `2a407062` on the same artifact as the first report (release manifest SHA-256 `fdd0677983509765036d4e585a72c6e638307b49f0c68271f2f1c9ab1b39a958`). Four prefill and four decode rounds measured the short story workloads below. Three more rounds per phase target sparse scoring, selection, compressed-history attention and the hyper-connection mix at the native 1M allocation. [First report](ernie55-optimization-2026-11-30.md) · [Family guide](../../../models/ernie55-vq.md)

A cold HTTP search through 1,048,512 tokens returned the planted code at 566.6 prefill tok/s, up from 284.9. At the same context allocation, appending 4,096 tokens after a 131,072-token prefix rose from 505.70 on main to 942.58–944.72 tok/s. Subsequent plain decode rose from 15.34 to 18.42–18.45 tok/s. [Long-context comparisons](#long-context-rounds) · [HTTP retrieval](#serving-at-2048-row-chunks)

Each comparison used fresh processes on cores 5–9 and 15–19, a 2 GiB host reserve and trip point, a 40% full-PSI limit, and a page-cache drop before loading. The 449 busy SM clock samples from the first phase read 2,184–2,190 MHz. On boot `d1c5b5bb`, `nvidia-clocks.service` applied the 300–2,200 MHz policy. Its systemd enablement state was `disabled`.

The final profiling-enabled Rust benchmark had SHA-256 `19f46007247a363bc84067e3b2f5a915c6be77a2b5ed86e100d0bea7f3162d91`. It used CUDA 13.5.37 and driver 620.70.10. Nsight Systems 2026.5.2 captured the full model. Nsight Compute 2026.4 collected counters on isolated kernels with clock control disabled.

Prefill rounds timed a cold 8,192-token story prefix with 16 greedy outputs. Decode rounds timed a cold 2,048-token prefix with 128 greedy outputs, plain and with two DSpark proposals. The decode rate includes the first step. Each prefix starts at the beginning of the same input, four copies of `tests/long_context_story_prompt.txt` each followed by one LF.

| Round | Commit | Change | Cold 8K prefill tok/s | 2K plain decode tok/s | Two proposals tok/s (ms per step, steps) | Values |
|---|---|---|---:|---:|---:|---|
| Main | `82628256` | 512-row prefill chunks | 632.87, 635.38 | 16.55 | 17.44 (99.2 ms/step over 74 steps) | |
| P1 | `51862bd3` | 2,048-row prefill chunks | 784.94–789.41 | | | Chunk switch |
| P2 | `a7593ff9` | BF16 rounding inside existing passes | 853.68–855.09 | | | Identical |
| P3 | `0f48b6f9` | BF16 rounding in the MMQ write-back | 913.20–917.37 | | | Identical |
| P4 | `06ecd724` | FP32 HCA head mix into the GEMM operand | 986.37, 989.54 | 16.54, 16.55 | 18.60 (98.3, 70) | Changed |
| D1 | `c4cde402` | Persistent decode experts | | 17.67–17.69 | 20.50–20.61 (88.7–89.2, 70) | Identical |
| D3 | `c650bec0` | MLA decode keys split over the SMs | | 18.18, 18.21 | 19.85, 19.90 (85.8–86.0, 75) | Changed |
| D2′ | `b5a8e6dd` | BF16 rounding inside MMVQ | 988.61, 989.60 | 18.78–18.80 | 20.07–20.18 (84.6–85.0, 75) | Identical |
| D4 | `bd7eb336` | Two-launch hyper-connection mix | 1,017.61, 1,018.25 | 19.05, 19.06 | 21.08–21.19 (82.7–83.2, 73) | Changed |

Ranges cover repeated fresh processes. "Identical" means byte-identical frontier logits and greedy IDs against the parent commit. Changed values were gated against accepted configuration switches (next section). A changed value also moves greedy text and with it the number of verify steps, so the two-proposal column compares time per step.

A rejected D2 replaced MMVQ's activation quantize with an F32-input Q8 GEMV over staged rows. At K ≥ 8,192 it ran two to four warps per CTA at 60–116 GB/s against MMVQ's 247, and plain decode fell from 17.69 to 14.36 and 14.59 tok/s.

## Prefill rounds

**P1.** A chunk streams each routed expert it touches once, so 512-row chunks read a layer's 2.1 GB of experts four times per 2,048 tokens. 1,024-row chunks measured 709.84 tok/s. The larger chunk adds 1.5 GiB to the row workspace and 0.27 GiB to each bank's HCA ring. The 1M one-bank DSpark-3 quote including the 2 GiB floor rises from 105.643 to 107.394 GiB.

**P2.** Every Q8_0 projection ran MMQ, MMQ's non-finite scrub and a separate BF16 rounding pass, and each matrix quantized its input to Q8_1 again. The 512-row trace in the first report spent 0.83 s of 12.86 s in rounding passes. Projections that share an input now take one Q8_1 pass and round in the scrub. The output gate rounds the grouped projection as it reads it.

**P3.** At 2,048 rows the BF16 outputs exceeded the 24 MB L2. Reading and writing them again in the scrub cost 0.64 s of a 9.65 s 8K prefill. MMQ now applies the same finite-then-BF16 boundary to a tile's sums before its write-back, or after the last partial sum on a stream-k tile. The trace fell to 8.97 s. K2-Horizon's Q8_0 and GLM VQ's Q4_K BF16 epilogues use the same write-back. [Sibling model checks](#shared-kernel-checks)

**P4.** The 37 HCA layers then ran an inverse-RoPE pass, a TF32 strided SGEMM over the 64-head mix and a pack of its F32 result for the grouped BF16 projection, moving about 480 KB per row. In the 8.97 s trace the mix took 0.33 s and the pack 0.25 s. All RoPE calls together took another 0.11 s. One kernel now applies the inverse RoPE and the head mix in FP32, and writes the grouped GEMM's BF16 operand. `DS4_ERNIE55_HCA_VHA=0` measured 915.46 tok/s on the same binary.

## Decode rounds

**D1.** Decode and verify rows ran one CTA per (tile, expert pair), and each CTA staged the 66 KiB codebooks before processing its rows. The experts took 12.9 ms of a 63.6 ms token, streaming 1.739 GB of selected expert codes and gains at 134 GB/s. Rows 1–8 now run one CTA per SM that stages the books once. CTA group *r* serves row *r*, and every group walks (expert slot, weight row) in one order, so experts that verify rows share meet in L2. The gate dot overlaps the first up-block load. The up dot overlaps the next gate-block load. The down kernel stages five intermediate rows at a time beside the codebooks. With layer 1's real routes and a cold L2, single-row gate/up fell from 0.196 to 0.133 ms and down from 0.108 to 0.074 ms. Three rows took 0.49 ms versus 0.739 ms. In the model, experts took 8.94 ms of a 58.05 ms token (195 GB/s).

**D3.** The six DSA layers used scalar MLA attention for decode and verify. One CTA per head walked 128 recent and up to 2,048 selected FP8 rows, one key per warp step. This cost 0.34 ms per layer and 2.06 ms per token. Rows below 32 now run the prefill tile with each row's keys split over the 48 SMs, merged by `l31_fa_combine` as A.X-K2's decode does. Q and P round to BF16 for the MMAs as in prefill. The tile and the merge took 0.21 ms per token.

**D2′.** Every Q8_0 projection of one to four rows ran an activation quantize, a memset, MMVQ, MMVQ's non-finite scrub and the BF16 rounding pass. That produced 2,145 launches per token. Small kernels and their gaps took 1.24 ms, while MMVQ streamed at 247 GB/s. One quantize per shared input, no memset (MMVQ writes every row) and the scrub's boundary inside MMVQ's write left 0.34 ms. A ds4 flag on MMVQ's fusion arguments enables rounding for ERNIE. Other callers retain their existing output format.

**D4.** Each hyper-connection mix ran an F32 BLAS projection of the 16,384-wide hidden row onto 24 weights (TF32 in prefill), `ernie_hc_mix` re-reading the row for its square sum, `ernie_hc_pre` re-reading it again and an RMSNorm. Those four launches read the row three times and took 1.8 ms of a 54.6 ms token and about 0.9 s of an 8K prefill. `ernie_hc_dots` stages 512-column slices of the mapping and writes each row's slice dots and square sum. The following `ernie_hc_split` adds the slices in order and applies the weights, pre-mix and RMSNorm from registers. `DS4_ERNIE55_HC_DOTS=0` measured 18.76 tok/s on the same binary.

## Numerical gates

P4, D3 and D4 change values. Each ran beside its kill switch on the same binary. On this host the accepted configuration switches were measured at 320 teacher-forced positions in eight held-out text, chat and tool sequences, mostly decode rows. Long-context comparisons used 64 novel-text positions after each of two story prefixes, 32K and 64K.

| Held-out comparison | Mean NLL | Mean abs. paired ΔNLL | Changed top-1 IDs |
|---|---:|---:|---:|
| Accepted `DS4_ERNIE55_HCA_FLASH=0` | 2.9087 → 2.9762 | 0.168 | 13 |
| Accepted `DS4_ERNIE55_GROUP_Q8=0` | 3.0238 → 2.8863 | 0.209 | 11 |
| Accepted 512-row chunks | 2.9087 → 2.9313 | 0.121 | 5 |
| Accepted `DS4_ERNIE55_MLA_PROJ=0` | 2.9087 → 2.9554 | 0.115 | 6 |
| P4, switch off → on | 2.9087 → 3.0238 | 0.176 | 15 |
| D3, switch off → on | 3.0238 → 3.0002 | 0.110 | 8 |
| D4, switch off → on | 3.0002 → 2.8829 | 0.200 | 12 |
| Start values → D4 | 2.9313 → 2.8829 | 0.184 | 14 |

The FP8 teacher chose the corpus token at 217 of the 320 positions. The starting configuration chose it at 218 positions and D4 at 215. The held-out tool case holds positions above 20 NLL, which dominate the means.

| Novel-text comparison | 32K mean NLL | 64K mean NLL | Mean abs. ΔNLL, 32K / 64K | Changed top-1 IDs, 32K / 64K |
|---|---:|---:|---:|---:|
| Accepted `DS4_ERNIE55_MLA_PROJ=0` | 1.940 → 1.885 | 2.464 → 2.496 | 0.131 / 0.166 | 3 / 3 |
| P4 | 1.940 → 1.845 | 2.464 → 2.411 | 0.155 / 0.198 | 5 / 5 |
| D3 | 1.845 → 1.882 | 2.411 → 2.430 | 0.101 / 0.153 | 4 / 3 |
| D4 | 1.882 → 1.861 | 2.430 → 2.492 | 0.145 / 0.167 | 2 / 4 |
| Before P4 → D4 | 1.940 → 1.861 | 2.464 → 2.492 | 0.156 / 0.167 | 3 / 2 |

P4 exceeded the MLA projection reference on both long prefixes (0.155/0.198 versus 0.131/0.166 absolute paired NLL). Its mean NLL decreased at both. D4 measured 0.145/0.167. The 64 positions per depth limit these comparisons.

The final build reproduced D4's NLL and top-1 ID at every one of the 320 held-out positions. These short fixtures use the scalar HCA path under D5's six-split cutoff.

At 32K and 64K, the final NLL and top-1 also matched the preceding FP8-score and split-HCA configuration at all 128 novel-text positions. The final means were 1.8437 and 2.4623. Relative to D4, mean absolute paired ΔNLL was 0.074/0.152, with three and two changed top-1 IDs.

Two further control runs changed only the prefill chunk from 2,048 to 512 rows on the same novel-text positions.

| Chunk comparison | 32K mean NLL | 64K mean NLL | Mean abs. paired ΔNLL, 32K / 64K | Changed top-1 IDs, 32K / 64K |
|---|---:|---:|---:|---:|
| Before the P4 head mix | 1.9403 → 1.8644 | 2.4641 → 2.5014 | 0.128 / 0.113 | 3 / 2 |
| D4 defaults | 1.8613 → 1.8618 | 2.4918 → 2.4661 | 0.168 / 0.144 | 5 / 2 |

P4 also exceeded its pre-change chunk control at both depths. D4's 32K movement was within its chunk reference and its 64K movement exceeded it by 0.023. The final scheduling rounds preserved the preceding long-context values.

P4's 8K frontier KL was 5.8 × 10⁻⁷ with the same 16 greedy IDs. With TF32 disabled on the previous path (`DS4_CUDA_NO_TF32=1`) as the FP32 reference, the 8K frontier KL was 4.5 × 10⁻⁷ for D4 and 8.1 × 10⁻⁷ for the previous TF32 path. At the six incremental frontiers, KL(main ‖ final) ranged from 2.85e-10 to 1.31e-05. The highest-scoring ID matched at 6 of six. Five complete 32-token greedy streams matched. At 16,384 tokens the first difference was output token 2.

## Long-context rounds

The long-context benchmark allocates 1,048,576 tokens, prefills 131,072 story tokens cold and appends another 4,096 after restoring the first frontier. It generates 32 greedy tokens at each frontier. The prompt consists of 17 copies of the repository story, each followed by an LF. Switch comparisons use fresh processes of the same binary.

The long prompt and the two-frontier workload can be reproduced with the profiling-enabled Rust benchmark.

```sh
python3 -c 'from pathlib import Path; s = Path("tests/long_context_story_prompt.txt").read_bytes(); Path("ernie-long.txt").write_bytes((s + bytes([10])) * 17)'
./ds4-bench-perf --cuda -m "$model" --prompt-file ernie-long.txt --ctx-alloc 1048576 \
  --ctx-start 131072 --ctx-max 135168 --step-incr 4096 --gen-tokens 32 \
  --dump-frontier-logits-dir "$dump" --csv "$csv"
```

For the deeper comparison, keep the native allocation and prompt and use `--ctx-start 262144 --ctx-max 270336 --step-incr 8192 --gen-tokens 96`. Disabling `DS4_ERNIE55_SCORE_MID` and `DS4_ERNIE55_TOPK_WIDE` with the value `0` restores the preceding kernels in the full 2,048-row prefill chunks and the one-row decode, respectively. The independent mix comparison changes only `DS4_ERNIE55_HC_PREFETCH`.

Fresh processes also ran the complete campaign baseline and D4 on this workload. Rates include the first decoded step at each frontier. Main and D4 each have one unprofiled run. The final range covers two runs.

| Build | Cold 131,072 prefill tok/s | 4,096-token append tok/s | Decode at 131,072 tok/s | Decode at 135,168 tok/s |
|---|---:|---:|---:|---:|
| Main `82628256` | 561.38 | 505.70 | 15.08 | 15.34 |
| D4 `bd7eb336` | 810.27 | 696.51 | 17.28 | 17.52 |
| Final `2a407062` | 1,008.73–1,014.12 | 942.58–944.72 | 18.21–18.22 | 18.42–18.45 |

At 135,168 the preceding dedicated-buffer tiling on the final binary measured 932.80 tok/s for the append with `DS4_ERNIE55_SCORE_MID=0`. Both sets of frontier logits and all 32 greedy IDs matched the final runs with tiling enabled. A separate cold 8,192-token run with 16 greedy outputs measured 1,019.41 prefill tok/s.

Minimum available host memory was 18.43 GiB on main and 16.63 GiB in both final runs. Across those three processes, busy SM clocks were 2,184–2,190 MHz and full PSI averaged zero in all samples. P1 accounts for the larger chunk workspace and HCA ring.

Main-to-final frontier KL on the repeated story was 5.62e-10 at 131,072 and 9.5e-11 at 135,168. Both complete 32-token greedy continuations matched. The novel-text teacher-forced measurements above use a different continuation.

| Changed path | Cold 131,072 prefill, off → on (tok/s) | 4,096-token append, off → on (tok/s) | Decode at 135,168, off → on (tok/s) |
|---|---:|---:|---:|
| P5 · Candidate-count score stride, `abc5eba5` | 813.86–814.90 → 890.61–891.09 | 699.24–699.58 → 747.91–748.42 | 17.53 → 17.52 |
| P6 · FP8 index scores, `b410bc9c` | 888.85–889.93 → 1,003.04–1,003.65 | 745.80–747.92 → 932.60–936.11 | 18.13–18.14 → 18.18 |
| D5 · Split HCA decode, `b3906e9e` | 1,001.94 → 1,004.09 | 929.33 → 930.07 | 17.53 → 18.20 |

The allocation stride left room for eight score rows per tile. Nsight Systems attributed 1.704 s to scoring and 0.251 s to selection in the 5.852 s append. Striding by the candidate count admits 63 rows at 131K with the same storage and identical logits. The six sparse layers still spent 1.43 s on scoring. At 64 queries × 131,072 keys the BF16 scorer achieved 39 TFLOP/s on the reproducer, with 8% occupancy and no eligible warp in 82% of cycles. The FP8 kernel uses the stored E4M3 codes directly and applies power-of-two scales after the dot. It reduced 3.52 ms to 0.82 ms (168 TFLOP/s, approximately 78% of the measured-clock FP8 peak). [GB10 ceilings](../../../hardware/gb10.md#compute-dense-mmasync)

The 37 HCA layers spent 3.96 ms of a 57.4 ms decode token on the scalar window and compressed history at 131K. The six-key-tile cutoff sends longer rows to the tiled prefill kernel and merges the splits. An earlier unthresholded comparison measured 17.55 → 18.18 tok/s twice at the second frontier. The retained cutoff selected the original path at 2K, where plain decode measured 19.07 and 19.08 tok/s.

Against their respective disabled switches, FP8 scores moved the mean absolute paired NLL by 0.080/0.152 at 32K/64K (2/5 changed top-1 IDs). Split HCA moved it by 0.091/0.146 (2/2). The accepted MLA projection switch measured 0.131/0.166 on these same positions. The FP8 held-out sequences end before sparse scoring begins.

### Scoring and selection above 131K

At a 1M allocation, the dedicated score buffer holds 8,388,608 floats. The idle expert intermediate holds 41,943,040 at a 2,048-row capacity. Filling the larger buffer reduced launch count but sometimes evicted the scores before radix selection. In an initial real 270K append the larger tiles took prefill from 745.70 down to 728.03 tok/s, despite a small improvement in both 131K appends (936.68 → 938.19 and 926.45 → 939.39). This unbounded version was rejected.

A model-free reproducer scores and selects 2,048 causal query rows of the real dimensions, with synthetic FP8 codes, scale distribution, and the engine's two kernels. At 270,208 candidates the 155-row tile took 114.72–114.79 ms versus 104.24–104.33 ms for 31 rows and 75.96–76.50 ms for 16. Nsight Compute measured a 7.7% L2 sector hit rate during selection at 155 rows and 80.4% at 16. The kernel took 24.8 and 13.4 µs per query respectively under eight counter replay passes with cache control disabled. At 1,048,448 candidates, four queries cost 727.0 ms, eight 536.9–540.1 ms, and 32 took 423.9–425.5 ms. At that depth, grouping more queries amortizes the streamed index keys. The dedicated and selected full-buffer runs returned the same ordered selections.

The GB10 FP8 path starts tiling at 32,768 candidates. Widths of 16–128 rows are chosen to keep the scores within 18 MiB and to divide the 192-CTA score grid into whole groups. Twelve rows cover the next range. Once even twelve rows exceed the 24 MiB L2, 32 queries share the streamed keys. The expert buffer is used only when the dedicated buffer cannot hold the chosen tile and the expert buffer is larger. Nine-row chunk capacities can still score late positions. Against the dedicated-buffer fallback, the final policy returned the same ordered selection at seven depths from 66,560 to 1,048,448 candidates. At 589,824 candidates it took 239.1–240.5 ms versus 262.6–263.7 and at 655,360 it took 262.7 ms versus 270.3–271.3. [GB10 L2 and bandwidth measurements](../../../hardware/gb10.md)

The retained P7 policy (`7e75596a`) and D6 split decode selection were then measured on the *same* binary, in off/on/on/off order. All prefill chunks were 2,048 rows and all decode steps were one row, so the two switches affected disjoint phases. Each prefilled 262,144 tokens cold, generated 96, restored the frontier, added 8,192 and generated another 96.

| Run | Cold 262,144 prefill tok/s | 8,192-token append tok/s | Decode at 262,144 tok/s | Decode at 270,336 tok/s |
|---|---:|---:|---:|---:|
| Off A | 900.40 | 748.51 | 17.90 | 17.93 |
| On A | 933.74 | 794.37 | 18.07 | 18.14 |
| On B | 936.44 | 795.83 | 18.03 | 18.12 |
| Off B | 895.11 | 738.36 | 17.85 | 17.95 |

Cold prefill improved by 3.70% and 4.62%, the append by 6.13% and 7.78%. Both frontiers, all output IDs and the recorded decode cycles matched across the four processes. Available host memory stayed above 15.9 GiB and full PSI averaged zero in every sample. Busy SM clocks (at least 70% GPU utilization) ranged from 2,177 to 2,190 MHz.

In D6, decode and verification of 1–8 rows with at least 49,152 candidates split each radix selection across 16–48 CTAs (`7f77cd50`). Four digit passes accumulate per-CTA histograms and a fifth launch places the selected indices in the same order. At 48 CTAs each row clears 13,415 words of the idle expert buffer. Wider prefill retains one CTA per row. Its warps count keys above the selected radix digit from their existing histograms, removing a separate read of the row.

At 270K, Nsight Compute measured one CTA for the entire single-block selection (161.54 µs under replay). The split first digit launched 32 CTAs and took 15.46 µs. On a single query the full selection fell from 69.9 to 34.1 µs at 131,072 keys and from 494.6 to 64.6 µs at 1,048,448. Two switch trials at the 135,168-token frontier raised decode from 18.20 to 18.24 and from 18.19 to 18.25 tok/s. The initial 270,336-token frontier improved from 17.75 to 17.93 tok/s. All 32 or 96 generated IDs and every frontier logit matched. The ordered results for both K=512 and K=2,048 matched a CPU reference through 262,144 candidates, including cutoff ties, causal masking, padded strides and multi-row inputs.

### D7 · Decode hyper-connection latency

The 135,168-token Nsight Systems range spent 39.65 ms in 2,752 block-mix calls over 32 generated tokens, or 1.24 ms per token. Each call launches one CTA for one row. Nsight Compute on the real first-layer weights and one token's four input streams found no eligible warp in 94.1% of scheduler cycles. With warm operands the split took 8.8 µs. Staging the hidden row and normalization weights in registers before the 20 Sinkhorn iterations reduced that to 6.37 µs. The real row's 24 coefficients and all 4,096 normalized values agreed. Shared coefficient storage alone took 8.79 µs. Dividing coefficient and normalization work between two CTAs took 6.32 µs and repeated part of the projection reduction. In the engine object the two paths used 128 and 40 registers per thread respectively, with zero local memory. Static shared memory grew from 1,408 to 1,536 bytes per block. Under the same counter replay the kernel fell from 19.01 to 10.62 µs and cycles without an eligible warp from 94.1% to 91.5%. The narrow dispatch covers block mixes of one to eight rows. At 2K with 128 generated tokens, two fresh runs measured 19.03–19.04 tok/s with prefetch off and 19.23–19.25 on. All greedy IDs and frontier logits matched. Cold 2K prefill ranged from 807.49 to 908.56 tok/s across the four processes. Each pair used the same 2,048-row prefill path, and full PSI remained zero.

The native-allocation switch comparisons (`3e6fb189`) kept the new score tiles and split top-k on for both sides. At 131,072, decode moved from 17.97 to 18.21 and from 17.97 to 18.22 tok/s. At 135,168 it moved from 18.28 to 18.45 and from 18.25 to 18.42. The four cold prefill rates spanned 1,008.73–1,014.12 tok/s and the appends 942.58–949.76. All frontier logits and greedy IDs matched. The retained 4- and 24-coefficient split kernels had the same SASS instruction sequences as before after masking parameter-bank offsets (584 and 1,240 instructions).

## Incremental throughput through 64K

| Frontier | Main prefill | Final prefill | Main decode | Final decode |
|---:|---:|---:|---:|---:|
| 2,048 | 593.48 | 914.59 | 16.30 | 19.01 |
| 4,096 | 643.47 | 1066.80 | 16.42 | 19.16 |
| 8,192 | 646.43 | 1068.60 | 16.30 | 19.09 |
| 16,384 | 643.38 | 1069.42 | 16.33 | 19.08 |
| 32,768 | 631.35 | 1054.01 | 16.16 | 19.00 |
| 65,536 | 618.16 | 1037.15 | 15.90 | 18.76 |

The arithmetic means were 629.38 → 1,035.10 prefill tok/s and 16.24 → 19.02 plain decode tok/s on this boot. D4 measured 990.89 and 18.71 on the same fixture. [Raw CSV](../../../../speed-bench/gb10_spark_ernie55_hvq_2a407062.csv) · [Run conditions](../../../../speed-bench/gb10_spark_ernie55_hvq_2a407062.meta.txt)

## Plain and speculative decode

On a cold 2K story with 128 generated tokens, plain decode reached 19.23 tok/s and two DSpark proposals reached 21.27 tok/s (82.4 ms/step over 73 steps). On the same fixture, main reached 16.55 plain and 17.44 with two proposals (99.2 ms/step over 74 steps). Depths four through seven were last timed at 512-row chunks with 64 generated tokens. [Initial depth comparison](ernie55-optimization-2026-11-30.md)

## Serving at 2,048-row chunks

The previous 852-token checklist prompt forked at 426, off the 2,048-row prefill grid. With different chunkings, the warm, fork and disk bank checks agreed on two of 16 greedy tokens. At the third position token 7881 led 1227 by 0.241 logits. The 2,750-token fixture places the fork at 2,048. The target passed all ten cache and bank checks, and DSpark passed all eleven at both two and three proposals. To make it, keep `tests/long_context_story_prompt.txt` through the last full stop in its first 12,600 bytes and append `\n\nSummarize what happened in the story so far in three sentences.\n`.

On that prompt the DSpark item first failed during replay in the common MTP gate. The gate reached its first multi-token block by one-row decode and cut its snapshot head's budget at half the tokens. ERNIE and Hy4 verify rows round apart from one-row rows, so either route can leave the captured stream at a near tie. `HCA_VHA` alone and `HC_DOTS` alone passed and together failed, although `HCA_VHA` changes only prefill rows, while the width-matched target replay stayed exact. With only the block replay changed, Hy4's DFly2 failed the snapshot item on the same story. Commit `2d5b13a4` replays the block, the stop and the snapshot head with the capture's own steps and budgets for these two families. ERNIE then passed at both depths and Hy4 passed all eleven items.

Two target banks at the default 1,048,576-token allocation served a cold 329-token chat and reused 328 tokens on its identical resend. The next turn reused 330 of 359 tokens, and a new process restored 360 of 391 from disk. The three-proposal server passed all 18 Chat Completions, Messages and Responses requests of the common HTTP check.

With disk KV disabled, a fresh target-only server returned `425791` from 65,536 cold tokens at 1,036.1 prefill tok/s, with 63.39 s to its first token. Another fresh server using the automatic two-proposal setting returned `631857` from 1,048,512 cold tokens at 566.6 prefill tok/s, with 1,851.28 s to its first token. Both receipts reported zero cached prompt tokens. The earlier 512-row build measured 584.4 and 584.9 tok/s on the 64K fixture and 284.9 tok/s on the 1M fixture. [Fixture text and hashes](ernie55-optimization-2026-11-30.md#retrieval-at-the-native-allocation)

Each retrieval was one cold HTTP request on the Rust server with SHA-256 `98702cfeb9867df9f035eb8b5e5dbe4b0c3d59437f1d49d3c56c226db97b28c6`. On the 1M fixture, prefill reached 1.99× the previous rate and time to first token fell from 61 min 21 s to 30 min 51 s. The response contained two generated tokens in one accepted step. Sustained decode rates come from the 32-, 96- and 128-token workloads above. Host memory available during the 1M run stayed at or above 10.44 GiB and full PSI averaged at most 0.36% over ten seconds.

## Shared kernel checks

Main and final ran the same story prefix and generated eight greedy tokens per frontier on each sibling artifact. All frontier-logit, generated-ID and step-record files matched byte for byte.

| Artifact | Frontiers | Shared path | Manifest SHA-256 prefix |
|---|---|---|---|
| K2-Horizon-375B-A23B hVQ | 2,048 | Q8_0 MMQ BF16 output | `7d3e2ab42ed0fd14` |
| GLM-5.3-Flash VQ Q4K-v3 | 2,048 and 4,096 | Q4_K MMQ BF16 output and K=512 radix selection | `11198c9a1bb302a2` |
| A.X-K2 VQ | 2,048 and 4,096 | K=2,048 radix selection | `3b4da5db6502611a` |

Nsight Systems recorded 187 shared radix kernel calls per GLM run and 1,037 per A.X-K2 run on both binaries. The manifest is `files.json` for GLM and `release.json` for K2-Horizon and A.X-K2.

On the final host, the Hy4-flash MXQ `MQ-Q5-Q8-SSD-ENGRAM-FP8` recipe and its Q8_0 DFly2 sidecar passed all eleven 4K serving checks at depth two. The width-matched replay reproduced 16 greedy and eight sampled outputs, the snapshot and the stop inside an accepted block. Its release manifest SHA-256 starts with `889d2a6a8622a230`.

## Where the final run spends time

Nsight Systems captured the 4,096-token append from 131,072 to 135,168 at the native 1M allocation. It took 4.328 s, down from 5.852 s at D4. The six sparse layers spent 339.3 ms scoring and 64.5 ms selecting, down from 1,703.6 and 250.5 ms. In the rejected wide-tile build those two kernels had taken 345.7 and 94.9 ms in 84 launches each. The final tiles took 768 launches each. Q8 MMQ took 836.6 ms (19.3% of the final append), the routed gate/up kernel 608.8 ms (14.1%), and HCA attention 392.8 ms (9.1%).

The last 32 decode tokens took 1.749 s. Q8 MMVQ occupied 912.2 ms (52.2%) and the grouped Q8 projections 216.1 ms (12.4%). Routed expert gate/up and down took 184.7 and 104.2 ms. The 2,752 block-mix splits took 21.35 ms, down from 39.65 ms before prefetch, saving 0.57 ms per token. Split radix selection took 6.22 ms over the 32 tokens. These shares measure the 135K frontier. The 1M HTTP retrieval below the context limit was timed separately.
