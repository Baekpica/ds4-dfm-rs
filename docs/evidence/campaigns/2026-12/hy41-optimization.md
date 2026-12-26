# Hy4.1-flash VQ optimization on GB10

The [original port](hy41-flash-gb10.md) reached 1,107.99 prefill and 19.82 decode tok/s with DFly2.1. Its 32-point sweep is a different workload from the short comparisons below.

The follow-up measures [32 cold prompts and a 320-turn history](../../../benchmarks/hy41-vq-spark-64k-2026-12-26/README.md) with the [fitted 4K cap](#fitting-the-single-user-default) and [long-context kernels](#long-history-on-gb10). The first campaign below used 2K appends.

## End-to-end results

Compare the same release before and after the twelve changes. Run order was optimized with DFly2.1, original with DFly2.1, original plain, optimized plain. Each row used one fresh process, 2,048 new tokens and 128 greedy outputs at each of 32 points from 2K to 64K. All rates are means of the per-point rates in tok/s, with the full range. The original executable was saved before editing. The optimized build used NVCC split compilation. Both use the same architecture, optimization flags and math mode. No profiler ran in these four processes.

| Build and mode | Prefill | Decode | Verify calls / tokens per call | Data |
|---|---:|---:|---:|---|
| 4ffdc641 fixed two | 1,104.00 (1,041.96–1,124.47) | 19.74 (16.74–24.28) | 2,495 / 1.642 | [CSV](../../../../speed-bench/gb10_spark_hy41_vq_28b175b9.csv) · [Receipt](../../../../speed-bench/gb10_spark_hy41_vq_28b175b9.meta.txt) · [Plot](../../../../speed-bench/gb10_spark_hy41_vq_28b175b9_ts.svg) |
| 2b5ecfd3 adaptive two | 1,170.21 (1,134.72–1,210.53) | 21.69 (18.82–29.58) | 2,612 / 1.568 | [CSV](../../../../speed-bench/gb10_spark_hy41_vq_77f0d9fe.csv) · [Receipt](../../../../speed-bench/gb10_spark_hy41_vq_77f0d9fe.meta.txt) · [Plot](../../../../speed-bench/gb10_spark_hy41_vq_77f0d9fe_ts.svg) |
| 4ffdc641 plain | 1,102.60 (1,043.97–1,126.19) | 17.80 (17.37–18.18) | — | [CSV](../../../../speed-bench/gb10_spark_hy41_vq_28b175b9_plain.csv) · [Receipt](../../../../speed-bench/gb10_spark_hy41_vq_28b175b9_plain.meta.txt) · [Plot](../../../../speed-bench/gb10_spark_hy41_vq_28b175b9_plain_ts.svg) |
| 2b5ecfd3 plain | 1,171.91 (1,135.41–1,211.38) | 18.56 (18.09–18.99) | — | [CSV](../../../../speed-bench/gb10_spark_hy41_vq_77f0d9fe_plain.csv) · [Receipt](../../../../speed-bench/gb10_spark_hy41_vq_77f0d9fe_plain.meta.txt) · [Plot](../../../../speed-bench/gb10_spark_hy41_vq_77f0d9fe_plain_ts.svg) |

Drafted prefill **+6.00%**, drafted decode **+9.89%**, plain decode **+4.26%**. At 240 GB/s the 10.20 GB read floor for each plain token is 42.5 ms. The target reached 78.9% of that throughput. Drafts amortize shared reads across emitted tokens. Their acceptance depends on the input and the generated text.

The drafted comparison raised prefill at all 32 points. The first 2K went from 1,041.96 to 1,203.06 tok/s (+15.46%). Across the other 31, prefill rose from 1,106.01 to 1,169.15 (+5.71%). From 34K to 64K it gained 5.10%. All 120,832 prefill logits matched at every frontier.

Drafted generation improved at 29 of 32 points. At 22K, 44K and 60K it fell by 0.10, 0.64 and 0.39 tok/s. At 6K it peaked at 29.58. Only one 128-token output matched throughout, with a median common prefix of 21 tokens over all points. The adaptive build made more calls but spent less time on each. Inferred from the CSV rates, decode took 208.80 → 190.10 s for 4,096 tokens, or 83.69 → 72.78 ms per step. See [fixed-input verification](#fixed-input-verify) for the effect on the same teacher positions.

Without drafting, prefill rose 6.29%. Plain decode improved at every point (+4.00% to +4.46%). The new iHC reduction changed all 32 continuations, with a median common prefix of 28. All four processes returned identical prefill logits at each position. On the optimized build, enabling the drafter improved mean decode 16.89%, winning 31 of 32 points. These are single full sweeps per mode. Shorter repeated comparisons below isolate the changes.

| Phase | Commits | Checks |
|---|---|---|
| Prefill | `85f35104`, `1b4ecf64`, `42816eff` | [HSS4 tiles](#hss4-matrix-dimensions), [activation hints](#activation-lookahead), [gate packing](#pack-the-gate-for-the-output-projection) |
| First response | `e7e26618` | [Embeddings and HTTP](#cold-input-and-first-response) |
| Plain decode | `ea3770ae`, `6a232a76`, `781ae017` | [iHC](#single-row-hyper-connections), [RMSNorm](#narrow-rmsnorm), [K/V](#per-head-kv-projections) |
| Drafting | `e7b9245f` | [Confidence and fixed-input replay](#dfly21-confidence) |
| Vision | `fd55cc82`, `517ae9a9`, `0b08053a`, `2b5ecfd3` | [Mapping](#first-image-and-repeat-vision-reads), [attention](#large-frame-attention), [video](#repeated-frames), [prefix](#covered-visual-prefixes) |

## Protocol

- Base `4ffdc641`, [Baekpica/Hy4.1-flash-VQ-GGUF at f881ea63](https://huggingface.co/Baekpica/Hy4.1-flash-VQ-GGUF/tree/f881ea63a1ae22e9df018ec7aebeb507cc302097), `common/body-q8_0-all.gguf`, HSS4, BF16 SSD Engram, aligned Q8 copies, FP8 sparse KV and BF16 window. The 111-file list and manifest match the [port receipt](../../../../speed-bench/gb10_spark_hy41_vq_74f2909a.meta.txt). All large-file download hashes match the list. No payload rehash.
- One DGX Spark, 48 SMs, boot `24b100b7-8a3f-4e6d-9dec-cf4b19c0a358`, active 300–2,200 MHz policy. Driver 620.70.10, CUDA 13.5.79, sm_121a, loaded runtime 13.5.76 and cuBLAS/Lt 13.11.0.59. Rust 1.100.0. Cores 5–9 and 15–19. One owner at a time under `tools/host_memory_guard.py` with 2 GiB reserve and trip, PSI full limit 20%. Cleared page cache between owners.
- Fresh Rust processes and empty KV. `DS4_HY4_PREFILL_CHUNK=2048 ./ds4-bench --cuda -m "$model" --prompt-file speed-bench/promessi_sposi.txt --ctx-start 2048 --ctx-max 8192 --step-incr 2048 --gen-tokens 24 --dump-frontier-logits-dir "$dump" --csv "$csv"`. No drafter unless specified. Each rate averages the four frontiers in one process. The first includes lazy allocation and cold reads. Setup, snapshot and restore sit outside the measured ranges.
- Run order AB, BA, AB. A disables only the named optimization. Compare all 120,832 finite logits per frontier, generated IDs and cycle records. Nsight Systems measures structure separately. Nsight Compute runs only on the isolated kernels, with clock and cache control disabled.

## HSS4 matrix dimensions

In a 2,048-token trace the 41 gate/up launches took 441.42 ms, down took 231.21 ms. Together that is 41.8% of 1,609.88 ms of kernels. The 1,997.60 ms host range includes a diagnostic readback of layer one's inputs, routes and books. At 2.19 GHz the useful FP16 products need at least 4.30 ms per layer at 107.8 TFLOPS. Layer one's 32,768 routes used 511 experts and 785 tiles of 64 rows. Reading each selected expert once costs 9.68 ms at 240 GB/s.

Replaying that layer from device memory, NCU reported 126/128 registers per thread, 82/90 KB of dynamic shared memory and one 512-thread block per SM. Gate/up issued in 29.7% of slots. Waiting warps accounted for 32.4% of cycles between issued instructions. Of the global sectors 23% were excess. Combining pairs of word loads with a lane shuffle took 18.66–19.32 ms per layer, up from 15.09–15.84. Widening to 128 rows spilled 104–112 bytes of stores per thread and took 16.23–16.56 ms.

`hy4m_gemm` now knows the HSS4 matrix dimensions at compile time. Plane strides, stage counts and divisions for the next tile become constants. The same two layer replays took 14.21–15.07 ms with 122/125 registers and no spills. The input scale, FP16 operands, F32 accumulation and BF16 boundaries stay the same. `tests/test_hy4_cuda` compares against the FP64 format formula and checks the first token across one, three and 70 input rows.

Fresh process means with binary `026cdbd78435`, tok/s. Set `DS4_HY41_HSS_FIXED=0` for A.

| Run | Prefill A | Prefill B | Decode A | Decode B |
|---|---:|---:|---:|---:|
| AB | 1086.33 | 1117.67 | 17.933 | 17.760 |
| BA | 1096.50 | 1110.32 | 17.867 | 17.895 |
| AB | 1084.77 | 1110.15 | 17.900 | 17.878 |

Median prefill rose 2.21%, and 2.19% excluding the first chunk. Decode moved −0.13%, with mixed signs (−0.96 to +0.15%). All frontier logits, IDs and cycles matched. Busy clocks 2,184–2,190 MHz, peak 60.8 °C, minimum available 11.73 GiB, full PSI 0.00%. No extra workspace.

In the retained 2K trace the same 41 calls took 414.38 and 214.56 ms (628.94 ms total, down 6.50%). This trace has no diagnostic readback. The wall range was 1,914.41 ms including 216.96 ms before embedding and 100.38 ms before the first Engram unpack. Use the unprofiled pairs for speed.

## Activation lookahead

At `85f35104` HSS4 still used 628.94 of 1,572.26 ms of prefill kernels. The isolated producer already streamed the next tile's weights, but each activation copy waited until its stage became free. Gate/up and down issued 0.29 and 0.26 warps per scheduler per clock in NCU (13.59 and 14.86 warp cycles per instruction). Only 12.8 bytes per global load sector were used.

Tested L2 hints at one, two, four and eight 64-column stages ahead. The two-stage version took 13.51–14.04 ms over two replays of layer one (baseline 14.17–14.81). One and four overlapped this range, eight reached 14.40 ms. Hints leave the full tile's shared footprint unchanged. Only the first lane of each eight-lane copy group issues a hint, only for an actual source and an in-range stage. Short batches showed no clear gain (0.400–0.423 ms vs 0.401–0.419 at width one), so batches under 64 rows keep the previous kernel.

Binary `fd16317f01a6`, A sets `DS4_HY41_HSS_PREFETCH=0`.

| Run | Prefill A | Prefill B | Decode A | Decode B |
|---|---:|---:|---:|---:|
| AB | 1114.38 | 1128.72 | 17.875 | 17.843 |
| BA | 1114.47 | 1129.76 | 17.905 | 17.900 |
| AB | 1115.72 | 1133.50 | 17.885 | 17.763 |

Median prefill +1.37%, appends +1.36%. Decode −0.24% (−0.68 to −0.03%), inside the preceding run spread with unchanged single-row dispatch. Peak 61.59 °C, clocks 2,184–2,190 MHz, minimum available 11.52 GiB, full PSI 0.00%. Logits, IDs and cycles matched. The FP64 fixture now straddles 63 and 64 rows.

The next full trace gave 395.13 ms gate/up and 203.46 down, 598.59 ms combined (−4.83%).

## Pack the gate for the output projection

At `1b4ecf64` the 42 sigmoid gates accounted for 73.87 ms of 1,895.73 ms at 2K. With 30 window and 12 sparse layers the gate processes 1,207,959,552 values per chunk. Reading two F32 arrays and writing F32 and Q8 costs 15.85 GB (66.1 ms at 240 GB/s). The Q8 output projections consume only the packed array. Their 30 wide and 11 narrow gates can skip 4.76 GB of stores. The remaining BF16 layer needs the float result.

The isolated 2,048 × 16,384 gate took 2.06 ms in NCU at 3.38% SM throughput. CUDA events on contiguous synthetic values gave 2.02–2.12 ms vs 1.33–1.37 ms, and 1.02–1.03 vs 0.66–0.72 at width 8,192. Packed bytes matched. Direct MMQ uses the existing Q8 buffer, clears its old association and leaves the F32 source intact for fallback. D2R overrides, disabled operand reuse, small batches and other weights keep the original path.

Binary `71f49ea5f3d2`, A sets `DS4_HY41_GATE_OUT=0`.

| Run | Prefill A | Prefill B | Decode A | Decode B |
|---|---:|---:|---:|---:|
| AB | 1125.22 | 1145.71 | 17.890 | 17.875 |
| BA | 1117.06 | 1137.01 | 17.900 | 17.863 |
| AB | 1124.76 | 1146.66 | 17.855 | 17.898 |

Median prefill +1.86%, appends +1.59%, plain decode −0.08%, steady decode +0.03%. Clocks 2,184–2,190 MHz, peak 62.74 °C, minimum available 11.46 GiB, full PSI 0.00%. `gate_output` in `tests/test_hy4_cuda` compares a 65-row projection with the two-stage result, including reuse of the original input. All measured frontier logits, IDs and cycles matched.

In the next trace 42 gate calls took 48.92 ms (−33.8%) and the 41 MMQ consumers took 105.34 ms (previously 108.70).

## Cold input and first response

At `42816eff`, 213.05 ms of the 1,856.63 ms cold 2K range preceded the embed kernel. That interval includes lazy graph setup. Another 98.16 ms preceded the first Engram unpack. The BF16 embedding sits in a separate host mapping. Gathering 6,144-byte rows synchronously exposed serial file faults.

On the same machine a host-only replay used the release tokenizer and the first 8,192 corpus IDs, evicting just the embedding file before each run. The first 2,048 IDs touched 901 distinct rows. The gather incurred 646 major faults, 154.72–182.41 ms. Issuing page-aligned Linux `MADV_WILLNEED` for just the selected rows before copying took 5.60–5.66 ms including hints, with no major faults and identical bytes. This does not prefetch Engram or pin embeddings. Tiny batches below 64 skip the syscalls.

Binary `de252349b0b6`, A sets `DS4_HY41_EMBED_READAHEAD=0`.

| Run | Prefill A | Prefill B | First 2K A | First 2K B | Decode A | Decode B |
|---|---:|---:|---:|---:|---:|---:|
| AB | 1146.55 | 1204.09 | 1100.78 | 1212.20 | 17.865 | 17.765 |
| BA | 1144.18 | 1204.54 | 1104.12 | 1213.65 | 17.763 | 17.863 |

Prefill +5.15%, first 2K +10.02%, appends +3.60%. Plain decode 17.814 both ways. All logits, IDs and cycles matched. Peak 62.36 °C, clocks 2,184–2,190 MHz, minimum available 11.70 GiB, full PSI 0.00%.

### HTTP

Fresh `44d51c92b1d2` servers, one continuous bank with serial requests, 16,384 configured context, 2K chunks, automatic prefix reuse, empty 2 GiB disk KV and Q8_0 DFly2.1 depth two. Local streaming chat, temperature zero, reasoning off. Measure from request send to the first nonempty content delta. This excludes server startup and includes queueing, rendering, sampling and streaming. The benchmark CSV's first decode step measures a different interval.

Cold prompt SHA-256 `60f77547915c59871dc1cb859e7d4ef2763c5338a4f80ab771adb0eb0c6665b1` (request body). It asks for 6 × 7 following the first 6,800 characters of the corpus. Repeat it, append the answer and ask to add five, then ask two unrelated geography questions.

| Request | Input / reused | Answer | A ms (AB, BA) | B ms (AB, BA) |
|---|---:|---|---:|---:|
| Cold | 2238 / 0 | 42 | 2301.8, 2287.7 | 2097.7, 2091.2 |
| Resend | 2238 / 2237 | 42 | 70.8, 70.7 | 70.0, 70.8 |
| Follow-up | 2261 / 2239 | 47 | 191.4, 187.5 | 187.1, 189.2 |
| New prompt | 33 / 0 | Paris | 223.3, 216.9 | 216.5, 219.5 |
| Korean | 44 / 0 | 서울 | 237.4, 235.5 | 233.1, 241.8 |

Cold median 2,294.73 → 2,094.44 ms (−8.7%). The other requests add fewer than 64 rows and serve as controls. Request hashes, content, usage and cached counts agreed. Peak 59.74 °C, minimum available 10.12 GiB, full PSI 0.00%.

The retained 2K trace took 1,692.72 ms. The gap before embed fell to 45.41 ms. The first Engram gap remained 99.63 ms.

## Single-row hyper-connections

At `e7e26618`, plain decode took 54.07 ms of kernels per token in a 2K/12 trace. Aligned Q8 GEMV accounted for 23.74 ms, HSS4 for 15.78, K/V heads for 2.94, F32 GEMV for 1.85 and residuals for 0.58. The output projection and gate total 3.898 GB of the released weights per token (30 windows, 11 Q8 sparse and one BF16 sparse layer). Their read floor alone is 16.24 ms at 240 GB/s. We kept those weights and the 5.125 BPW expert residuals.

- At one row the isolated HSS4 layer's 72.75 MB gives a 0.303 ms read floor. NCU measured 281 and 138 µs for gate/up and down. A direct warp lookup feeding MMA registers skipped grouping and shared operand tiles, but took 0.593–0.638 ms across 256, 384 and 512 threads. A 16-column consumer overlapped the baseline (0.399–0.415 vs 0.400–0.427 ms). All matched the original output. Keep the tiled implementation.
- The 84 iHC mixes read 33.03 MB of F32 coefficients, a 0.138 ms floor. A single block of eight warps per mix left 47 SMs idle. NCU confirmed one block per grid and 44 registers per thread. Replaying the 84 projections on separate synthetic matrices, the warp GEMV took 19.82–20.08 µs each. A dynamic 256-thread GEMV needed 23.06–23.33, a fixed unrolled block per output took 4.70–4.71. Splitting each stream's independent residual into 12 blocks took 1.54–1.78 µs vs 3.24–3.86. The wide fused kernel cost 47–48 µs vs about 33 for the old split sequence.

`ds4_gpu_hy4_mix` uses an unrolled F32 dot and a block reduction on one Hy4.1 row. The BF16 residual boundary stays in place. No new buffers. In a retained 2K/24 trace the 84 mixes took 416 µs per token and residuals 171 µs, previously about 1,720 and 577. `hc_row` checks the four streams with and without a residual and all eight outputs against FP64.

### Fixed text

The `hy4_quality` harness consumed 1,024 tokens then 129 teacher tokens from each of `speed-bench/promessi_sposi.txt`, `docs/architecture/runtime.md` and `crates/ds4-core/src/hy4/engram.rs` at `e7e26618` with the release tokenizer and no added specials. Compare next-token predictions after positions 1024–1152 inclusive. The existing `DS4_LING3VL_NO_F32_VEC=1` switches the single-row F32 path to the block reduction and supplies a host-local reference. This is a 387-position arithmetic check.

| Path | NLL | Mean absolute paired NLL difference | Top-1 changes | Correct next tokens |
|---|---:|---:|---:|---:|
| Old | 1.81528 | — | — | 249 |
| Existing switch | 1.82990 | 0.07686 | 14 | 252 |
| New iHC | 1.81706 | 0.06912 | 6 | 249 |

### Throughput

Binary `4836bb332427`, same four frontiers, **64** greedy tokens each. A sets `DS4_HY41_HC_ROW=0`.

| Run | Prefill A | Prefill B | Decode A | Decode B |
|---|---:|---:|---:|---:|
| AB | 1207.94 | 1199.78 | 18.005 | 18.170 |
| BA | 1202.23 | 1202.79 | 18.010 | 18.575 |

Median plain decode +2.03%, prefill −0.32% with mixed signs. The generation prefixes matched for 12, 19, 10 and 20 tokens respectively before diverging with the changed reduction. All prefill logits matched. The two B runs generated identical IDs to each other but differed by 2.2% in rate. Busy clocks 2,184–2,190 MHz, peak 65.04 °C, minimum available 11.62 GiB, full PSI 0.00%. The variation is unresolved. Both pairs improved.

A separate fresh pair timed only `ds4_bridge_eval` in the teacher harness with a monotonic clock. All 387 input IDs were checked in order. Rates rose 18.29 → 18.86 tok/s (+3.10%). By sequence, 18.19 → 18.73, 18.34 → 18.91 and 18.35 → 18.94. Both NLL and top-1 results reproduced.

## Narrow RMSNorm

At `ea3770ae` a 2K prompt followed by 24 tokens spent 40.13 ms in 5,352 rounded RMS norms. In a second 2K trace with 36 tokens and Q8_0 DFly2.1 depth two, 6,221 norms took 47.50 ms across 25 trials. Both paths frequently normalize one to four rows. The 3,072-wide single-row case moves just 36 KiB of useful data, 0.15 µs at 240 GB/s, but has only one block to hide latency.

`small_norm` holds each thread's inputs across the reduction and uses warp shuffles for the last five steps. The 256-way sum, epsilon and BF16 rounding stay in place. On isolated synthetic inputs, NCU reported 15.14 → 9.79 µs at width 3,072 (18 → 40 registers) and 7.68 → 5.98 at 1,024 (18 → 24). CUDA events gave these medians over five samples.

| Width | One row, µs | Three rows, µs |
|---|---:|---:|
| 3,072 | 5.55 → 3.43 | 5.60 → 3.46 |
| 1,024 | 2.73 → 1.94 | 2.77 → 2.01 |

In the next plain trace the new kernel took 15.58 ms for 2,532 launches in 12 tokens. The other widths took 0.28 ms. Together 1.32 ms/token, down from 1.67. `narrow_norm` in `tests/test_hy4_cuda` checks in-place output against the old kernel at one, three and four rows.

### Two successive decode changes

One binary `d386902eb87d`, 2K–8K, 64 tokens per frontier. Run A, B, C, C, B, A for plain then DFly2.1 depth two. A disables both changes, B enables just RMSNorm, C also enables the head tile below. Compare B against A with head tiles fixed. A sets `DS4_HY41_NORM=0`. The small-row path is inactive for these prefill widths.

| Run | Prefill A | Prefill B | Decode A | Decode B |
|---|---:|---:|---:|---:|
| Plain AB | 1207.42 | 1210.04 | 18.515 | 18.683 |
| Plain BA | 1207.07 | 1203.63 | 18.553 | 18.685 |
| DFly AB | 1209.59 | 1210.29 | 17.968 | 18.030 |
| DFly BA | 1208.95 | 1207.06 | 17.943 | 17.980 |

Median decode +0.81% plain and +0.28% drafted. Prefill −0.03% and −0.05%. Frontier logits, IDs and cycles all matched. The drafted runs needed 173 trials for 256 tokens (109 singles, 45 doubles, 19 triples). Low acceptance here makes drafting slower than plain. Across all 12 runs, busy clocks 2,184–2,190 MHz, peak 67.10 °C, at least 10.34 GiB available, full PSI 0.00%.

## Per-head K/V projections

With the narrow norms active, the 84 Q8 projections took 37.06 ms over 12 plain tokens (3.09 ms/token). The 561.51 MB of weights alone require 2.34 ms per pass at 240 GB/s. In a 64-head replay of the two matrices NCU reported 81.53/73.15% L1/TEX throughput at one row (40 registers), 87.20/72.86% at three (60).

`head_q8` stages 32 output rows on GB10 for Hy4.1 Q8 at one to four input rows. This halves the stage from 34,816 to 17,408 bytes at K=512 and gives eight warps four dots each. Unroll the block loop by two. No extra copy or change to FMA order. Cycling separate synthetic weights over 30 layers with 64 heads and 12 with 32 heads took 2.962 → 2.692 ms at one row and 3.291 → 3.054 at three (five-sample medians). Compiling both input widths separately took 2.639 and 3.082 ms and doubled the variants. Keep the dynamic input width.

`q8_heads` compares the result against FP64 for one, three, four and 16 rows. Compare C against B with RMSNorm fixed. B sets `DS4_HY41_HEAD_TILE=0`.

| Run | Prefill B | Prefill C | Decode B | Decode C |
|---|---:|---:|---:|---:|
| Plain BC | 1210.04 | 1203.99 | 18.683 | 18.830 |
| Plain CB | 1203.63 | 1202.07 | 18.685 | 18.835 |
| DFly BC | 1210.29 | 1204.26 | 18.030 | 18.030 |
| DFly CB | 1207.06 | 1205.08 | 17.980 | 18.063 |

Plain decode +0.80% (+0.79%, +0.80%). DFly2.1 +0.23% (tie, +0.46%), too close to claim a separate drafted gain. All outputs and cycle records matched. Prefill −0.32% and −0.33%. The comparison runs the same wide kernels in the same binary. Neither variant reaches the tile switch on 2,048 rows. Clocks averaged 2,188 MHz busy throughout, no pressure. The small prefill spread is unresolved.

With both changes the 2K/36 drafted trace took 78.61 ms for 2,100 head projections, previously 83.95. The 5,921 narrow norms took 36.47 ms. Use Nsight Systems with CUDA graph node tracing for attribution. Timing with tracing off is in the tables.

## DFly2.1 confidence

At `781ae017`, the 2K/36 trace had 25 trials, 47 proposals and 11 matches. In 20 interior full steps, proposal kernels took 6.21 ms and target kernels 67.04 ms. HSS4 alone took 31.30 ms. Their wall intervals averaged 7.66 and 79.40 ms with node tracing enabled. An additional row of 16 experts per layer can add up to 2.98 GB before reuse, 12.4 ms at 240 GB/s.

With tracing off and 128 outputs per frontier from 2K to 8K, fixed depth one ran at 21.08 tok/s, 339 trials, 72.72 ms/trial. Fixed depth two ran at 19.38 tok/s, 322 trials, 82.37 ms/trial. Different generated texts and shared experts make this a workload comparison. The 9.65 ms difference is an estimate.

### Calibration

A diagnostic link wrapper captured normed draft hidden rows, raw rank-128 corrections and corrected logits. It matched 637 proposals to the step and output records, checking the IDs of every accepted prefix. Among 317 full depth-two steps, 145 second slots scored below 0.2 under the released BF16 confidence head. Just four of those 145 reached the output. A threshold of 0.30 on either score would have removed 0.98 target rows per full trial and lost 18 of 505 emitted tokens at the recorded positions. A top-two logit gap below three would have removed 1.25 rows and lowered emissions from 1.59 to 1.44 per full trial. These replays ignore changed future positions. They select a candidate only.

`hy4::confidence` computes the sigmoid of the learned projection over the two vectors plus its F32 bias. The score shares the token ID's readback. `draft_confidence` checks both vectors, bias and retention of the last vocabulary ID. For the Q8_0 sidecar configured at depth two, stop before the first proposal below 0.30. Always verify the initiating token and the retained prefix with the request sampler. The drafter writes only sparse layers 25, 29, 33, 37 and 41. These use full-context slots, skip the index update and cannot evict a window row. The target overwrites each slot before it enters the history. Its verified width controls the seed, proposal count and committed frontier.

### Live trials

Binary `7c876bb18e9b`, 128 tokens per frontier. Fixed A sets `DS4_HY41_CONFIDENCE=0`. The reverse pair starts cold at 10,240 tokens, then adds 2,048 per frontier. Those positions were held out of the threshold decision.

| Frontiers, order | Mode | Prefill | Decode mean (range) | Trials | Tokens/trial | ms/trial |
|---|---|---:|---:|---:|---:|---:|
| 2K–8K AB | Fixed | 1212.39 | 19.44 (18.31–21.50) | 322 | 1.590 | 82.10 |
| 2K–8K AB | Adaptive | 1200.32 | 22.77 (18.70–29.80) | 319 | 1.605 | 72.71 |
| 10K–16K BA | Fixed | 1203.28 | 18.70 (16.82–20.52) | 336 | 1.524 | 82.01 |
| 10K–16K BA | Adaptive | 1205.86 | 21.04 (19.77–23.14) | 345 | 1.484 | 70.84 |

Decode +17.13% and +12.47%. Prefill −1.00% and +0.21%, same code path and identical logits. At the new widths the generated sequences shared 21, 19, 10, 16, 5, 128, 16 and 72 tokens respectively. Acceptance and text changed. The 29.80 tok/s point at 6K is especially sensitive to that. Clocks 2,184–2,190 MHz, peak 68.66 °C, at least 10.48 GiB available and full PSI 0.00%.

At 2K/36 the new trace offered 22 drafts (12 matches) across 24 trials. Eleven verified only the initiating token, four verified two rows and nine verified three. The 36 confidence kernels totaled 0.14 ms. HSS4 time per trial fell from 30.57 to 23.40 ms. The generated texts differ.

### Fixed-input verify

The same 387 teacher positions as the iHC check, now stepping the drafter with each teacher token and committing just that token. Reference noise comes from switching the existing fixed draft depth from two to one.

| Path | NLL | Mean absolute paired NLL difference | Top-1 changes | Correct next tokens |
|---|---:|---:|---:|---:|
| Fixed two | 1.82291 | — | — | 249 |
| Fixed one | 1.80762 | 0.07696 | 10 | 250 |
| Adaptive two | 1.79660 | 0.07406 | 10 | 253 |

Paired distance and top-1 changes are within that control. This small set establishes no general quality improvement.

An independent pair measured trial through commit with a monotonic clock. Verify time averaged 82.22 → 77.29 ms per teacher step (−5.99%) on the identical 387 inputs. By document, 82.68 → 68.43, 82.13 → 81.29 and 81.85 → 82.16 ms. Most of the gain came from prose. The technical and Rust inputs often used all three target rows. There were 414 matching proposals of 771 offered at fixed depth and 409 of 591 adaptive. The NLL and top-1 measurements reproduced.

## First image and repeat vision reads

In a traced server at `e7b9245f` the first 448 × 320 still took 1,412 ms to the first content delta. Of the 915 ms before text embedding only 21 ms were GPU kernels. Replaying the 0.87 GiB mapped projector with 8 MiB host copies showed 908–920 ms cold. The existing GB10 Linux `ds4_gpu_l32_prefetch` helper queues 128 KiB windows on first use. That replay took 210 ms including the hints.

Combining those hints with per-frame page drops was a poor trade. The first HTTP image took 862 instead of 1,502 ms but four green frames took 1,332 instead of 1,084. In a second host replay, dropping the mapping's page table entries caused 14,254 minor faults on the next pass with hints (74 ms) versus 7,131 without (43 ms). Leaving it mapped gave 32–33 ms and zero faults either way. The retained path leaves clean file-backed pages reclaimable, does no extra device allocation and keeps layer staging. Linux may reclaim up to 0.87 GiB of projector cache. Text does no read ahead on this file.

### HTTP comparison

Regular server `117fc1193e19`, [HTTP setup](#http) including the five text requests, then 14 visual prompts and fresh arithmetic. Each comparison uses two fresh processes per side, increasing then decreasing the enabled set. All times below are milliseconds to the first nonempty streaming delta. The pairs are listed in run order within each setting. The changes accumulate in this order.

| Setting | Added operation | Switch to turn it off |
|---|---|---|
| A | Original media execution | |
| B | First-use hints and retain clean mapping | `DS4_HY41_VISION_READAHEAD=0` |
| C | Large-frame tiled attention | `DS4_HY41_VISION_FLASH=0` |
| D | Consecutive equal video frames | `DS4_HY41_REPEAT_FRAME=0` |
| E | Covered media prefix | `DS4_HY41_MEDIA_REUSE=0` |

The sequence asks for the dominant color of 448 × 320 red, red again, blue, 1,024² gold and purple PNGs, then the color of a green MP4, temporal order in a red-to-blue MP4 and the colors of the red and blue stills together. Both clips have four 320 × 224 frames at 2 fps. Then use [the checked-in images](../../../../tests/fixtures/qwen-images/README.md) to ask for the failed count, the changed failed count, invoice total twice, tax as a follow-up and the planet. A final text request asks for 8 + 9.

A separate diagnostic link captured every projected plane and 120,832 finite logits per prompt. The hinted dense run matched all 14 original dense logits and planes. These captures and profiles are excluded from the HTTP latency pairs.

| Request | A ms | B ms | Median change |
|---|---:|---:|---:|
| Text, 2,238 tokens | 2105.5, 2112.1 | 2106.8, 2100.9 | -0.2% |
| First red | 1376.1, 1459.2 | 794.0, 827.3 | -42.8% |
| Red resend | 264.9, 245.0 | 242.7, 242.1 | -4.9% |
| Blue | 563.1, 564.9 | 553.6, 549.7 | -2.2% |
| Red → blue MP4 | 969.4, 957.0 | 894.5, 911.2 | -6.3% |
| Invoice | 2768.6, 2739.3 | 2721.2, 2738.4 | -0.9% |
| Final text | 215.0, 215.7 | 213.7, 213.8 | -0.7% |

## Large-frame attention

On a 1,024² image the original SigLIP2 path spent 611 ms in GPU kernels before text embedding, including 201 ms in 216 softmax launches. Both the dense path and Ling-3.2's tiled kernel accept one 16-head, 72-channel segment with interleaved QKV. Reuse the latter's BF16 pack and online attention on GB10. The 4,304-wide F32 FFN scratch can already hold all 3 × 1,152 BF16 elements per patch.

An isolated replay of one 4,096-patch segment with synthetic BF16 values widened to F32 measured 17.23 → 1.83 ms per layer by CUDA events. The QK and PV products alone cost at least 0.72 ms at 107.8 TFLOP/s. NCU put one dense softmax stripe at 897 µs, 16% SM throughput. The full fused attention kernel used 170 registers, 54% SM throughput and 12% occupancy. Its output differs because it rounds the online probability tiles and changes the reduction order. Relative RMS against dense was 0.00311. `visual_attention` in `tests/test_hy4_cuda` exercises a 1,040-patch tail against dense.

### Image logits

Compare all first-token distributions on the same 14 prompts. The existing 2,048 → 128 row prefill change gives the noise control. An unrestricted flash trial retained every top choice but shifted the temporal question and the two-image prompt more than the control. Those 280- and 560-patch frames saved just 0.074 and 0.24 ms per layer. Keep dense attention below 1,024 patches.

| Variant | Mean KL from dense | Maximum KL | Top-1 changes |
|---|---:|---:|---:|
| Prefill control | 0.008061 | 0.080702 | 0 |
| Flash at all widths | 0.024259 | 0.179149 | 0 |
| Flash from 1,024 patches | 0.000000635 | 0.00000762 | 0 |

Most prompts strongly favor one token. This is a focused regression gate. The separate encoder trace for the 6,144-patch invoice fell from 1,390 to 430 ms with the retained media changes.

| Request | B ms | C ms | Median change |
|---|---:|---:|---:|
| Text, 2,238 tokens | 2106.8, 2100.9 | 2111.7, 2099.2 | +0.1% |
| Gold | 1728.9, 1737.9 | 1321.8, 1287.5 | -24.7% |
| Purple | 1652.4, 1670.3 | 1247.6, 1235.8 | -25.3% |
| Screen | 1336.4, 1324.8 | 1109.4, 1120.6 | -16.2% |
| Changed screen | 1330.3, 1326.4 | 1104.9, 1113.9 | -16.5% |
| Invoice | 2721.2, 2738.4 | 1775.6, 1767.6 | -35.1% |
| Earth | 704.0, 711.1 | 682.2, 693.7 | -2.8% |
| Final text | 213.7, 213.8 | 215.7, 215.5 | +0.9% |

## Repeated frames

SigLIP encodes one frame independently. In the dense profile four green frames took 657 ms before text embedding but had only 40 ms of kernels. A frame still stages the whole tower even when the immediately preceding RGB bytes match. Compare the decoded RGB slices, then copy already projected rows on a match. This compares within one video, retains every frame, newline and position and allocates no additional buffer. Distinct frames still pay for the byte comparison, which can scan the full frame if only the last pixel differs.

`repeat_keeps_frame_rows` in `hy4/media.rs` changes the last byte of a 32² frame in the sequence A A B B A. Three calls yield the five original feature planes. Instrumentation showed four → one encoder calls for green and four → two for the changing clip. All projected rows and prompt logits matched the corresponding path without reuse. This gain requires adjacent byte-identical decoded frames.

| Request | C ms | D ms | Median change |
|---|---:|---:|---:|
| Text, 2,238 tokens | 2111.7, 2099.2 | 2099.8, 2099.3 | -0.3% |
| Green MP4 | 1019.7, 1021.5 | 826.6, 823.6 | -19.2% |
| Red → blue MP4 | 893.9, 904.3 | 759.0, 756.6 | -15.7% |
| Two stills | 741.5, 735.1 | 725.1, 731.9 | -1.3% |
| Final text | 215.7, 215.5 | 215.5, 217.6 | +0.4% |

## Covered visual prefixes

The existing Hy4 media identity hashes span positions, geometry, token kind and every RGB byte. The native prompt sync also checks the live common prefix and window coverage. These checks used to run after encoding all frames. For the invoice resend the large-frame kernel still took 461 ms to project the same pixels before a 55 ms sync.

Hy4.1 first passes validated geometry with null feature pointers when the history is long enough. If the usable prefix does not include the end of the final visual, native returns a miss before it changes the frontier. Rust supplies the features and retries. This uses the existing KV. No pixel or feature cache survives the request.

The encoder ran zero times for the repeated red image, repeated invoice and tax follow-up. The changed screen returned a miss, ran the encoder, and changed the answer from 3 to 9. The same held for red to blue. The covered requests' logits matched full encoding. The serial media lane still reported zero cached tokens in HTTP usage. The encoder call counts and sync traces establish reuse here.

| Request | D ms | E ms | Median change |
|---|---:|---:|---:|
| Text, 2,238 tokens | 2099.8, 2099.3 | 2097.7, 2100.7 | -0.0% |
| Red resend | 247.1, 239.0 | 147.1, 145.7 | -39.8% |
| Blue | 545.9, 549.0 | 556.6, 577.4 | +3.6% |
| Changed screen | 1102.7, 1111.0 | 1109.4, 1108.3 | +0.2% |
| Invoice | 1798.2, 1772.6 | 1774.2, 1783.8 | -0.4% |
| Invoice resend | 551.9, 565.2 | 147.5, 147.9 | -73.6% |
| Tax follow-up | 683.4, 694.1 | 284.1, 285.7 | -58.6% |
| Final text | 215.5, 217.6 | 213.7, 217.0 | -0.6% |

To check cache identity, send `screen.png` then `screen-changed.png` with “How many tasks Failed? Answer only the number.” Then send `document.png` twice with “What is the invoice total, including tax? Answer only the amount including the currency symbol.” Append the assistant answer and ask “How much was the tax? Answer only the amount including the currency symbol.” Each image precedes the question. Expect 3, 9, $385.00, $385.00 and $35.00. The final arithmetic control returned 17.

All 200 requests matched by body hash, content and token usage across the ten processes. Busy clocks 2177–2190 MHz, peak 68.57 °C, at least 7.79 GiB available and full PSI 0.00%. The two-run ranges include scheduler and file-cache variation.

| Selected first deltas, ms | A median | E median | Reduction |
|---|---:|---:|---:|
| First red | 1417.7 | 801.6 | 43.5% |
| Green MP4 | 1083.0 | 813.1 | 24.9% |
| Red → blue MP4 | 963.2 | 761.8 | 20.9% |
| Screen | 1347.1 | 1107.4 | 17.8% |
| Invoice | 2754.0 | 1779.0 | 35.4% |
| Invoice resend | 1534.4 | 147.7 | 90.4% |
| Tax follow-up | 1673.1 | 284.9 | 83.0% |

On a changed blue image immediately after a hit, E cost 20 ms more than D (+3.6%, both pairs slower) and 3 ms more than A. The separate diagnostic trace timed every probe miss below 0.01 ms. The source of the extra time remains unresolved. The larger changed screenshot was within 0.2% of D. Keep the probe for the repeated-image and follow-up savings.

## Serving checks

Run `./ds4 --cuda -m "$model" --serving-check --ctx 4096 --prompt-file "$prompt"` with and without `--mtp "$model/common/dfly21-q8_0.gguf" --mtp-draft 2`. The prompt uses the first 2,990 unformatted tokens of the same corpus, decoded with the release tokenizer, then rendered by the CLI (3,016 tokens, split at 2,048). CLI SHA-256 `5be3d9cd0e60`, same code as `2b5ecfd3`.

- With drafting, 11 items passed. Replay checked 16 greedy and eight sampled positions (temperature 0.8), accepted up to three tokens per step, matched the one-row streams, and passed prefix, stop and snapshot checks. Without drafting, all ten applicable items passed.
- Both runs kept 2,048 rows for prefix and rewind and 3,032 for continuation. The latter had one near tie in 17 rows (winning margin 0.052, measured allowance 0.908). Disk and snapshot restores matched all 17. Warm, forked, partial, disk-restored and concurrent banks matched every token.
- Busy clocks 2,177–2,190 MHz. Minimum available 8.50 GiB drafted and 11.51 GiB plain, full PSI 0.00%. The HTTP server still reports `mtp_unverified`, 8,192 qualified context and 1,439 qualified prompt tokens. Its visual lane reports cold even for live media reuse. No change to declarations or context limits. The [1M retrieval and 50,159-position evaluation](hy41-flash-gb10.md) remain measurements of the original port.

In a separate regular HTTP server using the same 16K settings, a 96-token story at temperature 0.8, seed 42, recorded 99 drafts and 33 hits. A greedy streamed `get_weather` call carried `{"city":"Seoul"}` and finished with `tool_calls`. Feeding back a synthetic tool result returned “22°C, sunny” and reused 217 of 241 prompt tokens. No external tool was invoked. Minimum available 10.21 GiB, busy clocks 2,184–2,190 MHz and full PSI 0.00%.

## Chunk size

Try larger prefill chunks only when the prompt is long and memory permits. The 512 experts see an average of 64 routed pairs per expert at 2K and 128 at 4K. Measure the whole graph, including the change in attention width. Use a fresh plain process for a cold 16,384-token prompt and 16 greedy outputs (`--ctx-start 16384 --ctx-max 16384 --gen-tokens 16`). The first pass used binary `7c876bb18e9b`, the reverse pass used `77f0d9fefdac`. One additional 4K launch lost its telemetry supervisor and was excluded. The two passes matched each other's logits and generated IDs at each shared width.

| Order | `DS4_HY4_PREFILL_CHUNK` | Prefill tok/s | Decode tok/s | Minimum available GiB |
|---|---:|---:|---:|---:|
| Forward | 2,048 | 1,242.67 | 17.53 | 11.63 |
| Forward | 4,096 | 1,349.49 | 17.35 | 9.72 |
| Forward | 8,192 | 1,313.10 | 17.65 | 5.86 |
| Reverse | 4,096 | 1,347.74 | 17.53 | 9.57 |
| Reverse | 2,048 | 1,242.74 | 17.46 | 11.71 |

Moving from 2,048 to 4,096 gave +8.52% prefill over the two pairs and left 2.03 GiB less available on average. The single 8,192 run was slower than 4,096. Its full PSI reached 0.18% and busy clocks dipped to 2,177 MHz. This is a sizing experiment. Short outputs do not establish decode rates. The top token stayed 39094. KL from 2,048 was 0.008172 at 4,096 and 0.003021 at 8,192, and the generated streams changed. The initial campaign retained 2,048. These runs alone establish neither 1M nor banked quality.

### Fitting the single-user default

On top of `6ad42ae0`, Hy4.1 starts at 4,096 rows. `hy4_sync_input` processes the smaller of the cap and the pending suffix. The server also limits scheduler work. An active decode can use the smaller live chunk. `quote_native_rows` tries one bank for automatic width and honors an explicit bank count before shrinking the chunk. The regression `hy41_fits_chunk_before_banks` exercises a one-byte shortfall, context clipping and override precedence.

With one bank at 16,384 context, Q8_0 DFly2.1 depth two and disk KV enabled, the same 7,987-token HTTP input took 6.437 s to first content at 2K and 6.019 s at 4K. The next two requests computed one and 22 new tokens. All 20 request hashes, answers, token counts and cache counts matched across the two processes. The first image took 0.817 and 4.038 s respectively. Allocating a second 4K workspace for media left 5.09 GiB available and full PSI avg10 peaked at 17.79%. The 2K run left 8.77 GiB. These are individual samples.

On the same build (server `ce2ce6a29916`, CLI `2a887eabe804`), `--serving-check` at 8,192 context with a 5,126-token prompt split at 4,096 and depth two passed all 11 items. Continuation agreed on 16/17 top tokens with one near tie. Snapshot, disk, both banks and greedy and sampled target replay passed. Minimum available was 5.01 GiB. Busy clocks across these checks held 2,177–2,190 MHz.

## Release checks

- `make CUDA_ARCH=sm_121 gate-hy4` passed CUDA arithmetic, eight host tests and nine grouped-output tests. With `HY4_MODEL_PATH` set, the three ignored Hy4 tests also passed for SSD gathers, both drafter layouts and vision, and the two body inventories.
- `make ci-lint` passed with existing warnings. The first workspace invocation inherited the `CUDA_ARCH` make override. Two scout tests rejected automatic replay with unreviewed environment controls. With that override removed, `env -u LD_LIBRARY_PATH make ci-rust` passed 2,315 tests, zero failures, 60 ignored. The replay guard is unchanged.
- `cargo run --locked -q -p ds4-core --example serving_docs` reproduced the capability matrix. All four CSVs have 32 frontiers, each with 2,048 prompt tokens, 128 emitted tokens and a finite 120,832-way distribution. Each cycle log accounts for all 128 tokens.

## One workspace for text and media

At `da480a66`, a 4,096-row workspace costs 3.55 GiB in the server quote. Allocating a second copy on the first image reduced free memory by about 3 GiB. The scheduler drains live banks before fallback. Reuse bank zero's temporary buffers for at most one serial graph with the same engine, context and cap. Each graph keeps its KV, draft seeds, verify storage and host logits. The last graph frees the shared buffers. Other contexts and prewarm sessions still allocate independently. `hy41_fits_chunk_before_banks` checks that media adds one bank of state.

Fresh one-bank servers at 16K context, automatic prefix reuse, 2 GiB disk cache, Q8_0 DFly2.1 depth two, 4K cap and the 7,987-token input above. The first five text requests precede the 14 image and video requests from the [media checks](#http-comparison). Finish with a fresh text request. Times below are to first content, in seconds. Each row lists both runs in order.

| Server SHA-256 prefix | First text | First image | Sum over 14 media inputs | Minimum available GiB | Peak full PSI avg10 |
|---|---|---|---|---|---|
| Separate `ce2ce6a29916` | 6.019, 5.952 | 4.038, 0.844 | 17.060, 11.534 | 5.09, 4.81 | 17.79%, 0% |
| Shared `d214a176f9a2` | 5.942, 5.959 | 0.771, 0.785 | 11.458, 11.422 | 8.08, 8.34 | 0%, 0% |

All 20 request hashes, responses, usage and cache counts matched. Busy SM clocks were 2,177–2,190 MHz. The first run stalled under memory pressure. The repeat did not, so the repeatable benefit is the free memory. No kernel arithmetic changed.

## Reusing attention storage in the FFN

On top of `138ebc32`, Hy4.1 reuses three dead attention buffers per graph. The attention gate can reuse the absorbed query after V projection. Dense and shared FFNs need at most 13,824 floats per row. HSS4 needs 24,576 half values, so either fits in the 16,384-float Q buffer. The gate and up projections fit in the two 32,768-float attention buffers. The Q8 verify head still sees its original 24,576-float capacity. MXQ's F32 intermediate does not fit. It retains separate allocations.

This saves 90,112 floats per row, or 1.375 GiB at 4K. The 4K scratch quote fell from 3.55 to 2.18 GiB. In the same 20-request test, `cb878fac6a37` matched both shared runs on every response and cache count. First text took 5.944 s, first image 0.781 s and all media 11.415 s. Minimum available rose to 9.50 GiB. Busy clocks were 2,184–2,190 MHz and full PSI was zero. This changes storage only.

The synthetic 118 GiB case in `hy41_fits_chunk_before_banks` went from a 2K quote to 4K. A real 1M boot with Q8 copies still refused its first 7,987-token request after opening at 2K. Without the copies, a 4K server passed the first request, repeat, continuation and two fresh prompts with 8.40 GiB available at minimum. Both used Q8_0 DFly2.1 depth two and a 2 GiB disk cache. A quote alone cannot qualify the configuration.

## Fitting native history

A 1,048,576-context server priced 102.29 GiB of weights including 377 aligned Q8 copies. After open it cut the cap to 2,048. The first 7,987-token request still returned HTTP 503. The ready sample showed 13.23 GiB available on the host and 12.53 GiB from CUDA. The host quote for history, workspace and the 4 GiB floor was 13.47 GiB. On this integrated GPU `ds4_gpu_mem_observe` used the larger reading. Neither the watchdog nor the OOM killer stopped that run.

Omitting every copy restored service but lost the aligned wide projections. In an Nsight Systems capture of one 65,536-token prefill at `138ebc32` (performance binary `f656525ddcb3`, 4K cap), `dense_q8_d2r_kernel` took 6.110 s of 49.526 s. The five grid sizes accounted for 2,720 launches, 170 per chunk. Keep copies for these projections only when the full set is too expensive. On this artifact they use 2.918 GiB, down from 5.758. The raw MMQ blocks stay resident in all modes. Narrow rows without a copy use the existing raw kernel.

A local serial boot can select this layout once before the weight upload. For the full-copy quote, compare bytes left above the requested floor with the GB10 startup cost. With weights subtracted from the drop in host availability between launch and readiness, this ranged from 1.97 to 3.92 GiB across the six single-history runs. The 4 GiB comparison selects the layout. It does not increase the admission floor. Reprice the selected weights and leave the server's normal fit and request checks active. Explicit layout choices win. `hy41_serial_q8_budget` tests the threshold and `hy41_prices_q8_copies` prices both inventories against the native counts.

### Repeated requests with 1M allocated

Fresh one-history HTTP servers. Each processed 20 growing prefixes of the same novel through 65,536 tokens, with no disk cache. Append 1K, 2K, 5K, 4K, 4K four times. Request one greedy token per turn, then 128 on turn 20. The next prompt can also reuse that last token if it matches the novel. Divide total newly computed tokens by summed prefill seconds derived from reported rates. The 4K column includes just the eight 4K appends. Single runs per cell, Q8_0 DFly2.1 at depth two, no guard trips.

| Q8 copies | Cap | New tokens | Overall tok/s | 4K appends tok/s | Last decode tok/s | Min host GiB | Peak full PSI avg10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 2K | 65,521 | 1,112.8 | 1,138.0 | 19.6 | 9.53 | 0% |
| None | 4K | 65,522 | 1,173.9 | 1,225.2 | 20.7 | 8.30 | 0% |
| Prefill | 4K | 65,521 | 1,214.7 | 1,272.3 | 19.6 | 5.09 | 0.18% |
| Prefill | 2K | 65,521 | 1,160.5 | 1,189.3 | 19.7 | 6.44 | 0% |

The 4K cap gained 5.49% without copies and 4.68% with the prefill set. Retaining this set gained 4.28% at 2K and 3.48% at 4K over no copies. The 170-copy runs used server `a344411d9c0e`, the no-copy runs `cb878fac6a37`. Busy clocks held 2,177–2,190 MHz. The short and overlapping 1K and 2K steps show no consistent gain. The last decode samples vary with accepted drafts.

### Q8 layout and teacher forcing

Changing the inventory can change the reduction used for narrow rows. Compare with all copies and use the original 1M no-copy layout as the arithmetic control. Run `hy4_quality` with Q8_0 DFly2.1 depth two. The 387-position check above showed a larger signed loss shift for the prefill set. Repeat with separate text at `6ad42ae0`. Take zero-based token IDs 2048–3328 inclusive from each of the novel, the optimization playbook, `serving_host.rs` and `ds4_hy4_gpu.cuh`. Start after 1,024 prompt tokens and compare predictions at positions 1024–1279 in each excerpt.

| Positions | Copies | NLL | Mean absolute paired difference | Top-1 changes | Correct |
|---|---|---:|---:|---:|---:|
| 387 | All | 1.79660 | — | — | 253 |
| 387 | None | 1.81128 | 0.10368 | 15 | 248 |
| 387 | Prefill | 1.82578 | 0.10144 | 9 | 251 |
| 1,024 | All | 2.47113 | — | — | 614 |
| 1,024 | None | 2.47028 | 0.21364 | 56 | 612 |
| 1,024 | Prefill | 2.47097 | 0.17261 | 55 | 614 |

Paired distance and top-1 changes stayed within the control on both. The signed increase did not repeat. This tests the two layouts on short excerpts. It does not establish long-context accuracy.

## Keeping one history before shrinking the cap

At 524,288 context the text bank plus a separate idle media history cut the automatic cap to 1,024 even before engine open. Forcing the 170-copy layout admitted a 4K bank at preflight but the opened plan rejected the extra history (`quote_overflow`). Try the same cap with one serial graph first when automatic width allows it. An explicit bank count or partial lane still takes precedence. `hy41_fits_chunk_before_banks` covers both choices.

With a single serial graph and all 377 copies, `57ffd36986fb` fit 4K at 524,288 context and matched the answers from the 20-request media check. It reused 7,989 tokens on continuation and 17 on the Korean prompt. The lane reported exact reuse. Minimum host availability was 6.04 GiB and minimum sampled CUDA free was 4.90 GiB. Full PSI peaked at 1.08% and busy clocks held 2,184–2,190 MHz. This check allocates the history and exercises the modalities with short prompts.

## Long history on GB10

With one history and a 4K cap, 20 requests adding about 64K tokens took 1,212.5 tok/s near the start and 620.9 tok/s near the native limit. The workspace fits, but processing a fixed amount of new text still gets slower as the twelve IndexPool layers search more keys.

In the [64K trace](#fitting-native-history), a 4K slice ending at 8K took 2,975.51 ms. The last slice took 3,196.54 ms. Scoring grew from 19.58 to 163.11 ms and top-511 selection from 8.73 to 71.15 ms. These explain 206 ms of the 221 ms increase. The largest fixed cost, HSS4, took 14.42 s in the full prefill.

### Matched runs

Use the same release and host as above, with the fitted memory changes through `ec2700fa`. All four settings run on one build per instrument type. A disables the three new paths. B enables the score walk, C adds insertion and D adds wide selection for decode. New paths require Hy4.1 on sm_121. Start a fresh process for each setting, one at a time. Use Q8_0 DFly2.1 at depth two, full Q8 copies and the 4,096-row default.

```sh
./ds4-bench --cuda -m "$model" --mtp "$model/common/dfly21-q8_0.gguf" --mtp-draft 2 \
  --prompt-file speed-bench/promessi_sposi.txt --ctx-start 131072 --ctx-max 163840 \
  --step-incr 4096 --gen-tokens 32 --dump-frontier-logits-dir "$out" --csv "$out/bench.csv"
```

Prefill 128K once, then eight 4K appends. Save and restore the prefix outside the timers. Divide tokens by summed time per phase. Time 32 generated tokens at each of nine frontiers. Nsight Systems with CUDA and NVTX on `ds4-bench-perf` (SHA-256 prefix `1ae16e5d0ab6`) measures device time separately. The first append in this description begins after 131,072 tokens.

### Reuse IndexPool queries

On A, index scoring took 5.391 s of a 102.801 s cold prefill and 370.08 ms per 4K append. Each 1,024-group slice performs 17.18 GFLOP for 4,096 queries, 16 heads and 128 dimensions. The BF16 floor is 159 µs at 107.8 TFLOP/s. The old kernel stages each query eight times and reads each key for every four queries.

Use the GLM query walk with Hy4 head count, scales and complete-group cutoff. Each block holds 16 queries across eight 128-key tiles with two shared buffers (68 KiB). Mask every tail element in the fixed-width slice before the merge. Keep the old grid below 512 queries. At 128 rows the walk lost 25.56 → 43.77 µs. At 256 rows it barely won 46.27 → 43.99 µs. At 512 rows the same synthetic slice fell from 87.86 to 46.55 µs.

Isolated Nsight Compute, detailed set, clocks and cache uncontrolled by the profiler, one synthetic full slice at 4K. Time fell from 855.17 to 473.44 µs. L1 throughput fell from 35.19% to 14.85% of peak. Tensor utilization reached 33.8%, limited in part by eight active warps per SM. The 154-register walk did not spill. No additional global workspace. Random scores and selected groups matched on partial slices and the 1,025-row `index_top` test checks the causal edge. The shared GLM test passed.

With B the 128K score time fell to 3.007 s. The 4K appends averaged 208.19 ms for scoring. Set `DS4_HY41_INDEX_WALK=0` for the four-query grid.

Uninstrumented reverse and forward runs on `ds4-bench` (`156ea4c2f09e`). A → B, 128K prefill 1,276.31 → 1,302.16 and 1,276.32 → 1,301.87 tok/s. Appends 1,147.30 → 1,194.20 and 1,146.77 → 1,194.44. Decode 18.941 → 18.931 and 18.941 → 18.924. Frontier logits, IDs and draft cycles matched.

### Update a short list of winners

On B the sort took 2.373 s of the 100.662 s cold prefill and 164.35 ms per 4K append. A block sorted 1,535 candidates plus padding even if no group could beat the current 511th score. Isolated NCU on the initial sort took 376 µs for 4K queries at 69% L1 throughput. Reading 1,024 scores and writing 511 pairs per row already costs about 140 µs at 240 GB/s if it reaches DRAM. Later slices can avoid writes.

From 16,384 previous groups and 512 queries, compact strict improvements over the current cutoff. If none, keep the row. Up to 32, rank against the sorted row by binary search and among the newcomers by score and group ID. Shift older entries once. Above that count, fall back to stable radix sort with the row untouched. On ties, older groups win. This uses 272 extra bytes of shared storage per block. `DS4_HY41_INDEX_INSERT=0` always sorts.

In an isolated sweep at 4K rows with random synthetic keys, score and selection per layer fell from 48.39 to 42.08 ms at 65,536 groups and 200.28 to 155.25 ms at 262,144. Real keys can put more winners in a single slice. `index_top` tests an empty update, ties across slices, the 32-winner boundary, overflow and a partial final slice. The separate replay matched IDs and scores with 0, 1, 31, 32, 33, 128 and 1,024 strict improvements.

Under Nsight Systems on C, sort and insertion together took 2.278 s on cold 128K and 140.97 ms per following 4K append (−14.2%). Only the second half of the cold prompt can take the new path.

In the same reverse and forward order, B → C raised 128K prefill from 1,302.16 to 1,305.06 and 1,301.87 to 1,304.43 tok/s. Appends 1,194.20 → 1,202.45 and 1,194.44 → 1,201.73. Decode 18.931 → 18.896 and 18.924 → 18.988. Frontier logits, IDs and draft cycles matched.

### Select once for decode

The 64K trace spent 17.54 ms in `index_scores` and 17.38 ms in `index_merge` in 16 tokens. Each target step launched both kernels once per 1,024 groups per sparse layer. At 1M this can reach 6,144 launches in one step. Isolated NCU at three rows showed 15.68 µs to score a slice, then 12.19 µs at 1.58% SM throughput to sort it with three blocks. The key reads alone on twelve layers at 1M have a 3.36 ms streaming floor at 240 GB/s.

Use idle prefill scratch to hold all scores and the existing 32-part `axk2_topk_wide` histograms. Take 512 IDs, then sort just those by score. Stable ties put the smallest group ID first. Attention and draft seeds still read only the first 511. Keep the slice loop below 8,192 groups, above eight queries or if either buffer is too small. `DS4_HY41_INDEX_WIDE=0` restores the loop.

Synthetic replay of 262,144 groups, CUDA events per layer. One row took 3,738 → 895 µs and three took 5,481 → 2,614 µs. At 2,048 groups three rows slowed from 41 to 63 µs. At 4,096 they were close (82 and 80 µs). At 8,192 they took 164 and 120 µs. Selected IDs matched across random and all-tied rows at widths 1–4 and 8, including partial slices up to 262,143 groups. The CUDA fixture checks 1, 3 and 8 rows against explicit group IDs.

Nsight Systems over nine 32-token generations. C issued 85,740 score kernels and as many sorts. D issued 2,328 score kernels and 13,968 selection and ordering kernels. Average GPU time for these kernels per generation fell from 165.78 to 69.34 ms. This excludes the scratch clears. Measured decode wall time fell from 1,850.91 to 1,755.19 ms including clears.

C → D without profiling, 18.896 → 20.104 and 18.988 → 20.237 decode tok/s. Combined prefill changed by +0.01% and +0.16%. The two uninstrumented passes used opposite orders. All 12 processes agreed on all nine vectors of 120,832 finite frontier logits, generated token IDs and draft cycles. Busy clocks held 2,177–2,190 MHz. Minimum host availability was 6.25 GiB with profiling and 7.52 GiB without. Full PSI stayed at zero. Decode was slower under tracing, especially with many short launches. Use the uninstrumented rates for comparisons.

| Run | Setting | Cold 128K | 4K appends | All prefill | Decode |
|---|---|---:|---:|---:|---:|
| profile | A | 1275.01 | 1146.50 | 1247.05 | 17.346 |
| profile | B | 1302.09 | 1192.79 | 1278.66 | 17.303 |
| profile | C | 1303.12 | 1200.56 | 1281.23 | 17.290 |
| profile | D | 1304.68 | 1199.33 | 1282.16 | 18.232 |
| reverse | A | 1276.31 | 1147.30 | 1248.24 | 18.941 |
| reverse | B | 1302.16 | 1194.20 | 1279.03 | 18.931 |
| reverse | C | 1305.06 | 1202.45 | 1283.16 | 18.896 |
| reverse | D | 1305.52 | 1201.24 | 1283.24 | 20.104 |
| forward | A | 1276.32 | 1146.77 | 1248.12 | 18.941 |
| forward | B | 1301.87 | 1194.44 | 1278.86 | 18.924 |
| forward | C | 1304.43 | 1201.73 | 1282.51 | 18.988 |
| forward | D | 1306.94 | 1202.02 | 1284.52 | 20.237 |

## Single-history server results

[Per-turn rates and guard measurements](../../../benchmarks/hy41-vq-spark-64k-2026-12-26/README.md#growing-one-history) · [Nine-frontier CLI samples](../../../benchmarks/hy41-vq-spark-64k-2026-12-26/index.csv)

At a 4K cap with one 1M history and the same 170 aligned copies on both builds, all 320 requests completed and every response matched. Total new-token throughput gained 19.1% (825.3 → 983.3 tok/s). The benefit rose with history length. In the final 20 turns after 960K, 1K appends gained 578.0 → 757.5, 2K gained 602.6 → 804.5, 4K gained 632.1 → 849.1 and 5K gained 622.4 → 835.6 tok/s. These four groups exclude the final shortened append. Last-request TTFT fell from 6.93 to 5.25 s. The 128-token decode went from 19.7 to 25.3 tok/s on that request.

For these 1M runs we matched the external reserve and trip to the [server default](../../../../crates/ds4-core/src/serving.rs) of 4 GiB. The [dedicated resident guard example](../../../serving/host-memory-guard.md) uses 2 GiB. Minimum logged host availability was 4.84 GiB on the optimized server, 0.84 GiB above the server floor. The device reading after requests bottomed at 3.88 GiB. No admission failure, guard trip or census fault. The original [cold retrieval](hy41-flash-gb10.md) used a different layout.

### Repository context in chat

First nonempty content over local streaming chat, temperature zero, reasoning off, 16-token limit. Two fresh servers at `20424ba2`, context 131,072, one bank, automatic reuse, empty 2 GiB disk KV and Q8_0 DFly2.1 depth two. Run the 2K override first and then the 4K default. Both used the same three request bodies. Answers, token usage and cache hits matched with no fallback.

| Request | Prompt | Reused | Answer | 2K cap | 4K cap |
|---|---:|---:|---:|---:|---:|
| Ask for Hy4.1's standalone cap | 65,609 | 0 | 4096 | 53.410 s | 48.837 s |
| Same request | 65,609 | 65,608 | 4096 | 0.112 s | 0.114 s |
| Ask for Hy4 MXQ's cap | 65,637 | 65,611 | 2048 | 0.266 s | 0.269 s |

The repository input took the first 65,536 release tokens from `AGENTS.md`, `CONTRIBUTING.md`, `docs/architecture/runtime.md`, `crates/ds4-core/src/hy4.rs`, `ds4_hy4_bind.inc`, `crates/ds4-core/src/serving.rs` and `crates/ds4-core/src/serving_host.rs` at `da480a66`. Prefix each file with a third-level heading containing its path and append a newline. SHA-256 `070a1a6f4dd47c8402026b8404537e1173f7c0eaba82875d676e136dab5a1f29`. Busy clocks were 2,177–2,190 MHz, full PSI zero and minimum availability 10.15 and 9.13 GiB. This is one matched pair. The cap matters when processing the initial instructions. The follow-up only processed 26 new tokens.

## Follow-up checks

- On the same release at `20424ba2`, `make gate-hy4` passed CUDA arithmetic, ten Rust tests and nine grouped-output tests. The larger index fixture first exposed a stale map in the test. Both the verify and router fixtures had the same address and size (9,437,184 bytes). This failed even with all new kernels off. Keeping the first mapping alive made the check pass with the new paths and in two runs with all three disabled. The CUDA map cache is unchanged.
- `make test-glm-vq-index-walk`, the three ignored Hy4 release tests and `hy41_serial_q8_budget` with the native server passed. The generated serving matrix matched. `make ci-lint` passed with existing warnings. `make ci-rust` passed 2,317 tests with 60 ignored.
- Repeat the 8,192-context serving check above with the final CLI (`922ff68c0150`). All 11 items passed at a 4,096 split, including disk, snapshot, two banks and greedy and sampled target replay. Continuation had one near tie in 17 rows. Minimum host availability was 7.48 GiB and full PSI zero. This does not raise the declared qualification limits.
- The [cold sweep](../../../benchmarks/hy41-vq-spark-64k-2026-12-26/run-1.csv) verified 32 exact token counts and prompt hashes, zero reused tokens, 128 outputs each, no fallbacks and no census faults. The [paired cap test](../../../benchmarks/hy41-vq-spark-64k-2026-12-26/chunk.csv) includes inputs smaller than either cap.
