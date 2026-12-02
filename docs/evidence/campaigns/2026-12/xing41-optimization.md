# Xing4.1 Preview hVQ prefill and decode on GB10

The Q8_0 release at `368d282630063b6c84ea2c7bf528e96f919c55cd` and the Q4_K body share 42 R13+8 expert layers, tokenizer, BF16 embedding and embedded predictor. Runtime measurements started at `9b4ceeab`. One GB10 used CUDA 13.5.37, driver 620.70.10 and a 300–2200 MHz clock policy. Busy clock samples reached 2184–2190 MHz. Each sweep used a fresh process with a 2 GiB memory reserve. [Initial port and independent reference](xing41-gb10.md)

The incremental workload appends `speed-bench/promessi_sposi.txt` through 2K, 4K, 8K, 16K, 32K and 64K and generates 32 tokens at each frontier, with MTP off unless specified. The 4K rate covers 2,048 new rows. The 64K rate covers 32,768. Binary identifiers are SHA-256 prefixes. Isolated replay times cover the named layer and operands.

## Expanded latent rows

At 512 real queries against 65,536 layer-zero keys the packed BF16 path took 8.8408 ms. Expanding each canonical row once took 0.5023 ms and the attention took 5.7163 ms. The BF16 output matched across the replay. Expand when the reused activation scratch holds the whole prefix. The canonical 656-byte cache still serves snapshots and decode. `DS4_XING41_MLA_EXPAND=0` selects direct unpacking.

## Narrow decode

With 256 experts, eight routed slots and the R13+8 books, layer-three scalar decode took 1.36–1.39 ms on four real inputs. Persistent decode took 0.429–0.501 ms with relative RMS 0.00233–0.00318. A 64K layer-zero query took 0.3131 ms in single-partition attention and 0.0344 ms in 16 partitions. At 32 partitions it took 0.0570 ms. The tiny-width operator checks exercise the scalar and persistent paths.

## Dense causal prefix

For a 2,048-row layer-zero append every causal key is selected. Expanding the per-head K/V projections once and running 192/128 BF16 attention took 5.8541 ms versus 14.529 ms for the absorbed path, with relative RMS 0.00149. The 2,048-row layer-three F32 router GEMM took 0.4563 ms versus 5.1973 ms for scalar dots and retained all 16,384 routed slots. Narrow and sparsely selected prefixes retain their separate dispatch.

## Two-row target verification

A one-token proposal forms a two-row target verify. A cut retains the preceding hidden and logits. One-row execution remains available for a cold disk window or a one-row cap. On the Q4_K body and 256 configured positions, the shared serving checklist replayed 16 greedy tokens and eight sampled at temperature 0.8, including a two-token commit. These checks measure sampler and state correctness. R1 binary `c6c8037d90bcca8f`, including the four preceding changes, ran at 700.01 prefill tok/s at 4K and 697.61/14.74 at 8K with a 2,048-row chunk.

## Q4_K body

The Q4_K manifest SHA-256 is `69ccf7e6da58d8da4ed6f847cd969fc2001fe4c9626082690f0b956d3bdfc94b`. Its body is `278cbc3b27485b7e7b6be6bf23ee689fde71fc92d64c8e1fa4b4319e0b7aa9c5`. Only the body projection recipe changes. The Q8_0 predictor and expert books keep their own types. On 256 identical held-out tokens, Q8_0→Q4_K mean NLL went from 2.014264 to 1.945182, paired sample SD was 0.75119 and the top token matched 228/256. The Q8_0 chunk-2048/512 control had SD 0.45869 and 236/256 matches. This weight replacement exceeds the measured arithmetic floor.

## Bias-corrected expert ranking

Each of the 256 threads ranks one sigmoid score with its correction bias. Ties select the lower expert ID. The eight original sigmoid weights are normalized in selection order. The focused route fixture checks ties and IDs. R2 couples this change to the Q4_K body and shared prefill inputs. Its end-to-end score applies to the combined configuration.

## Shared prefill activations

Projection pairs reading the same normalized activation prepare one Q8_1 operand for both MMQ launches. Q, index, gate and up keep their own output extents. R2 at a 2,048-row cap (`cafa1c51b1b58f01`) reached 959.32/19.10 tok/s at 2K and 709.02 prefill at 4K. This measurement includes the revised body and router.

## Q4_K absorbed decode

Eight warps per head read Q4_K blocks for the absorbed key and value projections in narrow decode. The operator fixture compares the pair with a scalar dequantized reference. R3 (`86a57b38487f689f`) at chunk 2048 gave 738.36 prefill tok/s at 4K and 614.32/19.50 tok/s at 64K.

## Shared decode activations

The one-to-four-row MMVQ pair prepares the activation once. Its public native adapter also accepts one matrix. R4 (`5a64384ff322bbd9`) at chunk 4096 gave 728.27 prefill at 4K and 642.31/20.22 at 64K. The earlier R3 sweep used a different cap.

## E4M3 sparse MLA

For wide selected prefixes, read the original 656-byte latent rows in a sparse E4M3 tile. On the same R5 binary (`4d60ac2d28fff85a`) at chunk 4096, `DS4_XING41_FA8` off/on gave 665.35→686.64 prefill tok/s at 64K. On reached 792.51 prefill at 4K and 20.43 decode at 64K. The 256-token paired NLL SD was 0.25722 and 242 top picks matched. The CUDA check compares the tile with the BF16 operand reference.

## Prepared Q4_K projections

Wide aligned trunk projections use shared FP16 operands after checking the folded Q4_K scale range. Narrow rows, unsupported shapes and out-of-range weights use MMQ. With `DS4_XING41_Q4P` enabled, R6 (`bd59e0aac39e2e35`) reached 811.23 prefill at 4K and 700.04/20.37 at 64K. Relative to R5, the 256-token paired NLL SD was 0.24502 with 244 matching top picks.

## Transposed value loads

An 8-bit transposed matrix load supplies the value operand in the sparse MLA tile. R7 (`995b6b61c8ff2909`) at chunk 4096 reached 849.77 prefill at 4K and 724.70/20.30 at 64K. Versus R6, 252/256 top picks matched, paired NLL SD 0.18160. At chunk 8192 the same binary gained 1.3–1.7% at 16K–64K and reduced minimum available RAM from 21.78 to 18.95 GiB.

## Fused prefill inputs

The normalization pass prepares FP16 projection rows and BF16 index rows, including the attention residual when present. Consumers apply rotary phases. The FP8 selector tiles scores for L2. R8 (`bf9686006793d144`) reached 1057.05/22.07 at 2K, 873.31/21.88 at 4K and 751.92/20.30 at 64K at chunk 4096. Relative to R7, 254/256 top picks matched and paired NLL SD was 0.05399. At 64K, sparse MLA, routed experts, index scoring and Q4_K projections took 638, 603, 473 and 433 ms per 2,048 rows respectively.

## Layer-wide E4M3 scaling

The layer RMS bound supplies a fixed scale for a temporary 640-byte attention row. One 64K layer-zero repack took 0.367 ms. The 2,048-query E4M3 replay fell from 13.886–14.206 to 11.565–11.755 ms. Relative RMS against F32 went from 0.00434 to 0.01300. On 256 aligned next tokens, paired NLL SD was 0.1522, mean ΔNLL +0.0016 and 253 top picks matched. The CUDA fixture checks both scales against BF16 operands. Two independent cap-4096 off/on pairs, using the same binary and embedding hints, gave 865.60→888.58 and 869.20→899.42 prefill tok/s at 4K, and 748.26→761.06 and 749.42→770.08 at 64K. Corresponding 64K decode rates were 20.21→20.04 and 20.25→20.24. The two failed alternatives were a lagging warp pipeline (17% more instructions) and transposed PV (13.835–14.131→14.096–14.415 ms in three pairs).

## Mapped embedding row prefetch

On cold SSD-backed 8,192-byte embedding rows, queuing the 2,048 story rows before gathering reduced major faults from 723 to zero and CPU time from 174–217 to 10–11 ms in ABBA order. At the next 2,048 rows the gather fell from 105–120 to 5–6 ms. A single cold matched full-model pair gave 894.54→971.47 prefill tok/s at 2K and 864.27→888.58 at 4K. All 131,072 logits and 32 greedy tokens matched at each of six frontiers. The shared mapped-row helper keeps the existing ERNIE behavior. Xing applies it at 128 or more rows and permits the diagnostic control `DS4_XING41_EMBED_PREFETCH=0`.

## Selected keys in short prefixes

For chunks of at least 2,048 rows through 4,096 keys, each query selects at least half its prefix. On that shape, build a membership bitmap and reuse the expanded BF16 K/V projections across queries. The complete layer-zero replay with 2,048 real queries fell from 16.81–17.17 to 14.64–15.43 ms. Relative output RMS was 0.00671. The 4K full-model trace rose from 907.48 to 927.76 prefill tok/s. R13 benchmark SHA-256 starts with `0adefb32641d4c52`. The CUDA fixture checks the inclusive causal boundary and selected values.

On 256 fixed next tokens across 4K story, 4K code, 16K code and 64K story, mean NLL moved from 1.26529 to 1.25666, paired sample SD was 0.21511 and 244 top picks matched. The Q4_K chunk-2048/512 control had SD 0.27033 and 241 matches. The story strata individually moved more than the control (4K SD 0.29235 vs 0.27768, 64K 0.23054 vs 0.16323). At the active 4K frontier, KL from the higher-precision absorbed BF16 path fell from 0.05151 to 0.00432. At 8K it fell from 0.02301 to 0.00555. At 32K it rose from 0.02244 to 0.05168 and at 64K from 0.00349 to 0.01496, after the changed prefix had propagated. All six frontier top tokens matched the BF16 run. On the 256 fixed targets, mean absolute distance from the BF16 NLL moved from 0.10872 to 0.10448 and top-pick agreement from 240 to 248. Paired SD against BF16 moved from 0.22281 to 0.24865, including 0.26774 to 0.36271 on the 64K story. `DS4_XING41_MASKED_PREFIX=0` restores the absorbed dispatch.

At 8,192 keys the joined layout from `82c19cf3` cost time. The Q4_K first layer processed story positions 4,096–8,191 with 2,048 selected keys per query. Across six alternating pairs, the absorbed sparse path took 33.702–34.285 ms and the joined BF16 masked path took 40.011–41.490 ms, including projection, mask preparation and attention. The joined path spent 5.497 ms on preparation and 35.672 ms on attention in the component measurement. Its 67,108,864 output coordinates differed from the absorbed path by relative RMS 0.006722. Keep the 4,096-key dispatch limit. [Paired 8K replay](../../../benchmarks/xing41-vq-spark-2026-12-03/masked-prefix-8k.csv)

## Joined short-prefix projections

The short-prefix projection produces adjacent 128-channel K and V rows for each head. Pass the joined layout and the shared rotary rows directly into the 192/128 attention kernel. The previous 4K trace spent 121.57 ms splitting those rows. Four pairs on the same 2,048 real layer-zero queries at 4K gave 14.2646–14.7588 ms for split and 11.8155–12.1324 ms for joined. All 33,554,432 output floats matched. The same configuration rose from 928.91 to 982.14 prefill tok/s at 4K on whole-model traces. All 786,432 frontier logits and 192 generated token IDs matched at 2K–64K. At 64K both versions used the absorbed kernel and measured 808.89 and 810.24 prefill tok/s. R15 benchmark SHA-256 starts with `f4b05e77d322a11a`.

## Default prefill chunk

The Rust memory planner and native allocator both default to 4,096 rows, clamped to the requested context. On the Q4_K R7 2K–64K sweep, raising the cap to 8,192 improved 16K–64K prefill by 1.3–1.7% and lowered minimum available host memory from 21.78 to 18.95 GiB. The operator can select 1–8,192 through `DS4_XING41_PREFILL_CHUNK`. The host regression checks the default, a 256-token context, a 768-row request and both sides of the cap.

## Teacher-forced measurements

Each row measures the negative log probability of the same next token under two configurations. Positions are zero-based. Top-1 agreement compares the two predicted tokens. The summary reports the standard deviation of the paired candidate-minus-reference differences, both overall and for each fixture. The raw rows omit prompt text and token IDs. [Per-position NLL](../../../benchmarks/xing41-vq-spark-2026-12-03/teacher-positions.csv) · [Aggregates and fixture digests](../../../benchmarks/xing41-vq-spark-2026-12-03/teacher-summary.csv)

The original 256 positions cover WikiText (69), Chinese chat (72), tool calls (72) and code (43). The four long-context segments each contribute 64 positions from 4K fiction, 4K code, 16K code and 64K fiction. The default arithmetic control in these receipts compares prefill chunks of 2,048 and 512 rows on the same body. Q8_0 and Q4_K have separate controls. The absorbed BF16 attention comparison uses identical Q4_K weights.

With the signed output projection held fixed, screening index keys in FP4 and rescoring the best 4,096 in FP8 matched full FP8 at 252/256 top picks. Mean NLL rose from 1.23970 to 1.25738 and paired SD was 0.23111 against the Q4_K chunk control of 0.27033. The 16K code and 64K fiction SDs were 0.42615 and 0.18204 against per-segment controls of 0.42583 and 0.16323. The raw FP4 selector had NLL 10.38634 on one 16K code target, compared with 3.23895 after rescoring and 0.29015 with full FP8. These comparisons use a 2,048-row chunk.

## Partial tiles for the KV projection

The Q4_K KV projection has 576 outputs and 4,096 input channels. At 512 input rows MMQ took 0.0697–0.0707 ms and the partial FP16 tile took 0.0724–0.0725 ms. At 768 rows they took 0.1102–0.1177 and 0.0728–0.0729 ms. At 2,048 rows the matched replay measured 0.4220–0.4241 and 0.1457–0.1458 ms. From 768 input rows the KV projection shares the Q projection’s prepared input and bounds its last output tile. The CUDA test covers 256 and 257 input rows against dequantized F32. The existing prefill scratch serves both paths. Set `DS4_XING41_Q4P_KV=0` to select MMQ.

On R18 with the S8 output projection disabled, two fresh-process comparisons ran in opposite order. Summed prefill time through 64K fell from 80.41 to 79.16 s and from 78.43 to 78.22 s. The 2K rate rose from 1,006.85 to 1,040.67 and from 1,011.52 to 1,036.73 tok/s. At 64K it rose from 762.90 to 775.10 and from 782.29 to 783.96. Eight thousand tokens in the reverse pair measured 951.30 and 950.67. Absolute speeds moved between pairs despite 2,184–2,190 MHz busy clocks. The 64K decode rates were 20.00→20.24 and 20.34→20.03 tok/s.

Over 256 fixed targets in the direct-index configuration the mean NLL moved from 1.26686 to 1.25218, paired SD was 0.25903 and 247 top picks agreed. The chunk control measured 0.27033 and 241 agreements. The 4K and 64K fiction strata had SDs of 0.38308 and 0.18981 against controls of 0.27768 and 0.16323. Against the absorbed BF16 reference the mean absolute NLL difference fell from 0.09747 to 0.09112. [Per-position comparisons](../../../benchmarks/xing41-vq-spark-2026-12-03/teacher-positions.csv)

## Sparse attention tile comparisons

Each replay uses the same 32 distinct layer-zero queries at 65,536 keys, repeated to 2,048 rows, on the Q8_0 fixture. Each query selects 2,048 keys. With the four canonical cache scales, interchanging the operands of the probability–value product took 14.096–14.415 ms against 13.835–14.131 ms with the transposing matrix load from `c50c6444`. The BF16 outputs matched. With the layer-wide cache scale from `af51b614`, an eight-head warp spanning all 512 latent channels took 17.547–17.920 ms against 11.638–12.012 ms. Giving each of 16 warps a quarter of the latent took 15.372–15.857 ms against 11.520–11.850 ms. Both alternatives retained relative RMS 0.01300 against the F32 reference. The production tile keeps eight warps. [Per-pair times and probe hashes](../../../benchmarks/xing41-vq-spark-2026-12-03/mla-replays.csv)

## Index score and selection crossover

The 64-head index scores 128 channels against the same canonical FP8 keys. On 512 distinct layer-zero queries at 64K, approximate FP4 selection retained 870,289 of 1,048,576 FP8 IDs. Rescoring a 4,096-key shortlist with the original FP8 dot retained 1,035,194, with at least 1,956 of 2,048 per query. An 8,192-key shortlist retained 1,048,211, but its 4.107–4.207 ms spanned the full FP8 selector’s 3.924–4.339 ms. Taking only 32 coarse heads with a 4,096-key shortlist retained 89.20%. The workload’s 16K code case also exposes a next-token loss with direct FP4. [Teacher comparisons](#teacher-forced-measurements)

On the incremental Q4_K story, the per-layer Nsight span starts at query packing and ends after the final ordered selection. For a 4,096-query append, full FP8 versus the 4,096-key refinement took 8.552 vs 10.933 ms at 16,384 keys, 16.496 vs 17.528 at 32,768 and 21.040 vs 21.351 at 40,960. At 45,056 keys the figures were 23.035 vs 22.841 and at 65,536 they were 32.386 vs 30.263. Each point averages 45 layer spans. The shorter prefixes in both traces use the same FP8 scorer. [Per-context spans and kernel sums](../../../benchmarks/xing41-vq-spark-2026-12-03/index-spans.csv)

## Wide routed expert arithmetic

On the local Q4_K body, 4,096-row routed projections can add separately rounded primary and residual codewords and use one signed integer matrix product. The standalone replay used layer-three router logits from the published Q8_0 body and the expert part shared by both bodies. Its first gate took 8.902 ms with two E4M3 products and 8.149 ms with the joined S8 product. At the 2,190 MHz dense peak, the arithmetic floors before item padding are 5.10 and 2.55 ms. The measured useful arithmetic rates were 61.75 and 67.46 trillion operations/s. Register use rose from 238 to 250 per thread. Both ran with 98.944 kB of shared memory allocated per block. [Isolated Nsight Compute counters](../../../benchmarks/xing41-vq-spark-2026-12-03/expert-gate-4096.csv)

The 4,096 story tokens made 32,768 routed pairs across 256 experts. The kernel scheduled 634 items and issued 2,167 groups of 16 pairs. The resulting 71,008,256 signed MMA instructions match the Nsight Compute source counters exactly. Including the 1,904 padding rows gives floors of 5.396 ms for the two-product E4M3 path and 2.698 ms for S8. At a 2,048-token append the same fixture had 1,856 padding rows for 16,384 pairs. [Route counts and issued instructions](../../../benchmarks/xing41-vq-spark-2026-12-03/expert-route-tiles.csv)

On matched R18/R19 Nsight Systems sweeps with chunk 4,096, the 64K routed GEMMs fell from 607.40 to 551.91 ms per 2,048 new tokens. The 64K prefill interval fell from 2,529.02 to 2,475.08 ms, with throughput 809.80→827.45 prefill and 20.05→19.88 plain decode tok/s. At 8K prefill rose from 990.67 to 1,016.95 tok/s. Each point includes 32 generated tokens. [Six contexts, binary hashes and kernel times](../../../benchmarks/xing41-vq-spark-2026-12-03/prefill-profiles.csv)

With the R19 selector and 256 fixed next tokens, switching the experts to S8 in the same binary moved mean NLL from 1.24890 to 1.27904. Paired SD was 0.41296 and 240 top picks matched. The measured Q4_K chunk control gave SD 0.27033 and 241 matches. On 16K code the signed experts produced SD 0.75563 with 56/64 matches, against control SD 0.42583 and 60/64. On 64K fiction SD was 0.23411 against 0.16323, with 62/64 matches in both. This arithmetic remains experimental. [Per-case scores](../../../benchmarks/xing41-vq-spark-2026-12-03/teacher-summary.csv) · [Paired positions](../../../benchmarks/xing41-vq-spark-2026-12-03/teacher-positions.csv)


The 256 fixed next-token IDs also give a direct count of correct top picks. The absorbed BF16 attention comparison correctly picked 177, the R19 E4M3 experts 174 and the S8 experts 167. On 16K code those counts were 52, 51 and 47 of 64. The mean absolute NLL distance to the absorbed BF16 configuration fell from 0.12156 to 0.11432 overall even as seven fewer target IDs were top-ranked. This reference uses the same quantized body, BF16 absorbed attention and the full FP8 selector at chunk 2,048. [Counts and reference distances](../../../benchmarks/xing41-vq-spark-2026-12-03/expert-fixed-targets.csv)

### R21 expert precision and scheduling

With E4M3 experts, the R19 and R21 builds agreed on 253 of 256 top picks. All 128 positions in the two 4K segments had identical NLLs. With the same R21 executable, chunk 4,096 and 45,056-key refinement threshold, changing only the experts to S8 raised mean NLL from 1.24970 to 1.26450. Paired SD was 0.28892 versus the chunk control’s 0.27033. Both comparisons agreed on 241 top picks. Actual next-token hits fell from 175 to 169, with two gains and eight losses. On 16K code the count went from 51 to 49, and on 64K fiction from 32 to 30. The public default retains E4M3 experts. The local Q4_K quality executable SHA-256 was `8db5bb84c25348867e43404906c4e76cf7fdc577cc5eb7ffe02236bfae665cbb`. [Per-position NLL](../../../benchmarks/xing41-vq-spark-2026-12-03/teacher-positions.csv) · [Counts against fixed targets](../../../benchmarks/xing41-vq-spark-2026-12-03/expert-fixed-targets.csv)

On 32 real routed rows at layer three, the 4,096-query E4M3 and S8 outputs differed from the original F32 dot by relative RMS 0.01788 and 0.02525. At 2,048 queries the values were 0.01721 and 0.02454. Two address-scheduling variants kept every F32 output identical in both formats. On 4,096 E4M3 queries, specializing the prefetch step won one of eight pairs and fixing the matrix shape won two. Their median times were 31.89 and 31.98 ms, against 31.50 ms for the existing complete routed FFN. [All scheduling pairs](../../../benchmarks/xing41-vq-spark-2026-12-03/routed-expert-schedules.csv) · [Scalar errors by source row](../../../benchmarks/xing41-vq-spark-2026-12-03/routed-expert-scalar.csv)

## Sparse MLA and index work at 64K

On the local Q4_K body, R20 appended 32,768 tokens from 32K to 64K in 40.539 s. The MTP-off Nsight range averaged 2,533.66 ms per 2,048 new tokens. The benchmark SHA-256 was `c66c13d2fcf217a25791b3346e5b203815230051ba78124de744f688edaa07c4` and the exported trace SHA-256 was `c07fabb6fa414c1f175c55f5ba9ef047b57350472bea427a2a3c997baf8c25eb`.

Each of the 45 sparse attention layers ran 128 heads over 2,048 keys. Per 2,048 queries, QK and PV issued 1.100 trillion E4M3 FLOP and the rotary QK issued 68.72 billion BF16 FLOP per layer. The measured GB10 ceilings at 2,190 MHz give a combined floor of 258.18 ms for 45 layers. The kernel took 549.67 ms. Holding the rest of the trace fixed, removing every cycle above this floor would give 913.40 prefill tok/s at 64K. The isolated common-scale tile from `af51b614` took 11.538 ms per layer and occupied the tensor pipe 49.68% of elapsed cycles on 32 real layer-zero queries repeated to 2,048. [Bounds by context](../../../benchmarks/xing41-vq-spark-2026-12-03/r20-sparse-floors.csv) · [GB10 ceilings](../../../hardware/gb10.md)

The R20 launch grids match the source-derived causal tile and shortlist counts at all five indexed frontiers. At 64K the coarse NVFP4 pass took 280.56 ms, full E4M3 scoring on earlier chunks took 89.31 ms and the E4M3 shortlist rescore took 56.66 ms per 2,048 new tokens. Their arithmetic floors are 140.07, 64.56 and 21.51 ms. The NVFP4 ceiling of 430.57 TFLOP/s is calculated from 48 SMs, 4,096 FLOP per SM cycle and 2,190 MHz. An independent 48-query tile at position 65,024 took 269.34 µs on NVFP4 and 360.26 µs on E4M3. The two formats occupied the tensor pipe 44.26% and 66.63% and the load/store pipe 81.40% and 53.13%. These timings cover score generation. [Launch counts and floors](../../../benchmarks/xing41-vq-spark-2026-12-03/r20-index-floors.csv) · [Isolated NCU counters and report digests](../../../benchmarks/xing41-vq-spark-2026-12-03/index-score-ncu.csv)

## Cold 1M HTTP

The R21 local Q4_K server received a cold OpenAI chat request with 1,048,480 tokens at 1,048,576 configured positions. The single bank used partial prefix reuse, 4,096-row prefill, no persistent checkpoints, MTP off and E4M3 routed experts. The request repeated the Italian novel and placed one verification code at token 524,273. The tokenizer and the server agreed on the input length. The server recorded zero cached tokens and returned HTTP 200 with 23 output tokens. The requested answer was the code alone. The model copied the entire source sentence containing the correct code. The original exact-answer check failed and the harness exited with status 1. [Raw HTTP response](../../../benchmarks/xing41-vq-spark-2026-12-03/cold-1m-response.json) · [Request, model and CUDA server digests](../../../benchmarks/xing41-vq-spark-2026-12-03/cold-1m-http.json)

The first token took 7,836.37 s and the HTTP request took 7,863.47 s. The server reported 133.9 prefill tok/s and 0.8 decode tok/s for this single request. The minimum available memory was 13.301 GiB against a 2 GiB guard, with maximum PSI full avg10 of 0.54. Busy SM samples spanned 2,184–2,190 MHz. Clock sampling paused from 03:49 to 04:00 KST. Two rate-limited 106 MiB reads of a separate, saved profiler trace ran during the request. The server emitted 10,315,423 cold reads totaling 1,537,014,775,168 logical bytes across the request. [Complete receipt](../../../benchmarks/xing41-vq-spark-2026-12-03/cold-1m-http.json)

A 4,096-token control used the same server binary, body, settings, corpus, archive sentence and final question. The code began at token 2,081. All 4,096 input tokens were uncached. The response contained the code alone (8 tokens), passing the same exact-match check. Time to first token was 3.842 s and the request took 4.171 s. [Short control and digests](../../../benchmarks/xing41-vq-spark-2026-12-03/cold-4k-control.json) · [Raw response](../../../benchmarks/xing41-vq-spark-2026-12-03/cold-4k-response.json)

Between final-layer writes at 786,432 and 917,504 tokens the observed rate was 80.90 rows/s. From 917,504 to 1,044,480 it was 68.82 rows/s. Process logical reads rose from 2.6677 to 2.9886 MiB per row between these intervals. The GPU was busy on average 65.18% and 64.47%. The last layer still executes attention and FFN after each observed write. [Interval counters with their sample times](../../../benchmarks/xing41-vq-spark-2026-12-03/cold-1m-windows.csv)

## Q8 prefix arithmetic at bank forks

On GB10, the published Q8_0 body kept 11 shared rows but reproduced only 2/16 tokens in the R18 partial-bank gate. Forcing row-wise MLA in the same binary restored 16/16. R20's narrow batched projection passed that bank item and missed serial continuation at one of 17 scored positions. R22 uses the decode-row attention path on Q8 appends below 64 rows. In the 256-position common checklist all 11 items passed on 22-token Q8_0 and Q4_K inputs and a 93-token Q8_0 input. The latter split at token 46 and crossed the 64-row dispatch boundary. Serial continuation on the 22-token Q4_K case matched at 14/17 positions with three picks inside the reference tolerance. Both bodies replayed the target at 16 greedy and eight sampled positions. The one-row sampled stream differed on Q8_0 with 22 input tokens. [All 66 historical and current item records](../../../benchmarks/xing41-vq-spark-2026-12-03/short-serving-checks.csv)

Two fresh pairs on the public body measured the short-prompt cost with MTP off and eight generated tokens per point. The incremental rates were 16 tokens, 32.96–35.47 to 41.95–42.44 tok/s. 64 tokens, 127.33–127.50 to 82.17–85.57 tok/s. 256 tokens, 260.04–265.34 to 260.63–265.02 tok/s. Appends of 64 rows or more keep the batched path. [Both pairs and every prompt increment](../../../benchmarks/xing41-vq-spark-2026-12-03/short-serving-speed.csv)

At 4,096 configured positions, one serial history with partial reuse and one proposal returned 5 over JSON and SSE and streamed a call to `get_weather` for Seoul. The client sent the result with the server's call ID. The two responses and cached input counts are recorded individually with SHA-256 digests for all four original HTTP bodies. [Q8_0 and Q4_K HTTP](../../../benchmarks/xing41-vq-spark-2026-12-03/short-serving-http.csv)

## Published 2K–64K throughput

The Q8_0 and Q4_K releases ran on one DGX Spark with the same CUDA binary, E4M3 routed experts, MTP off and 8,192-row prefill. Each fresh process extended the same novel through 2K, 4K, 8K, 16K, 32K and 64K and generated 32 greedy tokens at each frontier. The last prefill rate covers the 32,768 newly appended tokens. Decode includes the first generated token. The four processes ran in Q8_0, Q4_K, Q4_K, Q8_0 order. Lines and table cells give per-frontier medians. The shading shows both observed values. [Raw CSV](../../../benchmarks/xing41-vq-spark-2026-12-03/gb10-throughput.csv) · [Binary, clocks and memory](../../../benchmarks/xing41-vq-spark-2026-12-03/gb10-throughput.json) · [CUDA source](https://github.com/Baekpica/ds4-dfm-rs/commit/0976648a9f90aed1d4211b9762f76d8801aecb4a)

![Xing4.1 R13+8 hVQ incremental prefill above plain decode for both weight bodies on one GB10](../../../benchmarks/xing41-vq-spark-2026-12-03/gb10-throughput.png)

| Context | Q8_0 prefill (tok/s) | Q4_K prefill (tok/s) | Q8_0 decode (tok/s) | Q4_K decode (tok/s) |
|---:|---:|---:|---:|---:|
| 2K | 970.31 | 1,052.39 | 14.86 | 21.56 |
| 4K | 948.62 | 1,020.95 | 14.82 | 21.50 |
| 8K | 914.12 | 1,010.12 | 14.84 | 21.55 |
| 16K | 885.36 | 1,025.72 | 14.79 | 21.31 |
| 32K | 835.38 | 959.87 | 14.47 | 20.73 |
| 64K | 756.78 | 858.17 | 14.25 | 20.16 |

Both releases contain 46 GGUF parts. Q4_K replaces 406 trunk matrices, reducing the body from 9,494,322,816 to 5,143,125,632 bytes. The other 45 parts are byte-identical. [Q8_0 release](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-GGUF) · [Q4_K release](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-Q4K-GGUF)

## Release precision checks

Each configuration scored the same 256 next-token targets across four 4K–64K segments. The matched Q4_K 2,048/512-row control had paired NLL SD 0.27033 and 241 matching top predictions. [Every position](../../../benchmarks/xing41-vq-spark-2026-12-03/teacher-positions.csv) · [Per-segment aggregates](../../../benchmarks/xing41-vq-spark-2026-12-03/teacher-summary.csv)

| Change | Mean NLL | Paired SD | Same top token | Correct next tokens |
|---|---:|---:|---:|---:|
| Late NVFP4 index with FP8 rescoring | 1.24888 → 1.24970 | 0.10384 | 253/256 | 174 → 175 |
| Scaled S8 attention output at the late crossover | 1.25202 → 1.24970 | 0.19827 | 242/256 | 172 → 175 |
| Wide E4M3 chunk 4096 to 8192 | 1.24970 → 1.28043 | 0.52523 | 250/256 | 175 → 175 |

The late index switch kept all 192 scores at 4K and 16K identical. At 64K its paired NLL SD was 0.20888 against a segment control of 0.16323, and correct next tokens rose from 31 to 32 of 64.

The 8,192-row option had 250 matching top predictions. The 16K code segment had paired SD 1.03484 against its 0.42583 control. The default stays at 4,096 rows.

## Release prefill paths

At 64K on Q4_K, screening in NVFP4 and rescoring the highest 4,096 keys in FP8 raised prefill from 801.16 to 807.20 tok/s in one pair and from 804.55 to 809.05 in the reverse pair. The switch starts at 45,056 keys. Writing the Q projection straight to its BF16 and FP32 consumers at 4,096-row prefill raised 64K from 814.61 to 820.26 and from 810.05 to 819.69 tok/s. All 1,572,864 vocabulary logits and 384 generated token IDs agreed across the two pairs. [Late index switch](../../../benchmarks/xing41-vq-spark-2026-12-03/late-index-rates.csv) · [Q projection rates](../../../benchmarks/xing41-vq-spark-2026-12-03/split-query-rates.csv) · [Q projection frontiers](../../../benchmarks/xing41-vq-spark-2026-12-03/split-query-frontiers.csv)

For 512 distinct layer-zero queries at 64K and a simulated 32K hot window, row-wise reads needed 340,246 calls. Coalescing selected 32-row pages needed 31 calls to recover the same selected latent words. Across four cold page-cache samples, the isolated file read took 459.52–462.13 ms row-wise and 22.93–29.76 ms batched. The native-context HTTP measurement above records one end-to-end request on the batched path. [Paired file I/O samples](../../../benchmarks/xing41-vq-spark-2026-12-03/cold-page-replay.csv)
