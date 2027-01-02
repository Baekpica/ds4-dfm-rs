# Performance references

The [README table](../../README.md#performance-and-release-evidence) presents
recorded whole-model prefill and decode examples. This guide explains their
conditions and links to the original reports. Workloads, clocks, artifacts and
sampling differ between rows; use the original protocol for a comparison.

Rates are tokens/second. `K` means 1,024 tokens; `8K + 64` means 8,192 input
tokens and 64 generated tokens. Prefill processes the prompt; decode generates
the continuation. A sweep with reused state measures incremental suffixes,
while a cold request computes the whole prompt. MTP changes the decode workload.
Throughput does not establish context, bank, cache or media qualification.

## Qwen

Qwen3.8 Flash Next Base Q5 on one DGX Spark / GB10, with only the SSD-PLE
format changed. The [FP8 PLE guide](../models/qwen38-ple-fp8.md#reproduce-the-card-sweep)
owns the exact command, identities, paired results and numerical limits.

| PLE format | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| BF16 | 1,245.1 | 28.59 |
| FP8 | 1,323.1 | 28.93 |

These cells are medians of three run means over 32 frontiers, from 2K to 64K.
Each process uses one warm session, 2,048-token incremental prefills and 128
greedy outputs per frontier. The same frozen binary and aligned-Q8 owner serve
both formats, with a 2 GiB PLE cache, 16 page workers and an 8,192-token chunk cap.

![Qwen Base Q5 BF16 and FP8 PLE comparison](qwen38/qwen38-ple-fp8-base.png)

Curves show per-frontier medians; bands show observed min/max, not confidence
intervals. MTP draft 2 was requested; one BF16 run autoquenched and remains in
the data. FP8 changes embedding values and can change tokens and draft
acceptance. This is the recorded automatic-policy result, not an isolated MTP
speedup or a cold 64K/256K serving measurement.

Source: [paired results and verification](../models/qwen38-ple-fp8.md),
[raw CSVs and receipt](qwen-ple-fp8-2026-09-08/).

Later cold-prefill and draft/prefix campaigns retain their own protocols:
[September 6](../evidence/campaigns/2026-09/qwen38-prefill-2026-09-06.md),
[September 7](../evidence/campaigns/2026-09/qwen38-prefill-2026-09-07.md),
[September 14](../evidence/campaigns/2026-09/qwen38-perf-2026-09-14.md).

### Qwen Uncensored

The same [paired card sweep](../models/qwen38-ple-fp8.md#reproduce-the-card-sweep) records
1,310.8 prefill / 28.96 decode for Uncensored Q5 with FP8 PLE. It is a separate
main model, measured with the same protocol. The README graph shows Base Q5.
Swift's card reuses the Base Q5 graph as a reference; no Swift throughput is
reported here.

## Agnes-3.1-Pro hVQ

One GB10 averaged **2,946.9 prefill and 33.03 decode tok/s** with the DFlash 2
drafter, **2,962.9 and 26.96** without it. Each of 32 frontiers from 2K to
64K adds 2,048 tokens to one session and generates 128 greedy tokens. The
figures are medians of three run means, every run a fresh process.

![Agnes-3.1-Pro hVQ prefill and decode](../../speed-bench/gb10_spark_agnes31_pro_hvq_d2076761_64k.png)

| | Value |
|---|---:|
| Prefill a frontier, drafter on | 2,854–3,020 tok/s |
| Decode a frontier, drafter on / off | 28.8–46.9 / 26.8–27.2 tok/s |
| Sixteen chat prompts, 400 tokens, sampled / greedy | 36.8 / 40.7 tok/s |
| One prompt of 120,031 tokens over HTTP | 4,260–4,280 tok/s |
| One prompt of 989,684 tokens over HTTP | 3,940 tok/s, then 27.4 tok/s decode |

A 2,048-token step is a quarter of the graph's 8,192-row pass and reads every
expert all the same: whole prompts run faster than the sweep.
[CSVs](../../speed-bench/) · [receipt](../../speed-bench/gb10_spark_agnes31_pro_hvq_d2076761.meta.txt) ·
[rounds, output checks and rejected variants](../evidence/campaigns/2027-01/agnes31-pro-gb10.md)

## Hy4-flash MXQ

Tencent Hy4-flash MXQ's `MQ-Q5-Q8` recipe on one DGX Spark processed **1,170.10 prefill and 20.97 decode tok/s**. One process reused its KV across 32 frontiers from 2K to 64K, with 2,048 new tokens and 128 greedy outputs at each frontier. The engine used 2,048-row chunks, direct SSD reads for Engram, FP8 sparse latent KV and the Q8_0 DFly2 at draft depth two. Prefill ranged from 1,088.14 to 1,197.96 tok/s. Decode ranged from 17.09 to 28.61, averaging 1.77 output tokens per verification. [Raw CSV](../../speed-bench/gb10_spark_hy4_mxq_q8_cafaccab.csv) · [Binary and artifact receipt](../../speed-bench/gb10_spark_hy4_mxq_q8_cafaccab.meta.txt). The `MQ-Q5` recipe, which keeps Tencent's BF16 dense projections, measured 1,187.23 / 19.49 tok/s at 1.78 tokens per verification. [Raw CSV](../../speed-bench/gb10_spark_hy4_mxq_322c6ac1.csv) · [Receipt](../../speed-bench/gb10_spark_hy4_mxq_322c6ac1.meta.txt).

![Hy4-flash MXQ MQ-Q5-Q8 incremental prefill and DFly2 decode](../../speed-bench/gb10_spark_hy4_mxq_q8_cafaccab_ts.svg)

The published [Qwen3.8 Flash Next Base FP8-PLE measurements](../models/qwen38-ple-fp8.md) used the same novel, frontiers and generation length. Hy4 reached **88.4%** of Qwen's 1,323.1 prefill tok/s and **72.5%** of its 28.93 decode tok/s (MQ-Q5: 89.7% and 67.4%). The Qwen reference takes the median of three run means and used its 2 GiB PLE cache, an 8,192-token chunk cap and embedded MTP. Hy4's single run used SSD Engram and the separate DFly2. An MQ-Q5-Q8 decode token reads 11.17 GB of weights (MQ-Q5: 13.45 GB), which bounds plain decode at 21.5 tok/s on this host. [Hy4 optimization and quality measurements](../evidence/campaigns/2026-11/hy4-optimization-2026-11-19.md).

## Hy4.1-flash VQ

One GB10 averaged **1,347.2 prefill and 21.32 decode tok/s** with a 4,096-token cap and Q8_0 DFly2.1 at depth two. Each of the 32 requests processed the entire prompt from empty KV, then generated 128 greedy tokens. Cold prefill at 64K was 1,341.5 tok/s. [Samples, paired caps and hardware](hy41-vq-spark-64k-2026-12-26/README.md)

![Hy4.1-flash VQ full prompt prefill and DFly2.1 decode](hy41-vq-spark-64k-2026-12-26/throughput.png)

With one 1M history, 320 requests averaged **983.3 new tokens/s** over prefill time. At 960K and above the same 4K cap reached 832.4 tok/s, up from 620.9 before the index changes. [Growth curve and limits](hy41-vq-spark-64k-2026-12-26/README.md#growing-one-history)

The earlier incremental run averaged **1,170.21 prefill and 21.69 decode tok/s**. Each point added 2,048 tokens to one history and generated 128 tokens. [Earlier graph](../../speed-bench/gb10_spark_hy41_vq_77f0d9fe_ts.svg) · [CSV](../../speed-bench/gb10_spark_hy41_vq_77f0d9fe.csv) · [Receipt](../../speed-bench/gb10_spark_hy41_vq_77f0d9fe.meta.txt)

Without drafting, the same build measured **1,171.91 / 18.56 tok/s**. Reading 10.20 GB of weights per token bounds plain decode near 23.5 tok/s at 240 GB/s. Each extra verify row can add 2.98 GB in routed weights. The realized gain depends on acceptance and expert overlap. [Target-only CSV](../../speed-bench/gb10_spark_hy41_vq_77f0d9fe_plain.csv) · [Receipt](../../speed-bench/gb10_spark_hy41_vq_77f0d9fe_plain.meta.txt) · [Paired builds, text and visual latency](../evidence/campaigns/2026-12/hy41-optimization.md) · [Original port](../evidence/campaigns/2026-12/hy41-flash-gb10.md)

## GLM-5.4 hVQ

One GB10 at `eb8101b4`, 16,384-row chunks, up to two MTP drafts and 64 greedy
tokens per point. The release's 131 GiB of experts do not fit: up to 95 GiB
stay in memory and the rest is read from the SSD. Six incremental frontiers
from 2K to 64K averaged **386.76 prefill and 7.10 decode tok/s**; without
drafts, 394.96 and 5.63. The 2K and 4K steps are bound by the SSD at about
200 tok/s, 64K runs at 518. In a 1M allocation the steps to 128K, 256K and
512K ran at 501, 464 and 397 prefill and 7.2, 7.1 and 3.3 decode tok/s. At 512K the
K/V rows have taken over a quarter of the expert pool. The step to 1M was not
completed.

![GLM-5.4 text throughput from 2K to 512K on GB10](../../speed-bench/gb10_spark_glm54_hvq_eb8101b4_ts.svg)

[CSV](../../speed-bench/gb10_spark_glm54_hvq_eb8101b4_mtp2.csv) · [Run details](../../speed-bench/gb10_spark_glm54_hvq_eb8101b4_mtp2.meta.txt) · [Repeats](../../speed-bench/gb10_spark_glm54_hvq_eb8101b4_mtp2_repeat.csv) · [Plain](../../speed-bench/gb10_spark_glm54_hvq_eb8101b4_plain.csv) · [64K–512K CSV](../../speed-bench/gb10_spark_glm54_hvq_eb8101b4_mtp2_long.csv) · [Run details](../../speed-bench/gb10_spark_glm54_hvq_eb8101b4_mtp2_long.meta.txt) ·
[Rounds, fidelity and limits](../evidence/campaigns/2026-12/glm54-gb10.md)

## INTELLECT-4 hVQ

One GB10 at `fdc7fbb2`, 4,096-row chunks and 64 greedy tokens per point, no
drafter. Six incremental frontiers from 2K to 64K averaged **2,565.41
prefill and 24.49 decode tok/s**. Two more processes stayed within 2,559–2,563
and 24.4–25.0. In a 1M allocation the steps to 128K, 256K, 512K and 1M ran at
2,389, 2,174, 1,813 and 1,365 prefill and 24.5, 24.2, 23.6 and 22.4 decode
tok/s; the 1,047,552 tokens took 641.5 seconds.

![INTELLECT-4 text throughput from 2K to 1M on GB10](../../speed-bench/gb10_spark_intellect4_hvq_fdc7fbb2_ts.svg)

[CSV](../../speed-bench/gb10_spark_intellect4_hvq_fdc7fbb2.csv) · [Run details](../../speed-bench/gb10_spark_intellect4_hvq_fdc7fbb2.meta.txt) · [Repeat](../../speed-bench/gb10_spark_intellect4_hvq_fdc7fbb2_repeat.csv) · [64K–1M CSV](../../speed-bench/gb10_spark_intellect4_hvq_fdc7fbb2_long.csv) · [Run details](../../speed-bench/gb10_spark_intellect4_hvq_fdc7fbb2_long.meta.txt) ·
[Optimization rounds](../evidence/campaigns/2026-12/intellect4-optimization.md) ·
[Fidelity, memory and limits](../evidence/campaigns/2026-12/intellect4-gb10.md)

## NemoChonk-Flash Preview hVQ

One GB10 at `68a3b46d`, 4,096-row chunks, 3 proposals and 64 greedy
tokens per point. Six incremental frontiers from 2K to 64K averaged
**1,486.97 prefill and 37.63 decode tok/s** (1,487.91 and 37.65 on a
repeat), against 1,185.03 and 37.72 at `8c63abb3`. A second process
allocated the native 1,048,576 tokens, prefilled 64K cold at 1,502.78
tok/s and doubled to 1,047,552. The 256K → 512K step ran at
**1,361.69 tok/s**. The last step, half of it past the 524,288 resident
K/V rows, ran at **1,109.67 tok/s**. Decode there measured 17.73
tok/s.

![NemoChonk text throughput from 2K to 1M on GB10](../../speed-bench/gb10_spark_nemochonk_hvq_68a3b46d_ts.svg)

[MTP 3 CSV](../../speed-bench/gb10_spark_nemochonk_hvq_68a3b46d_mtp3.csv) · [Run details](../../speed-bench/gb10_spark_nemochonk_hvq_68a3b46d_mtp3.meta.txt) · [64K–1M CSV](../../speed-bench/gb10_spark_nemochonk_hvq_68a3b46d_mtp3_long.csv) · [Run details](../../speed-bench/gb10_spark_nemochonk_hvq_68a3b46d_mtp3_long.meta.txt) ·
[Repeat, tool turns and limits](../evidence/campaigns/2026-12/nemochonk-optimization.md#published-sweep-at-68a3b46d) ·
[`8c63abb3` sweep](../evidence/campaigns/2026-12/nemochonk-optimization.md#published-long-context-sweep)

At `67331042` the plain target averaged 1,128.28 prefill and 17.62 decode
tok/s over the six frontiers, against 1,126.16 and 37.82 with 3 proposals.
[Plain CSV](../../speed-bench/gb10_spark_nemochonk_hvq_67331042_plain.csv) · [Run details](../../speed-bench/gb10_spark_nemochonk_hvq_67331042_plain.meta.txt) · [Plot](../../speed-bench/gb10_spark_nemochonk_hvq_67331042_ts.svg) ·
[Earlier sweep](../evidence/campaigns/2026-12/nemochonk-optimization.md#published-sweep)

## ERNIE 5.5 Flash Preview hVQ

On one GB10, `6dd4b8e3` processed the last 128K of a 256K story at
**987.16 tok/s** with **18.90 tok/s** plain decode. With two DSpark
proposals the rates were **981.24** and **24.89 tok/s**. The matched
`9f605a5e` runs measured 955.30 and 18.79 plain, 947.85 and 24.68
with DSpark. Each process started cold at 2K and doubled the saved
prefix through 256K, with 64 greedy tokens per step and a 1M allocation.
[Five changes, raw comparisons and conditions](../evidence/campaigns/2026-12/ernie55-long-context.md#matched-long-context-sweep)
· [Plain CSV](../../speed-bench/gb10_spark_ernie55_hvq_6dd4b8e3_plain_256k.csv)
· [DSpark CSV](../../speed-bench/gb10_spark_ernie55_hvq_6dd4b8e3_dspark2_256k.csv)

![ERNIE hVQ through 256K on GB10](../../speed-bench/gb10_spark_ernie55_hvq_6dd4b8e3_256k.png)

### Earlier 2K–64K measurements

On one GB10, the target averaged **1,173.73 prefill and 19.92 plain decode tok/s** at six frontiers from 2K through 64K. The first 2,048 tokens were cold. Each later step reused the preceding story prefix and generated 32 greedy tokens. The time-weighted prefill rate was 1,176.39 tok/s. At 64K the 32K append ran at 1,165.43 tok/s and decode at 19.62 tok/s. [Raw CSV](../../speed-bench/gb10_spark_ernie55_hvq_02d451e4.csv) · [Run conditions](../../speed-bench/gb10_spark_ernie55_hvq_02d451e4.meta.txt)

![ERNIE 5.5 hVQ incremental prefill and plain decode on GB10](../../speed-bench/gb10_spark_ernie55_hvq_02d451e4_ts.svg)

At 2K with 128 greedy outputs, two DSpark proposals raised decode from 20.18 to 23.67 tok/s. With two proposals the same 2K–64K sweep averaged 1,169.98 prefill and 22.96 decode tok/s, each frontier's rate following its acceptance. [DSpark sweep CSV](../../speed-bench/gb10_spark_ernie55_hvq_0b44e7d8_dspark2.csv) · [Verify and host-gap levers](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r4.md) · [Prefill, decode and DSpark rounds](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md) A fresh serial server retrieved the planted code from 1,048,512 uncached HTTP prompt tokens at 566.6 prefill tok/s. [Long-context measurements](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md) · [Initial measurements](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md)

## Solar

Solar Open2 250B MXQ-v1, one GB10, cold `ds4-bench` requests, 64 greedy outputs,
4,096-token chunks, MTP off. The [September 14 round 2](../evidence/campaigns/2026-09/solar-open2-optimization-2026-09-14.md#round-2-skip-redundant-q3-handoff-down-sanitize)
records 1,095.61 prefill / 17.43 decode at 8K and 943.18 / 13.01 at 64K.
Both are medians of three interleaved comparisons under the 300–2200 MHz
clock range; sampled SM clocks were 2190 MHz. Logits and IDs matched byte for byte.

![Solar Open2 clock-capped cold FATTN_WS comparison](solar-open2/solar-open2-2026-09-14-throughput.png)

The curve shows the separate round-1 FATTN_WS off/on comparison. The README
uses the later round-2 result. These are cold benchmark requests, distinct
from HTTP reuse and the earlier uncapped campaigns. Keep the recorded clock
conditions when reproducing the result.

## Motif

Motif-3 MQ87-88's [August 21 C baseline](../evidence/model-family-history.md#motif-3-remesure-on-the-v062-dfm-line-2026-08-21)
records 627.19 prefill / 15.06 decode at 8K + 64 on GB10. It uses a 4,096-token
chunk, aligned-Q8 VMM owner, greedy non-thinking generation and no speculation.
This is inherited `v0.6.2-dfm` evidence, not a fresh Rust-host measurement.

## dots3

dots3-note MQ87's [September 6 campaign](../evidence/campaigns/2026-09/dots3-optimization-2026-09-06.md)
records 604.3 prefill / 16.78 decode at 8K + 64, serial plain decoding on GB10.
The same-binary kill-switch comparisons preserve the frontier argmax, top-10
and all 64 greedy IDs. The result does not qualify later opt-in banks or MTP.

## K2

K2-Horizon MQ87's [September 5 continuation scoreboard](../evidence/campaigns/2026-09/k2-optimization-2026-09-05-cont.md#scoreboard)
contains two all-default round-6 samples: 644.78 / 13.34 and 641.94 / 13.07
prefill/decode. The README retains their ranges rather than selecting the faster
sample. These are fresh GB10 processes, 8K + 64, context 8,257, no MTP or reuse.
The report defines the accepted arithmetic differences and clock conditions.

## K2-Horizon hVQ

K2-Horizon-375B-A23B with 13-bit hVQ routed experts on all 58 MoE layers, a
Q8_0 trunk and NVFP4 K/V
([model card](https://huggingface.co/Baekpica/K2-Horizon-375B-A23B-hVQ-GGUF))
records **711.9 prefill / 13.96 decode** tok/s over 2K–64K at `c089901f`:
medians of three fresh run means across 32 frontiers on one DGX Spark /
GB10. Fresh matched runs of the first serving commit `56c66463` record
619.4 / 12.26, so the gains are **+14.9% / +13.9%**
([raw record](../../speed-bench/gb10_spark_k2h_hvq_aee84ba4.meta.txt), [report](../evidence/campaigns/2026-11/k2h-vq-optimization-2026-11-25.md)).
At 8K + 64 (MQ87's protocol, a full prefill in 4,096-row chunks) three
fresh runs give 1,060.8–1,064.6 / 15.40–15.72 tok/s, against MQ87's
641.94–644.78 / 13.07–13.34.

Every frontier adds 2,048 prompt tokens over the cached prefix and generates
128 forced greedy tokens, with all K/V resident and default PDL; busy clocks
span 2,184–2,190 MHz under the 300–2,200 MHz policy and PSI stayed 0. The
2K–32K summary is 857.6 / 14.89 tok/s.

![K2-Horizon hVQ prefill and decode on one DGX Spark](../../speed-bench/gb10_spark_k2h_hvq_aee84ba4_ts.svg)

## Gemma-4 26B A4B hVQ

The contributor's hVQ measurements below used WMMA expert prefill.
To reproduce that kernel selection, set `DS4_GEMMA4_VQ_WMMA=1`.
The [integration comparison](../evidence/campaigns/2026-12/gemma4-hvq-review.md)
also measures the scalar default against the recipe-only baseline.

On one DGX Spark / GB10, the current full-prompt record is the
[2K–128K campaign](gemma4-hvq-spark-128k-2026-11-29/README.md):
the release resident in unified memory with 2,048-row prefill,
`DS4_GEMMA4_Q8_DOWN_TOK=32`, `DS4_GEMMA4_DRAFTER_DEVICE=1`, MTP draft 2
and 128 greedy tokens in three fresh processes per frontier. Decode peaks at **62.4 tok/s at 8K**; the median of
the three run means is **1,540.02 prefill / 44.30 decode** tok/s, with 1,236.9
prefill and 22.9 decode at 128K. Busy SM clocks held 2,190 MHz under the
300–2,200 MHz policy.

![Gemma-4 26B A4B hVQ prefill and decode on one DGX Spark](../../speed-bench/gb10_spark_gemma4_hvq_bf16_28ff2df3_ts.png)

With E4M3 full-layer rows the same Spark sweep reads **1,354.26 prefill /
44.06 decode** tok/s median of run means, peaks of 1,636.0 and 59.9, and
**799.2 / 21.5 at 128K**
([record](gemma4-hvq-spark-fp8-128k-2026-11-29/README.md)). The
rows save 1.34 GB at 128K over bf16 (1.98 against 3.32 GB) and cost prefill
against it (128K 1,236.9), so the Spark serves bf16 rows; E4M3 is the 12 GiB
enabler. A dedicated 2K–16K E4M3 campaign reads **1,554.92 / 52.80** with
peaks of 1,647.5 at 8K and 60.6 at 4K
([record](gemma4-hvq-spark-fp8-16k-2026-11-30/README.md)); it is
the short-range view of the same lane.

![Gemma-4 26B A4B hVQ 2K-128K with E4M3 full-layer KV on one DGX Spark](../../speed-bench/gb10_spark_gemma4_hvq_fp8_e583f87f_ts.png)

The earlier twin pass recorded **1,223.36 prefill / 25.69
decode** tok/s over 2K–64K (incremental, 2,048 new prompt tokens per frontier,
chunk 512, no drafter); the dense-down Q8_0 twin was **+15.8% prefill** over
the earlier default measured in the same campaign
([raw record](../../speed-bench/gb10_spark_gemma4_hvq_16ecf327.meta.txt)).

On an RTX 4070 SUPER, the current full-prompt record is the
[2K–16K campaign](gemma4-hvq-4070-16k-2026-11-29/README.md):
three fresh processes per frontier, no `--ssd-streaming` flag, a
4 GiB expert cache, MTP draft 2 and 128 greedy tokens. Decode peaks at
**109.6 tok/s at 8K**; the median of the three run means is **2,440.34
prefill / 87.88 decode** tok/s, with 2,787.8 prefill tok/s at 16K. The whole
routed expert set fits the card (2.35 GiB resident spans plus the 4 GiB pool)
and the 8K run logs 1,996,343 cache hits against 3,337 misses, so expert
reads are served from the card. Clocks were unpinned (2,505 MHz median).
The server fits 128K with `DS4_GEMMA4_FULL_KV=fp8` (1.65 GiB of full-layer
rows against 2.89 GiB bf16), a 4,096 MiB pool and a 1,024-row chunk; the
[128K record](gemma4-hvq-4070-fp8-128k-2026-11-29/README.md) carries
the rates. The native 262,144 context is not
qualified on 12 GiB with the drafter; on GB10 it is measured, prefilling the
whole frontier at 929.37 tok/s
([record](gemma4-hvq-spark-native-262k-2026-11-30/README.md)).

![Gemma-4 26B A4B hVQ prefill and decode on one RTX 4070 SUPER](../../speed-bench/rtx4070_super_gemma4_hvq_bf16_834d4136_ts.png)

The 128K FP8 lane carries its own
[2K–128K record](gemma4-hvq-4070-fp8-128k-2026-11-29/README.md):
E4M3 full-layer rows beside MTP draft 2, a 4,096 MiB pool and a 1,024-row
chunk, three fresh processes per frontier. The median of the three run means
is **2,153.06 prefill / 82.88 decode** tok/s; decode peaks at **107.9 tok/s at
8K** and reads **58.1 at 128K**, where prefill is 1,668.3. The E4M3 rows have
no quality verdict yet: the family's paired long-context NLL and top-1 gate is
not recorded.

![Gemma-4 26B A4B hVQ 2K-128K with E4M3 full-layer KV](../../speed-bench/rtx4070_super_gemma4_hvq_fp8_e583f87f_ts.png)

The earlier two-pass 2K–64K record, before the verify-width pass, measured
**2,635.61 prefill / 42.61 decode** tok/s, 8K 2,676.7 and 64K 2,480.2, with
the opt-in dense-down tile 32
([record](../../speed-bench/rtx4070_super_gemma4_hvq_72e0a0fc.meta.txt)). The branch
default is tile 4, bit-identical to the shared kernel and 2,515.6 at 8K; tile
32 moves the 8K frontier by rel-RMS 0.10 and needs the family's paired NLL and
top-1 gate. `DS4_GEMMA4_Q8_DOWN_TOK` selects the dense-down tile; the twin is
on by default and `DS4_GEMMA4_Q8_DOWN=0` restores the shared entry.

## Inkling

Inkling Small MQ85GB's [September 22 capped-clock result](../evidence/campaigns/2026-09/inkling-optimization-2026-09-22.md)
records 452.58 prefill / 13.07 decode for the retained router tile. Workload:
cold 8K + 64, MTP off, chunk 2,048, three interleaved pairs on GB10. SM clocks
were 2190–2197 MHz. The higher unlocked-clock figures are a separate result;
contexts above 8K were not measured in this campaign.

## Step

Step 3.7 Flash MQ83's [capped-clock aggregate](../evidence/campaigns/2026-09/step37-optimization-2026-09-13-r3.md#final-aggregate-ab)
records 1,194.64 prefill / 22.77 decode in the matched final 2K + 64 comparison.
It uses the Q8 MTP sidecar, draft 3, three fresh-process pairs and the same VMM
owner under a 300–2200 MHz GB10 clock range. Logits and tokens match exactly.
The separate 16K result changes the MTP trajectory and is not this table row.

## Ling

Ling-3.0-flash-VL MQ-Q5's [GB10 campaign](../models/ling3-flash-vl.md#cuda-campaign-gb10)
records 1,889 prefill / 24.65 decode at 8K + 64 after PR #48, with busy SM
clocks 2177–2197 MHz. The family has no MTP. Later PR #49/#50 results use
different retained paths and are recorded separately.

![Ling MQ-Q5 2K–64K throughput, #48 vs #49 vs #50](ling3/ling3-flash-vl-2k-64k-throughput.png)

This later card sweep uses one warm session per fresh process. Curves are
per-frontier medians; bands are observed min/max over two #48 runs and three
each for #49 and #50. The [raw CSVs and receipt](ling3-flash-vl-2026-09-17/)
retain the workload and artifact identities.

## MiMo

MiMo-V2.6-Flash-RL mixed quant's [September 26 round 3](mimo2-2026-09-26/README.md#gateup-bounded-scheduling)
records 1,217.76 prefill / 24.44 decode, medians of three fresh samples per arm.
Workload: 8K + 128, chunks 4,096, MTP/DFlash off, shared VMM owner, GB10 under
a 300–2200 MHz clock range. All 152,576 logits and 128 tokens match exactly.
The [media campaign](mimo2-media-2026-09-26/README.md) is separate.

### MiMo MOPD

The [September 30 MOPD round 2](2026-09-30-mimo2-mopd-spark.md#prefill-2-pipelined-down-worklists)
records 1,206.290 prefill / 24.180 decode for the retained ON path at 8K + 128.
Three rotated fresh-process rounds use chunk 4,096, a shared VMM owner and
MTP/DFlash inactive. Busy clocks were 2184–2190 MHz within the 300–2200 range.
The longer 8K + 1,024 check has equal OFF/ON decode medians; it does not reproduce
the short-decode decrease. This is a separate artifact and workload from RL.

## Naive

Naive-N0.5-Flash MQ87's [October 1 paired index result](naive-2026-10-01/README.md#p8-paired-index-score-query-reuse)
records 518.85 prefill / 18.85 ordinary decode for `index2-on` on GB10.
Three fresh processes per side use separate warmups, chunk 2,048 and 32
greedy outputs; all 915,456 checked logits and token/argmax decisions match
exactly. Sampled clocks are 2190–2197 MHz. Native source is `ee28ed26`;
the report pins each round's benchmark bytes and eager/actual-state proofs.
The [September 30 index-packing pair](naive-2026-09-30/index-pack.md)
remains historical. These results do not qualify DSpark acceleration or
long-context serving; use the [family guide](../models/naive-n05-flash.md) for those limits.

## GLM-5.3 Flash VQ

The 19-layer R13+8 release of GLM-5.3 Flash VQ
([model card](https://huggingface.co/Baekpica/GLM-5.3-Flash-VQ-GGUF), HF
`71c73e7e`: routed layers 3–17, 22, 27, 41 and 44 add an 8-bit residual
stage, Q4_K nonexperts unchanged) recorded **1,101.3 prefill / 30.93 decode**
with two embedded MTP drafts in the
[2K–64K sweep](glm53-vq-spark-64k-19-layers-2026-10-19/README.md)
(`94d776ac`). The 14-layer revision (layers 3–16, tag `r13p8-l3-16`)
measured 1,119.6 / 32.02 in the same interleaved runs and binary: prefill
−1.6% from five more layers' residual MMAs, a verify cycle +1.0% from 7.98
instead of 7.85 GB per token, and 2.171 instead of 2.226 tokens per verify
on these continuations. The 19-layer revision lowers held-out PPL from 4.042
to 3.895 and stops looping on long-context served answers (0 of 10 seeds
instead of 4); its 1M quote keeps one bank with 4,096-row prefill chunks.

![GLM-5.3 Flash VQ R13+8 on 19 vs 14 layers on one DGX Spark](glm53-vq-spark-64k-19-layers-2026-10-19/throughput.png)

The 14-layer revision (HF `35d3833d`) recorded **1,113.7 / 31.81** in the
[2K–64K sweep](glm53-vq-spark-64k-r13p8-2026-10-18/README.md)
(`90517b6b`). The previous R13 release measured 1,175.4 / 35.00 in the same
interleaved runs and binary: prefill −5.2% from the residual MMAs, a verify
cycle +5.5% from 7.85 instead of 7.5 GB per token, and 2.226 instead of 2.321
tokens per verify on these continuations. These are medians of three run means
across 32 frontiers in three fresh `ds4-bench` processes per release on one
DGX Spark / GB10: one warm session, 2,048-token incremental prefills and 128
forced greedy tokens per frontier. Clock range 300–2200 MHz; busy clocks
2,177–2,190 MHz.

![GLM-5.3 Flash VQ R13+8 vs R13 on one DGX Spark](glm53-vq-spark-64k-r13p8-2026-10-18/throughput.png)

The R13 release recorded **1,163.5 / 35.08** in the
[2K–64K sweep after the prefill PR](glm53-vq-spark-64k-prefill-2026-10-17/README.md)
(`3dd964ba`, #88).

Incremental prefill falls 7.1% from 4K (1,238.0) to 64K (1,149.9); the 2K point
is each process's first prefill. MTP decode follows draft acceptance on the
generated text (28.7–44.4 per frontier, 2.32 tokens per verify); a verify
cycle averages 66.2 ms. The [sweep at `c5384b5e`](glm53-vq-spark-64k-main-2026-10-17/README.md)
recorded 1,042.2 / 35.12 (2.34 tokens per verify): #88 changed prefill only.
The [earlier October 17 sweep](glm53-vq-spark-64k-2026-10-17/README.md)
(`60d0b689`) recorded 1,022.6 / 24.82 with MTP off; 512-token decodes at 2K
with MTP off measure 25.9 tok/s since `c5384b5e`. A whole 8K prompt (7,936
tokens) prefills at 1,343.8 tok/s (two fresh runs, MTP off). The
[GLM VQ page](../models/glm53-vq.md) records the optimization steps, numerical contract
and quality screens. Throughput does not
qualify serving limits or long-context quality.

### Sage-S2.1-Flash hVQ

On one DGX Spark, the median of three run means over 2K–64K rose from
**1,098.0 to 1,230.3 tok/s for prefill** and **29.94 to 32.51 tok/s for
decode**. Each frontier added 2,048 tokens and generated 128 greedy
tokens. The original media-enabled build used two fixed MTP drafts. The
final build used up to three drafts with a 3.0 confidence margin. Decode
improved at 23 of 32 frontiers and fell from 36.85 to 30.55 tok/s at 32K.

![Sage hVQ incremental prefill and decode on one DGX Spark](../../speed-bench/gb10_spark_sage_hvq_ed42e39d_64k.png)

With 2,048-row chunks, prefill at the 524,288-token frontier rose from
745.86 to 1,015.46 tok/s. The last 57,344 tokens at 1,040,384 ran at
556.61 → 856.73 tok/s. In a separate HTTP test, Sage retrieved the fact
planted midway through a 900,068-token prompt. All throughput measurements
in this section use Sage. Swift and Nex share its tensor shapes and kernels.
[Sweep, long-context curve and raw data](../evidence/campaigns/2026-11/glm53-vq-optimization-2026-11-18.md).

## Ling-3.1-flash VQ

Ling-3.1-flash with GVQ1 routed experts and Q4_K/FP8 nonexperts, v2 trunk
(Q4_K KDA decay/gate, Q8_0 embeddings;
[model card](https://huggingface.co/Baekpica/Ling-3.1-flash-VQ-GGUF)) recorded
**774.1 prefill / 17.70 decode** with MTP off across the 32 frontiers of the
[2K–64K v2 sweep](ling31-vq-spark-64k-v2-2026-10-18/README.md)
(`709cf8df`), and **861.0 / 23.58** with two embedded MTP drafts over 2K–32K
(MTP off on that range: 861.7 / 17.83). These are medians of three run means
in three fresh `ds4-bench` processes per variant on one DGX Spark / GB10: one
warm session, 2,048-token incremental prefills and 128 forced greedy tokens
per frontier. MTP stops at 32K, as in the earlier sweeps. Clock range
300–2200 MHz.

![Ling-3.1-flash VQ prefill and decode on one DGX Spark](ling31-vq-spark-64k-v2-2026-10-18/throughput.png)

Decode gains 16% at 2K and 20% at 64K over v1: Q4_K decay/gate remove
1.85 GB of each token's 12.6 GB of weight reads, and FP8 latent rows shrink
the part that grows with context. Prefill is unchanged within the run spread;
incremental prefill falls 35% from 4K (964.9) to 64K (625.8) as the nine MLA
layers re-expand the latent cache in each step. MTP decode follows draft
acceptance (20.4–30.1 per frontier). The
[prefill-round sweep](ling31-vq-spark-64k-prefill-2026-10-18/README.md)
(`a64e323b`, v1, #93) recorded 778.8 / 14.86 and 859.8 / 21.15; the
[first sweep](ling31-vq-spark-64k-2026-10-18/README.md)
(`4d6f096b`, #92) 669.6 / 15.24 and 751.6 / 20.99. The
[Ling-3.1 page](../models/ling31-flash-vq.md) records the execution paths, serving
shapes and quality screens. Throughput does not qualify serving limits or
long-context quality.

## Ling-3.2-flash VQ

The 12-bit hVQ release uses a Q4_K body and a BF16 vision projector. [Model card](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF)

Two embedded MTP drafts reached **1,081.7 prefill / 24.66 decode** tok/s over
2K–64K on one DGX Spark. MTP off reached **1,089.4 / 19.06** at
`11fcbd0d`. These are medians of three fresh run means per mode with
2,048-token incremental prefills and 128 greedy tokens at each frontier.
[Measurements and ranges](ling32-flash-vq-spark-64k-2026-12-12/README.md) · [Previous sweep](ling32-flash-vq-spark-64k-2026-12-10/README.md)

![Ling-3.2 Flash VQ prefill and decode on one DGX Spark](ling32-flash-vq-spark-64k-2026-12-12/throughput.png)

In separate paired tests, the three MLA changes raised cold 64K prefill
by 1.93% and subsequent 2K appends by 3.88%. Vision attention cut total
time to first token over six warm requests by 42.9%. Reading weights ahead
reduced first-image latency by 48.6% with a cold page cache.
[Round measurements and quality limits](../evidence/campaigns/2026-12/ling32-long-vision.md) · [Earlier 1M runs](../models/ling32-flash-vq.md#1m-context-yarn)

## Ling-3.3-flash VQ

The 12/13-bit hVQ release has a Q4_K body, sparse attention and a DSpark drafter. [Model card](https://huggingface.co/Baekpica/Ling-3.3-flash-VQ-GGUF)

DSpark reached **1,341.8 prefill / 25.85 decode** tok/s over 2K–64K on one DGX Spark, the target alone **1,346.7 / 19.42**, at `c45751be`. These are medians of three fresh run means per mode with 2,048-token incremental prefills and 128 greedy tokens at each frontier. [Measurements and ranges](ling33-flash-vq-spark-64k-2026-12-27/README.md)

![Ling-3.3-flash VQ prefill and decode on one DGX Spark](ling33-flash-vq-spark-64k-2026-12-27/throughput.png)

At 200,000 tokens decode takes 19.21 tok/s with every sparse row resident and 18.08 with 131,072 of them, the rest on the SSD; prefill keeps 1,395–1,399 tok/s. A 1,040,115-token chat prefilled at 1,198 tok/s over HTTP and decoded its next turn at 21.2. [Rounds and output checks](../evidence/campaigns/2026-12/ling33-gb10.md)

## Beam-1.0 VQ

Beam-1.0-501B-A23B with GVQ1 routed experts (13-bit on layers 3–10, 12-bit
above) and Q4_K nonexperts
([model card](https://huggingface.co/Baekpica/Beam-1.0-501B-A23B-VQ-GGUF))
recorded **1,241.2 prefill / 25.23 decode** across the 32 frontiers of the
[2K–64K sweep](beam-vq-spark-64k-2026-10-21-tuned/README.md)
(1,326.0 / 26.03 to 32K), medians of three run means in three fresh
`ds4-bench` processes on one DGX Spark / GB10, after the
[October 21 optimization round](../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md) (830.4 /
15.86 [before it](beam-vq-spark-64k-2026-10-21/README.md)). Decode
falls from 26.61 at 2K to 23.67 at 64K; prefill peaks at 1,413.7 at 4K and
ends at 1,087.2. With the DFlash2 drafter (draft 7, margin 2) the same
raw-prose sweep runs 1,225.7 / 24.73; five greedy chat prompts gain 22%
(26.23 → 32.03 tok/s). The [Beam page](../models/beam-vq.md) records the execution
paths, the Harmony protocol, DFlash2 and the quality gates. Throughput does
not qualify serving limits or long-context quality.

![Beam-1.0 VQ prefill and decode on one DGX Spark](beam-vq-spark-64k-2026-10-21-tuned/throughput.png)

## MiniMax-M3.1-Flash VQ

MiniMax-M3.1-Flash with GVQ1 routed experts (13-bit on all 57 MoE layers, an
8-bit residual stage on 20) and Q4_K nonexperts
([model card](https://huggingface.co/Baekpica/MiniMax-M3.1-Flash-VQ-GGUF),
unchanged release) recorded **1,011.0 prefill / 22.10 decode** in the fresh
[October 27 2K–64K sweep](minimax-vq-spark-64k-2026-10-27/README.md),
after [three prefill and three decode rounds](../evidence/campaigns/2026-10/minimax-vq-optimization-2026-10-27.md).
These are medians of three fresh-process run means, with gated DSpark draft
3 (2K–32K: 1,033.1 / 21.90). Each frontier adds 2,048 prompt tokens and
generates 128 forced greedy tokens, then restores the prompt snapshot.
The session allocates 524,288 tokens with SSD-tier K/V; the prefill cap is
2,048 rows (1.00 GiB workspace). The operator's 300–2200 MHz policy is
preserved; busy SM clocks are 2,177–2,190 MHz, PSI zero, minimum available
RAM 5.88 GiB. Main CPU 5 and helpers on `5-9,15-19` are recorded.

Run means span 0.19% prefill / 1.39% decode. Short-frontier decode is less
stable because the timing-based gate changes call sequences: at 58K,
48 / 48 / 74 calls produce the same 128 tokens at 27.11 / 26.92 / 22.71
tok/s. The graph preserves those min–max bands. At 64K the frontier medians
are **966.6 / 19.80**; this is incremental prefill and adaptive drafting,
distinct from the resident plain-decode adoption protocol.

The [October 24 sweep](minimax-vq-spark-64k-2026-10-24-gate/README.md)
(905.1 / 19.56, `ff430197`) remains historical. Its clock metadata is
unreconciled, and runtime/workspace/receipt collection differ, so no
cumulative A/B percentage is claimed. The [MiniMax page](../models/minimax-vq.md)
retains the dated long-context records. These text measurements do not
extend serving limits, vision or long-context quality qualification.

![MiniMax-M3.1-Flash VQ prefill and decode on one DGX Spark](minimax-vq-spark-64k-2026-10-27/throughput.png)

## A.X-K2 VQ

A.X-K2 with GVQ1 routed experts (10-bit on layers 16, 20, …, 40, 9-bit on the
other 53) and Q4_K/Q8_0 nonexperts
([model card](https://huggingface.co/Baekpica/A.X-K2-VQ-GGUF)) recorded
**387.4 prefill / 15.25 decode** across the 32 frontiers of the
[October 29 2K–64K sweep](axk2-vq-spark-64k-2026-10-29/README.md)
(452.9 / 15.57 to 32K), medians of three run means in three fresh
`ds4-bench` processes on one DGX Spark / GB10, measured code `8bb463ed`.
Every frontier adds 2,048 prompt tokens over the cached prefix and generates
128 forced greedy tokens. CPU 9 is fixed; busy SM clocks are 2,184–2,190 MHz
under the unchanged 300–2,200 MHz policy. Run means span 386.94–388.50
prefill and 15.02–15.29 decode; the remaining decode variation and observed
power-cap samples are retained in the receipt.

Prefill falls from 602.4 at 2K to 282.6 at 64K, where the DSA indexer scores
every causal key per row and layer; decode falls from 15.95 to 14.71. The
[campaign](../evidence/campaigns/2026-10/axk2-optimization-2026-10-29.md) records three prefill and three
decode adoptions, their separate paired gains and resource costs. The
[October 27 sweep](axk2-vq-spark-64k-2026-10-27/README.md) remains
historical; no cumulative A/B percentage is inferred from it. The release
has no drafter. The [A.X-K2 page](../models/axk2-vq.md) retains the dated quality and
serving receipts; this text throughput campaign does not extend them.

![A.X-K2 VQ prefill and decode on one DGX Spark](axk2-vq-spark-64k-2026-10-29/throughput.png)

## MiMo-V2.6-Flash VQ

MiMo-V2.6-Flash-RL UNCENSORED with GVQ1 routed experts (13-bit on all 47
MoE layers, an 8-bit residual stage on 32) and Q8_0 nonexperts
([model card](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-UNCENSORED-VQ-GGUF);
the [RL release](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-VQ-GGUF)
shares its runtime and shapes) recorded **1,294.9 prefill / 23.96 decode**
without drafting across the 32 frontiers of the
[October 31 2K–64K sweep](mimo2-vq-spark-64k-2026-10-31/README.md)
(2K–32K: 1,400.4 / 24.46), and **1,292.2 / 26.35** with two embedded MTP
drafts, the server default. These are medians of three run means in three
fresh `ds4-bench` processes per variant on one DGX Spark / GB10, measured
code `2fa8c08e`: 2,048-token incremental prefills and 128 forced greedy
tokens per frontier. Busy SM clocks 2,177–2,190 MHz under the
300–2,200 MHz policy; minimum available memory 23.31 GiB, PSI 0.

Prefill falls from 1,492.2 at 2K to 1,106.1 at 64K (25.9% lower), decode
from 24.86 to 23.04. The October 30 sweep measured 1,226.5 / 23.97 and
998.0 at 64K: full-layer prefill now scores E4M3 queries against the stored
E4M3 keys, and the MTP blocks see the prompt within their 128-position
window. MTP decode on this forced novel continuation follows each
frontier's acceptance (22.8–32.4; mean gain 10%); on chat prompts two
drafts decode 25.4–36.3 tok/s against 24.9–25.1 plain
([optimization report](../evidence/campaigns/2026-10/mimo2-vq-optimization-2026-10-31.md)). The
[MiMo VQ page](../models/mimo2-vq.md) records the execution paths, serving plans and
quality gates. Throughput does not qualify serving limits or long-context
quality.

![MiMo-V2.6-Flash VQ prefill and decode on one DGX Spark](mimo2-vq-spark-64k-2026-10-31/throughput.png)

## Inkling-2-Small VQ

Inkling-2-Small with 12-bit hVQ routed experts on all 48 layers, a Q4_K body
and NVFP4 full-layer K/V
([model card](https://huggingface.co/Baekpica/Inkling-2-Small-VQ-GGUF))
records **1,428.9 prefill / 31.53 decode** tok/s without drafting over
2K–64K at `496f315e`: medians of three fresh run means across 32 frontiers
on one DGX Spark / GB10. Fresh matched runs of the starting `4242cf82`
record 1,239.9 / 29.72, so the gains are **+15.2% / +6.1%**
([raw record](../../speed-bench/gb10_spark_inkling2_31efb8d0.meta.txt), [report](../evidence/campaigns/2026-11/inkling2-optimization-2026-11-25.md)).
The [November 15 record](../../speed-bench/gb10_spark_inkling2_671bc661.meta.txt)
at `457e60f4` was 1,248.1 / 29.79 ([six-round report](../evidence/campaigns/2026-11/inkling2-optimization-2026-11-14.md)).

Every frontier adds 2,048 prompt tokens over the cached prefix and generates
128 forced greedy tokens, with all K/V resident and default PDL. Final run
means span 1,428.6–1,435.7 prefill and 31.30–32.04 decode; busy clocks read
2,184–2,190 MHz under the 300–2,200 MHz policy. The six runs kept at least
5.68 GiB available, with PSI 0 once the model was resident. The 2K–32K
summary is 1,494.0 / 32.17 tok/s. The same steps to 258K gain 24.3% /
11.4% on average and 37.1% / 19.2% at the 258K frontier; a cold 64K prompt
runs 1,574.9 / 30.59 against 1,238.4 / 27.77 (4,096-row chunks: contexts of
at most 262,144 tokens; past that 1,424 tok/s).

The plot shows the median prefill run; raw files preserve all repeats. The
[family page](../models/inkling2-vq.md#performance) has the long-context, SSD-tier
and DSpark measurements.

![Inkling-2-Small VQ prefill and decode on one DGX Spark](../../speed-bench/gb10_spark_inkling2_31efb8d0_ts.svg)

## DeepSeek V4.1

DeepSeek V4.1 Flash `vq8sh14-q4k-mtpnative`, original Engram tables and
`grrb-code_fit_n15360-engine` recorded **1,039.65 prefill / 38.17 decode**
in the [October 13 2K–64K campaign](ds41-spark-64k-2026-10-13/README.md).
These are medians of three run means across 32 frontiers, using three fresh
Rust-server processes on one DGX Spark / GB10. Each request prefills its full
prompt with zero KV reuse and generates 128 greedy tokens with automatic
embedded MTP. Clock range remains 300–2200 MHz; request-clock medians were
2,184–2,190 MHz.

![DeepSeek V4.1 Flash prefill and decode on one DGX Spark](ds41-spark-64k-2026-10-13/throughput.png)

The warm path is measured separately, because the cache that holds the sidecar
mount and the engram open across requests is invisible to a zero-reuse sweep.
The [warm-path campaign](ds41-warmpath-2026-10-13/README.md) runs the
author's five-case HTTP suite on the archived case bytes and reads warm-prefix
TTFT at **190.9 → 15.1 ms** on the 54-token prose case, 196.7 → 17.3 and
194.1 → 14.1 ms on the other short cases, and 265.7 → 99.1 and 273.4 → 99.5 ms
on the two long ones (medians; 45 samples over three passes against the archived
pre-change pass). Cold first-touch TTFT improves as well (0.657 → 0.427 s on the
same prose case) and decode stays at parity, so the warm cell is not bought with
a slower cold path or slower decode.

![DeepSeek V4.1 warm path: cache off against cache on](ds41-warmpath-2026-10-13/bench-compare.png)

[JLFN](https://github.com/JLFN) ported DeepSeek V4.1 Flash serving to
`ds4-dfm-rs` ([#80](https://github.com/Baekpica/ds4-dfm-rs/pull/80)), using the
[YoungAi engine](https://github.com/fodelf/YoungAi) and
[VQ model artifacts](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash).
Curves show per-frontier medians; bands retain the observed min–max. The
[Prefill and Decode tables](ds41-spark-64k-2026-10-13/tables.md)
list all 96 samples and actual input counts. The 64K frontier has
66,608 actual input tokens and records
**969.5 prefill / 39.8 decode** at the median.

The graph follows the Qwen card's presentation, but Qwen uses incremental
prefill and this sweep uses full prompt prefill. They are separate workloads.
The [earlier review qualification](ds41-spark-review-2026-10-13/README.md)
retains source parity, serving gates and the supplied 40K screenshot comparison.
This campaign establishes throughput on the recorded serial corpus, without
extending broad long-context quality, 1M throughput or concurrent-bank claims.

## Bonsai

Prism Bonsai 2 27B PQ2_0's [September 30 prefill evidence](../releases/bonsai-perf-2026-09-30.md#evidence)
uses an **RTX 4070 SUPER**, not GB10. Three fresh-server pairs on a 2,140-token
prompt with 64 outputs record mean prefill 1,023.3; the same tiled runs decode
at 18.00 / 17.50 / 18.00. The README reports that observed decode range.
Loaded clocks were 2775–2790 MHz. IDs matched the control.

The [later split-K report](../releases/bonsai-splitk-2026-09-30.md) measures 15K/30K
workloads. Its decode figures are not combined with this earlier prefill row.

## MiniMax-H3 video and audio

H3 is diffusion generation; its measurements are seconds per clip. The
[October 26 GB10 validation](../evidence/campaigns/2026-10/minimax-h3-validation-2026-10-26.md) pins the BF16
model, runtime, full 50-layer stack, seed, prompt, conditioning and outputs.

| Entry point | Workload | Observed wall time | Scope |
|---|---|---:|---|
| Rust CLI / h3.c | 512×512, 56 frames, 20 steps | 762.36 / 764.62 s | Identical MP4; one matched pair |
| Native local API | 768×768, 107 frames, 2 steps | 1,340.264 s | Create through completed download, with 10-second polling |

The CLI denoise phase took 620.051 s. The larger API workload spent
975.987 s denoising and 263.217 s decoding video. These runs establish
execution cost and bounded correctness; they do not establish sustained
throughput, 20-step API performance or a Rust speedup. The two-step API clip
is an execution check rather than quality evidence.

## Measuring and qualifying changes

- [ds4-perf](../playbooks/profiling.md): inspection, profiling, paired comparisons and serving workloads.
- [Optimization playbook](../playbooks/optimization.md): bottlenecks and numerical contracts.
- [Speed benchmarks](../../speed-bench/README.md): manual sweeps and plot generation.
- [Contributing](../../CONTRIBUTING.md#performance-and-profiling): fresh processes, matched settings and required proofs.

Use unprofiled timing for throughput; use profiler captures to explain the
execution path. Preserve the exact model, quant, prompt, cache state, context,
output, bank count and clock conditions. A kernel speedup alone does not
establish end-to-end improvement.

Release qualification remains in the [release ledgers](../README.md#release-ledgers)
and [migration evidence](../evidence/migration/README.md). The original split matrix,
Qwen ABBA/soak, RC.3 serving checks, GLM smoke and K2 admission gates have their
own commits and workload limits. Historical PASS results do not qualify a
different artifact, a larger prompt or the current machine's live service.
