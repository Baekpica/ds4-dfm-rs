# ERNIE 5.5 Flash Preview hVQ at long context on GB10

Three CUDA changes speed up prefill. Two reduce the time per target
decode step. At the 256K frontier,
the last 128K append with two DSpark proposals rose from **947.85 to
981.24 tok/s** and generation rose from **24.68 to 24.89 tok/s**.
[Both modes at all eight lengths](#matched-long-context-sweep)

| Commit | Measured change | Median gain over preceding path |
|---|---|---:|
| `3fca1592` | [Gate and pack activations](#gate-and-quantize-the-attention-output), cold 32K | +1.35% |
| `c21b3267` | [Stage sparse keys](#stage-selected-ids-in-full-sparse-attention), cold 32K | +2.24% |
| `150eac2c` | [Read contiguous HCA history](#read-hca-as-two-spans), 32K append to 128K | +0.60% |
| `1b43d8ef` | [Parallel expert selection](#parallel-top-ten-for-the-dual-router), plain decode at 68K | +0.41% |
| `6dd4b8e3` | [Expert sum and RMS](#reduce-and-normalize-the-expert-latent), plain decode at 68K | +0.36% |

## Measurement

Base `9f605a5e`, [Preview R13+8](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF/tree/ea01bb256530b6f78395cbc9cf825d1a1b5a18ac)
([part hashes](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF/blob/ea01bb256530b6f78395cbc9cf825d1a1b5a18ac/release.json),
manifest SHA-256 `fdd0677983509765036d4e585a72c6e638307b49f0c68271f2f1c9ab1b39a958`).
One DGX Spark, 48 SMs, driver 620.70.10, CUDA 13.5.79, runtime
13.5.76, cuBLAS and cuBLASLt 13.11.0.59. The enabled clock service
applied 300–2,200 MHz on boot `bd9b2e59-46c4-4905-a6c3-c20c5a63d080`.
Build with `make -j6 CUDA_ARCH=sm_121 ds4-bench-perf`.

Each arm starts a fresh process on cores 5–9 and 15–19 after dropping the
page cache. One bank, native 1,048,576 allocation, 2,048-row chunks,
resident input embedding, no disk KV. The host guard reserves 2 GiB,
trips at 2 GiB available or 40% full PSI and caps the scope at available
memory minus the reserve. The allocation describes capacity. The actual
prompts are shorter.

For each change, set just its `DS4_ERNIE55_*` switch to 0 or 1 in the same
binary with the preceding changes enabled. Run off/on, on/off, off/on.
The first frontier starts empty. The next restores the prompt snapshot
and appends 4,096 tokens except in the HCA span round, which adds 32,768. Plain greedy generation includes the first step.
Tables give tok/s in pair order. Each frontier dump contains 201,216
logits, the greedy IDs and per-step emitted counts.

```sh
python3 -c 'from pathlib import Path; p = Path("tests/long_context_story_prompt.txt"); Path("story.txt").write_bytes((p.read_bytes()+bytes([10]))*4)'
python3 tools/host_memory_guard.py --max-gib 128 --high-gib 128 \
  --reserve-gib 2 --trip-gib 2 --psi-full-limit 40 --log "$log" -- \
  taskset -c 5-9,15-19 ./ds4-bench-perf --cuda -m "$model" \
    --prompt-file story.txt --ctx-alloc 1048576 --ctx-start 32768 \
    --ctx-max 36864 --step-incr 4096 --gen-tokens 32 \
    --dump-frontier-logits-dir "$dump" --csv "$csv"
```

Nsight Systems 2026.5.2 (`--sample=none --cpuctxsw=none --trace=cuda,nvtx
--cuda-graph-trace=node`) attributes the 65,536-token cold prompt,
4,096-token append and 16-token decodes within Rust NVTX ranges.
Only unprofiled runs enter the speed comparisons. Nsight Compute 2026.4.1
ran on isolated kernels only, with `--clock-control none --cache-control none`.
Use 240 GB/s streaming and 107.8 BF16 TFLOP/s at 2,190 MHz as
[reference ceilings](../../../hardware/gb10.md).

## Gate and quantize the attention output

In the base trace the GPU was busy for 99.13% of the 56.15 s cold
prefill. Routed MMAs took 28.03% and dense MMQ took 17.38%. For the
attention output, a separate sigmoid gate and MMQ activation quantizer
took 1,290 and 585 ms together across 37 HCA and six DSA layers per
chunk. They took 80.9 and 36.8 ms in the 3.62 s append.

Replaying the same kernels on synthetic 2,048 × 8,192 rows took 826 and
355 µs in NCU. The two working sets exceed L2. Their logical traffic
(201 and 86 MB) implies 244 and 242 GB/s. A faster copy had little room.
`ernie_gate_q8` writes the four scales and 128 signed codes of each MMQ
D4 block in the released expert intermediate, saving an F32 store and
load per element. The prequantized MMQ adapter zeros its tail and uses
the same finite BF16 write-back. No extra allocation. Up to eight rows
retain the previous path.

For HCA the input rounds before the gate. DSA gates the unrounded
head mix. Both round the product. `tests/test_ernie55_group` compared
every packed byte with the separate gate and stock quantizer, including
zero groups at 9 and 2,048 rows for both widths.

In separate CUDA event runs, 2,048-row HCA fell from 1.18–1.24 to
0.67–0.69 ms and DSA from 2.36–2.41 to 1.33–1.34 ms. All six runs
with `DS4_ERNIE55_GATE_Q8` (binary SHA-256
`ab5882828397b7a04d821bb4b81fb1c33aaa1216b12a6fbaf2237bb12bacc1e7`)
matched all dumped logits and IDs. The decode path was unchanged.

| Workload | Off | On | Median change |
|---|---|---|---:|
| Cold prefill | 1,179.59, 1,179.66, 1,175.65 | 1,200.20, 1,189.60, 1,195.57 | +1.35% |
| Decode after cold | 19.58, 19.61, 19.59 | 19.58, 19.61, 19.64 | +0.10% |
| Append | 1,177.31, 1,181.70, 1,178.95 | 1,205.24, 1,190.92, 1,197.45 | +1.57% |
| Decode after append | 19.72, 19.73, 19.73 | 19.71, 19.71, 19.72 | -0.10% |

At 64K the fused kernel took 1,059 ms cold and 66.2 ms on append.
The other activation quantizers still ran. Both profiled frontiers
matched the baseline dumps.

## Stage selected IDs in full sparse attention

With gate packing enabled, DSA attention took 3.27 s of the 55.14 s cold
prefill and 210 ms of the 3.57 s append (17.51 ms per layer per chunk).
QK and PV alone require about 584 GFLOP for 2,048 queries, 64 heads,
2,176 keys and 512 latent columns, or 5.42 ms at peak before rotary work.

The isolated replay kept the 656-byte FP8 latent, four scales, rotary
coordinates and sinks. It used synthetic values and strided selections
rotating through a 64K prefix. Locality therefore differs from the story.
NCU measured 18.47 ms, 31% tensor throughput, 255 registers per thread and
21.2 million local load requests. Each warp fetched four IDs before
starting its dependent copies and read each row's scales synchronously.

When a chunk begins at or beyond 2,176 and has at least 32 queries,
`ax_fa_keys::ernie_full` always processes four recent tiles then 64
selected tiles. Reuse the two mask buffers to prefetch IDs one tile
ahead. Copy the four aligned scales with the row. The existing wait
and block barrier cover both. No new scratch or change to persistent KV,
selector, normalization, split decode or earlier rows.

In CUDA event timings, specializing the complete tiles and copying
scales asynchronously took 15.49–16.20 ms. Including ID prefetch took
12.88–14.29 ms against 18.80–19.49 ms in the same replay. A 128K
dispersed synthetic walk took 15.69–16.80 vs 20.12–21.15 ms.
All F32 latent outputs matched. `tests/test_ernie55_attention` covers
the dense transition, the first eligible position, ring wraps and sinks.
All six `DS4_ERNIE55_MLA_FULL` processes matched the frontier dumps
(binary SHA-256 `e839b4ad0d50c930c4b13517b6f8ae616ab773ea1a676c4b05815fc792cd4ff4`).

| Workload | Off | On | Median change |
|---|---|---|---:|
| Cold prefill | 1,192.90, 1,202.23, 1,194.08 | 1,220.83, 1,215.81, 1,221.95 | +2.24% |
| Decode after cold | 19.61, 19.65, 19.63 | 19.63, 19.60, 19.57 | -0.15% |
| Append | 1,197.15, 1,204.54, 1,195.57 | 1,227.21, 1,225.56, 1,226.83 | +2.48% |
| Decode after append | 19.73, 19.72, 19.70 | 19.72, 19.71, 19.68 | -0.05% |

DSA attention in the next trace took 2.23 s cold and 138 ms on append.
Both the 64K and 68K dumps matched. The decode dispatch did not change.

## Read HCA as two spans

At `c21b3267`, the 37 HCA layers spent 2,586 ms in tiled attention
on the 64K prompt. The append took 3,481 ms, including 230 ms (6.60%)
for 74 HCA tiles of 2,048 queries. With about 648 keys per query,
QK and PV require 174 GFLOP per layer and chunk, about 1.61 ms at peak.

The BF16 replay used synthetic queries, a raw ring and the compressor
rows at 65,536 past tokens with zero sinks. NCU with a 2,176-row ring
measured 3.12 ms, 53.6% tensor utilization, 90.3% L2 hits and 16.5%
occupancy at 255 registers per thread. The tile computed ring offsets
and passed arbitrary key IDs through shared memory even though only
the tail can be masked.

`ernie_hca_prefill` wraps the start once per query. The first four tiles
read the raw window. Remaining tiles walk the contiguous BF16 history,
clamp padded addresses and zero-fill padding. The softmax checks the
valid length directly. Same scratch, key order, sinks, arithmetic and KV.
The specialization needs BF16 queries and output, at least 32 rows and
a starting position of 32,768 or later. Split decode is unchanged.

In unprofiled CUDA events with the production 2,175-row ring, median
times for five batches of eight calls changed from 2.203 to 2.176 ms
at 32K, 3.075 to 2.896 ms at 64K, 4.965 to 4.667 ms at 128K and
8.837 to 8.287 ms at 256K. All output bytes matched.
`tests/test_ernie55_attention` checks wraps, sinks, tail padding and
the compressor boundary against the original tile and scalar reference.

For `DS4_ERNIE55_HCA_SPAN` (binary SHA-256
`f16c06c8fb1cb74fecd09f14af248cd9b256ea9743aa56282d929100c7df5161`),
repeat the story twelve times. Start at 131,072 and append 32,768
to reach 163,840. Generate 32 tokens at each frontier.
The six frontier files per process (logits, IDs and step counts at
two positions) matched across all six processes.

| Workload | Off | On | Median change |
|---|---|---|---:|
| Cold prefill | 1,167.77, 1,166.02, 1,162.50 | 1,170.09, 1,170.22, 1,171.60 | +0.36% |
| Decode after cold | 19.08, 19.06, 19.07 | 19.12, 19.06, 19.03 | -0.05% |
| Append | 1,052.34, 1,051.93, 1,048.14 | 1,058.28, 1,058.26, 1,059.34 | +0.60% |
| Decode after append | 18.99, 19.03, 19.05 | 19.01, 19.00, 18.94 | -0.16% |

The cold and append ranges separated in all three pairs. The two
median decode shifts stayed within 0.03 tok/s, with a 0.11 tok/s
drop on the last append. Narrow rows never enter the new tile.

On the next trace, HCA took 2,550 ms across the 64K prompt including
the original kernel below 32K. The 4K append took 222.4 ms in the new
tile against 229.7 ms previously. Both frontier dumps matched.

## Parallel top ten for the dual router

After `150eac2c`, the 68K trace spent 824.8 ms on 16 decode steps,
98.89% on device. Choosing ten experts in each of 42 layers took
5.49 ms (0.67%, 8.17 µs per call). Two arrays of 512 F32 logits,
the bias, ten scales, IDs and probabilities total under 7 KB, or
less than 0.03 µs at peak bandwidth. One thread scanned 16 warp
maxima per selection. The other 15 warps waited at the barrier.

NCU on one 512-thread CTA with warm synthetic logits found 0.25
eligible warps per scheduler and 10.5 of 20.05 cycles per instruction
waiting at a block barrier. Keep all 16 warps. Reduce finite FP32
ranks as order-preserving unsigned keys with a single key
for both signs of zero. Two ballots choose the lowest warp and lane
on ties. The winning lane stores the original unbiased score. The sum,
normalization order and per-expert scales stay unchanged. Nonfinite
ranks and pre-SM80 builds retain the original comparison path.

Unprofiled CUDA events for the selection prototype gave medians
of 7.27 → 3.20 µs for one row and 128.59 → 44.91 µs at 2,048.
The integrated kernel also checks for nonfinite ranks.
`tests/test_ernie55_routes` compared all IDs and weights on tied
zero ranks, negative ranks and biased selections.

For `DS4_ERNIE55_ROUTER_WARP` (binary SHA-256
`b114aaa8c64a7300880aa92a0ab41fba7dfee3f56339c9f4772e754a994ed1c2`),
start at 65,536 and append 4,096. Generate 256 tokens per frontier.

| Workload | Off | On | Median change |
|---|---|---|---:|
| Cold prefill | 1,213.69, 1,214.67, 1,211.85 | 1,215.47, 1,215.84, 1,216.61 | +0.18% |
| Decode after cold | 19.58, 19.59, 19.58 | 19.67, 19.64, 19.66 | +0.41% |
| Append | 1,178.93, 1,175.59, 1,175.88 | 1,181.65, 1,179.36, 1,178.44 | +0.30% |
| Decode after append | 19.56, 19.57, 19.58 | 19.65, 19.64, 19.65 | +0.41% |

At each decode frontier the slowest run with parallel selection beat
the fastest run with the original router.
All six processes produced identical logits, IDs and cycle counts. The
same selection also runs at prefill width.

The next 68K trace measured 4.12 µs per router call, 2.77 ms for
16 tokens. Cold 64K routing fell from 174.6 to 65.0 ms. Both dumps
matched the pre-change trace.

## Reduce and normalize the expert latent

After `1b43d8ef`, the 68K trace spent 818.4 ms on 16 steps, 98.91%
on device. Reducing ten 2,048-channel expert outputs took 1.14 ms
and the following 672 RMS normalizations took 4.46 ms. Together
they cost 0.68% of decode. Even counting two latent reads and an
intermediate write, about 119 KB per layer would take 0.50 µs at
peak bandwidth. These narrow rows took 8.33 µs.

An isolated one-row replay reduced synthetic BF16-valued down
projections with ten probabilities, then applied BF16 norm weights.
NCU saw 23.9 of 31.46 cycles per issued instruction waiting on
L1TEX data in the norm. The runtime-width loop serialized loads
and read the intermediate twice. With eight channels per lane,
the median unprofiled time for both kernels dropped from 5.12
to 3.35 µs. Fusing the same layout with the expert sum took
3.02 µs against 5.09 µs in that pair. The prototype used 40
registers per thread without spills. Inputs were warm and timings
include launch overhead.

`ernie_latent_norm` applies to one through eight rows. Keep each
expert sum in order, round before squaring, sum squares in the
original 256-thread order and round the weighted output. No new
scratch. Wide prefill keeps its separate norm after the gather.
`tests/test_ernie55_routes` compared every output with separate
reduction and norm on the fixture's expert projections for all
eight widths.

For `DS4_ERNIE55_LATENT_NORM` (binary SHA-256
`a221be35ff52dcd4f41e940c393b2ed871a6e76a31e70238f15af25b4040fcf7`),
use the same 64K and 68K frontiers with 256 generated tokens each.

| Workload | Off | On | Median change |
|---|---|---|---:|
| Cold prefill | 1,210.40, 1,211.00, 1,213.47 | 1,220.62, 1,217.70, 1,218.84 | +0.65% |
| Decode after cold | 19.68, 19.64, 19.63 | 19.72, 19.71, 19.73 | +0.41% |
| Append | 1,176.58, 1,174.00, 1,177.28 | 1,181.67, 1,181.60, 1,181.15 | +0.43% |
| Decode after append | 19.67, 19.64, 19.63 | 19.71, 19.70, 19.73 | +0.36% |

All six processes matched both frontier dumps including 256 IDs.
The on and off decode ranges separated. The full prefill chunks
never run this specialization. Their sub-percent variation remains
unattributed.

In the final 68K trace, the fused kernel took 2.64 ms for the same
672 calls (3.93 µs each). Decode used 42 fewer launches per step.
All six traced binaries matched both frontier dumps.

## Run stability

Across the 30 unprofiled processes the guard exited cleanly, the
lowest sampled available memory was 14.47 GiB and peak full PSI
avg10 was zero. Of 4,547 samples at ≥70% GPU use the SM clock
range was 2,177–2,190 MHz (2,184–2,190 outside the 128K round).
Temperatures reached 78.57 °C. NVML reported the software power cap
in 136 busy samples across both arms, and the reliability policy
in the rest. Neither thermal slowdown bit appeared in those samples.

## Matched long-context sweep

Compare `9f605a5e` → `6dd4b8e3` in tok/s with all five changes at their
defaults. Each revision ran once per mode in a fresh Rust benchmark
process. Use the twelve-copy story, `--ctx-start 2048 --ctx-max 262144
--step-mul 2 --gen-tokens 64`, and `--mtp-draft 2` only for DSpark.
The earlier one-change comparisons provide the repeats. K means 1,024.
At 256K only the added 128K counts toward prefill throughput.

| Context | Added | Plain prefill | Plain decode | DSpark prefill | DSpark decode | Cycles |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2K | 978.35 → 1,015.15 (+3.76%) | 20.09 → 20.22 (+0.65%) | 985.23 → 971.20 (-1.42%) | 25.64 → 25.81 (+0.66%) | 33 |
| 4K | 2K | 1,219.04 → 1,236.47 (+1.43%) | 19.97 → 20.05 (+0.40%) | 1,204.48 → 1,222.54 (+1.50%) | 21.14 → 21.28 (+0.66%) | 40 |
| 8K | 4K | 1,224.73 → 1,256.99 (+2.63%) | 19.91 → 20.04 (+0.65%) | 1,203.83 → 1,252.19 (+4.02%) | 23.65 → 23.75 (+0.42%) | 36 |
| 16K | 8K | 1,209.99 → 1,248.63 (+3.19%) | 19.87 → 20.01 (+0.70%) | 1,195.74 → 1,236.83 (+3.44%) | 19.55 → 19.70 (+0.77%) | 43 |
| 32K | 16K | 1,187.63 → 1,226.73 (+3.29%) | 19.76 → 19.90 (+0.71%) | 1,175.93 → 1,214.98 (+3.32%) | 23.84 → 24.06 (+0.92%) | 35 |
| 64K | 32K | 1,167.05 → 1,207.78 (+3.49%) | 19.60 → 19.69 (+0.46%) | 1,155.25 → 1,181.58 (+2.28%) | 23.17 → 23.39 (+0.95%) | 36 |
| 128K | 64K | 1,095.41 → 1,133.82 (+3.51%) | 19.23 → 19.33 (+0.52%) | 1,085.29 → 1,125.48 (+3.70%) | 22.93 → 23.17 (+1.05%) | 36 |
| 256K | 128K | 955.30 → 987.16 (+3.34%) | 18.79 → 18.90 (+0.59%) | 947.85 → 981.24 (+3.52%) | 24.68 → 24.89 (+0.85%) | 33 |

Within each mode, all 24 files matched byte for byte between revisions
(eight full frontier logits, eight sequences of 64 IDs and eight cycle
records). Plain decode took 64 steps each time. The cycles column
counts two-proposal DSpark steps including the anchor. Compare DSpark
at the same prefix across builds. The continuation changes by prefix,
so its acceptance affects the shape of the curve.

| Engine | Plain | Two DSpark proposals |
|---|---|---|
| `9f605a5e` | [CSV](../../../../speed-bench/gb10_spark_ernie55_hvq_9f605a5e_plain_256k.csv) · [Conditions](../../../../speed-bench/gb10_spark_ernie55_hvq_9f605a5e_plain_256k.meta.txt) | [CSV](../../../../speed-bench/gb10_spark_ernie55_hvq_9f605a5e_dspark2_256k.csv) · [Conditions](../../../../speed-bench/gb10_spark_ernie55_hvq_9f605a5e_dspark2_256k.meta.txt) |
| `6dd4b8e3` | [CSV](../../../../speed-bench/gb10_spark_ernie55_hvq_6dd4b8e3_plain_256k.csv) · [Conditions](../../../../speed-bench/gb10_spark_ernie55_hvq_6dd4b8e3_plain_256k.meta.txt) | [CSV](../../../../speed-bench/gb10_spark_ernie55_hvq_6dd4b8e3_dspark2_256k.csv) · [Conditions](../../../../speed-bench/gb10_spark_ernie55_hvq_6dd4b8e3_dspark2_256k.meta.txt) |

![GB10 rates across eight incremental story frontiers](../../../../speed-bench/gb10_spark_ernie55_hvq_6dd4b8e3_256k.png)

Counting the 262,144 new prompt tokens once and summing prefill time
across all eight steps gives about 1,037 → 1,072 tok/s plain and
1,028 → 1,063 with two proposals. This excludes process startup,
snapshot I/O and generation. Available memory stayed above 14.43 GiB
plain and 7.74 GiB with DSpark. Busy clocks spanned 2,177–2,190 MHz
and full PSI avg10 was zero. The CSVs give the individual
rates including the slower first DSpark prefill. At 16K, two proposals
needed 43 cycles to generate 64 tokens and trailed plain decode
19.70 to 20.01 tok/s.

### Cold 2K DSpark variance

The sweep started with a 1.42% lower DSpark prefill rate. Followed
up with two fresh pairs on the same 12-copy file and native allocation,
ending after 2,048 prompt and 64 output tokens. All three dump files
matched the sweep. The first step of each sweep includes lazy graph
allocation. The extra processes spent 22.56–23.74 s preparing weights
outside the timed prefill. Busy SM clocks were 2,184–2,190 MHz. Full PSI
avg10 reached 0.18% in the slowest run. These observations do not isolate
the cause of the spread. The sign reversed in both repeats and the ranges
overlap. We claim no cold 2K DSpark prefill gain.

| Order | Base prefill | Final prefill | Base decode | Final decode |
|---|---:|---:|---:|---:|
| Sweep, final first | 985.23 | 971.20 | 25.64 | 25.81 |
| Repeat, base first | 904.35 | 1,003.68 | 25.68 | 25.85 |
| Repeat, final first | 949.56 | 986.43 | 25.69 | 25.83 |

## Serving and scope

Built the Rust CLI and server at `6dd4b8e3`. Server SHA-256
`f51451c5235191564946160f8b4ceb18a0ff97e2ea5a242ed869fc58fe1fe1ee`.
With the [2,750-token fixture](../../../models/ernie55-vq.md#verification)
and 4,096 allocation, `ds4 --serving-check` passed ten checks plain
and eleven with `--mtp-draft 2`, including prefix rewind, snapshot,
disk and bank cases. The continuation kept 2,766 tokens and agreed
on all 17 top choices, with a reported maximum absolute logit
difference of 23.07 against the prefill reference. At verification
width the target replay matched all 16 greedy and eight sampled
draws. Greedy output also matched the one-row stream. Sampling at
temperature 0.8 differed from that stream. Repeating the depth-two
check with all five new switches disabled yielded the same checklist
byte for byte, including both cross-width observations.

One fresh `ds4-server` process used CUDA, one bank, the native
1,048,576 context, 2,048-row chunks, automatic depth two, a 2 GiB
floor and no disk cache. The plan quoted 108.929 GiB. Two serial
Chat Completions requests used temperature zero, reasoning off and
a 48-token limit. A numbered archive with 3,400 entries included
the number `746293` after entry 1,099 (zero based). The 64,672-token
prompt returned that number alone with zero cached tokens. The
64,696-token follow-up returned it again with 64,675 cached tokens.
Client wall times were 52.20 s and 0.46 s. Minimum sampled available
memory was 8.40 GiB and full PSI avg10 stayed at zero.

These checks cover one retrieval, its continuation and the recorded
story frontiers. They do not establish 1M retrieval on this build,
sustained generation, broader quality or throughput on other GPUs.
