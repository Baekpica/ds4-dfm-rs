# MiniMax-M3.1 VQ optimization, 2026-10-27

Campaign target: at least three adopted prefill rounds, emphasizing long
contexts, and three decode rounds. Current adoption: **prefill 3, decode 3**.
The optimization target is closed. The requested fresh
[2K–64K DSpark sweep and graph](../../../benchmarks/minimax-vq-spark-64k-2026-10-27/README.md)
record **1,011.0 prefill / 22.10 decode tok/s**, median of three fresh run
means. The
[October 25 report](minimax-vq-optimization-2026-10-25.md) is historical;
its rounds do not count toward this campaign.

One GB10, CUDA 13.4.92, KMD 615.71.10, busy clocks 2,177–2,190 MHz under
the unchanged 300–2,200 MHz policy. Artifact: the unchanged
[MiniMax-M3.1-Flash VQ release](../../../models/minimax-vq.md#model-and-format), `release.json`
SHA-256 `2110c1e5cba8d59987e370d50dab6dde5d5f7fc82009cdc27d8131452536f4b0`.
CUDA runtime 13.4.92 and cuBLAS/cuBLASLt 13.8.0.4 were loaded from the
system CUDA installation; no framework libraries were loaded.

## Protocol

Rust `ds4-bench-perf`, base source `be372776` plus P1's recorded patch;
binary SHA-256 `8e70bfaa965e05d7ba1d87622d8286819c39bbf1002b56d28309d43a00a37250`.
Each sample uses a fresh process, cleared freed-driver/page cache, one GPU
job, and the host memory guard with 2 GiB reserve/trip. PSI is recorded.

```sh
DS4_MINIMAX_CUR_BF16=0 ./ds4-bench-perf --cuda -m "$MODEL" \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 8192 --ctx-max 65536 --step-incr 57344 \
  --ctx-alloc 131072 --gen-tokens 64 --warmup-prefill 4096 \
  --dump-frontier-logits-dir "$PROOF"
```

Repeat with `DS4_MINIMAX_CUR_BF16=1`, order off/on/on/off/off/on.
The 4,096-row warmup is untimed and the session restarts at position zero.
8K computes 8,192 prompt tokens; 64K computes a 57,344-token suffix after
restoring the 8K prompt snapshot. K/V stays resident. MTP is off; decode
forces 64 greedy tokens excluding EOS. This is distinct from the older
512K-allocation, SSD-tier, 2,048-row incremental DSpark sweep.

## P1: store text-prefill residuals as BF16 — adopted

The baseline 64K suffix took 52.03 s under Nsight: experts 41.35%, Q4
projections 27.54%, attention 10.33%, residual/norm 5.85%, expert reduce
2.05%. The residual's 1.812 ms per 4,096 rows already approached its
streaming-byte floor (~222 GB/s against ~240): reduce bytes rather than
arithmetic. Decode uses PDL, so overlapping kernel durations must not be
added as wall time.

Residual values already have BF16 rounding. P1 stores them as BF16 during
text prefill, carrying the format through embedding, RMS, residual adds,
head slicing and DSpark taps. Each forward selects its format: decode,
verify, media spans and traces keep F32. Tensor allocation sizes are
unchanged. `DS4_MINIMAX_CUR_BF16=0` restores the prior storage path.

Numerical class: **bit-identical**. Addition, RMS reduction order and q4p
input preparation are unchanged. The F32 RMS and both F32-residual kernel
instruction streams match the original binary's SASS exactly after
removing dump addresses/comments.

Matched model-free NCU (`--clock-control none`, 2.20 GHz, 4,096 rows,
BF16 branch) measured residual **1.883040 → 1.422912 ms**, a 24.4% time
reduction. Global load/store requests fell from 14,159,872 to 11,014,144
32-byte sectors, saving 100,663,296 bytes per call. Both use 64 registers
per thread with no spills. NCU's default clock control was excluded from
the comparison because it selected 2.42 GHz.

Unprofiled medians of three, tok/s:

| Frontier | Prefill off | Prefill on | Change | Decode off | Decode on |
|---:|---:|---:|---:|---:|---:|
| 8K | 1,175.68 | 1,197.63 | +1.87% | 21.27 | 20.97 |
| 64K | 1,100.65 | 1,121.21 | +1.87% | 20.91 | 20.61 |

All three prefill pairs improved. The short decode windows varied by
about 3%; their marginal medians show -1.4%. The final matched pair was
21.27 → 21.27 at 8K and 20.91 → 20.90 at 64K. An additional fresh off/on
pair, cold single 64K with **256 tokens**, measured **20.42 → 20.40**
decode (-0.10%) and 1,114.49 → 1,132.09 prefill (+1.58%). Together with
unchanged F32 device instructions, this supports adopting the reproducible
prefill gain; no decode gain is claimed.

Validation: the model-free fixture passed 20 width/branch/storage cases
(1, 8, 9, 128, 4,096 rows), checking CPU BF16 residual sums, exact norm,
q4p input/scales, RMS, embedding and tap rows. All 200,064 frontier logits
and all 64 greedy tokens matched the original binary at 8K and 64K in
every full-model sample. The 256-token follow-up also matched exactly.

Raw build, guard, clocks, NCU, Nsight, proofs and commands remain in ignored
`scratch/minimax-m31-20261027/`. The scoped [P1 receipt](../../../benchmarks/minimax-m31-2026-10-27/p1.json)
retains the samples. These gates cover text performance and the changed
storage path; they do not extend serving, media or 1M qualification.

## P2: emit the indexer's MMQ input from the residual — rejected

After P1, the 64K suffix profile was 50.94 s. Its 840 separate MMQ input
quantizers cost 0.468 s and read a 100.7 MB F32 norm per 4,096-row call.
The trial emitted the exact D4 Q8 input from the residual, omitted that
F32 norm, and consumed existing context scratch without new tensors.
Independent byte parity and integrated producer/consumer probes passed;
all frontier logits and 256 greedy tokens matched at both frontiers.

The isolated residual plus quantizer fell from 1.977248 to 1.107136 ms,
with 64 registers and no spills. Three fresh unpinned pairs improved
64K prefill from a median 1,122.01 to 1,137.31 tok/s (+1.36%), but decode
fell from 20.84 to 20.36 tok/s (-2.30%). A further non-profiled pair on
the operator's performance CPUs (`taskset -c 5-9,15-19`) reproduced the
tradeoff: prefill 1,119.82 → 1,138.45; decode 20.68 → 20.29 (-1.89%).
Steady-state rates excluding the first token also fell.

Full Nsight traces preserving snapshots and proof dumps showed the
opposite decode sign (~2% faster), identical kernel counts and ~99.6%
GPU coverage. They do not explain or invalidate the repeatable unprofiled
regression. The GPU-state cause remains unresolved. The trial was removed;
the prefill gain does not outweigh the decode cost for the joint target.
The [rejected receipt](../../../benchmarks/minimax-m31-2026-10-27/p2-rejected.json)
retains both CPU protocols. P2 contributes no adopted round.

## D1: resolve decode projection kernels before prefill — adopted

Two different prefill-only trials exposed sensitivity of later decode
measurements to initialization conditions. Broad `CUDA_MODULE_LOADING=EAGER`
reversed a decode comparison's sign but lowered minimum available host RAM
by 1.3–1.4 GiB. It was not retained. The precise cache/driver mechanism is
unresolved; no instruction-cache diagnosis is claimed.

D1 calls `cudaFuncGetAttributes` for 22 existing Q4 and joint projection
functions when allocating the MiniMax graph, after expert setup and before
prefill. [CUDA documents this as loading a kernel before execution](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html).
The diagnostic `DS4_MINIMAX_PRELOAD_DECODE=0` restores the previous setup.
No GPU arithmetic or tensor allocation changes. The four hot one-row
projection instruction streams match the prior binary exactly.

These measurements explicitly use lazy module loading, P1 enabled and the
P3 reduction trial disabled. Cold loading can use CPUs `5-9,15-19`; during
the untimed 4K warmup, the main thread is fixed to CPU 5 and helpers retain
that performance-core set. Samples exclude serving, media and MTP, and
use the same 8K → 64K snapshot/proof workload with **256 generated tokens**.
This CPU protocol differs from P1's unpinned samples and is not counted as
an optimization round. Resolving this setup issue precedes more prefill
work so later comparisons share a controlled baseline.

Three fresh-process pairs, off/on/on/off/off/on; medians in tok/s:

| Frontier | Decode off | Decode on | Change | Prefill off | Prefill on |
|---:|---:|---:|---:|---:|---:|
| 8K | 20.69 | 21.00 | +1.50% | 1,201.81 | 1,195.72 |
| 64K | 20.29 | 20.64 | +1.72% | 1,121.87 | 1,118.65 |

Every pair improved decode at both frontiers, including rates excluding
the first token. The smallest 64K paired gain was 0.79%, versus a 0.59%
control run range. Prefill marginal medians are -0.51% / -0.29%, within
the control ranges of 0.70% / 0.46%; one pair improves, so a repeatable
prefill regression was not established. No measurable peak-memory increase
or PSI occurred. The preload-only model-free timer measured 0.069 / 0.164 ms
(off/on), after CUDA initialization; this is separate from model load time.

All 200,064 frontier logits and all 256 generated IDs matched at both
frontiers in every sample. The [D1 receipt](../../../benchmarks/minimax-m31-2026-10-27/d1.json)
retains raw samples, affinity checks, resource bounds and the measured
binary identity. P3 is compiled but inactive for this D1 comparison.

## P3: consume expert reduction in the residual — adopted

A fresh retained P1+D1 whole-workload profile measured the 64K suffix at
51.125 s: experts 41.98%, Q4 projections 27.89%, attention 10.52%,
residual/norm 4.47% and expert reduction 2.08% (1.061 s). Reduction was
already close to its streaming floor. P3 removes its intermediate BF16
branch store and read: 100,663,296 bytes per 4,096-row call, with no new
tensor allocation. Four expert offsets/scales are loaded once per row.
The fused kernel retains ascending expert F32 multiply/add order, shared
BF16 rounding, branch BF16 rounding and the residual/norm/q4p order.
`DS4_MINIMAX_REDUCE_RESIDUAL=0` restores the separate launches. Decode,
verify, media and tracing retain their existing paths.

Fourteen model-free cases cover F32/BF16 residual and shared rows, widths
9/128/4,096, the final layer and norm without q4p. Independent CPU sums and
the separate GPU path match exactly. A warmed seven-sample median improved
the isolated pair from **2.697024 to 2.331488 ms (-13.55%)**. The minimum
row traffic is about 503 MB, a 2.14 ms floor at 235 GB/s; this isolates
synthetic skewed routes and does not reproduce every producer-cache state.
NCU with clock control disabled measured 2.352352 ms versus the separate
1.368192 + 1.422912 ms, 64 registers and no spills. Issued instructions
fell 50.22% and global request sectors 40.78%; those sector counts include
cached metadata and are not DRAM byte counts. Retained F32 RMS/residual
instruction streams match P1 exactly.

Three fresh-process pairs use the same frozen binary and fixed-CPU protocol
as D1, with P1 and D1 enabled and only reduction fusion varied. All runs
explicitly use lazy loading, 256 generated tokens and resident KV:

| Frontier | Prefill off | Prefill on | Change | Decode off | Decode on |
|---:|---:|---:|---:|---:|---:|
| 8K | 1,199.88 | 1,204.84 | +0.41% | 20.85 | 21.14 |
| 64K | 1,122.69 | 1,128.05 | +0.48% | 20.45 | 20.77 |

Every pair improved prefill at both frontiers. The smallest 64K paired gain
is 0.42%, above the control range of 0.25%; all on samples exceed all off
samples. Decode did not regress (+1.39% / +1.56% marginal medians), but this
prefill change contributes only one prefill round. All 200,064 logits and
all 256 token IDs match at both frontiers in all six samples. Minimum host
availability was 7.33–7.61 GiB with PSI zero. The
[P3 receipt](../../../benchmarks/minimax-m31-2026-10-27/p3.json) records the complete
cohort, resources, affinity and target counters. The earlier pool-only and
broad-eager diagnostic pairs remain excluded from adoption evidence.

## P4: prepare indexer Q8 in both residual paths — adopted

The new retained P1+D1+P3 profile measured a 50.952 s 64K suffix. The
indexer's input quantizer still took 0.464 s in 840 calls. P4 revisits P2
on this controlled baseline and extends it to P3's fused MoE residual.
Both producers emit the canonical MMQ D4 Q8 layout into existing context
scratch; when QKV consumes prepared q4p input too, the F32 norm is dead.
The prepared QKV path leaves that scratch intact until the indexer reads
it. Dense residuals and the fused MoE residual share the same Q8 helper.
`DS4_MINIMAX_NORM_Q8=0` restores the retained quantizer and F32 norm.
Decode, verify, media and tracing retain the F32 path. No new tensor buffer
or floating-point reduction order is introduced.

The earlier rejected P2 remains a rejection on its measured baseline;
these are new measurements of the combined retained path. Twenty-six
model-free reduction cases compare the producer with the actual canonical
`quantize_mmq_q8_1_cuda` entry, including untouched slack/guard and stale
F32 norm. Thirty-two native row cases also exercise real 512/128 × 6,144
Q8_0 indexer matrices, passing NULL raw input to prove prepared consumption.
All seven retained hot/F32 instruction streams match the preceding binary.

A warmed seven-sample 4,096-row median improved P3 residual plus canonical
Q8 quantization from **2.940736 to 2.027328 ms (-31.06%)**. The remaining
payload is about 431 MB: a 1.83 ms floor at 235 GB/s, against 2.03 ms measured.
NCU with clock control disabled measured 2.028480 ms at 2.196 GHz, 64
registers and no spills. Total issued instructions fell 2.17% and global
request sectors 24.66% against the retained pair. Sector counts include
cached scale/metadata requests and are not DRAM byte counts.

Three fresh-process pairs, same fixed CPU and 8K → 64K/256-token protocol,
P1/D1/P3 enabled, only Q8 emission varied; medians in tok/s:

| Frontier | Prefill off | Prefill on | Change | Decode off | Decode on |
|---:|---:|---:|---:|---:|---:|
| 8K | 1,207.70 | 1,231.24 | +1.95% | 21.03 | 21.13 |
| 64K | 1,129.13 | 1,147.85 | +1.66% | 20.67 | 20.77 |

All pairs improved prefill; the smallest 64K gain is 1.46%, above the
control range of 0.31%. Decode shows no regression (+0.48% marginal median
at both frontiers). All frontier logits and 256 token IDs match exactly in
all six samples, with PSI zero. The
[P4 receipt](../../../benchmarks/minimax-m31-2026-10-27/p4.json) retains samples,
affinity, host availability and counters. P4 contributes one prefill round;
at this checkpoint the prefill target closed and two decode rounds remained.

## D2: 16-warps for one-row R13+8 gate/up — adopted

A fresh retained whole-workload diagnostic with PDL disabled separated
execution from dependency waits. At 64K, gate/up took 2.550 s of the
12.633 s decode range (174.76 µs per layer call); down took 1.288 s.
PDL remains enabled for adoption measurements. Q4's apparent 157 µs output
projection became 116 µs in isolation, already near the streaming floor.
Changing its shared/L1 carveout slowed every tested shape and was rejected.

The 1,024-thread gate/up bound limits each thread to 64 registers. R13+8
spilled a 24-byte frame; model-free NCU measured 264,192 local-load and
159,744 local-store sectors per call. D2 uses 512 threads for **one-row
R13+8 only**: 112 registers per thread, no spills, 57,344 registers per CTA
instead of 65,536, and the same shared memory and tensor buffers. Resident
warps fall from 32 to 16. Plain R13 slowed with that schedule and keeps
32 warps, as do verify widths. Per-warp arithmetic, task coverage and BF16
outputs are unchanged. `DS4_MINIMAX_GU16=0` restores the original schedule.
Both functions are prepared at initialization in either mode.

The existing model-free harness now rotates distinct layer codebooks as
well as weights, and compares every BF16 output with the original kernel.
Eight-set repeated samples improved R13+8 gate/up from 228.6/229.6 to
223.9/224.8 µs, and unchanged down from 121.8/122.4 to 117.2/118.0 µs.
These use synthetic inputs and ordinary launches. Cold NCU replay instead
slowed **230.720 → 252.576 µs (+9.48%)**, despite eliminating local requests
and reducing issued instructions by 3.52%. This cold/steady difference is
retained as a tradeoff, not explained away; spill removal alone does not
explain the larger end-to-end gain. Descriptor-reference and cross-matrix
prefetch probes were not retained.

To resolve a potentially small decode gain, these fresh-process comparisons
extend generation from 256 to **1,024 forced greedy tokens** at each of the
same 8K/64K frontiers, with resident KV, fixed main CPU 5 and performance-core
helpers. Rates are not a matched comparison with prior 256-token rounds.
Three pairs use one frozen binary, P1/D1/P3/P4 enabled and only GU16 varied:

| Frontier | Decode off | Decode on | Change | Prefill off | Prefill on |
|---:|---:|---:|---:|---:|---:|
| 8K | 20.78 | 21.39 | +2.94% | 1,223.87 | 1,227.63 |
| 64K | 20.34 | 21.00 | +3.24% | 1,145.80 | 1,147.61 |

All pairs improve decode and every on rate exceeds every off rate; the
on ranges are only 0.04 tok/s at either frontier. Prefill medians are
+0.31%/+0.16%; the last pair is -0.02%/-0.37%, so zero regression is not
assumed, but no repeated prefill cost was established. First-token medians
improve as well. All 200,064 logits and 1,024 IDs match at both frontiers in
all six samples, including the prior 256-ID golden prefix. PSI is zero.
The [D2 receipt](../../../benchmarks/minimax-m31-2026-10-27/d2.json) contains the cold
counter cost, resource tradeoff, affinity and raw cohort. At this checkpoint
one decode round remained.

## D3: add the decode residual during expert reduction — adopted

The retained baseline's 24-CTA expert reduction materialized a 6,144-wide
F32 branch, then a single-CTA residual kernel read it, added cur and applied
RMS. D3 performs only that residual add in the parallel reduction, then
uses the existing RMS kernel without converting the already BF16-rounded
cur again. The final layer needs no successor norm and omits the residual
launch entirely. The numerical contract is class 5.1: ascending expert
order, separate F32 multiply/add, shared and branch BF16 boundaries, the
residual BF16 boundary and the RMS reduction order are all preserved.

This applies to **one-row F32 text MoE only**, with no media span or trace.
Prefill and wider verification keep their paths. The existing residual
bundle carries the output; `ffn_out` is no longer written in this case but
its allocation is retained. `DS4_MINIMAX_DECODE_RESIDUAL=0` restores the old
path. Both reduction functions and the new RMS function are prepared in
either mode. The old reduce/RMS definitions moved to their existing shared
headers so the model-free test executes the production kernels. All nine
selected retained instruction streams are identical, including the moved
old reduce and F32/BF16 RMS functions.

The focused fixture compares full cur/norm bytes with the separate path and
checks the residual add against an independent CPU calculation. An actual
MoE API gate uses about 8 MB of synthetic GVQ data, aliases valid matrices
across experts, and checks cur/norm, absent successor norm, untouched dead
output and rejected formats. It reproduced a prefill-only buffer-validator
restriction before the fix and passed afterward. The initial failed full
cohort is excluded entirely; all adopted samples use the repaired binary
`c9c627eb6294a2c0931cfdb2b569acfb1b454f64ed39b0ce947de0ad18e137f6`.

Seven alternating warmed model-free pairs all improved, with median
**3.78625 → 3.72625 µs** for the pair. These synthetic partials are hot in
cache and omit the preceding weight stream. Cold NCU replay measured
11.776 → 10.368 µs; issued instructions fell 14,496 → 14,240 (-1.77%). L2
read requests stayed at 5,880 sectors; writes fell 2,304 → 1,536, saving
24 KiB per normalized row. These are L2 requests, not DRAM bytes. Reduction
registers increase 22 → 24, while RMS uses 62; all have zero spills and the
same 256-thread blocks. The approximate payload floor is 1.10 → 0.99 µs at
235 GB/s before metadata, launch/dependency latency and the single-CTA RMS
limit; these tiny kernels are latency-bound.

A paired full-model diagnostic on the same frozen binary disabled PDL to
remove dependency waits from intrinsic durations. Both profiles used 256
generated tokens and reproduced all 200,064 logits and IDs. At 64K:

| Target | Off | On |
|---|---:|---:|
| Reduction, µs/call | 1.597 | 1.905 |
| Successor residual/RMS, µs/call | 4.141 | 2.547 |
| Combined target, µs/token | 327.085 | 251.226 |
| Target interval including gaps, µs/token | 343.344 | 267.196 |

The combined target saves **23.19%** (22.18% including gaps). Dispatch is
57 reductions plus 56 rounded-input RMS calls per token; the last layer
omits its norm. The reducer's extra work is outweighed by the successor
and removed store. The diagnostic whole decode changes 12.4858 → 12.4693 s;
PDL remains enabled for the release comparison below.

Three fresh-process pairs use P1/D1/P3/P4/D2, fixed main CPU 5 and helper
cores `5-9,15-19`, the unchanged resident 8K/64K protocol and 1,024 tokens:

| Frontier | Decode off | Decode on | Change | Prefill off | Prefill on |
|---:|---:|---:|---:|---:|---:|
| 8K | 21.17 | 21.45 | +1.32% | 1,228.74 | 1,224.27 |
| 64K | 20.80 | 21.09 | +1.39% | 1,145.58 | 1,144.61 |

All three paired decode rates improve. Prefill medians are -0.364%/-0.085%,
within the controls' ranges of 0.474%/0.214%; the last 64K prefill pair
improves. No meaningful long-prefill regression was established. The off
decode range is about 3%, so the entire observed median throughput gain is
not attributed to this boundary. Adoption rests on the measured in-model
work reduction, consistent paired direction, exact outputs and unchanged
tensor allocations. Every sample matches all logits and 1,024 IDs at both
frontiers; available memory stays above 7.14 GiB, PSI is zero and busy clocks
are 2,177–2,190 MHz. The [D3 receipt](../../../benchmarks/minimax-m31-2026-10-27/d3.json)
retains the raw samples, target attribution, counters and exclusions.

The campaign has **three adopted prefill and three adopted decode rounds**.
The [fresh 2K–64K DSpark sweep](../../../benchmarks/minimax-vq-spark-64k-2026-10-27/README.md)
is a separate protocol; this resident plain-decode table does not replace it.

## Final 2K–64K card sweep

Three fresh processes use the retained binary above, 32 frontiers at
2,048-token intervals, 128 forced greedy tokens, gated DSpark draft 3 and
a 524,288-token SSD-tier allocation. To avoid unused workspace pressure,
the prefill cap matches the actual 2,048-row forward width (1.00 GiB rather
than 1.91 GiB). The completed default-cap payload remains an exact-output
reference, but its controller was killed by systemd-oomd and its telemetry
is incomplete, so it is excluded from the graph's performance cohort.

| Median of three run means | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| 2K–64K, DSpark 3 gated | 1,011.0 | 22.10 |
| 2K–32K, DSpark 3 gated | 1,033.1 | 21.90 |

All 96 observations have finite full-vocabulary logits and 128 token IDs;
the repeats are bit-identical. Run-mean ranges are 0.19% / 1.39%, but short
frontier decode varies more with timing-based gate choices (58K min–max
22.71–27.11 tok/s, 74 versus 48 calls). The graph retains those bands.
Every guard/payload exits 0; full-run PSI is zero, minimum available RAM
5.88 GiB, busy clocks 2,177–2,190 MHz under the operator's 300–2200 MHz
policy. Main CPU 5 and helper pool `5-9,15-19` stay unchanged.

The receipt archives samples, clocks, conditions, proof/cycle hashes and
the graph. It supersedes the HF performance graph without claiming a
matched cumulative percentage against the October 24 record: runtime,
workspace cap and proof collection differ, and old clock metadata remains
unreconciled. No model weights changed and no HTTP, vision or 1M gate was
rerun for this publication.

## Other rejected decode probes

Starting the joint projection's Q8 CTAs first slowed warmed four-layer
samples from 144.64/144.61 to 148.73/148.09 µs, despite exact outputs and
unchanged 48 registers. Cold replay also slowed 177.280 → 191.040 µs,
instructions rose 0.35% and active warps fell 60.53% → 57.57%. The native
candidate was removed before any full-model A/B. The retained opt-in `proj`
fixture checks real QKV/indexer shapes and guards against the separate
production APIs. A lossless BF16 router path was ineligible: only 10 of
786,432 values in the inspected F32 router tensor are exact BF16 values;
router values and storage were not changed.
