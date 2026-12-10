# Ling-3.2 Flash VQ on GB10, December 10

The baseline is `28f3a941` and the artifact is
[`Baekpica/Ling-3.2-flash-VQ-GGUF`](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF)
at recipe `ling32-hvq8-all12-q4k-visbf16-embssd-v1`.
All runs used one GB10, CUDA 13.5.79, driver 620.70.10 and the
operator's 300–2200 MHz clock range. Fresh Rust benchmark processes
ran serially on cores 5–9 and 15–19 with a 2 GiB memory reserve and
trip threshold. A/B pairs used the same input and generation length.
The stock benchmark restores its prompt snapshot between frontiers.
The decode crossover uses a fresh session on the same weights for
each sample. Profile times are separate from unprofiled throughput.
The [December 9 bring-up](ling32-optimization.md) records the earlier rounds.

| Phase | Commit | Measured change | Gain |
|---|---|---|---:|
| Prefill | `c03f7da7` | [Q4_K activation loads](#stage-contiguous-q4_k-activations), 2K–8K | +2.00% |
| Prefill | `e5a6dcf5` | [MLA value projection](#one-mla-value-projection-across-heads), 32K–40K | +0.67% |
| Prefill | `86f77f77` | [MLA key segments](#longer-mla-key-segments), 32K–40K | +0.77% |
| Decode | `ccd95dff` | [Expert routing](#grouped-expert-selection), 4K ordinary | +0.85% |
| Decode | `f2ad9eb3` | [Q4_K verification](#right-sized-q4_k-verification-tiles), 4K with two MTP drafts | +1.49% |

The final 2K–64K sweep at `f2ad9eb3` measured 1,061.2 / 18.98 tok/s
with MTP off and 1,055.0 / 24.41 with two drafts, each the median of three
fresh run means. [Graph, absolute ranges and all 192 frontier samples](../../../benchmarks/ling32-flash-vq-spark-64k-2026-12-10/README.md)

Each gain compares the feature with its own retained baseline. The
[frontier samples](../../../benchmarks/ling32-flash-vq-spark-64k-2026-12-10/round-frontiers.csv),
[decode samples](../../../benchmarks/ling32-flash-vq-spark-64k-2026-12-10/decode-owners.csv)
and [profile ranges](../../../benchmarks/ling32-flash-vq-spark-64k-2026-12-10/profile-ranges.csv)
retain individual measurements. [Reproduction](../../../benchmarks/ling32-flash-vq-spark-64k-2026-12-10/reproduce/README.md)

## Stage-contiguous Q4_K activations

In the 2K–8K Nsight Systems prefill ranges, the E4M3 Q4_K GEMMs
occupied 2,012 ms of 6,557 ms. A 2,048-token, 8,192 × 4,096 projection
took 1.17 ms against a 0.64 ms tensor-core floor at 2.19 GHz. Nsight
Compute attributed 38% of its warp issue interval to L1TEX
dependencies. A copy warp reads the same 64-column stage from many
tokens. Storing the prepared E4M3 blocks and both FP16 sums in that
order reduced L1 global-load sectors from 36,831,232 to 29,491,200.
The isolated projection took 1.10 ms. The byte count, scratch size,
scale and MMA order are preserved.

| 2K–8K, 2,048 new tokens and 32 greedy steps per frontier | Baseline runs | Candidate runs |
|---|---|---|
| Prefill tok/s | 1250.76, 1250.18, 1243.22 | 1281.08, 1275.19, 1273.14 |
| Plain decode tok/s | 18.86, 19.09, 19.01 | 17.97, 18.40, 18.96 |

The median prefill gain was 2.00%. All four full-vocabulary frontiers,
greedy token IDs and cycle lengths matched in each pair. The six-shape
fixture passed for F32 and BF16 inputs, odd token counts and output
tails. All 18,784 instructions in the 28 traced decode kernels matched
between the two executables. Decode varied by process even at
2,184–2,190 MHz. The slowest candidate process reached 17.97 tok/s and
the fastest reached 18.96 tok/s. These samples establish a prefill gain
only.

The 2,160 GEMMs fell from 2,011.5 to 1,881.0 ms across the four profiled
prefills. Including all 864 input packs, the pair fell from 2,130.8 to
2,002.7 ms. Total profiled prefill fell from 6,557 to 6,470 ms.

## One MLA value projection across heads

At the 34K frontier, 81 batched value GEMMs occupied 66.20 ms of the
2,013.74 ms prefill. All 64 heads consume the same BF16 latent rows.
Their contiguous value weights and outputs admit a single 8,192 × 512
matrix with FP32 accumulation. At 4,096 keys the 34.36 GFLOP projection
has a 0.32 ms BF16 tensor-core floor. CUDA events gave 0.84 → 0.55 ms.
In Nsight Compute it took 878 → 634 µs and SM throughput rose from
36.9% to 50.9%. The 34K append's value group fell to 43.32 ms and
prefill to 1,980.80 ms. The cold 32K value group fell from 279.15 to
187.02 ms. The production buffer layout and allocations stay the same.

| 32K cold, then four 2K appends with 16 greedy steps | Before | After |
|---|---|---|
| Prefill tok/s | 1049.59, 1052.40, 1054.54 | 1061.12, 1059.48, 1059.39 |
| Plain decode tok/s | 18.33, 18.67, 18.68 | 18.74, 18.54, 18.77 |

Median run-mean prefill improved 0.67%. All 15 pairs of full-vocabulary
frontiers and their generated IDs and cycle lengths matched. The isolated
217-, 2,048- and 4,096-key GEMMs agreed byte-for-byte. The production
fixture checks every value at 67 rows and cache offset three with a
different basis column per output. Two diagnostic runs, including a
profiled control, were excluded from the six unprofiled samples.

## Longer MLA key segments

On the retained projection path, the 34K append spent 415.20 of
1,980.80 ms in 81 segmented attention calls. At 2,048 queries,
4,096 keys and 64 heads, the BF16 QK/PV floor is 3.19 ms. Nsight
Compute measured 5.44 ms and 58.8% SM throughput. Isolated 4,096-
and 6,784-key merges took 5.67 and 8.65 ms. Fewer segments reduce
repeated reads of the accumulated attention output and normalization
state. The KDA projections already reserve 40,960 bytes per query row
for each of K and V. At the 4,096-query cap, the K view can hold 6,784
expanded keys in whole 64-key tiles, keeping the existing allocation
and FP8 latent-dequant scratch. A partial or causal segment retains its
actual length. The 34K append used 54 calls and 396.90 ms of attention
in 1,973.07 ms. Cold 32K attention fell from 3,101.47 to 3,054.64 ms.

| 32K cold and four 2K appends, 16 greedy steps | Before | After |
|---|---|---|
| Prefill tok/s | 1059.39, 1060.59, 1061.47 | 1063.74, 1069.89, 1068.76 |
| Appends only, tok/s | 1002.40, 1004.95, 1004.09 | 1008.90, 1014.64, 1013.89 |
| Plain decode tok/s | 18.77, 18.64, 18.59 | 18.31, 18.74, 18.70 |

The median run mean gained 0.77% including cold 32K and 0.98% across
the four appends. Changing the key boundaries moves the online softmax
merge order. Across the five frontiers mean / max KL was
0.00481 / 0.01387, against 0.00360 / 0.00604
with 2,048-row query chunks and 0.00760 / 0.02505 with 1,024-row
chunks on the old key schedule. All five next-token choices matched.
Greedy 16-token continuations diverged at 32K and 36K. The native
fixture matched the reference kernel through a 6,784-key prefix and
a 200-row causal tail.

For teacher forcing we prepended the first 12K, 16K and 24K corpus
tokens to the fixed Korean, code and math evaluation prompts. All
195 assistant positions used identical histories. The 4,096-row
baseline NLL was 0.71503 nats/token. Candidate NLL was
0.71390 (-0.00113), with 192/195 top-1 agreement.
The 2,048-row chunk control measured 0.71712
(+0.00209), with 194/195 agreement. Mean absolute
per-token NLL differences were 0.03958 and 0.03491,
respectively. Set `DS4_LING32_MLA_SEGMENT=0` to restore the old segment
boundaries.

## Grouped expert selection

The 68 MoE layers select eight of 512 experts after masking four of eight
groups by their two best biased sigmoid scores. The old router used eight
threads to scan the groups, then one warp scanned all experts eight times.
On the retained 32K/34K workload its 1,088 one-row calls took 7.86 ms in
864.1 ms of plain decode. Each group now uses one warp to rank its
64 experts. Only the eight strongest per group enter the final reduction.
Integer reductions preserve the lower-ID tie break, original unbiased
probabilities, summation order, divisor floor and nonfinite propagation.
One row reads 4 KiB of logits and bias. At 245 GB/s the transfer floor
is under 0.02 µs, so selection and launch time dominate this shape.

Isolated one-row CUDA events gave 6.40 → 2.38 µs and 2,048 rows took
89.1 → 18.1 µs. Nsight Compute measured 11.62 → 5.38 µs and 72 → 28
registers per thread at width one. The updated model spent 2.73 ms in
the same 1,088 calls out of 864.7 ms of decode. The prefill router
group took 100.03 → 17.89 ms over the cold 32K and 2K append. Programmatic
dependent launches overlap, so summed kernel times and wall time differ.

| 4,096 prompt tokens and 128 greedy tokens | Before | After |
|---|---|---|
| Decode tok/s, means by weight owner | 18.845, 19.149, 19.009 | 19.170, 19.198, 19.035 |
| Prefill tok/s, means by weight owner | 1440.001, 1442.943, 1446.915 | 1447.722, 1449.902, 1451.355 |
| Separate stock processes, decode tok/s | 19.09 | 19.18 |
| Separate stock processes, prefill tok/s | 1349.93 | 1352.97 |

The median owner mean changed 19.009 → 19.170 tok/s
(+0.85%). The per-owner changes were +1.72%, +0.25%, +0.14%.
7 of 9 adjacent pairs improved. Each fresh weight
owner ran a warm-up and six alternating fresh sessions, with the reverse
order in the second owner. All 21 sessions agreed on the complete
F32 frontier and final logits, 128 token IDs and 128 cycle lengths.
Each independent stock process also agreed on the complete frontier, IDs
and cycles. Busy owner clocks were 2,177–2,190 MHz, available
memory stayed above 8.01 GiB and peak full PSI avg10 was 0.00%.

The native fixture checks the CPU reference and serial GPU path, tied
and saturated scores, normalization and nonfinite input. The Ling-3.2
graph selects the grouped implementation. Set `DS4_LING32_GROUP_ROUTER=0`
to replay the serial path.

## Right-sized Q4_K verification tiles

On the retained two-draft model, 39,334 Q4_K MMA calls occupied 3648.6 ms
in 5864.8 ms of decode over the four 2K–8K frontiers. The generic
16-warp, two-stage CTA reserves 74,752 bytes of dynamic shared memory.
A five- or six-block row fits in a single stage and consumes one warp
per live block. A 16-block row also needs only one stage and keeps its
original kernel. Dot products and live block reduction order are
preserved. The fused gate/up epilogue keeps its original schedule.

At three tokens the 4,096 × 1,280 shared-down matrix reads 2.95 MB.
Its transfer floor at 245 GB/s is 12.0 µs. With rotating weights above
80 MiB, isolated CUDA events gave 21.43 → 17.08 µs. Nsight Compute gave
27.62 → 21.38 µs. The five-warp CTA uses 12,800 dynamic bytes and
admits five resident CTAs instead of one. The 12,288 × 1,536 MLA uses
six warps and four resident CTAs, taking 51.73 → 46.03 µs. The 8,192 × 4,096 KDA stays at one
CTA and needs 37,376 dynamic bytes, taking 88.41 → 86.60 µs. Forcing two CTAs by capping the
register count slowed the isolated KDA projection and was discarded.
In the matched trace all Q4 MMA calls occupied 3588.8 ms in 5757.1
ms of two-draft decode. These sums include unchanged epilogues and
overlapping programmatic dependent launches.

| 4,096 prompt tokens and 128 greedy tokens | Before | After |
|---|---|---|
| Decode tok/s, means by weight owner | 21.524, 21.480, 21.413 | 21.800, 21.758, 21.813 |
| Prefill tok/s, means by weight owner | 1436.638, 1435.444, 1438.013 | 1439.128, 1433.576, 1436.227 |
| Separate stock processes, decode tok/s | 21.43 | 21.70 |
| Separate stock processes, prefill tok/s | 1334.90 | 1336.67 |

The median owner mean changed 21.480 → 21.800 tok/s
(+1.49%). The per-owner changes were +1.28%, +1.29%, +1.87%.
9 of 9 adjacent pairs improved. Each fresh weight
owner ran a warm-up and six alternating fresh sessions, with the reverse
order in the second owner. All 21 sessions agreed on the complete
F32 frontier and final logits, 128 token IDs and 74 cycle lengths.
Each independent stock process also agreed on the complete frontier, IDs
and cycles. Busy owner clocks were 2,177–2,190 MHz, available
memory stayed above 6.17 GiB and peak full PSI avg10 was 0.00%.

The native fixture checks widths 2, 3 and 8 against the F64 reference
and the staged path, including partial output tiles. The ordinary
one-token direct projection and wide-prefill paths have separate
dispatch. Set `DS4_LING32_Q4_VERIFY=0` for 16-block, two-stage dispatch.
Only the Ling-3.2 graph selects the fitted tiles.
