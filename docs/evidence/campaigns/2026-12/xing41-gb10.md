# Xing4.1 Preview hVQ on GB10

The release contains a Q8_0 body, BF16 embedding, 42 R13+8 expert layers and one embedded predictor. The 46 part files total 101,888,558,720 bytes. The measurements use the public release at `368d282630063b6c84ea2c7bf528e96f919c55cd` and the source at `0b056837dd19d4348e8d71395b340e7af0236382`. [GGUF revision](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-GGUF/tree/368d282630063b6c84ea2c7bf528e96f919c55cd) · [Source revision](https://huggingface.co/XingChen-AGI/Xing4.1-Preview/tree/0b056837dd19d4348e8d71395b340e7af0236382)

One DGX Spark ran CUDA 13.5.37, driver 620.70.10 and `sm_121a`. The clock service held 300–2200 MHz and busy samples reached 2190 MHz. Each throughput run used a fresh process, the 2 GiB host reserve and trip floor, one GPU owner and the repository's `speed-bench/promessi_sposi.txt`. Benchmark rates exclude weight loading and snapshot I/O. Prefill counts the suffix since the preceding frontier. Decode rates below count all eight outputs.

## Scalar execution and Q8_0 batching

At `1a330e27` the 64-token scalar prefill took 7,919 ms in the CUDA/NVTX trace. Scalar Q8 projections took 44.5% of wall time and the three routed expert projections took another 44.2%. In eight decode steps the same operations took 45.9% and 42.4%. The 4,096 × 16,384 layer-three output projection reads 71,303,168 bytes. Its one-row scalar kernel took 667 µs under NCU, with 0.31 eligible warps per scheduler. At 241–246 GB/s, a single weight read costs 290–296 µs. [GB10 limits](../../../hardware/gb10.md)

At 64 rows, the scalar projection took 38.51 ms. The existing Q8_0 × Q8_1 MMQ implementation took 0.448 ms. At 512 rows the pair took 301.91 and 2.415 ms. Activation quantization produced relative RMS error 0.00292–0.00295 on this matrix. The layer-major schedule can also retain F32 activations with `DS4_XING41_PREFILL_Q8=0`. That control reproduced every scalar frontier logit at 64 tokens with a 32-row chunk.

| Frontier | New input | Prefill scalar | Prefill MMQ | Decode scalar | Decode after MMQ |
|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 8.13–8.14 | 15.80–15.85 | 7.82–7.85 | 7.84–7.89 |
| 256 | 192 | 8.08–8.08 | 15.82–15.84 | 7.77–7.79 | 7.73–7.74 |

The four fresh processes ran scalar, MMQ, MMQ, scalar at 320 allocated positions with a 128-row MMQ cap. All four had 2190 MHz busy samples. The second run included Nsight Systems. The scalar and MMQ full-vocabulary rows had KL 0.06536 at 64 and 0.02309 at 256. Both retained the same top token at both frontiers. Later greedy tokens diverged. The decode kernel remained the scalar implementation and followed each run's generated history.

An independent PyTorch 2.11.0+cu130 decoder reconstructed the same GGUF weights in F32 with TF32 disabled. At the identical 64 story tokens, the scalar and MMQ rows had KL 0.01918 and 0.06978 against its single-chunk distribution. The reference itself moved by KL 0.53276 when split into two 32-row appends. This is a single reference comparison. Native execution used system cuBLAS 13.10.0.20 and the Python reference used its bundled CUDA libraries.

## Input, target and predictor

At 18 rendered arithmetic tokens the native and independent F32 decoder both predicted token 28 (`5`) from target and predictor. Full-vocabulary KL was 0.00000188 for the target and 0.00000759 for the predictor. The latter pairs the final token's embedding with the normalized hidden state from the preceding target position.

At 256 configured positions a fresh target-only HTTP session returned `5` in JSON and again in a streamed resend. A streamed tool request emitted `get_weather` with `{"city":"Seoul"}` and finished with `tool_calls`. After the client returned 16 °C and sunny weather in the next request, the model's 19-token answer reported both values.

## Bank state and disk payloads

With scalar prefill, 256 configured positions, a 22-token arithmetic prompt and two banks, `ds4 --serving-check` kept 21 prefix rows on warm, fork, partial-fork and disk admissions. Each produced the same 16 tokens as cold generation. Simultaneous admissions reproduced the single-bank streams (16/16 and 4/4 through stop). Serial memory and disk restores kept 38 rows and reproduced 17/17 frontier picks exactly. The small cache fixture also restores logical histories across hot capacities 3→5, 11→2 and 2→11 and forks nine rows back to seven with three hot slots. [Payload fixture](../../../../tests/test_xing41_payload.c)

## Routed R13+8 prefill

At `683527f6`, scalar expert projections occupied 86.4–86.8% of the 64/256-token Q8-prefill trace. A layer-three gate/down used 0.43–0.47 eligible warps per scheduler and about 48 GB/s. The tensor path groups the eight assignments per token by expert, streams both E4M3 books and restores the original slot order for the weighted sum. Its input uses per-128-channel E4M3 scales and its outputs round to BF16.

With 64 varied rows derived from a stored hidden state and eight real expert matrices, the three projections, routing and sum took 90.77 ms with scalar dots and 0.678 ms grouped. The grouped output had 0.99926 of the reference norm and 0.03471 relative RMS error. On 64 and 256 story frontiers the same binary with grouping disabled gave 15.83 and 15.83 prefill tok/s. Grouping gave 99.00 and 109.43. Eight-token decode was 7.92/7.78 and 7.86/7.78 respectively. These legs used 128-row chunks, scalar attention and independent processes.

Across 80 fixed next tokens in English, Chinese, code and tool transcripts, scalar experts had mean NLL 2.79424. Grouping gave 2.80418, paired mean absolute difference 0.17697 and 75/80 identical top picks. The accepted F32/Q8 activation control on the same rows moved NLL by 0.25142 absolute and retained 72/80 top picks. Twelve positions also have published BF16 teacher values. The remaining positions measure configuration sensitivity.

An earlier candidate passed a zero SiLU clamp, erased the routed branch and gave frontier KL above 11. Its timings were discarded. The retained kernel uses unbounded SiLU. The route fixture checks both Xing and ERNIE worklist layouts. [Route fixture](../../../../tests/test_ernie55_routes.cu)

## Embedded predictor

The release predicts one position ahead. The initial implementation evaluates two target rows sequentially and retains both distributions for the Rust sampler. At 256 configured positions the serving checklist replayed 16 greedy and eight sampled tokens (temperature 0.8) against the target. Both one-row streams matched, both accepted lengths occurred, the initiating-token stop kept one row, and restoring the snapshot reproduced the target frontier with maximum logit difference zero. This qualifies commit/rollback and sampling for that workload. It does not measure an acceleration.

## Sparse MLA and index scoring

At 2,304 tokens on the grouped expert path, the scalar MLA scores and weighted latent sum took 46.2% and 34.0% of prefill wall time. The two projections took another 8.6%. A replay of layer zero with 65,536 real story keys, the final 32 queries and the release’s 656-byte latent rows matched the independent score and attention references with relative RMS 0.000000165 and 0.000000743. One query took 1.32 ms in scalar index scoring, 0.587 ms in attention scores and 0.412 ms in the weighted sum.

The tensor path scores 64 E4M3 index heads, then applies ordered top-2,048 over every causal key. It expands Q8_0 projection weights into a reused BF16 buffer, uses strided GEMMs for K and V and attends in two 64-head groups. On the same 32-query replay, all 65,536 selected IDs matched the reference. Score and attention relative RMS were 0.00000119 and 0.00108. A 512-query tail at 64K took 4.27 ms for score and selection at a 32-row tile and 8.67 ms for attention.

With chunk 512, two fresh processes gave 115.94→392.77 prefill tok/s at 512 tokens and 38.82→391.87 at 2,304. Eight-output decode was 7.54→7.50 and 6.13→6.13 respectively. At 2,304 the target frontier retained token 266 and moved by KL 0.01405. On the 80 short teacher-forced rows the grouped-plus-MLA path gave mean NLL 2.81691, paired absolute movement 0.18577 against Q8 scalar experts and 73/80 identical picks. The same-host control moved 0.25142 and retained 72/80. The synthetic CUDA fixture exercises both head groups on opposite sides of the inclusive causal/top-k boundary.

## Reusing YaRN phases

The 2,304-token trace spent 272 ms (6.0% of prefill wall time) recomputing the same 32 rotary angles for every head and layer. On 512 actual 128-head queries at 64K, rotations took 1.552 ms with in-kernel trigonometry and 0.0996 ms with a shared per-position table. Building that table took 0.0151 ms. All 12,582,912 output elements matched bitwise. The predictor prepares its own table for its shifted positions.

At chunk 512 the matched phases-off/on run gave 393.79→413.31 prefill tok/s at 512 and 387.59→409.66 at 2,304. The full-vocabulary frontier dumps matched byte-for-byte at both points. Eight-output decode was 7.53→7.50 and 6.14→6.11. The table costs 256 bytes per prefill row.
