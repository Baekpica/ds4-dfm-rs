# Ling-3.2 Flash VQ on GB10, December 10

The baseline is `28f3a941` and the artifact is
[`Baekpica/Ling-3.2-flash-VQ-GGUF`](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF)
at recipe `ling32-hvq8-all12-q4k-visbf16-embssd-v1`.
All runs used one GB10, CUDA 13.5.79, driver 620.70.10 and the
operator's 300–2200 MHz clock range. Fresh Rust benchmark processes
ran serially on cores 5–9 and 15–19 with a 2 GiB memory reserve and
trip threshold. Each pair used the same text, context, greedy length
and snapshot restore. Profile and fixture times are separate from the
unprofiled throughput samples. The [bring-up](ling32-optimization.md)
records earlier rounds.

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
