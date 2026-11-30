# ERNIE 5.5 Flash Preview hVQ on GB10: DSpark verify and host-gap levers

This round runs from main `a2f4fd70` (PR 167) to `0b44e7d8` on the artifact of the earlier reports (release manifest SHA-256 `fdd0677983509765036d4e585a72c6e638307b49f0c68271f2f1c9ab1b39a958`). It tried the open levers of the [previous round](ernie55-optimization-2026-11-30-r3.md#where-the-final-run-spends-time). Two were adopted, both value-preserving; two were rejected on model-free reproducers.

Against main on the same boot, two DSpark proposals decoded a cold 2K story with 128 greedy outputs at 23.66 and 23.67 instead of 23.37 and 23.40 tok/s (+1.2%), with identical tokens. Across six 2K–64K frontiers with two proposals, decode rose at every frontier, from a mean of 22.70 to 22.96 tok/s. Plain decode was unchanged. [Final comparison](#final-comparison)

Comparisons used fresh processes on cores 5–9 and 15–19, a 2 GiB host reserve and trip point, a 40% full-PSI limit and a page-cache drop before loading, on boot `d1c5b5bb` with the 300–2,200 MHz clock policy. Busy SM clocks read 2,177–2,190 MHz. The benchmark had SHA-256 `5ddfa533ad89d3f2251fbf595cfbd49c79c1e483694a75ea05fe16064c5de9dd`, built with CUDA 13.5.37 and driver 620.70.10. Decode workloads are a cold 2,048-token story prefix with 128 greedy outputs, plain or with two (DSpark-2) or three proposals.

## Shared verify experts: rejected

At DSpark-2's three verify rows, 18% of the 30 (row, expert) pairs repeat an expert another row chose, and the per-row persistent kernels decode its codes once per pair. A kernel that walks (distinct expert, weight row) on every CTA, stages all rows' latents and decodes each codeword once for all its rows gives bit-identical gate/up outputs (`ernie_dot_rows` replays the one-row FMA chain per row). A model-free reproducer times one layer's gate/up with distinct expert buffers, cold L2 and 30 pairs:

| Distinct experts | Per-row kernel, µs | Shared kernel, µs |
|---:|---:|---:|
| 30 (none shared) | 382.5 | 398.1 |
| 25 (DSpark-2's 82%) | 322.3 | 338.1 |
| 20 | 317.2 | 306.2 |
| 15 | 285.1 | 259.0 |
| 10 (all three rows share) | 294.1 | 179.3 |

The per-row kernel gains as much from 30 → 25 distinct experts as the shared one (60 µs each): interleaved rows already meet a shared expert in L2, and at three rows the kernels are bound by DRAM latency, not decoding. The shared kernel wins only below about two-thirds distinct, which needs deeper drafts. Templating its member count to keep the sums in registers spilled the 128-register budget (848–2,088 B of stack) and ran up to 4.6× slower than the per-row kernel.

## Expert L2 prefetch at two and three rows (`DS4_ERNIE55_EXPERT_PREFETCH`)

Nsight Compute on the reproducer put the one-row gate/up kernel at 35% memory and 49% SM throughput, 1.34 eligible warps per scheduler and a long-scoreboard stall of 2.28 cycles per issued instruction (down: 3.10, without any prefetch). Shared memory (the 66 KiB books) and 128 registers hold a CTA to 16 warps. Each task now asks L2 for the six 128-byte lines of the row one task stride ahead.

| Rows | No prefetch, µs | One task ahead | Two tasks ahead |
|---:|---:|---:|---:|
| 1 | 214.8 | 250.1 | 249.1 |
| 2 (17 distinct) | 372.2 | 358.4 | 362.4 |
| 3 (25 distinct) | 548.0–548.3 | 508.1–513.3 | 505.7–516.6 |
| 4 (32 distinct) | 693.1 | 649.7 | 676.4 |

One row streams each expert's rows in order and only pays for the requests; verify rows interleave experts and open new DRAM pages per task. In the model, four traces in both orders put verify down at 7.97–8.05 → 7.64–7.65 ms and gate/up at 14.38–14.40 → 14.22–14.27 ms per DSpark-2 cycle. Five alternating DSpark-2 pairs measured 23.36 → 23.47 tok/s (+0.5%; three pairs +0.6–1.0%, two unchanged). Four DSpark-3 pairs measured 21.36 → 21.27 (−0.4%), so four or more rows keep the previous kernels. Values are bit-identical (`tests/test_ernie55_routes`).

## More warps per expert CTA: rejected

The kernels spend their registers at 16 warps. At 20 warps the down kernel spilled 64 bytes and the pair lost 3–10% at one row and 12% at three. At 24 warps down spilled 184 bytes and gate/up, held to 80 registers, took twice as long.

## Resident input embedding (`DS4_ERNIE55_EMBED_RESIDENT`)

The host gathered each token's 8 KiB BF16 row from the mapped SSD part. In a DSpark-2 trace the host spent 0.94 ms per cycle between proposal and verify, and in 9 of 32 cycles about 1.7 ms gathering the verify rows. The engine now copies the 1.65 GB table to host memory once, after the CUDA weight binding, and gathers from the copy; the memory plan counts the embedding part with the trunk. At 1,048,576 tokens with the 2 GiB floor, the one-bank DSpark quote rose from 107.394 to 108.929 GiB, plain one bank from 100.760 to 102.295 and two banks with partial reuse and disk KV from 108.055 to 109.590.

Copying before the binding instead slowed DSpark-2 to 21.98 and 21.68 tok/s and cold 2K prefill by 7–10% against 23.36–23.56 without the copy; a third such run decoded at 23.44 but still prefilled 7% slower. Placed after the device weights, the copy recovered both. With the page cache dropped before each process, as in every run here:

| Workload | Rows from the mapped part | Resident copy |
|---|---:|---:|
| DSpark-2, 128 outputs | 23.47, 23.48 | 23.69, 23.71 |
| Cold 8K prefill | 1,165.50 | 1,172.92 |
| Cold 2K prefill, then 128 plain decode | 1,041.15, 20.16 | 1,044.97, 20.19 |

Tokens and frontier logits are identical. A long-running server with a warm page cache gains less; the cost is 1.5 GiB of host memory.

## Final comparison

Main `a2f4fd70` (the PR 167 build) and the final build ran back to back in fresh processes.

| Workload | Main | Final | Change |
|---|---:|---:|---:|
| Two proposals, 2K story, 128 outputs | 23.37, 23.40 | 23.66, 23.67 | +1.2% |
| Plain decode, same prefix (cold 2K prefill) | 20.18 (1,030.12) | 20.18 (1,045.64) | 0 (+1.5%) |
| Cold 8K prefill | 1,165.71 | 1,170.54 | +0.4% |
| 2K–64K plain sweep, mean prefill / decode | 1,164.31 / 19.85 | 1,162.31 / 19.91; 1,181.31 / 19.89 | within run spread |

Greedy tokens matched in every pair and at all six sweep frontiers.

With two DSpark proposals, 64 greedy tokens per frontier across the same 2K–64K story sweep:

| Frontier | PR 165 | PR 167 | Final |
|---:|---:|---:|---:|
| 2,048 | 24.24 | 25.62 | 25.77 |
| 4,096 | 18.09 | 20.95 | 21.24 |
| 8,192 | 19.58 | 23.53 | 23.75 |
| 16,384 | 17.15 | 19.37 | 19.59 |
| 32,768 | 22.24 | 23.86 | 24.01 |
| 65,536 | 21.57 | 22.88 | 23.40 |
| Mean decode | 20.48 | 22.70 | 22.96 |
| Mean prefill | 1,027.36 | 1,166.07 | 1,169.98 |

A frontier's rate follows how many proposals its continuation accepts, so frontiers differ more than builds. [DSpark sweep CSV](../../../../speed-bench/gb10_spark_ernie55_hvq_0b44e7d8_dspark2.csv) · [Run conditions](../../../../speed-bench/gb10_spark_ernie55_hvq_0b44e7d8_dspark2.meta.txt)

## Serving checks

`ds4 --serving-check` on the final binary with the 2,750-token checklist prompt passed all ten target items and all eleven DSpark items at two proposals. The DSpark check kept at least 11.14 GiB available (PR 167: 12.88). The native-context DSpark retrieval of the [long-context report](ernie55-optimization-2026-11-30-r2.md#serving-at-2048-row-chunks) kept at least 10.44 GiB available; it was not repeated with the 1.5 GiB copy.
