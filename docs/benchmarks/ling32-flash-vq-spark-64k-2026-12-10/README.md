# Ling-3.2 Flash VQ on one DGX Spark, December 10

Three fresh Rust benchmark processes per mode ran on the same GB10. Each
frontier adds 2,048 prompt tokens to the preceding snapshot, generates
128 greedy non-EOS tokens and restores the prompt before advancing. Curves show the
per-frontier median and the range of the three measurements.

![Ling-3.2 Flash VQ prefill and decode at 32 context frontiers](throughput.png)

| Configuration | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| MTP off, 2K–32K | 1,189.5 | 19.14 |
| MTP off, 2K–64K | 1,061.2 | 18.98 |
| Two embedded MTP drafts, 2K–32K | 1,181.6 | 24.60 |
| Two embedded MTP drafts, 2K–64K | 1,055.0 | 24.41 |

Each table entry is the median of the three run means.

| Context | Plain prefill | Plain decode | MTP 2 prefill | MTP 2 decode |
|---:|---:|---:|---:|---:|
| 2K | 1,167.6 | 19.17 | 1,144.6 | 24.04 |
| 4K | 1,348.4 | 19.22 | 1,339.4 | 25.63 |
| 8K | 1,295.3 | 19.25 | 1,282.8 | 24.29 |
| 16K | 1,196.9 | 19.15 | 1,194.7 | 23.44 |
| 32K | 1,059.3 | 19.01 | 1,050.6 | 22.23 |
| 48K | 932.1 | 18.84 | 929.3 | 30.68 |
| 64K | 842.9 | 18.66 | 836.2 | 24.27 |

At 4K and 64K, median ordinary prefill was 1,348.4 and 842.9 tok/s. Across the 32 frontiers the two-draft run emitted 1.80–2.61 tokens per call. The correlation between tokens per call and median decode throughput was 0.98.

## Run variation

| Mode / run | Mean prefill tok/s | Mean decode tok/s | Decode SM MHz, median | Decode °C, median | Min. available GiB |
|---|---:|---:|---:|---:|---:|
| plain 1 | 1,061.2 | 17.97 | 2,184 | 70.0 | 7.37 |
| plain 2 | 1,061.6 | 18.98 | 2,184 | 71.8 | 7.34 |
| plain 3 | 1,060.6 | 18.99 | 2,184 | 72.8 | 7.34 |
| mtp2 1 | 1,055.6 | 24.41 | 2,184 | 68.1 | 5.13 |
| mtp2 2 | 1,055.0 | 24.37 | 2,184 | 67.8 | 5.13 |
| mtp2 3 | 1,053.0 | 24.45 | 2,184 | 69.0 | 5.09 |

Ordinary decode varied from 17.97 to 18.99 tok/s across processes with the same tokens and cycles. The cause of the process spread is unresolved. The clock and temperature columns use 500 ms samples inside each measured decode interval, excluding its first and last 500 ms. Full clock, load and power readings are in [the telemetry](clocks.csv).

## Reproduction

- Runtime `f2ad9eb3c10b36b4b6fb6eed3b6ea281cf75b8f5`, Rust release `ds4-bench` built for `sm_121a`.
  Executable SHA256 `3f2c3340fb8cc143aa0701134bd5645852e06f02528ea632b30e95a511d1b0ed`.
- Artifact `ling32-hvq8-all12-q4k-visbf16-embssd-v1`, release manifest SHA256
  `e57f32d7feab56f90f5e2239672acbf4814d7496f476c113c352e3516373c973`.
- DGX Spark / GB10, CUDA 13.5.79, driver 620.70.10. Clock service
  300–2200 MHz, boot `22dcda53-f797-46f8-baa9-1c01917bd234`,
  busy SM clocks 2,177–2,190 MHz
  at 80% GPU utilization or higher. The serialized host guard reserved
  2 GiB with a 2 GiB trip and 20% PSI threshold. Minimum available
  memory was 5.09 GiB, peak full PSI avg10
  0.00%. CPU affinity was 5–9 and 15–19.
- The run order was plain, MTP 2, MTP 2, plain, plain, MTP 2. Each
  launch started with at least 117 GiB available after the previous
  process exited and its caches were cleared. The first 2K frontier
  includes lazy allocation. The default prefill chunk was 4,096 rows.

```sh
ds4-bench --cuda -m "$MODEL" --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 65536 --step-incr 2048 --gen-tokens 128 --csv run.csv --dump-frontier-logits-dir proof
```

Add `--mtp-draft 2` for the drafting run. The corpus SHA256 is
`f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.

All 32 complete F32 frontier vectors, token IDs and cycle lengths repeated within each mode. The two-draft run emitted 1.96 tokens per speculative call across the sweep. [Sweep proof digests](sweep-proof.json) · [Round frontiers](round-frontiers.csv) · [Profile ranges](profile-ranges.csv) · [Decode controls](decode-owners.csv) · [Reproduce the gates](reproduce/README.md)

plain samples [1](plain-1.csv), [2](plain-2.csv), [3](plain-3.csv).

mtp2 samples [1](mtp2-1.csv), [2](mtp2-2.csv), [3](mtp2-3.csv).

[Summary and run ranges](summary.json) · [Clock, load and temperature samples](clocks.csv) · [Optimization rounds and gates](../../evidence/campaigns/2026-12/ling32-followup.md) · [Previous sweep](../ling32-flash-vq-spark-64k-2026-12-09/README.md)
