# Ling-3.2 Flash VQ on one DGX Spark, December 12

Three fresh Rust benchmark processes per mode ran on the same GB10. Each
frontier adds 2,048 prompt tokens to the preceding snapshot, generates
128 greedy non-EOS tokens and restores that snapshot. Curves show the
per-frontier median and the range of the three measurements.

![Ling-3.2 Flash VQ prefill and decode at 32 context frontiers](throughput.png)

| Configuration | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| MTP off, 2K–32K | 1,211.1 | 19.22 |
| MTP off, 2K–64K | 1,089.4 | 19.06 |
| Two embedded MTP drafts, 2K–32K | 1,202.2 | 24.55 |
| Two embedded MTP drafts, 2K–64K | 1,081.7 | 24.66 |

Each table entry is the median of the three run means.

| Context | Plain prefill | Plain decode | MTP 2 prefill | MTP 2 decode |
|---:|---:|---:|---:|---:|
| 2K | 1,173.2 | 19.25 | 1,157.1 | 24.08 |
| 4K | 1,363.4 | 19.34 | 1,359.9 | 25.76 |
| 8K | 1,308.9 | 19.31 | 1,295.5 | 24.39 |
| 16K | 1,224.0 | 19.26 | 1,212.7 | 23.71 |
| 32K | 1,087.5 | 19.10 | 1,080.8 | 24.89 |
| 48K | 968.3 | 18.91 | 959.0 | 30.81 |
| 64K | 876.5 | 18.73 | 871.0 | 24.44 |

At 4K and 64K, median ordinary prefill was 1,363.4 and 876.5 tok/s. Across the 32 frontiers the two-draft run emitted 1.73–2.51 tokens per call. The correlation between tokens per call and median decode throughput was 0.98.

## Long prompts and multimodal input

![Cold 64K prefill, 2K appends and first-token times for images and video](long-media.png)

These are separate tests with MTP off and three fresh pairs per comparison.
The text comparison toggles all three MLA changes together. Each session
starts empty and generates 16 greedy tokens at each frontier.

| Workload | Before | After | Change |
|---|---:|---:|---:|
| Cold 65,536 tokens | 1,148.4 tok/s | 1,170.6 tok/s | +1.93% |
| Four 2,048-token appends through 73,728 | 820.5 tok/s | 852.3 tok/s | +3.88% |
| Plain decode across those five frontiers | 18.06 tok/s | 18.05 tok/s | −0.06% |

Media time runs from in-memory bytes through processing, vision encoding
and prefill to the first token in a 16K session. Each request starts
at position zero. Warm denotes resident weights. The first image is
the `warm` row in the CSV because it warms those weights.

| Change | Input | Before | After | Time saved |
|---|---|---:|---:|---:|
| BF16 attention | Invoice | 3.675 s | 1.600 s | 56.5% |
| BF16 attention | Four-frame video | 2.758 s | 1.719 s | 37.7% |
| BF16 attention | Two images | 2.551 s | 1.504 s | 41.0% |
| BF16 attention | Sum of six warm requests | 13.322 s | 7.612 s | 42.9% |
| Read ahead | First 256 × 256 image, cold page cache | 2.499 s | 1.285 s | 48.6% |

The video answer missed the 3 → 9 → 3 change with either attention path.
The wider text segments changed four of five 16-token completions.
See the [numerical checks and serving smoke](../../evidence/campaigns/2026-12/ling32-long-vision.md)
for the tie at 64K, chunk controls and fixed histories.

- [Text timings](round-frontiers.csv), [profiles](profile-ranges.csv),
  [proof digests](round-proof.json), [teacher scores](long-prefix-teacher.json)
  and [128 corpus targets](corpus-targets.json)
- [Media timings](media.csv), [profiles](media-profiles.csv),
  [outputs and digests](media-proof.json), [teacher scores](media-teacher.json)
  and [converter goldens](goldens.json)

## Run variation

| Mode / run | Mean prefill tok/s | Mean decode tok/s | Decode SM MHz, median | Decode °C, median | Min. available GiB |
|---|---:|---:|---:|---:|---:|
| plain 1 | 1,088.9 | 19.08 | 2,184 | 71.7 | 7.33 |
| plain 2 | 1,089.9 | 19.06 | 2,184 | 71.1 | 7.36 |
| plain 3 | 1,089.4 | 18.91 | 2,184 | 71.5 | 7.34 |
| mtp2 1 | 1,080.9 | 24.66 | 2,184 | 69.3 | 5.15 |
| mtp2 2 | 1,083.5 | 24.60 | 2,184 | 69.0 | 5.13 |
| mtp2 3 | 1,081.7 | 24.67 | 2,184 | 69.4 | 5.15 |

Ordinary decode varied from 18.91 to 19.08 tok/s across processes with the same tokens and cycles. The cause of the process spread is unresolved. The clock and temperature columns use 500 ms samples inside each measured decode interval, excluding its first and last 500 ms. Full clock, load and power readings are in [the telemetry](clocks.csv).

## Reproduction

- Runtime `11fcbd0dfab85e0db59eb0d8b482c3d8b2dd88a3`, Rust release `ds4-bench` built for `sm_121a`.
  Executable SHA256 `70e29dc858e61a70b93a59436f7e5749871340129fac00a1a11a75fee19490b7`.
- Artifact `ling32-hvq8-all12-q4k-visbf16-embssd-v1`, release manifest SHA256
  `e57f32d7feab56f90f5e2239672acbf4814d7496f476c113c352e3516373c973`.
- DGX Spark / GB10, CUDA 13.5.79, driver 620.70.10. Clock service
  300–2200 MHz, boot `bd9b2e59-46c4-4905-a6c3-c20c5a63d080`,
  busy SM clocks 2,177–2,190 MHz
  at 80% GPU utilization or higher. The serialized host guard reserved
  2 GiB with a 2 GiB trip and 20% PSI threshold. Minimum available
  memory was 5.13 GiB, peak full PSI avg10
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

All 32 complete F32 frontier vectors, token IDs and cycle lengths repeated within each mode. The two-draft run emitted 1.98 tokens per speculative call across the sweep. [Sweep proof digests](sweep-proof.json) · [Reproduce the gates](reproduce/README.md)

plain samples [1](plain-1.csv), [2](plain-2.csv), [3](plain-3.csv).

mtp2 samples [1](mtp2-1.csv), [2](mtp2-2.csv), [3](mtp2-3.csv).

[Summary and run ranges](summary.json) · [Clock, load and temperature samples](clocks.csv) · [Optimization rounds and gates](../../evidence/campaigns/2026-12/ling32-long-vision.md) · [Previous sweep](../ling32-flash-vq-spark-64k-2026-12-10/README.md)
