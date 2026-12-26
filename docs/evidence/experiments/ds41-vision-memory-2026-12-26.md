# DeepSeek V4.1 Flash 1214 image memory on GB10

[Issue 179](https://github.com/Baekpica/ds4-dfm-rs/issues/179) reports
refusals near the 2× prefill threshold. These checks isolate two allocations
on the serial V4.1 path. The reporter's image history and expanded prompt
length remain unknown.

## Controls

One DGX Spark, CUDA 13.5.79, driver 620.70.10, clocks limited to 300–2,200 MHz.
Two fresh processes used the [1214 release and sidecars](deepseek41-1214-spark-2026-12-15.md#artifact)
at `bf762e52` with empty, separate disk caches. The baseline was `11b08516`.
Both used `make -j8 CUDA_ARCH=sm_121 NVCC_EXTRA_FLAGS=--split-compile=8 ds4-server`.

| Server | SHA-256 |
|---|---|
| Baseline | `1c88c60c1598b8cfc84b1bed7fc0ffcc61a6f6eb321efa74a4563f506c007db9` |
| Patched | `223e37c9acc2114b75d84276178dfac6b6e177d704deed80d547227efb3750ae` |

```sh
python3 tools/host_memory_guard.py --max-gib 128 --high-gib 128 \
  --reserve-gib 2 --trip-gib 2 --psi-full-limit 40 --timeout 2400 -- \
  taskset -c 5-9,15-19 ./ds4-server --cuda -m "$BASE" --engram-dir "$ENGRAM" \
  --vision-gguf "$VISION" --mem-budget-mb 110000 --mem-floor-gb 2 \
  --kv-disk-dir "$CACHE" --kv-disk-space-mb 32768 --no-update-check \
  --model-id DeepSeek-V4.1-Flash-1214-VQ --host 127.0.0.1 --port 18179
```

The server reported context 1,048,576, one sequence, exact reuse and MTP
auto. Inputs were base64 solid red and blue RGB PNGs, 1,708 × 961 pixels.
Each gave 69 × 122 patches and 968 prompt rows. The first encode grew
BF16 QKV to 49.3 MiB, FP32 scores to 127.9 MiB and BF16 probabilities
to 64.0 MiB. Their capacities stay warm across ordinary requests.

## Allocation lifetime

After one seven-image warm-up, three successive image turns alternated
blue, red, blue with a text control after each turn. Each used a distinct
batch number, temperature 0, seed 179, reasoning off and 64 streamed tokens.
The prompts asked for the last color and a count to 100, or just the count.
The image prompts had 6,810 tokens and the text prompts had 25.

The server released 7 × 968 × 5,120 × 4 bytes (132.34 MiB) after prefill.
At 100 ms sampling, the GPU process used **134 MiB less during decode** in
all three pairs. The tower still needs the same peak. Process measurements include allocator rounding.

| Phase or metric, in run order | Baseline | Patched |
|---|---|---|
| Tower plateau, MiB | 112,659 | 112,659 |
| Image decode plateau, MiB | 112,057 | 111,923 |
| Text decode plateau, MiB | 110,077 | 110,077 |
| Tower, s | 20.27 / 20.29 / 20.23 | 20.33 / 20.31 / 20.32 |
| Image prefill including tower, tok/s | 276.9 / 276.7 / 277.5 | 275.9 / 276.4 / 276.6 |
| Image first content, s | 24.677 / 24.683 / 24.610 | 24.759 / 24.716 / 24.697 |
| Image decode, tok/s | 52.12 / 49.13 / 52.14 | 52.42 / 44.64 / 52.05 |
| Image total, s | 25.886 / 25.965 / 25.818 | 25.961 / 26.128 / 25.907 |
| Text prefill, tok/s | 135.5 / 135.3 / 135.9 | 135.7 / 132.1 / 136.2 |
| Text decode, tok/s | 63.27 / 63.58 / 63.64 | 63.54 / 62.85 / 63.36 |

Decode here is 63 tokens divided by time from first content to HTTP
completion, including teardown. Median image total rose 75 ms (0.29%).
The second decode took 129 ms longer. Both ran 14 DSpark rounds averaging
86.6 and 87.4 ms. The scheduler accepted one more draft token on the
patched run (turn checkpoint 6,877 vs 6,878). The remaining tail variation
is unresolved. These are memory results with a short timing control.
At ≥90% GPU utilization both runs sampled 2,184–2,190 MHz. Peak full PSI
avg10 was 0.54% and 22.86% respectively, the latter during startup.
Minimum host headroom including pressure cases was 6.47 and 5.89 GiB.

## Admission and correctness

The 14-image baseline missed its 9,306 MiB gate by 38 MiB. On the second
process it passed without trimming, with more host headroom. The evidence
for recovery comes from the two **within-request** readings below. Both
requests used repeated blue images and asked for the final color. Gates
use the native prefill and image byte formulas for the expanded prompt.

| Patched request | Required MiB | Before trim | After trim | Result |
|---|---:|---:|---:|---|
| 20 images | 10,166 | 9,555 | 9,798 | Refused. A single image then rebuilt all three slots and answered Blue. |
| 16 images, 15,503 tokens | 9,588 | 9,360 | 9,603 | Admitted and answered Blue in 56.94 s. |

All 15 ordinary requests matched in output, usage, finish reason and cache
count. The eight first-token F32 logits rows captured with `DS41_GEN_LOGITS`
matched byte for byte across text, red, repeat (987 cached), continuation
(989), changed pixels (0), appended image (989), a sampled two-color request
(temperature 0.7) and the seven-image warm-up. After both trims the second
timed image prompt restored all 6,810 positions from disk and reproduced its
64-token answer. No long Harness session or million-token prefill was tested.

`make gate-ds41` covers the [checkpoint and abort boundary](../../../tests/test_ds41_generate_boundary.c)
and [capture, sync and partial free failures](../../../tests/test_ds41_vision_scratch.cpp).
The checkpoint test failed on the baseline. The engine-close fixture also
needed the current Hy4 slots and null-safe tensor free.
`cargo test --locked -p ds4-core v41_run -- --test-threads=1` covers the
unchanged margin, unreadable retry and no-trim path.
