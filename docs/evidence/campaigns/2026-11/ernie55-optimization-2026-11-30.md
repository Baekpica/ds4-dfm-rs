# ERNIE 5.5 Flash Preview hVQ on GB10

The Rust CUDA hosts ran the released 43-layer target and its bundled DSpark. The native context is 1,048,576 tokens. [Family guide](../../../models/ernie55-vq.md)

## Cold prefill and plain decode

The artifact's release manifest has SHA-256 `fdd0677983509765036d4e585a72c6e638307b49f0c68271f2f1c9ab1b39a958`. CUDA 13.5.37 on a 48-SM GB10 ran under the 300–2,200 MHz clock policy. A single guarded process held the GPU for each measurement, with a 2 GiB host reserve and trip point. Each row in the following comparison used the same 2,048-token story prefix, 12 generated tokens, 2,128-token allocation and greedy decoding. The decode column includes the first step. The harness also reports steady decode separately.

| Runtime path | Prefill tok/s | Decode tok/s | Evidence |
|---|---:|---:|---|
| Original routed kernels | 73.00–73.21 | 15.08–15.16 | Two fresh processes |
| Batched hVQ experts | 206.49–207.37 | 15.08–15.16 | Two fresh processes |
| Batched experts and grouped HCA projection | 418.82–419.97 | 15.81–15.83 | Two fresh processes |

At 2K the original routed gate/up and down kernels took 19.06 s of the 27.86 s prefill. Packing the ten expert assignments per token into worklists lets the existing FP8 tensor-core kernels reuse each expert across tokens. Replaying 512 rows of layer-one routes with synthetic BF16 activations reduced the expert operations from 117.74 to 9.20 ms. Set `DS4_ERNIE55_EXPERT_MMA=0` for the scalar path.

The independent profile of the grouped path measured 417.43 tok/s prefill and 15.75 tok/s decode. The preceding trace attributed 5.22 s of 9.91 s prefill to the HCA grouped output projection. At 512 rows the grouped BF16 GEMM, including transient Q8 weight decoding into existing scratch, took 1.91 ms against 35.72 ms in the scalar kernel. At one row the grouped Q8 vector product took 0.161 ms against 0.234 ms. A 16-row continuation takes the GEMM path when the query workspace can hold one weight group. Set `DS4_ERNIE55_GROUP_Q8=0` to run the original projection.

At 8,192 tokens, MLA attention took 4.62 s and DSA index scores took 2.25 s of a 23.79 s prefill. The BF16 attention tile reads the four FP8 scales and rotary keys from the released 656-byte row. The index tile scores all 64 heads from the 132-byte index rows. With a 512-row append at 7,680 past tokens, attention fell from 56.12 to 4.11 ms and index scoring from 49.32 to 1.79 ms. At one query row and 65,536 past tokens, scoring fell from 0.811 to 0.040 ms. The isolated tests used synthetic queries and cache values in the runtime layout.

| 8K prefill path | Prefill tok/s | Decode tok/s, 16 tokens |
|---|---:|---:|
| Grouped HCA projection, scalar MLA and index, profiled | 344.36 | 15.46 |
| Tiled MLA only | 424.73 | 15.61 |
| Tiled index only | 381.97 | 15.49 |
| Both tiles | 468.45 | 15.44 |
| Both tiles, profiled | 475.02 | 15.41 |

Set `DS4_ERNIE55_MLA_FLASH=0` or `DS4_ERNIE55_INDEX_MMA=0` to select the corresponding scalar path. On the 8K story frontier, all three accelerated configurations chose the same next token. The KL from the combined path to each single-feature path was below 2.6 × 10⁻⁷.

On eight held-out text, chat and tool sequences with 320 teacher-forced positions, the original FP8 teacher's mean next-token NLL was 2.9685. The first implementation measured 2.9717, batched experts 2.9661 and the grouped HCA path 2.9840. The accepted 512-to-32-row chunk change on the first implementation moved mean NLL by −0.0633 and changed 11 top-1 IDs. The first two optimizations together changed 13 top-1 IDs, with a mean absolute paired NLL movement of 0.1465 against the chunk reference's 0.1911. Measurements cover the supplied positions.

Opening the 1M, one-bank DSpark configuration with three proposals quoted 98.089 GiB of shared weights, 5.024 GiB for the target cache, 0.007 GiB of additional draft state and 0.524 GiB of workspace. With the 2 GiB floor the estimate was 105.643 GiB. Checking the full selected-file hashes took 34.70 s end to end in `--check-config`, down from 110.44 s with one reader. Four readers add up to 64 MiB of transient host buffers.

## Compressed window attention

On the 8K trace after tiled DSA, HCA attention still took 2.04 s of 17.25 s. The 512-row scalar capture at 65,024 past tokens issued 686 million global load sectors with a 99.3% L2 hit rate. It repeatedly walked the same raw and compressed rows across heads. Commit `92f8d2e0` stages both sets into shared memory, computes BF16 probability/value products and retains FP32 normalization with the attention sink.

| Past tokens | Scalar ms | Tiled ms |
|---:|---:|---:|
| 0 | 2.47 | 0.84 |
| 7,680 | 3.87 | 0.91 |
| 65,024 | 12.42 | 1.22 |
| 1,048,064 | 153.72 | 8.48 |

These are isolated 512-row calls with synthetic cache rows in the runtime layout. Relative output RMS error ranged from 0.0021 to 0.0043. The fresh whole-model 8K pair rose from 477.02 to 517.58 prefill tok/s. Steady decode was 16.38 and 16.37 tok/s. A separate retained trace put HCA at 0.50 s of 15.74 s. The eight held-out sequences measured 2.9650 mean NLL, with 11 changed greedy IDs and 0.1082 mean absolute paired NLL change against the original path.

## Grouped MLA projections

After tiling HCA, the six sparse layers still spent 2.42 s in the value projection and 0.63 s in key absorption during a 15.74 s prefill. Nsight Compute recorded 25.76 ms for the scalar value projection at 512 rows, 931 million global load sectors, 97.2% L2 hits and 21.5% issue utilization. Both projections read the same Q8 matrix of 64 heads with 192 key rows and 256 value rows per head. Decoding its 14,680,064 elements into the existing expert workspace once lets both products use cuBLAS. Wider prefill uses BF16 inputs and FP32 accumulation. The value input gains a BF16 rounding boundary.

On the released layer-seven matrix and synthetic activations, the 512-row key and value products went from 6.31–7.99 and 25.67–27.25 ms to 1.25–1.31 and 1.11–1.19 ms. The first optimized time includes decoding all the weights. Relative RMS error was 1.6 × 10⁻⁷ for the key product and 0.00148 for the value product. The 64 heads perform 15.03 GFLOP over these two projections at 512 rows. At the host's approximately 108 BF16 TFLOP/s ceiling the arithmetic alone takes 0.14 ms. Packing, matrix layout and BLAS dispatch are included in the measured times. [GB10 hardware measurements](../../../hardware/gb10.md)

A fresh 8K pair measured 516.04 to 626.05 prefill tok/s. Plain decode measured 15.70 and 15.65 tok/s, or 16.26 and 16.30 after the first token. The first 16 greedy IDs agreed and the off-to-on frontier KL was 5.07 × 10⁻⁷. The 320-position held-out NLL fell from 2.9650 to 2.9313 with four changed greedy IDs. Mean absolute paired NLL movement was 0.1256 against the initial chunk reference of 0.1911.

On these 320 positions the original FP8 teacher chose the corpus's next token 217 times and the final runtime chose it 218 times. The teacher supplies a correct/incorrect flag per position. The top-1 ID comparisons between runtime configurations use their actual greedy IDs.

An independent Nsight Systems run of `48db1fcc` recorded 637.05 tok/s for a cold 8K prefill. Of the 12.86 s wall time, routed gate/up and down took 4.27 s (33.2%), dense Q8 matrix products took 2.22 s (17.2%) and BF16 row rounding took 0.83 s (6.4%). Window attention occupied 0.50 s. Across the 16 plain decode tokens, dense Q8 vector products accounted for 44.2% of 1.02 s, routed experts 20.2% and grouped HCA Q8 projections 9.1%.

## Plain decode bandwidth

At a 2K prefix, one target step reads about 8.246 GB of Q8 matrices plus 1.739 GB of selected expert codes and gains. The latter counts 42 layers × ten selected experts × three projections. A single streaming pass over these bytes at 235 GB/s takes 42.5 ms, an optimistic ceiling around 23.5 tok/s. This calculation omits BF16/FP32 body weights, KV traffic, scratch and launch costs. The 2K + 64 plain run measured 16.45 tok/s including the first token and 16.60 in steady state. [Measured GB10 bandwidth](../../../hardware/gb10.md)

## Incremental throughput through 64K

Commit `48db1fcc` ran a fresh target-only process with 65,664 tokens allocated, 512-row chunks and 32 greedy outputs per frontier. The first prompt starts cold. The subsequent increments reuse their story prefix, with generated rows rewound for the next append. Busy SM clocks were 2,184–2,190 MHz. Minimum host memory available was 24.42 GiB and maximum full PSI avg10 was 1.36%. [CSV](../../../../speed-bench/gb10_spark_ernie55_hvq_48db1fcc.csv) · [Artifact, binary and reproduction command](../../../../speed-bench/gb10_spark_ernie55_hvq_48db1fcc.meta.txt)

| Prompt tokens | New tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|---:|
| 2,048 | 2,048 | 595.10 | 16.32 |
| 4,096 | 2,048 | 642.43 | 16.45 |
| 8,192 | 4,096 | 644.05 | 16.39 |
| 16,384 | 8,192 | 640.81 | 16.31 |
| 32,768 | 16,384 | 628.88 | 16.19 |
| 65,536 | 32,768 | 616.30 | 15.92 |

The six rates average 627.93 / 16.26 tok/s. Dividing total tokens by total phase time gives 624.19 / 16.26 tok/s, using the rounded CSV rows.

### Teacher-forced continuations at 32K and 64K

The repeated story alone made a weak numerical test. Both 256- and 512-row chunks chose all 128 expected tokens, with mean NLL below 0.00003 at each frontier. A second fixture inserted a 64-token passage absent from the preceding story at each frontier. The earlier engine used grouped HCA projections and scalar attention. The 256-row reference used the final engine and changed only its prefill chunk. [Story prefix](../../../../tests/long_context_story_prompt.txt) · [Continuation text](../../../../tests/ds41-long-prompt.txt)

| Frontier | Earlier mean NLL | Final mean NLL | Final with chunk 256 | Mean absolute NLL change, final vs earlier / chunk 256 | Changed top-1 IDs, final vs earlier / chunk 256 |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 1.85545 | 1.86441 | 1.82046 | 0.12200 / 0.12074 | 2 / 3 |
| 65,536 | 2.49009 | 2.50141 | 2.48229 | 0.16123 / 0.19414 | 3 / 1 |

To reproduce the tokens, encode the four-copy story from the sweep and the transistor text separately with the release tokenizer's `encode_text`. Replace story tokens `[32768:32832]` with transistor tokens `[0:64]`, and `[65536:65600]` with `[256:320]`. Score the next corpus token at positions 32767–32830 and 65535–65598. The final target chose the corpus token at 41/64 and 31/64 positions. These are comparisons between engine configurations on the same 128 continuations.

## Draft query width

Each DSpark query block has an anchor and a mask for each remaining proposal. Commit `bc70e39a` computes the requested number of rows in the noncausal block. With three proposals on the same 2,048-token prefix and 64 generated tokens, the fixed seven-row implementation measured 17.21 decode tok/s and the requested-width implementation measured 17.53. Steady rates were 17.33 and 17.62. This pair used the grouped HCA projection baseline preceding the later attention improvements.

## Verify expert scheduling

The three-proposal decode trace spent 1.05 s in routed gate/up and 0.54 s in down out of 3.83 s. A four-row scalar gate using actual layer-one routes took 0.799 ms in Nsight Compute, with 4.12 million global load sectors, 24.1% L2 hits and 41.9% issue utilization. The width and number of selected experts leave partially occupied waves on the 48-SM device.

Commit `487fc196` changes only how many CTAs split a matrix. An isolated replay of three route groups varied the number of blocks at widths one through eight and evicted 96 MiB from L2 between measurements. The three-row expert projections took about 27% less time at eight tiles. Widths one, four and seven kept their previous mapping. No additional workspace is allocated. A separate comparison of vector and MMQ Q8 products at five to eight rows produced mixed results across body matrices; the common dense dispatch was retained.

| Two proposals on a 2K prefix, 64 generated | Run 1 | Run 2 |
|---|---:|---:|
| Previous grid, decode tok/s | 17.90 | 17.85 |
| Tuned grid, decode tok/s | 20.20 | 20.20 |

All four processes produced the same 64 IDs in 32 verification cycles. The two untuned prefill rates were 577.06 and 590.89 tok/s. The tuned runs measured 593.21 and 597.27. Only short expert grids changed. At the requested depth of two, most target trials have three rows, and the draft tower uses two.

At three proposals the same grid comparison measured 18.52 and 18.72 decode tok/s. Both processes emitted the same 64 IDs in 29 target verifications.

## DSpark depth on a fixed continuation

Each row used a fresh process, a cold 2,048-token prefix from `tests/long_context_story_prompt.txt`, a 2,200-token allocation and 64 greedy outputs. Every depth produced the same 64 token IDs. Decode includes the first step. Steady decode starts after it.

| Proposals | Prefill tok/s | Decode tok/s | Steady decode tok/s | Target steps | Output tokens per step |
|---:|---:|---:|---:|---:|---:|
| Plain | 593.88 | 16.45 | 16.60 | 64 | 1.00 |
| 2 | 597.27 | 20.20 | 20.30 | 32 | 2.00 |
| 3 | 595.51 | 18.72 | 18.85 | 29 | 2.21 |
| 4 | 590.46 | 16.49 | 16.61 | 29 | 2.21 |
| 5 | 594.03 | 15.22 | 15.36 | 29 | 2.21 |
| 6 | 593.01 | 13.47 | 13.55 | 30 | 2.13 |
| 7 | 594.95 | 12.90 | 13.00 | 29 | 2.21 |

Two proposals increased decode by 22.8% over plain on this continuation. Three saved another three target steps but increased the cost of each verify. Wider blocks took 29–30 steps and continued to increase verification time. The first target step took 95 ms for plain, 114 ms at two proposals and 192 ms at seven.

### Draft agreement on fixed text

At each of 312 consecutive positions across the eight held-out cases, the draft received the corpus token as an anchor. The target checked the following proposals greedily at the trial width. The harness committed only the anchor so the next trial started on the same text at every depth. Each run scored all 320 teacher positions.

| Proposals | Mean accepted tokens including anchor | Anchor alone, of 312 trials | Entire block, of 312 trials |
|---:|---:|---:|---:|
| 2 | 2.228 | 84 | 155 |
| 3 | 2.593 | 84 | 112 |
| 5 | 3.167 | 88 | 73 |
| 7 | 3.449 | 86 | 37 |

With two proposals, the eight case means ranged from 1.82 to 2.64 accepted tokens. With seven, the range widened to 1.92–5.85. The fixed-text experiment measures proposal agreement. The preceding story benchmark includes the time each width spends verifying those rows.

### Short chat requests

Three fresh servers used one serial lane at 4,096 context with exact prefix reuse. Each received the four user messages below in order through Chat Completions, with thinking disabled, temperature zero and a limit of 96 output tokens. All twelve responses used the full limit. Rates come from the server's `timings.decode_tok_s` after its first token.

| User prompt | Plain tok/s | 2 proposals tok/s | 3 proposals tok/s |
|---|---:|---:|---:|
| Write the opening of a short story about a stationmaster finding an old letter. Write at least 180 words. | 16.8 | 19.5 | 17.4 |
| 한국어로 비가 온 뒤 흙냄새가 나는 이유를 세 문단으로 자세히 설명해 주세요. | 16.8 | 19.3 | 18.6 |
| Write a Python function that stably merges two sorted lists without modifying them. Include a docstring and three worked examples. | 16.9 | 25.8 | 22.1 |
| Write a detailed day-by-day seven-day itinerary for a walking holiday in Kyoto, with a morning and an afternoon activity each day. | 16.8 | 23.9 | 22.0 |

Two proposals gained 31.5% on the arithmetic mean of the four decode rates (16.825 to 22.125 tok/s). Three averaged 20.025. At two proposals the server emitted 1.81–2.40 tokens per target step. TTFT on the first request was 612 ms for plain and 582 ms with two proposals. On each later request, two proposals added 30–33 ms to TTFT. Free-running text differed between ordinary and speculative decoding on all four prompts. The native checklist separately checks target draws at the actual verification width.

Commit `dcc3c7ee` selects two proposals automatically on one serial lane. A fresh server with both MTP flags omitted produced the same text and tokens per target step as the explicit two-proposal server on all four prompts. Decode measured 19.5, 19.3, 25.7 and 23.9 tok/s, averaging 22.10. The pre-open plan charged 7,111,039,872 additional weight bytes and 7,597,056 bytes of draft state. With the draft body removed, the serial automatic plan rejected the incomplete artifact. Target-only and two-bank automatic plans opened the same trunk inventory in `--check-config`.

Two more fresh servers sampled 96 tokens for each of the same four prompts, with temperature 0.8, top-p 0.95, top-k and min-p zero, and seed 20261130. Plain decode measured 16.2, 16.3, 16.4 and 16.3 tok/s. Automatic DSpark measured 18.4, 19.4, 26.0 and 22.4 tok/s, with 1.81–2.53 tokens per target step. The four-prompt mean rose from 16.30 to 21.55 tok/s (+32.2%). DSpark added 21–37 ms to TTFT on these sampled requests.

## Retrieval at the native allocation

The HTTP server at `dcc3c7ee` used one lane, 512-row chunks, partial prefix reuse and a 1,048,576-token allocation. Each request started with an empty cache, disk KV disabled, thinking disabled and temperature zero. The server executable had SHA-256 `e6f8482628b6bf51a6c7bacc8256370da2fc0a7599045f5c8b22b5ef343b0b0d`.

Two fresh target-only servers each read all 65,536 tokens and answered `425791`, the code placed near token 21,834. The first tokens arrived after 112.304 and 112.190 s. Prefill ran at 584.4 and 584.9 tok/s, and the completed HTTP requests took 112.374 and 112.263 s. Across both runs, the guard recorded at least 19.80 GiB available, zero peak full PSI avg10 and busy SM clocks of 2,184–2,190 MHz. The 302,598 user bytes have SHA-256 `d3dd70f2933e4bd43549744808be08459108dd86b73f61c8418aa8f46352ac47`.

With automatic two-proposal DSpark, the server read all **1,048,512 tokens**, reported zero cached tokens and returned only **`631857`**, the code near token 349,493. Prefill measured **284.9 tok/s**. The first token arrived after 3,681.220 s and the HTTP request finished in 3,681.232 s. Both output tokens arrived in one verification step. The guard recorded at least 13.15 GiB available, peak full PSI avg10 of 3.14% and busy clocks of 2,184–2,190 MHz across 1,839 samples at or above 80% utilization. Both server and guard exited successfully.

The release encoder supplies the system and assistant control spans. The request allowed up to 24 generated tokens at the native context. Its 4,842,921 user bytes have SHA-256 `dc3baf9e1d84f84b81d88771bcf5821dea9e832a50c1c556a7bc86b1e194199f`. To reproduce the user content from the repository fixture, run the following in the checkout.

```python
from pathlib import Path

block = Path("tests/long_context_story_prompt.txt").read_bytes() + b"\n"
user = (
    b"A clerk is searching this archive. One record contains an archive verification number.\n"
    + block * 11 + block[:70828]
    + b"\nOfficial record for archive JUNIPER-17. Its verification number is 631857. End of record.\n"
    + block * 23 + block[:1281]
    + b"\nReturn only the six-digit verification number in the official record for archive JUNIPER-17.\n"
)
```

For the 65,536-token fixture, use archive `JUNIPER-05` and code `425791`, with `block[:100773]` before the record and `block + block[:61243]` after it.
