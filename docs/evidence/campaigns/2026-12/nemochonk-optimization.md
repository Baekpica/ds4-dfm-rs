# NemoChonk-Flash hVQ on GB10

[Release](https://huggingface.co/Baekpica/NemoChonk-Flash-422B-A24B-Preview-VQ-GGUF/tree/3a7b3b4a504739533035294fcaa9db0a57a77439)
from Mistral revision `418b84aa0a1f4c912fe220f544f515a44b259389`.
The manifest SHA-256 is `ae425d434c17107f88045cd6b143273ee0e808bc6fcc8ba863294fe9fede5ae4`.
One GB10, CUDA 13.5.79, driver 620.70.10, SM 121a, 300–2,200 MHz
clock service, 2,184–2,190 MHz at ≥90% utilization during the chunk pairs.
Each arm starts a new process with two GiB reserved and a two GiB trip.
Model hashing and cache setup precede timing.

## Chunk size

At `ab223315`, run `ds4-bench --cuda -m "$MODEL" --prompt-file "$STORY"
--ctx-alloc 65664 --ctx-start 2048 --ctx-max 65536 --step-mul 2
--gen-tokens 32 --csv "$CSV" --dump-frontier-logits-dir "$OUT"`.
Concatenate four copies of `tests/long_context_story_prompt.txt` with a
newline after each (SHA-256 `4db3453fb18ec777708d140a22609e47398ff9b811524fcf6d107f0122dccb15`).
Set `DS4_NEMOCHONK_PREFILL_CHUNK` to 2048 then 4096, reverse through 16K.
Prefill measures only the extension from the prior frontier. Each decode
is greedy with drafting disabled. Values in tokens/s follow run order.

| Context | Added | Prefill A | Prefill B | Decode A | Decode B |
|---:|---:|---:|---:|---:|---:|
| 2K | 2K | 825.97 / 829.19 | 823.05 / 822.97 | 17.44 / 17.43 | 17.49 / 17.57 |
| 4K | 2K | 729.57 / 730.13 | 726.80 / 728.58 | 17.67 / 17.73 | 17.79 / 17.79 |
| 8K | 4K | 725.95 / 728.92 | 761.07 / 762.72 | 17.65 / 17.66 | 17.78 / 17.77 |
| 16K | 8K | 725.55 / 728.11 | 759.57 / 760.36 | 17.68 / 17.67 | 17.76 / 17.72 |
| 32K | 16K | 718.22 | 753.73 | 17.57 | 17.66 |
| 64K | 32K | 707.76 | 743.10 | 17.44 | 17.51 |

In the first 8K Systems trace the expert MMAs took 2,596 of 10,692
kernel ms. An isolated R13 gate with 1,536 input and 7,168 output channels,
512 experts, ten picks, synthetic uniform routes and 16 distinct weight
sets took 7.26 / 11.44 ms per 2,048 / 4,096 rows under Compute.
SM throughput rose from 34.5% to 40.1%. Useful FP8 work rose from 62 to
79 TFLOP/s. Actual routing and residual books differ. Wider chunks cost
1.03 GiB of shared scratch. The 2K additions use the same kernels and
lost up to 0.75%. Every larger addition gained over 4%. Full-vocabulary
KL(A || B) averaged 7.18e-8 at six frontiers. All 320 generated IDs
matched across both pairs.

On the retained 4,096-row setting, Systems at 8K with one decode token
recorded 2,029 ms in expert MMAs, 2,695 ms in Q4_K, 1,531 ms in GDP
and 824 ms gathering selected rows in 10,213 kernel ms overall. These
kernel totals include setup launches. Throughput comes from unprofiled runs.

## Input and state checks

The trunk at `ab223315` was checked against the same quantized weights
in a separate PyTorch forward. The [release reference](https://huggingface.co/Baekpica/NemoChonk-Flash-422B-A24B-Preview-VQ-GGUF/blob/3a7b3b4a504739533035294fcaa9db0a57a77439/tools/make_goldens_nemo.py)
produces the student fixture (SHA-256
`a6c789298384e2595273a71f891823fc34548d6e9aab837f6a7e2c4f458e6b1c`).
Build `make tests/nemochonk_goldens` and run
`tests/nemochonk_goldens "$MODEL" "$STUDENT" "$JSONL"`. Compare each fixed history at the reference
top 20, renormalizing each distribution on that set. These are agreement
figures with a quantized reference. They do not measure base-model quality.

| Sequence | Top-1 matches | Mean KL | Max KL |
|---|---:|---:|---:|
| Short answer | 52/53 | 0.00572 | 0.171 |
| Raw text | 152/161 | 0.01537 | 0.195 |
| Tool exchange | 211/264 | 0.16082 | 4.279 |
| Document checkpoints | 5/5 | 0.00406 | 0.006 |
| Document continuation | 30/32 | 0.00694 | 0.074 |
| Pixtral image | 17/17 | 0.00647 | 0.025 |

The tool sequence has the largest disagreement. In zero-based logit rows
[10, 154), the tool definition matched 98/144 top choices (KL 0.25268).
The call turn [175, 212) matched 37/37 (0.00167), and the answer after
the result [236, 251) matched 14/15 (0.00662). Short successful calls do
not qualify arbitrary transcripts.
An 8K serial HTTP process answered red and blue image prompts and a text
question, streamed the requested lookup for Seoul, then used the supplied
17 °C result. The client supplied the result without contacting a service.

With banks and the bundled predictor added, `ds4 --serving-check` ran at
2,048 context, 686 prompt tokens and a 512-row prefill grid with two
proposals. All 11 checks passed. The partial bank fork retained 512 tokens.
Both concurrent histories matched their 16 reference tokens. The serial
continuation matched 16/17 top choices, with one 0.133 logit margin.
The verifier reproduced all 16 greedy and eight temperature-0.8 draws at
matched width, including snapshot and stop handling. Neither full sequence
matched width-one sampling. Compare the restored frontier at verify width.

## Paired GDP rows

The following projection, recurrence and sparse-attention trials share one
binary (SHA-256 `25142f977532198c72a88f48b6a56b86fb21813e1088c2b3e0f9d6f0a33de669`).
The base implements the state transitions of `97eb0908`. Each run selects
only the named candidates, with 4,096-row chunks and the sweep above
starting at 4K and ending at 16K. A single 8K prefill plus one generated
token under Systems measures kernel time independently of these sweeps.

At 4,096 rows the old GDP kernel had 160 CTAs of 16 warps, 1.11 waves
per SM and 15.22% of issue slots busy. Compute measured 18.13 ms for one
layer on a zero-filled input. An independent synthetic test with nonzero
inputs at the same geometry took 18.03–19.06 ms, falling to 7.05–8.00 ms
with two independent state rows per warp and eight warps per CTA. Both
rows share key, query and gate loads. The state and outputs matched
exactly. The kernel uses the same storage and arithmetic per state row.

| Context | Off prefill | On prefill | Off decode | On decode |
|---:|---:|---:|---:|---:|
| 4K | 817.21 / 813.79 | 897.03 / 897.36 | 17.44 / 17.39 | 17.45 / 17.41 |
| 8K | 763.65 / 762.95 | 840.31 / 832.11 | 17.78 / 17.71 | 17.73 / 17.69 |
| 16K | 760.97 / 759.62 | 834.08 / 830.47 | 17.71 / 17.65 | 17.65 / 17.66 |

`DS4_NEMOCHONK_GDP_PAIR=0/1/1/0` improved prefill 9.06–10.27%.
Busy SM clocks were 2,184–2,190 MHz with zero full PSI and at least
11.4 GiB available. Decode changed by −0.34% to +0.12% on its unmodified
dispatch. All six full-vocabulary KLs were zero and all 192 IDs matched.

For 80 prefill launches the measured recurrence fell from 1,530.47 to
602.45 ms. Total kernel time fell from 10,213 to 9,319 ms. At 4,096
rows the minimum prep traffic alone is 461 MB per launch, or 1.69 ms
at 273 GB/s. The dependent updates add two dot products per key pair
and cannot overlap adjacent tokens freely. The standalone test checks
257 rows plus all three partial states of a four-row verification.

## Fused sparse attention

With paired rows on (`3c66b242`), gathering selected rows consumed
819.80 of 9,318.81 kernel ms at 8K. For 64 queries × 2,048 choices,
Compute measured 803 µs for the gather alone, with 64% excessive global
sectors. Each 528-byte source row became 1,024 bytes of temporary BF16
keys and values before the two matrix products. The 134 MB store alone
would need 492 µs at peak DRAM bandwidth if fully written back.

The fused kernel unpacks directly into shared memory, partitions each
selected list four ways and merges online softmax statistics in FP32.
For full lists before eviction it reuses attention scratch. Partial,
narrow, spilled and predictor queries retain the gather path. Random
selections from 16K rows in a warm pool measured 1.514–1.555 ms for
gather, both products and softmax after warmup, versus 0.146–0.254 ms
fused. The warm pool fits in L2. Relative RMS against the former path was
0.00136. The model-free FP64 check spans both warp groups and measured
0.000141.

| Context | Off prefill | On prefill | Off decode | On decode |
|---:|---:|---:|---:|---:|
| 4K | 897.36 / 895.44 | 1,014.70 / 1,014.59 | 17.41 / 17.40 | 17.42 / 17.44 |
| 8K | 832.11 / 836.66 | 1,064.15 / 1,068.66 | 17.69 / 17.68 | 17.67 / 17.68 |
| 16K | 830.47 / 834.08 | 1,061.56 / 1,065.52 | 17.66 / 17.65 | 17.69 / 17.63 |

`DS4_NEMOCHONK_FLASH=0/1/1/0` gained 13.1–13.3% on the mixed
dense/sparse first chunk and 27.7–27.9% on the sparse extensions.
Busy SM clocks stayed at 2,184–2,190 MHz with at least 11.4 GiB free
and zero full PSI. All six frontier top choices matched. Full-vocabulary
KL averaged 5.63e-7 (max 1.23e-6). At the same 4K, 8K and 16K token
prefixes the stock 96-row MMQ chunk control averaged 2.23e-6 (max
4.50e-6). That control started at 2K and used the original recurrence.
In each pair 95/96 generated tokens matched. The 22nd generated ID at
8K moved from 101566 to 206189, also seen in the 2K-start chunk sweeps.
The 96-row control chose 66419 there.

Across the 1,152 sparse tiles of the 8K Systems trace, gather, score,
softmax and value products took 819.71, 490.85, 88.62 and 393.99 ms.
The fused and merge kernels took 164.50 and 15.72 ms. Kernel time
overall dropped from 9,318.81 to 7,704.31 ms.

## Q4_K body projections

After sparse fusion (`09232c1e`) 752 Q4_K GEMMs cost 2,697.59 of
7,704.31 kernel ms plus 289.62 ms of input preparation. Compute on the
isolated 4,096 × 5,632 by 15,360 × 5,632 GDP key projection measured
7.85 ms at 84.4% SM throughput. This is 90 TFLOP/s of useful work against
108 TFLOP/s dense FP16 at 2,190 MHz. E4M3 offers twice the tensor rate.
The candidate reuses the Q4_K nibble path with one E4M3 input scale
per row. Squared-ReLU intermediates stay on FP16.

| Context | FP16 prefill | E4M3 prefill | FP16 decode | E4M3 decode |
|---:|---:|---:|---:|---:|
| 4K | 1,014.70 / 1,014.59 | 1,115.02 / 1,124.93 | 17.42 / 17.44 | 17.40 / 17.47 |
| 8K | 1,064.15 / 1,068.66 | 1,181.38 / 1,185.93 | 17.67 / 17.68 | 17.67 / 17.76 |
| 16K | 1,061.56 / 1,065.52 | 1,182.32 / 1,181.47 | 17.69 / 17.63 | 17.65 / 17.70 |

The retained two FP16 runs and two fresh `DS4_NEMOCHONK_Q4F8=1` runs
gained 9.89–11.38% in prefill. Plain decode was within −0.23% to +0.45%.
Busy SM clocks were 2,184–2,190 MHz, full PSI zero, available memory at
least 11.3 GiB. All 192 suffix IDs matched. Mean frontier KL was
1.87e-6 (max 5.02e-6) versus 1.10e-6 (max 2.26e-6) from the fused
baseline to the 96-row control. The large peak probabilities on the
story can mask arithmetic changes.

Systems measured 672 E4M3 products at 1,469.25 ms, plus 80 retained FP16
products at 466.45 ms. Preparation took 188.15 and 76.84 ms. Combined
projection time fell from 2,987.21 to 2,200.69 ms. Total kernel time
fell from 7,704.31 to 6,914.26 ms.

To test less predictable text, build `make tests/nemochonk_quality` and
run `tests/nemochonk_quality "$MODEL" "$CASES" "$JSONL" 0`. The cases
use the same release reference as above. Each contains `case`, integer
`ids` and `positions` with zero-based `position` fields. Prefill the
prefix through the first position, then feed the reference tokens one by
one. Score the next token at each position. Use the tool sequence p2
at 175–262, raw p1 at 127–159 and separate histories of document p3 at
2,048–2,111 and 2,899–2,998. All three processes score the same 285
positions. The arithmetic control uses the 96-row chunk.

| Input path | Mean NLL | Mean absolute NLL change | Equal top choices vs FP16 | Correct next token |
|---|---:|---:|---:|---:|
| FP16 | 2.60021 | — | — | 147/285 |
| 96-row control | 2.57733 | 0.14757 | 269/285 | 149/285 |
| E4M3 | 2.55431 | 0.13200 | 267/285 | 151/285 |

The E4M3 NLL change by sequence was −0.16622, −0.03057, +0.01183,
+0.01799. The document increases were similar to the chunk control's
absolute deltas of 0.02334 and 0.01787. Adopt for the repeated prefill
gain, comparable teacher drift and unchanged scratch. The four extra
correct choices in this small set do not establish better model quality.
