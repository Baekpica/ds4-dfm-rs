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
per row. Squared-ReLU intermediates stay on FP16. At 257 tokens, the
15,360 × 5,632 projection test measured 2.29e-5 relative RMS against
FP64 using the same E4M3 operands and 0.0233 against F32 inputs.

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

## Decode quality and acceptance

The first three rows use the same trial build with paired recurrence,
sparse fusion and FP16 body prefill. The three-proposal run at `67331042`
sets `DS4_NEMOCHONK_Q4F8=0` to keep that prefill path. Use the quality command
above with cases 4, 5, 12 and 13 (zero-based) from the
[chat fixture](../../../../tests/fixtures/nemochonk/chat.json).
Take each token list from its first end-of-instruction marker (ID 4)
through the penultimate token as the logit positions, retaining the entire
preceding history. Compare depth 0, depth 0 with
`DS4_NEMOCHONK_EXACT=1` for BF16-expanded Q4_K, depth 2 and depth 3. At each
step commit only the teacher token, including after a rejected draft.

| Path | Mean NLL | Mean absolute NLL change | Equal top choices vs plain | Correct next token |
|---|---:|---:|---:|---:|
| Plain | 4.12186 | — | — | 126/228 |
| BF16 projection reference | 4.10695 | 0.20459 | 218/228 | 125/228 |
| MTP 2 | 4.12713 | 0.21505 | 219/228 | 126/228 |
| MTP 3 | 4.07674 | 0.18945 | 220/228 | 126/228 |

With two proposals the mean NLL increased 0.00527. Its mean absolute change slightly
exceeded the projection control. Top choices moved at nine positions
against ten for that control. The first row of each case uses direct
prefill. Of 224 subsequent trials, 68 accepted only the initiating token,
37 accepted two tokens and 119 accepted all three, averaging 2.23 tokens.
With three proposals, mean NLL fell 0.04512 and the match count against
the next teacher token stayed at 126. Of 224 trials, 73 accepted one
token, 36 accepted two, 45 accepted three and 70 accepted four (mean 2.50).
These fixed-history counts precede the one-token host cut. They measure
acceptance separately from throughput.

## Decode timing

With the three retained switches enabled, a 4K prompt and 96 generated
tokens under Systems measured 17.61 tok/s plain and 31.49 tok/s with
two proposals. The latter used 33 width-three target calls and one
width-one call. Ignoring the first call and terminal boundary, compare
successive equal-width target embedding launches. Each interval includes
any proposals before the following target pass.

| Per interval | Plain | MTP 2 |
|---|---:|---:|
| Intervals | 94 | 31 |
| Mean ms | 56.26 | 89.20 |
| Range ms | 55.76–58.24 | 84.47–92.61 |
| Kernel ms | 54.94 | 87.31 |
| Quantized matrix-vector ms | 36.00 | 49.27 |
| Expert MMA ms | 11.71 | 26.61 |
| Launches | 1,716 | 1,891 |

Plain decode reads about 8.68 GB of body projections and 1.95 GB of
routed experts per token. Even at 273 GB/s this traffic costs 38.9 ms.
Verifying several tokens amortizes the body read. The expert and
proposal cost makes the result sensitive to acceptance.

With profiling off, compare `--mtp-draft 2` and `--mtp-draft 3` on the
same 4K-start sweep with 64 generated tokens. Each depth ran once.
Busy SM clocks were 2,184–2,190 MHz and the minimum available memory
was 9.1 GiB. Neither process recorded full PSI.

| Context | Prefill 2 | Prefill 3 | Decode 2 | Decode 3 | Cycles 2 / 3 |
|---:|---:|---:|---:|---:|---:|
| 4K | 1,107.35 | 1,118.23 | 31.17 | 36.41 | 23 / 17 |
| 8K | 1,179.15 | 1,178.48 | 33.67 | 36.55 | 22 / 18 |
| 16K | 1,175.08 | 1,180.63 | 33.00 | 38.49 | 22 / 17 |

The three-proposal run gained 8.55–16.81% on this story with the same
frontier logits and 192/192 identical generated IDs. Use three for the
published comparison. The serial automatic plan retains two proposals.
The teacher cases show why a repeated story alone cannot predict draft
acceptance on an interactive workload.

## Serving checks

At `67331042`, `make gate-nemochonk` passed the CUDA and Rust gates.
Both release-dependent tests passed separately with the model directory
in `DS4_NEMOCHONK_MODEL`. They check the named tensors and tokenizer IDs.

For the larger serving check, use the first 20,500 bytes of
`tests/long_context_story_prompt.txt` (SHA-256
`fc7a340bac66589d42dd2ac9e22b8ace7e8753b6882959525bd75c0fe081c29f`).
Run `ds4 --cuda -m "$MODEL" -c 8192 --serving-check --prompt-file "$PROMPT" --mtp-draft 3`.
All 11 checks passed at 4,588 prompt tokens and a 4,096-row grid.

| Check | Observation |
|---|---|
| Prefix and rewind | Kept 4,096, exact logits |
| Continuation | Kept 4,604, 17/17 top choices agreed, maximum absolute logit difference 5.192 |
| Disk and snapshot | Kept 4,604, exact logits |
| Warm bank, fork, partial fork, disk | Kept 4,096, matched 16/16 tokens in each case |
| Two active banks | Matched 16/16 tokens on both histories |
| MTP | Exact replay for 16 greedy and eight temperature-0.8 tokens, up to four tokens committed. Both streams also matched width one on this prompt. Snapshot and stop checks passed. |

`ds4-server --check-config` admitted the native 1,048,576-token plan with
one history, automatic MTP depth two and partial reuse. Its estimate of
113.57 GiB includes a 4 GiB floor. Both the native and 8K plans warn about
the smaller declared qualification. Forcing MTP on with two banks at 8K
returned `mtp_lane`.

With `-c 8192 --max-seqs 2 --mtp-mode off --prefix-reuse partial`, two
simultaneous HTTP requests returned 67 and 68 for 55 + 12 and 56 + 12.
The continuous scheduler reported two served and no fallback.

With `-c 8192 --max-seqs 1 --mtp-mode on --mtp-draft 3 --prefix-reuse partial`,
five greedy low-effort requests identified solid red and blue PNGs,
answered Paris, streamed a `lookup` call with city Seoul and returned
17 °C after the client supplied that value. The follow-up reused 87 of
107 input tokens. The server counted 123 drafts and 68 hits (55.28%)
across the requests. This checks the HTTP path, including speculative
decoding and the tool loop. It is too small for a throughput estimate.

At `30d431bc` the same five requests passed again with 68/123 draft hits.
The server emitted the complete lookup with its registered ID and the
client returned the result. A valid call followed by a truncated one had
previously leaked the first call before final parsing rejected the group.
The [stream regression](../../../../crates/ds4-server/tests/nemochonk_output.rs)
checks that the entire malformed group stays in the answer across chat
completions, messages and responses.

### Native allocation and ring boundary

The first native-context HTTP run lost its guard process during the
second image request. The parent exited with status 143 without a logged
trip. The last sample had 7.02 GiB available, and peak full PSI over
10 seconds reached 36.77%. The server was stopped. The cause is unknown.

A fresh process kept the same context, automatic MTP, clock policy and
guard with a disk-backed `DS4_KV_OFFLOAD_DIR`. It served the text and
streaming tool exchange first, then a retrieval and both image requests.
The serial graph allocated 1,048,576 positions and reserved a 6,643,777,536-byte
spill file. It recorded 83 hits in 124 draft tokens. The guard exited
normally, with 6.07 GiB minimum available and 0.54% peak full PSI.

The retrieval placed one badge code at the start of a repeated story
and asked for it at the end. The user text contained 131,136 ordinary
Tekken tokens (SHA-256 of UTF-8 bytes
`a9080cda384b030dbecd232b235bef016575b3dfe3aef954c417ffc6a5f913d5`).
The server counted 131,151 input tokens, zero cached and 36 generated.
It returned `QX-8472` correctly in 118.77 seconds including generation.
This crossed the 131,072-row K/V window. One successful lookup cannot
establish the source of the answer, sustained SSD throughput or accuracy
at a million tokens.

### Serial resends

At `67331042` a 24-token question fit in one prefill chunk. After 16
generated tokens an identical resend kept zero rows. The old rewind
needed an earlier chunk boundary to regenerate the prompt's final logits.
The serial checkpoint now includes that row, adding up to 2 MiB across
two slots. Only prompt ends may use the saved logits.

Under the same 8K serial HTTP settings with three proposals, requesting
the capital of France twice now returns Paris with 0 then 24 cached tokens.
The following question about the country returns France with 24 of 37
tokens cached. The [release reference test](../../../../crates/ds4-cli/examples/nemochonk_goldens.rs)
also checked the full restored logit vector on each short text sequence.
It reused 52, 160 and 263 tokens respectively after one decode step,
with all 262,144 logits restored exactly in each case.

With all prefill changes enabled, the 495 short text and image rows had
the same agreement statistics as the earlier build. The five document
checkpoints matched 5/5 (mean top-20 KL 0.00765, max 0.0194). The document
continuation matched 31/32 (mean 0.00570, max 0.0590). Both builds used
the same reference. The throughput measurements below predate the
checkpoint change.

## Published sweep

Engine `6733104233de4c50db7e690cdce7f61ecebd6ba6`, same boot, story and context allocation as above,
default dispatch, 64 greedy tokens at each frontier and separate fresh
processes. The MTP arm adds `--mtp-draft 3`. Decode uses `gen_tps` and
includes the first step. Tokens per cycle include the initiating target token.
All 262,144 saved logits matched between the two modes at each frontier,
as did all 384 generated IDs. Every proposal at 64K was accepted on the
repeated story. The short HTTP prompts above had lower acceptance.

| Context | Added | Plain prefill | MTP 3 prefill | Plain decode | MTP 3 decode | Tokens/cycle |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2K | 984.69 | 981.31 | 17.58 | 36.31 | 3.76 |
| 4K | 2K | 1,110.21 | 1,102.21 | 17.75 | 37.16 | 3.76 |
| 8K | 4K | 1,188.59 | 1,184.73 | 17.67 | 37.92 | 3.76 |
| 16K | 8K | 1,177.72 | 1,181.23 | 17.66 | 38.37 | 3.76 |
| 32K | 16K | 1,166.48 | 1,166.55 | 17.61 | 38.26 | 3.76 |
| 64K | 32K | 1,142.00 | 1,140.92 | 17.45 | 38.90 | 4.00 |

A fresh process with both `--ctx-start` and `--ctx-max` set to 65,536
prefilled all 65,536 tokens at **1,153.51 tok/s**, then generated 64
tokens in 16 cycles at **38.02 tok/s** with three proposals. Its 64 IDs
matched the incremental run. Full-vocabulary KL (incremental to cold)
was 1.40e-8. Each measurement ran once. Across these three processes
the busy SM clocks were 2,184–2,190 MHz, available memory stayed above
9 GiB and full memory PSI (10 s average) peaked at 0.18%.

[Plain CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_67331042_plain.csv) · [Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_67331042_plain.meta.txt) · [MTP 3 CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_67331042_mtp3.csv) · [Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_67331042_mtp3.meta.txt) ·
[Cold 64K CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_67331042_mtp3_cold.csv) · [Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_67331042_mtp3_cold.meta.txt) ·
[Plot](../../../../speed-bench/gb10_spark_nemochonk_hvq_67331042_ts.svg)

### Repeat after the serial cache fix

Both MTP 3 runs were repeated at `4738a4a32b64d0aacfa3b0f4567f6e315e673f6c`
with the same commands. All six incremental frontiers and the cold 64K
frontier matched their earlier 262,144 logits and all 448 generated IDs.
The six incremental rates averaged 1,124.37 prefill and 37.88 decode
tok/s. The 64K extension measured **1,137.92 and 38.61 tok/s** (−0.26%,
−0.75% from the chart). The full 64K prompt measured **1,151.96 and
37.58 tok/s** (−0.13%, −1.16%). Busy SM clocks were 2,184–2,190 MHz
in both processes. Each build ran each case once.

[Incremental CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_4738a4a3_mtp3.csv) ·
[Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_4738a4a3_mtp3.meta.txt) ·
[Cold CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_4738a4a3_mtp3_cold.csv) ·
[Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_4738a4a3_mtp3_cold.meta.txt)
