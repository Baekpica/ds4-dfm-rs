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

## Long-context prefill

The `11d6eec0` build slowed sharply past its 131,072-row K/V ring. The
steps below were measured on working builds of the tree committed as
`8c63abb30369716b04382145d3a548512f8e02c0`. Each switch selects the
earlier path in that tree. Boot, driver, clock service and guard are
those of the published sweep. Busy SM clocks were 2,164–2,190 MHz and
every process exited normally.

Concatenate 68 copies of `tests/long_context_story_prompt.txt` with one
newline after each (SHA-256
`e6ad583452029486bd17386baeccb852feaec880f88ab2f9c50b0258e0484464`).
Run `ds4-bench` with `--ctx-alloc 262400 --ctx-start 65536 --ctx-max
262144 --step-mul 2 --gen-tokens 32 --mtp-draft 3`. Prefill tok/s:

| Build | 64K cold | 64K → 128K | 128K → 256K | Minimum available |
|---|---:|---:|---:|---:|
| `11d6eec0` | 1,149.20 | 1,093.04 | 247.40 | 8.81 GiB |
| 524,288 resident rows | 1,146.12 | 1,089.86 | 906.49 | 6.95 GiB |
| Sampled floor, per tile | 1,143.22 | 1,099.89 | 1,047.46 | 6.65 GiB |
| Striped floor, score layout, stream and projection rows | 1,201.62 | 1,188.01 | 1,162.83 | 6.66 GiB |

Generated IDs and draft cycles were identical in all four runs, as were
the 64K and 128K logits. At 256K the last three share their logits. The
first build differs from them by a full-vocabulary KL of 3.04e-8 with the
same top choice: it gathered spilled rows outside the fused kernel. Its
256K decode ran the same nine cycles at 27.37 tok/s against 34.00, 33.30
and 33.95, since one-row calls also read spilled rows.

### Resident rows

Index scores select from the whole history with little recency bias.
In the 128K → 256K append 26% of the selected rows were older than the
ring, and each came back through its own file read. A layer now keeps
524,288 rows by default: 2.49 GiB more than the earlier ring across 12
layers once the context exceeds it. `DS4_NEMOCHONK_KV_RESIDENT_ROWS`
accepts 4,096 to 1,048,576. The host plan prices the rows and the
staging buffer. Snapshots record their own ring size and store rows in
history order, so a restore accepts any ring up to the saved context.

### Staged spill rows

Past the ring, an append of at least 128 rows reads each layer's whole
spill once, in order, into a device buffer the size of the spill. The
fused attention kernel then addresses ring and staged rows. Narrower
calls keep per-row reads. With `DS4_NEMOCHONK_KV_RESIDENT_ROWS=4096` the
2K–32K sweep spills nearly everything:

| Frontier | 2K | 4K | 8K | 16K | 32K |
|---|---:|---:|---:|---:|---:|
| Prefill, 4,096 resident | 1,015.74 | 1,096.39 | 1,156.63 | 1,152.04 | 1,138.84 |
| Prefill, default | 971.99 | 1,095.43 | 1,171.55 | 1,169.22 | 1,153.24 |
| MTP 3 decode, 4,096 resident | 34.3 | 32.9 | 29.3 | 28.4 | 29.5 |
| MTP 3 decode, default | 33.7 | 36.0 | 36.1 | 36.5 | 39.4 |

All 15 logit, token and cycle files matched. Decode with spilled rows
remains slower: one-row calls read each selected row.

At the final commit, `DS4_NEMOCHONK_KV_RESIDENT_ROWS=131072` repeats the
first table's workload with the earlier ring:

| Ring rows | 64K cold | 64K → 128K | 128K → 256K | 256K decode |
|---|---:|---:|---:|---:|
| 131,072 at `11d6eec0` | 1,149.20 | 1,093.04 | 247.40 | 27.37 |
| 131,072, staged | 1,241.19 | 1,220.99 | 1,155.53 | 26.39 |
| 524,288 | 1,201.62 | 1,188.01 | 1,162.83 | 33.95 |

The 524,288-row line is the earlier working build. Staged and resident
rows gave equal logits and tokens at all three frontiers. Staging
restores the append with 69 MB of buffer at this context. The larger
ring is kept for decode, which ran the same nine cycles 29% faster.

### Sampled selection floor

Systems traces of a cold 262,144-token plain prefill give the
kernel time of the chunk ending near 258K, over 12 sparse layers:

| Kernel ms per 4,096 rows | Full select | Floor per tile | Striped | Score layout, 16 rows |
|---|---:|---:|---:|---:|
| `score_fp8` | 504 | 516 | 481 | 223 |
| `axk2_topk_kernel` | 989 | – | – | – |
| `pick_select` and `pick_floor` | – | 46 | 32 | 32 |
| Chunk wall | 4,919 | 3,991 | 3,942 | 3,446 |

The last column also contains the stream, projection and activation
changes below. Each query scores one key in 32, offset by a hash, and
takes the 128th of those scores as its floor. A second pass scores every
key and keeps the pairs at or above the floor. An exact select over the
pairs writes IDs in the full selector's order. A row that keeps fewer
than 2,048 or more than 8,192 pairs sets a flag and the layer-chunk
repeats through the full select. The model-free check kept 3,664–4,475
of 40,000 keys per row and reproduced the full selection, including a
forced fallback. Appends under 128 rows or 32,768 keys keep the full
select. `DS4_NEMOCHONK_PICK=0` disables the floor.

Query codes previously sat head-major in shared memory, which placed
eight lanes of a warp's MMA operand on one bank. Stored by 32-dim step
and lane, the operand is 256 contiguous bytes. Blocks now hold 16
queries, so keys stay in registers across more products. At 258K keys
the two changes took scoring from about 56 to 120 TFLOP/s against the
215.6 TFLOP/s E4M3 peak at this clock.

### Stream and projection rows

A chunk's three residual streams occupy 138 MB and every sublayer wrote
them, then read them back in a second kernel. `write_read` defers each
write to the following read and folds in the routed block's shared
update. A GDP mixer's projections feed a convolution and a gate that
round to BF16, so the E4M3 product now writes BF16 rows (503 → 252 MB
per chunk). Paired fresh MTP 3 processes, prefill tok/s:

| Frontier | 2K | 4K | 8K | 16K | 32K |
|---|---:|---:|---:|---:|---:|
| Fused streams | 1,030.66 | 1,132.85 | 1,207.51 | 1,212.93 | 1,197.54 |
| `DS4_NEMOCHONK_STREAMS=0` | 994.37 | 1,099.99 | 1,179.64 | 1,177.71 | 1,163.59 |
| BF16 projections | 1,039.00 | 1,147.46 | 1,228.96 | 1,227.80 | 1,213.19 |
| `DS4_NEMOCHONK_GDP_BF16=0` | 1,025.05 | 1,132.90 | 1,208.52 | 1,212.02 | 1,197.47 |
| BF16 projections, repeat | 1,043.72 | 1,144.35 | 1,233.32 | 1,233.20 | 1,218.60 |

Stream fusion gained 2.4–3.6% and BF16 projections 1.0–2.1%. Logits
and tokens were identical within each group.

### Fused expert activation

The routed experts wrote 10 × 7,168 BF16 gate values per row, and a
second kernel activated and quantized them for the down product. The
gate product now applies the squared ReLU in its epilogue, takes each
64-row tile's peak in shared memory and writes E4M3 codes and scales.
`make test-minimax-mma8w` compares rows and scales bit for bit with the
two-pass path in four layouts. Its isolated R13 case took 4.31 against
5.05 ms. Paired fresh MTP 3 processes in the order on, off, on, off:

| Frontier | 2K | 4K | 8K | 16K | 32K |
|---|---:|---:|---:|---:|---:|
| Fused | 977.14 | 1,181.00 | 1,269.80 | 1,273.87 | 1,251.58 |
| `DS4_NEMOCHONK_ACT=0` | 975.32 | 1,153.21 | 1,231.11 | 1,227.45 | 1,215.24 |
| Fused | 1,065.71 | 1,186.03 | 1,266.60 | 1,262.55 | 1,254.17 |
| `DS4_NEMOCHONK_ACT=0` | 1,037.02 | 1,148.57 | 1,238.23 | 1,236.12 | 1,219.91 |

From 4K the gain was 2.1–3.8% with identical logits. The first 2K chunk
varied by 9% between equal runs. MTP 3 decode stayed at 34–39.5 tok/s.

### Disk checkpoints

A restart check on the new ring found three host faults, fixed in
`38a37ce3`:

- The host's payload check required a 131,072-row ring. With any other
  ring every save failed with `invalid NemoChonk session payload prefix`.
  It now accepts a ring up to the saved context.
- A record is found by its text. That text came from decoded tokens,
  and NemoChonk controls decode to nothing while the prompt spells
  them, so no record ever matched. `Vocab::prompt_text` spells them.
- Once records matched, a re-rendered turn restored the shallower
  record instead of rewinding the live state. In every family, a record
  no deeper than the live rewind is now skipped.

Cached tokens at 16,384 context with three proposals, thinking disabled
and an 8,531-token first prompt:

| Request | Before | Key text only | All three |
|---|---:|---:|---:|
| Next turn in the same process | 8,531 | 8,192 | 8,531 |
| Next turn after a restart | 0 | 8,192 | 8,192 |

The server keys records by its binary and every `DS4_*` setting, so a
record never crosses ring sizes there. Turn records serve OpenAI chat
requests without thinking or tools, as in every family.

### Remaining kernel time

The same cold 262,144-token trace at the final tree measured 1,225.62
tok/s under Systems, against 1,005.03 for the full select with resident
rows. Kernel ms per 4,096-row chunk:

| Kernel | Near 16K | Near 258K |
|---|---:|---:|
| Routed experts (`mw_kernel`) | 1,030.6 | 1,038.4 |
| Q4_K E4M3 products and preparation | 825.4 | 826.7 |
| GDP recurrence, preparation and output | 456.0 | 452.8 |
| Stream write and read | 267.7 | 264.4 |
| Q4_K FP16 products and preparation | 250.8 | 249.8 |
| Sparse attention | 123.1 | 155.3 |
| Index score and select | 48.4 | 254.8 |
| Chunk wall | 3,194.3 | 3,446.0 |

Expert and Q4_K products now take 61% of a long-context chunk. Both were
tuned in the first campaign and stay as they are. Decode over a long
history still selects through the full score rows and reads spilled rows
one at a time.

### Published long-context sweep

Engine `8c63abb30369716b04382145d3a548512f8e02c0`, three proposals, 64
greedy tokens per frontier, fresh processes, same boot and guard. The
incremental command is the published one. Prefill tok/s:

| Context | Added | `4738a4a3` | Run 1 | Repeat | MTP 3 decode, run 1 |
|---:|---:|---:|---:|---:|---:|
| 2K | 2K | 975.01 | 916.71 | 997.65 | 36.13 |
| 4K | 2K | 1,103.59 | 1,179.29 | 1,190.11 | 37.31 |
| 8K | 4K | 1,186.52 | 1,266.21 | 1,274.60 | 37.82 |
| 16K | 8K | 1,179.01 | 1,262.42 | 1,266.97 | 38.26 |
| 32K | 16K | 1,164.17 | 1,245.69 | 1,252.33 | 38.11 |
| 64K | 32K | 1,137.92 | 1,239.86 | 1,248.17 | 38.67 |

From 4K the two runs gained 6.7–9.7%. Their six-frontier means were
1,185.03 and 1,204.97 prefill and 37.72 and 37.77 decode tok/s, against
1,124.37 and 37.88. The first 2,048-row chunk ranged from 917 to 1,066
tok/s across equal processes in this round. Its cause was not isolated.
Both runs gave equal logits at every frontier, the same 384 IDs and the
earlier 17, 17, 17, 17, 17 and 16 cycles. A cold 65,536-token prompt
measured **1,243.38 prefill and 37.84 decode tok/s** (1,151.96 and 37.58
before). All its 262,144 logits equal the `11d6eec0` cold frontier.

The long run allocates the native 1,048,576 tokens, prefills 65,472 cold
and doubles four times. It keeps the default 524,288 rows, so the last
step stages spilled rows for every chunk:

| Context | Added | Prefill | MTP 3 decode | Cycles | ms per cycle |
|---:|---:|---:|---:|---:|---:|
| 65,472 | 65,472 | 1,228.18 | 36.06 | 17 | 104 |
| 130,944 | 65,472 | 1,218.60 | 34.63 | 18 | 103 |
| 261,888 | 130,944 | 1,189.65 | 32.02 | 19 | 105 |
| 523,776 | 261,888 | 1,138.09 | 25.76 | 23 | 108 |
| 1,047,552 | 523,776 | 978.55 | 17.86 | 25 | 143 |

The 1,047,552 tokens took 982 s of prefill, 1,066 tok/s overall. Decode
falls with accepted proposals on this text. Only the last frontier adds
time per cycle, from row reads. Busy SM clocks were 2,184–2,190 MHz in
the short runs. The long run recorded 457 samples from 2,093 to 2,190
MHz, 416 of them at 2,184 and five below 2,171. Available memory stayed
above 9.5 GiB in the short runs and 4.43 GiB in the long one. Full PSI
peaked at 1.43%.

[MTP 3 CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_8c63abb3_mtp3.csv) · [Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_8c63abb3_mtp3.meta.txt) ·
[Repeat CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_8c63abb3_mtp3_repeat.csv) · [Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_8c63abb3_mtp3_repeat.meta.txt) ·
[Cold 64K CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_8c63abb3_mtp3_cold.csv) · [Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_8c63abb3_mtp3_cold.meta.txt) ·
[64K–1M CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_8c63abb3_mtp3_long.csv) · [Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_8c63abb3_mtp3_long.meta.txt) ·
[`11d6eec0` 64K–256K CSV](../../../../speed-bench/gb10_spark_nemochonk_hvq_11d6eec0_mtp3_long.csv) · [Run details](../../../../speed-bench/gb10_spark_nemochonk_hvq_11d6eec0_mtp3_long.meta.txt) ·
[Plot](../../../../speed-bench/gb10_spark_nemochonk_hvq_8c63abb3_ts.svg)
