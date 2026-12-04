# Gemma-4 hVQ integration on GB10

[Contributor PR #163](https://github.com/Baekpica/ds4-dfm-rs/pull/163) at
`ca18420d` added the hVQ recipe, CUDA fast paths and assistant serving.
The comparison baseline is main `c12c58bd` with only the recipe acceptance
commit `316df116` applied (`080ad872`). Both binaries consume the same bytes.
The repaired submission with WMMA enabled by default has the source tree
of `5178a304`. The integrated tree at `943c0da7` makes WMMA opt-in,
repairs serial reuse and restricts streamed persistent MoE to narrow
forward passes.

| HF revision | Recipe | Trunk bytes | Total GGUF bytes | Tensors including assistant |
|---|---|---:|---:|---:|
| [f96a3c04](https://huggingface.co/Jlfn/gemma-4-26b-a4b-hvq-gguf/tree/f96a3c04d066964506a41ecf858753ae0bb3b3c4) | hVQ, version 1 | 5,730,270,592 | 7,828,661,376 | 12,225 |
| [bb5d8fc6](https://huggingface.co/Jlfn/gemma-4-26b-a4b-vq-gguf/tree/bb5d8fc6562b87ddfd421b1e5ee5a575b206dba7) | R13+8, version 2 | 8,588,461,824 | 10,686,852,608 | 23,805 |

Both releases passed the full inventory and layout check with their declared
assistant and the SHA-256 check for all three GGUF files. A valid hVQ embedding
paired with a different manifest recipe passed the old reader. The loader
now checks the part's recipe and version when it opens any selected header.
Production serving no longer contains the offline calibration writer.

## Request and memory regressions

- Eight model-free regressions failed before the protocol fix. They cover
  prompt-open thought, late channels, quoted tool text, final deltas, Responses
  item order and usage, and buffered/streamed output. Chat Completions,
  Messages and Responses share the Gemma channel scanner.
- A one-token host cut previously committed three tokens. Greedy and seeded
  cuts of one, two and three preserve the native and Rust token histories.
  The release gate restores the drafter's hidden input before checking target
  rows, RNG advancement and the continuation after an interior cut.
- Four mixed-route cases failed on the submitted dispatch. The GPU receives
  only resident experts, even with one free slot. All five route cases pass.
  The persistent diagnostic now compares against the per-expert implementation
  at the selected width. The Q8 comparison rejects nonfinite results.
- A failed 385.5 MiB split-attention growth previously lost the allocation
  needed for the smaller shape. The allocator and quote now reserve shared
  split scratch once across banks. An explicitly promoted assistant costs
  621,995,136 bytes per graph. The default keeps the mapped assistant.
- At a 175-token split of a 351-token prompt, BF16 warm, fork and disk
  banks agreed with the first 6 of 16 one-shot greedy tokens. Each matched
  all 16 tokens of an independent serial session at the same split. The
  first differing serial top pick was tied, within the measured 2.844-logit
  margin. Disabling WMMA or using an on-grid split restored 16/16 one-shot
  agreement. The bank check reports both counts when it actually kept the
  tested boundary. The partial-fork and width checks still use cold banks.
  The input repeated `Explain why the Moon has phases and why the Sun illuminates half of it.`
  22 times with a space after each copy, `--serving-check -c 8192`
  and a 2,048-row chunk.

On GB10, forcing the serial assistant with the default automatic bank width
previously selected two banks and refused to start. The planner now selects
one serial session and checks draft depth against the loader's six-token
maximum. Explicit bank widths of one and two still reject forced drafting.
The hVQ HTTP server answered `Paris`, streamed a complete `get_weather` call
with `{"city":"Seoul"}`, and used the returned `17°C` in its next answer.
Messages returned `Paris` through `message_stop` and Responses through
`response.completed`. The first request on a fresh server returned the
exact string `LARCH-7315` from 55% of a 7,063-token archive, with zero
cached tokens.

With disk KV enabled, two one-word questions sharing a travel log returned
`Paris` and `France`. The second request used to report zero cached tokens.
On a disk miss the host now asks the live session how far it can rewind.
It reused 204 of 218 tokens below the 512-token disk threshold and 754 of
768 above it. The model-free regression reported zero before the fix and
the two rows actually kept after it. All 45 serial disk-sync tests passed.

The CUDA target regression and its independent Xing cause are recorded in
[PR #170](https://github.com/Baekpica/ds4-dfm-rs/pull/170).

At the native 262,144-token context, `--check-config --print-plan` with
`--native-chunk 2048 --mtp-mode on` selected one serial session for draft
depths 2 and 6. Both quoted 5,997,854,720 bytes of KV and 1,957,802,496
bytes of scratch. With a 2 GiB floor, the total was 17,973,966,556 bytes.
Promoting the assistant raised it to 18,595,961,692 bytes at both depths.

For near-window generation, append a second copy of `promessi_sposi.txt`,
set `--ctx-alloc 262144 --ctx-start 262135 --ctx-max 262135 --gen-tokens 8`
and keep BF16 KV, a 2,048-row chunk and the mapped assistant. Each run used
a fresh process. All 262,144 final-prompt logits were finite and identical
between arms. Both picked token 4651 first. The greedy streams diverged
at the second token. Busy SM clocks were 2,190 MHz in both runs.

| Near-window arm | Prefill tok/s | Decode tok/s | Generated | Tokens per round |
|---|---:|---:|---:|---:|
| Plain | 707.57 | 18.12 | 8 | 1.00 |
| Draft 6 | 706.87 | 5.27 | 8 | 1.00 |

Draft 6 kept no extra proposals in its eight rounds. These two samples
exercise generation at the window boundary. Answer quality at that length
and the corresponding placement on a 12 GiB GPU remain unqualified.

The tree at `943c0da7` passed `make ci-lint`, `make ci-rust`, `make ci-parity`
and `make ci-model-free`. Regenerating the serving capability matrix
reproduced the checked-in bytes. The GB10 CUDA build passed `make gate-gemma4`.
The full `make cuda CUDA_ARCH=sm_89` build completed and `cuobjdump` found
the Ada cubin in `ds4-server`. The final GB10 CLI generated
`The capital of France is Paris.` with the R13+8 release.

## Malformed model output

The hVQ trunk's embedded template writes a newline after
`<|channel>thought`. In a contributor's 128K trace the model sampled a
space there and also emitted a call terminator inside a function name.
On the reviewed host at `44b51204`, replaying
`\n<|channel>thought plan\nsecond line<channel|>Stockholm` returned
`\nsecond lineStockholm` as visible content. The eight existing
channel regressions passed. The numerical comparison below uses the same
hVQ weights on both sides and cannot attribute the malformed generations
to quantization. [Contributor's trace](https://github.com/JLFN/ds4-dfm-rs/commit/88d0e320ed1387f84f40738719b395b599b08a39) · [Whitespace follow-up](https://github.com/JLFN/ds4-dfm-rs/commit/35f64fc3fedb57ba0ffdef2ff719e9a4a063d7d7)

## Reproducing the numerical comparison

Use the same hVQ release and tokenizer for both binaries. The timed input is
[`promessi_sposi.txt`](../../../../speed-bench/promessi_sposi.txt).
Each frontier starts a fresh process, prefills the entire prompt and
generates 128 greedy tokens. All reported rates use a 2,048-row chunk.
The noise comparison changes the baseline chunk to 512 and scores the first
frontier before generation. The decode reference turns off the active
split-attention MMA kernel with `DS4_GEMMA4_ATTN_SPLIT_MMA=0`.
Toggling `DS4_GEMMA4_ATTN_FAST` alone left all 80 baseline rows unchanged
because split attention took precedence.

The recipe-only tree predates the Gemma scoring target. Copy
[`gemma4_quality.rs`](../../../../crates/ds4-cli/examples/gemma4_quality.rs)
into its examples and add `tests/gemma4_quality` to the Makefile rule
shared by `tests/ernie55_quality` and `tests/xing41_quality`.
Both builds use the same scorer and the same shared `heldout` code.

```sh
DS4_GEMMA4_PREFILL_CHUNK=2048 ./ds4-bench --cuda -m "$MODEL" \
  --prompt-file speed-bench/promessi_sposi.txt --ctx-start 131072 --ctx-max 131072 \
  --gen-tokens 128 --dump-frontier-logits-dir "$OUT" --csv "$OUT.csv"
make tests/gemma4_quality
DS4_GEMMA4_PREFILL_CHUNK=2048 ./tests/gemma4_quality "$MODEL" \
  tests/fixtures/gemma4/assistant-quality.json "$OUT-assistant.jsonl"
```

The assistant fixture scores fixed replies to the checked-in English,
Korean, arithmetic and code prompts. To score the longer texts, read the
JSON array on the first line of `ds4 --dump-tokens -m "$MODEL" --prompt-file FILE`.
For a prefix of length `n`, use the first `n+16` IDs and score zero-based
positions `n-1` through `n+14`. Each row scores the next token. The shared
teacher-forcing implementation rejects nonfinite logits and commits only
the teacher token in a speculative trial.

| Source | Prefix tokens | Scored positions |
|---|---:|---:|
| [Manzoni](../../../../speed-bench/promessi_sposi.txt) | 7,168 and 131,072 | 16 each |
| [Code audit](../../../../tests/test-vectors/prompts/long_code_audit.txt) | 192 | 16 |
| [Story](../../../../tests/long_context_story_prompt.txt) | 256 | 16 |
| [Archive](../../../../tests/test-vectors/prompts/long_memory_archive.txt) | 128 | 16 |

## Cold prefill and decode

Each sample started a fresh GB10 process with resident weights, prefilled
the entire prompt and generated 128 greedy tokens. The recipe-only build
and integrated default each ran three times at each length. The five
optional configurations each ran twice. Rates are medians in tokens per
second with the observed range in parentheses.

| Configuration | 7,168 prefill | 7,168 decode | 131,072 prefill | 131,072 decode |
|---|---:|---:|---:|---:|
| Recipe only | 979.0 (978.6–979.6) | 31.67 (31.57–31.74) | 793.9 (793.1–794.0) | 21.25 (21.22–21.27) |
| Integrated default | 1,115.5 (1,114.7–1,116.5) | 40.94 (40.92–40.94) | 882.1 (880.7–882.9) | 25.61 (25.60–25.66) |
| Q8 tile 32 | 1,163.0 (1,162.6–1,163.4) | 41.09 (41.05–41.14) | 911.8 (911.3–912.2) | 25.59 (25.55–25.63) |
| FP8 KV | 1,088.8 (1,087.2–1,090.4) | 41.22 (41.21–41.22) | 628.7 (628.1–629.2) | 28.20 (28.14–28.27) |
| Draft 2 | 1,109.8 (1,108.7–1,110.8) | 61.92 (61.80–62.05) | 881.0 (880.9–881.1) | 28.68 (28.65–28.71) |
| WMMA only | 1,674.3 (1,671.7–1,676.9) | 40.77 (40.72–40.82) | 1,192.1 (1,191.7–1,192.6) | 25.54 (25.51–25.57) |
| Original sweep settings | 1,763.1 (1,761.0–1,765.1) | 66.99 (66.95–67.03) | 1,243.2 (1,242.4–1,244.1) | 23.86 (23.83–23.89) |

The original sweep settings combine WMMA, tile 32, draft 2 and device
promotion of the assistant. Every compute sample at 80% GPU utilization
or higher ran at 2,177–2,190 MHz. The median was 2,190 MHz.
[Raw CSVs](../../../../speed-bench/gb10_gemma4_hvq_review/) · [Builds, flags and hardware](../../../../speed-bench/gb10_gemma4_hvq_review/review.meta.txt)

![Median prefill and decode with observed ranges at both prompt lengths](../../../../speed-bench/gb10_gemma4_hvq_review/throughput.svg)

At 131,072 tokens, FP8 reduced the reported KV allocation from
3,317,714,996 to 1,979,464,796 bytes. Median decode rose from 25.61
to 28.20 tok/s and prefill fell from 882.13 to 628.66. With BF16
and the mapped assistant, draft 2 emitted 128 tokens in 52 rounds at
7,168 tokens and 53 rounds at 131,072.

## Expert prefill decision

The two cold full-vocabulary frontiers kept their original argmax.
Switching the submitted WMMA tile off reproduced every baseline logit
at both lengths. All KL values use natural logarithms and the recipe-only
distribution as the reference.

| BF16 configuration | KL at 7,168 | KL at 131,072 |
|---|---:|---:|
| Baseline chunk 512 against 2,048 | 0.191 | 0.627 |
| Submitted WMMA | 0.406 | 0.714 |
| Scalar expert tile | 0.000 | 0.000 |

On the 80 fixed-text positions, baseline NLL was 6.944. Changing the
baseline chunk gave 6.955 and switching its split-attention arithmetic
gave 7.081. WMMA gave 7.150. Its mean absolute change was 0.965 nats,
compared with 0.511 and 0.406 for the controls. Its 63 matching top picks
also fell below the controls' 71 and 73. Both the baseline and WMMA picked
the gold token at 30 positions. The extra prefill speed is available via
`DS4_GEMMA4_VQ_WMMA=1`.

With WMMA disabled in the same binary, mean NLL was 7.063, mean absolute
change was 0.430, and 73/80 top picks matched. The scalar tile picked the
gold token at 31 positions. All 32 assistant top picks matched the baseline,
with a mean loss difference of −0.003 nats. The controls support retaining
the scalar tile as the release default.

## Held-out results

Each row compares the same target positions with the recipe-only BF16
build. NLL and its differences are in nats. The assistant column compares
the 32 fixed reply positions independently of the 80 text positions.

| Configuration | Text NLL | Mean absolute ΔNLL | Same top-1 / 80 | Gold top-1 / 80 | Assistant ΔNLL | Same top-1 / 32 |
|---|---:|---:|---:|---:|---:|---:|
| Recipe only | 6.944 | 0.000 | 80 | 30 | 0.000 | 32 |
| Baseline chunk 512 | 6.955 | 0.511 | 71 | 30 | — | — |
| Baseline scalar split attention | 7.081 | 0.406 | 73 | 31 | +0.004 | 32 |
| Submitted WMMA | 7.150 | 0.965 | 63 | 30 | +0.027 | 32 |
| Integrated default | 7.063 | 0.430 | 73 | 31 | −0.003 | 32 |
| Integrated + Q8 tile 32 | 7.239 | 0.734 | 64 | 32 | +0.053 | 31 |
| Integrated + FP8 KV | 7.068 | 1.192 | 61 | 27 | −0.048 | 32 |
| Integrated + draft 2 | 7.006 | 0.313 | 72 | 30 | +0.020 | 32 |
| Integrated + FP8 KV + draft 2 | 7.280 | 1.285 | 61 | 26 | −0.030 | 32 |

Within FP8 KV, the integrated plain path moved mean NLL by +0.040 against
the recipe-only FP8 build and kept 72/80 top picks. Adding draft 2 to the
integrated build moved mean NLL by −0.057 with BF16 and +0.212 with FP8,
with 75/80 and 69/80 top picks retained against their respective plain
paths. Both retained 32/32 assistant top picks. Q8 tile 32 against tile 4
moved mean NLL by +0.176 and kept 68/80 text top picks. Tile 32, FP8 KV
and the assistant remain explicit choices. Repeating the five integrated
configurations after changing streamed dispatch reproduced all 560 scored
rows with resident weights.

## Eight-slot expert cache

A 64-row forward can require one-row transfers when only eight expert
slots are available. The submitted dispatch chose persistent decode
arithmetic from the transfer width. At 96 cold prompt tokens this changed
the frontier argmax and gave KL 1.766 against the recipe-only build.
Changing the baseline chunk from 64 to 32 gave KL 0 on the same input.
Limiting the persistent path to forward widths of at most eight restored
every frontier logit and the four subsequent greedy tokens. With the
per-expert diagnostic on and off, the final frontier and greedy stream
matched for both resident and eight-slot weights.

Use `--ssd-streaming --ssd-streaming-cache-experts 8` for the cold
frontier. For teacher forcing, `DS4_GEMMA4_MOE_CACHE_MIB=10` allocated
the same eight slots and gave identical frontier logits. Score the 48
code, story and archive positions above with the 32 assistant positions.
Each comparison below uses the recipe-only pool at chunk 64 as reference.

| Configuration | Mean NLL | Mean absolute ΔNLL | Same top-1 / 80 | Gold top-1 / 80 |
|---|---:|---:|---:|---:|
| Recipe only | 3.934 | 0.000 | 80 | 50 |
| Baseline chunk 32 | 4.074 | 0.222 | 75 | 50 |
| Baseline scalar split attention | 4.101 | 0.247 | 75 | 49 |
| Dispatch by transfer width | 4.330 | 0.653 | 70 | 49 |
| Persistent MoE off | 3.981 | 0.106 | 79 | 50 |
| Dispatch by forward width | 3.981 | 0.156 | 76 | 50 |

The compiled dispatch fixture splits both eight and nine rows into
one-row transfers. Only the eight-row forward takes the persistent path.
On the draft-2 run, the diagnostic compared the selected expert outputs
with the per-expert loop across all 30 layers. The largest reported
relative L2 was 0.00453 and the largest absolute error was 0.007812.

At 96 prompt and four output tokens, the recipe-only pool measured
22.34 tok/s prefill (21.56–23.97) and 22.13 decode (20.37–22.31) over
three fresh processes. The integrated pool measured 22.94 (22.89–23.40)
and 23.66 (23.57–23.89). Dispatch by transfer width had reached
26.90 / 23.67 on one run at the quality cost above. These GB10 results
exercise slot eviction. The physical 12 GiB GPU record is the contributor's.
