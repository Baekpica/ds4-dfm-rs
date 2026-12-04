# Gemma-4 hVQ integration on GB10

[Contributor PR #163](https://github.com/Baekpica/ds4-dfm-rs/pull/163) at
`ca18420d` added the hVQ recipe, CUDA fast paths and assistant serving.
The comparison baseline is main `c12c58bd` with only the recipe acceptance
commit `316df116` applied (`080ad872`). Both binaries consume the same bytes.
The repaired submission with WMMA enabled by default has the source tree
of `5178a304`. The release candidate at `9fcde86b` makes WMMA opt-in and
repairs serial plan selection.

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

On GB10, forcing the serial assistant with the default automatic bank width
previously selected two banks and refused to start. The planner now selects
one serial session and checks draft depth against the loader's six-token
maximum. Explicit bank widths of one and two still reject forced drafting.
The hVQ HTTP server answered `Paris`, streamed a complete `get_weather` call
with `{"city":"Seoul"}`, and used the returned `17°C` in its next answer.
It returned the exact code `LARCH-7315` on a cold 7,063-token request with
the code at 55% of the archive.

The CUDA target regression and its independent Xing cause are recorded in
[PR #170](https://github.com/Baekpica/ds4-dfm-rs/pull/170).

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
