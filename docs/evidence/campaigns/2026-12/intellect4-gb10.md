# INTELLECT-4 hVQ on GB10

INTELLECT-4 keeps DeepSeek V4 Flash's architecture. This record covers the choice of its expert format, the changes the Flash graph needed, and the release's fidelity, speed and serving checks on one DGX Spark. [Release](https://huggingface.co/Baekpica/INTELLECT-4-VQ-GGUF) · [Source at `c3971e3c`](https://huggingface.co/PrimeIntellect/INTELLECT-4/tree/c3971e3c25929870745a9fc18238ad3150330f52) · [Model contract](../../../models/intellect4-vq.md)

## Expert format pilot

DeepSeek V4 Flash's mixed-quant release stores experts as IQ2_XXS (gate, up) and Q2_K (down) with an importance matrix. The pilot converted 16 of 256 experts in layers 3 and 6 to that format, to Q2_K throughout and to R13+8 hVQ, all from the same 999,912 calibration tokens. It then compared the router-weighted expert outputs on 199,838 held-out tokens, giving every format the source's own inputs and routes. The error is `Σ‖Δy‖² / Σ‖y‖²`.

| Routed experts | Bits per weight | Layer 3 | Layer 6 |
|---|---:|---:|---:|
| IQ2_XXS gate/up, Q2_K down | 2.25 | 0.1217 | 0.1022 |
| Q2_K | 2.625 | 0.0960 | 0.0813 |
| hVQ, 13-bit words alone | 1.625 | 0.1293 | 0.1010 |
| hVQ R13+8, second word fitted after the first pass | 2.625 | 0.0483 | 0.0372 |
| hVQ R13+8, both words chosen together, one candidate | 2.625 | 0.0400 | 0.0314 |
| hVQ R13+8, eight candidates | 2.625 | 0.0359 | 0.0281 |
| hVQ R13+8, books refitted once for the chosen words | 2.625 | 0.0349 | 0.0274 |
| hVQ R13+8, four refits and 16 candidates | 2.625 | 0.0345 | 0.0271 |

At equal bits hVQ leaves a third of Q2_K's error. Choosing the 13-bit and 8-bit words of a block together accounts for most of the gain over the two-pass residual fit. The release takes three passes of 8, 8 and 16 candidates and refits the 13-bit book after the first and the 8-bit book after the second.

## Release fidelity

Teacher forcing on held-out text the calibration never saw: 21 sequences, 79,784 positions, up to 12,288 tokens each. The reference is the MXFP8 source run by the same PyTorch code; the candidate carries the release's experts. KL is source ‖ release in nats.

| Text | Positions | KL | Same next token | NLL, source → release |
|---|---:|---:|---:|---:|
| Reasoning, answers and tool calls | 36,510 | 0.0224 | 94.8% | 0.849 → 0.861 |
| Prompts, code and tool output | 28,184 | 0.0756 | 92.7% | 1.394 → 1.431 |
| Web pages and Wikipedia | 15,090 | 0.0946 | 89.0% | 1.549 → 1.637 |
| All | 79,784 | 0.0548 | 93.0% | 1.174 → 1.209 |

The body keeps the source's values except for the Q8_0 rounding of attention, shared experts and the head, which this comparison does not include. The engine rows below do.

## Engine against the reference

`tests/intellect4_quality` ran the release at `fdc7fbb2` on rows of the same text, a decoded token at a time after a prefill.

| | Three rows, 12,291 positions | 21 rows, 1,418 positions |
|---|---:|---:|
| NLL, source in PyTorch | 1.1505 | 0.9602 |
| NLL, release's experts in PyTorch | 1.1806 | 0.9962 |
| NLL, engine | 1.1785 | 0.9927 |
| Same top token as the source | 93.2% | 94.1% |
| Same top token as the release in PyTorch | 96.6% | 96.9% |

Captured graphs and eager launches gave the same 12,291 values. The [optimization rounds](intellect4-optimization.md#rounds) add 298 prefilled positions and a chunk size's effect on them.

## What the Flash graph needed

**Private tensor types at load.** For a single-file model the builder of GPU copies parses the file itself and stops at an unknown tensor type. A `GVE8` release got none, and its Q8_0 matrices ran on the slow kernels. The engine's own tensor records now feed the builder.

**Index scores in row tiles.** V4 scores every new row against every compressed row. At 4,096 rows and 1M tokens that is 4 GiB of scores and as much of mask. A chunk now holds at most 4,096 rows × 16,386 keys, a whole chunk up to 64K tokens, and larger ones run in row tiles (256 rows at 1M). `check_index_row_tiles` compares the selections. Since [round 7](intellect4-optimization.md#7-index-picks-without-score-rows) runs of 64 rows and more write no scores at all.

**F32 rows left unmapped.** The packed FP8 K/V rows and FP4 index keys are the only ones read. Prefill already wrote F32 rows to scratch; serial decode still wrote them into the F32 cache and committed its pages as a reply grew. It now emits to the same scratch. A bank context also keeps the shared graph's own caches as reservations.

**Index keys of generated tokens.** V4's ratio-4 layers keep one 128-wide key per four tokens and attend to the 512 best-scoring rows. The one-row CUDA kernel that packs a key in decode skipped the Hadamard transform's 1/√128, which the batch kernel applies. A generated row's key was 11.3 times too large and outscored the prompt. The defect needs more than 2,048 tokens of context to show, and grows with the reply. Over 4,096 decoded tokens after a 4,096-token prompt, agreement with the PyTorch reference rose from 95.7% to 96.4%, and from 92.7% to 94.7% in the last 512; the text's NLL did not move measurably. `check_one_row_pack` compares both kernels' bytes. DeepSeek V4 Flash and Pro share the kernel.

**Compressor state after a chunk.** The next compressed row after a prompt could pool the wrong tokens, in every V4 artifact. [Fault and measurements](intellect4-optimization.md#state-fix-a-wrong-compressed-row-after-every-chunk)

## Prefix reuse

A re-rendered conversation shares a prefix with the live one and then differs. Raw rows and compressed rows stay in place, but the windows the compressors were filling exist only at the newest position. `v4_rewind` cuts at the last multiple of 128 that leaves four shared tokens and replays from there. The first replayed chunk builds the ratio-4 row across the cut from stale inputs, so the engine keeps that row and writes it back. The 128-row raw window must still be in the ring, which holds 4,352 rows.

Three held-out rows after a 1,500-token branch, each resent with 5,125 and with 5,129 tokens and each with an edited tail of 1,500 and of 1,501: 780 positions decoded after the cut, against the same prompt prefilled from zero. The floor is that prompt prefilled in two pieces instead of one.

| | Mean KL | Same top token |
|---|---:|---:|
| Two pieces against one, the floor | 0.0017 | 776 of 780 |
| Rewound against one | 0.0021 | 773 |
| Rewound against two | 0.0018 | 777 |

The resends kept 5,120 tokens, the prompts edited after token 5,000 kept 4,992. In every layer the rows below the cut and the kept row held their values.

Codex's review of [PR #183](https://github.com/Baekpica/ds4-dfm-rs/pull/183) found a fault in the serial lane's first version. A replay that ends inside a group of four emits its rows one by one, and the first layer's second row ended the write-back for the whole graph. In a replay of nine or of 1,509 tokens, 20 of 21 K/V rows and all 21 index keys stayed stale. The write-back now ends with the last ratio-4 layer. The 1,509-token replay went from KL 0.0042 to 0.00005 against two pieces, two of three rows bit for bit. A server's sessions emit a replay in one piece and were not affected. `tests/test_v4_rewind.c` checks where the cut falls and that every layer gets its row back.

## Memory

`ds4-server --check-config` quotes one session, GiB, 4,096-row chunks:

| Context | Weights | Session | Scratch | Host floor | Total | With a second session |
|---:|---:|---:|---:|---:|---:|---:|
| 64K | 92.79 | 0.76 | 4.44 | 6.00 | 103.99 | 104.75 |
| 128K | 92.79 | 1.07 | 4.49 | 6.00 | 104.34 | 105.41 |
| 256K | 92.79 | 1.60 | 4.58 | 6.00 | 104.97 | 106.57 |
| 512K | 92.79 | 2.70 | 4.77 | 6.00 | 106.26 | 108.96 |
| 1M | 92.79 | 4.87 | 5.14 | 6.00 | 108.80 | 113.66 |

The process holds 92.96 GiB of weights on the device; the files are 93.04 GiB. The rounds took 6.2 GiB off the first draft, whose Q8_0 matrices needed a second, aligned copy. A server with two sessions of 1M and 256,224 tokens in one of them left the host 9.7 GiB. Two starts took 46 and 48 seconds, one took 117; preparing the 8-bit matrices varied from 21 to 91.

## Throughput

`ds4-bench` at `fdc7fbb2`: `tests/long_context_story_prompt.txt` repeated, 4,096-row chunks, 64 greedy tokens per point, a fresh process per run, no drafter. Every point adds its new tokens to the context before it.

| Context | New tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|---:|
| 2K | 2K | 2,416.51 | 25.10 |
| 4K | 2K | 2,278.32 | 24.56 |
| 8K | 4K | 2,725.13 | 24.30 |
| 16K | 8K | 2,708.05 | 24.37 |
| 32K | 16K | 2,661.16 | 24.37 |
| 64K | 32K | 2,603.31 | 24.24 |
| 128K | 64K | 2,388.59 | 24.49 |
| 256K | 128K | 2,173.96 | 24.23 |
| 512K | 256K | 1,813.08 | 23.57 |
| 1M | 512K | 1,364.85 | 22.41 |

The means of the first six are 2,565.41 and 24.49 tok/s; two more processes gave 2,559.70 and 24.45, and 2,562.33 and 24.93 after a reboot. The first draft had 1,077.2 and 18.59. The last four rows come from one process with a 1M allocation, which read its first 64K at 2,553.72 and all 1,047,552 tokens in 641.5 s, 1,633 tok/s. A server with one session of 64K decoded at 23.9 tok/s after a prompt of 5,686 tokens. [Rounds](intellect4-optimization.md)

[Records](../../../../speed-bench/gb10_spark_intellect4_hvq_fdc7fbb2.meta.txt) · [Long contexts](../../../../speed-bench/gb10_spark_intellect4_hvq_fdc7fbb2_long.meta.txt)

## Serving checks

`ds4 --serving-check` passes at `fdc7fbb2`: reuse, disk, snapshot and bank items, works 10, FAIL 0, WRONG 0, undeclared 0.

`ds4-server` at the native 1,048,576 tokens with a disk KV directory and otherwise default options, which gave two sessions:

| Request | Prompt | Reused | First token |
|---|---:|---:|---:|
| Question on 6.5K tokens of documentation | 6,594 | 0 | 2.68 s |
| The same request again | 6,594 | 6,528 | 1.05 s |
| Second turn | 6,793 | 6,780 | 0.17 s |
| Third turn | 6,996 | 6,982 | 0.17 s |
| Second turn, sent back without the reasoning | 6,718 | 6,528 | 0.34 s |
| Another question on the same text | 6,599 | 6,528 | 1.13 s |
| Next turn from disk, after a restart | 13,307 | 13,296 | 0.35 s |
| Key halfway into 256K tokens, found | 256,224 | 0 | 109.1 s |
| Key 30% into 1M tokens, found | 1,040,382 | 0 | 632.0 s |

- Chat completions, Messages and Responses returned the expected text, tool calls and answers to tool results, buffered and streamed (`tests/chat_template_live.py`): 18 requests, and 22 on a server with two sessions of 262,144 tokens, where pairs ran side by side.
- Arithmetic, code, Korean and logic questions at low, high and max reasoning, one with the default sampling and one with reasoning off: 14 of 14 right.

## Limits

- The source publishes no MTP weights. V4 Flash's public drafters were not tried.
- No DeepSeek V4 Flash or Pro artifact was at hand. What they share with this model was checked here and in fixtures, the hyper-connection step at Pro's width included.
- `GVE8` has no distributed run and no weight server.
- A resumed prompt with 9 to 127 new tokens runs them on the kernels for a few rows: 66 tokens took 1.05 s, 190 took 0.34 s.
- A new conversation that shares only its system prompt with a disk record starts from zero.
