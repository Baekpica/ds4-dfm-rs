# INTELLECT-4 hVQ prefill and decode rounds

[Release](https://huggingface.co/Baekpica/INTELLECT-4-VQ-GGUF/tree/6e3569f31167964e9bc2316989e1c9a1c5dd9a53) on one GB10, driver 620.70.10, CUDA 13.5.79, SM 121a, clock service at 300–2,200 MHz. Every number comes from a fresh process that drops the page cache first and keeps the 2 GiB host reserve. [Port, fidelity and memory](intellect4-gb10.md)

**Speed.** `ds4-bench --cuda -m "$MODEL" --prompt-file "$STORY" --ctx-alloc 65664 --warmup-prefill 2048 --ctx-start 2048 --ctx-max 65536 --step-mul 2 --gen-tokens 64`: six incremental frontiers, means below. `$STORY` is four copies of `tests/long_context_story_prompt.txt`, SHA-256 `4db3453fb18ec777708d140a22609e47398ff9b811524fcf6d107f0122dccb15`.

**Output.** Prefill 21 held-out rows (79,784 tokens) in steps of 256 and of 1,024 tokens and keep the logits after every step: 298 and 64 positions. The floor is the starting commit against itself with `DS4_METAL_PREFILL_CHUNK=128`. A few positions of one row swing by whole nats under any change, the floor's included, so read the median beside the mean.

## Rounds

| Round | Prefill tok/s | Decode tok/s | KL mean / median, 256-token steps | Same next token |
|---|---:|---:|---:|---:|
| Start, `8543c2cc` | 1,077.2 / 1,080.1 | 18.59 / 18.59 | | |
| Floor, 128-token chunks | | | 0.0322 / 0.0007 | 289 of 298 |
| 1. Attention tile | 1,309.6 | 18.59 | 0.0316 / 0.0006 | 290 of 298 |

## 1. One attention block per token

At 64K a 4,096-token chunk took 3,929 ms. The attention tile held 20.1 ms of a ratio-4 layer and 14.1 ms of a ratio-128 layer, plus 4.3 ms for a separate pass that normalised and turned F32 queries. The tile served four tokens at a time from the union of their keys in F16. The picks of neighbouring tokens differ, so most of a union is masked for each of them, and building it cost a sort.

`flash_attn::tile` gives a block one token, its 64 heads and its own key list. Keys and values are one 512-wide row, so half a warp's tile serves both products. Queries are normalised and turned on the way in, and outputs turned back on the way out as F16 for the output projection. The codes already sit at powers of two; a working copy moves them to one scale per layer. The 448 coded channels divide by the sum of the probabilities as rounded to E4M3, which takes that rounding's bias out.

| Layer | Before | After | Arithmetic floor |
|---|---:|---:|---:|
| Ratio 4, 512 picks | 24.4 ms | 5.1 ms | 1.8 ms |
| Ratio 128, every row | 18.4 ms | 3.7 ms | |

`tests/test_flash_attn` compares it with an F64 evaluation. `DS4_FLASH_ATTN=0` restores the old kernels.
