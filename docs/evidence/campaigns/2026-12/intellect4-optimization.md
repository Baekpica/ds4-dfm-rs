# INTELLECT-4 hVQ prefill and decode rounds

[Release](https://huggingface.co/Baekpica/INTELLECT-4-VQ-GGUF/tree/6e3569f31167964e9bc2316989e1c9a1c5dd9a53) on one GB10, driver 620.70.10, CUDA 13.5.79, SM 121a, clock service at 300–2,200 MHz. Every number comes from a fresh process that drops the page cache first and keeps the 2 GiB host reserve. [Port, fidelity and memory](intellect4-gb10.md)

**Speed.** `ds4-bench --cuda -m "$MODEL" --prompt-file "$STORY" --ctx-alloc 65664 --warmup-prefill 2048 --ctx-start 2048 --ctx-max 65536 --step-mul 2 --gen-tokens 64`: six incremental frontiers, means below. `$STORY` is four copies of `tests/long_context_story_prompt.txt`, SHA-256 `4db3453fb18ec777708d140a22609e47398ff9b811524fcf6d107f0122dccb15`.

**Output.** Prefill 21 held-out rows (79,784 tokens) in steps of 256 and of 1,024 tokens and keep the logits after every step: 298 and 64 positions. The reference is the source model's logits at the same positions, from the PyTorch run that made the conversion. The floor is the starting commit with `DS4_METAL_PREFILL_CHUNK=128`. A few positions of one row swing by whole nats under any change, the floor's included; the last KL column leaves that row out.

## Rounds

| Round | Prefill tok/s | Decode tok/s | KL to the source, mean / median | Same next token | NLL | Mean KL, 20 rows |
|---|---:|---:|---:|---:|---:|---:|
| Source | | | | | 0.8895 | |
| The conversion in PyTorch | | | 0.0426 / 0.0050 | 273 of 298 | 0.9261 | 0.0315 |
| Start, `8543c2cc` | 1,077.2 / 1,080.1 | 18.59 / 18.59 | 0.0406 / 0.0044 | 274 | 0.9130 | 0.0372 |
| Floor, 128-token chunks | | | 0.0384 / 0.0057 | 275 | 0.9045 | 0.0332 |
| 1. Attention tile | 1,309.6 / 1,308.9 | 18.59 / 18.58 | 0.0368 / 0.0049 | 277 | 0.9202 | 0.0317 |
| 2. Dense matrices in E4M3 | 1,396.7 / 1,402.0 | 19.09 / 19.02 | 0.0536 / 0.0042 | 275 | 0.9397 | 0.0316 |
| 3. Hyper-connections in one visit | 1,730.8 / 1,730.8 | 19.02 / 18.98 | 0.0397 / 0.0054 | 279 | 0.9260 | 0.0293 |
| 4. Experts by input step | 1,912.7 / 1,914.6 | 19.02 / 18.97 | 0.0743 / 0.0058 | 273 | 0.9523 | 0.0352 |
| 5. Queries, heads and out_a in 8 bits | 2,204.4 / 2,200.0 | 19.10 / 18.91 | 0.0342 / 0.0056 | 277 | 0.9148 | 0.0325 |
| 6. Gate and up in one S8 pass | 2,414.3 / 2,400.0 | 19.14 / 19.14 | 0.0584 / 0.0058 | 276 | 0.9302 | 0.0342 |
| 7. Index picks without score rows | 2,504.8 / 2,487.8 | 19.11 / 19.16 | 0.0337 / 0.0062 | 278 | 0.9091 | 0.0333 |
| 8. A decoded token's rows in spans | 2,508.4 / 2,506.1 | 21.64 / 21.61 | prefill unchanged | | | |
| State fix | 2,508.4 / 2,512.8 | 21.63 / 21.64 | 0.0434 / 0.0056 | 277 | 0.9137 | 0.0316 |
| 9. Compressors and the index query in E4M3 | 2,571.9 / 2,557.9 | 22.75 / 22.71 | 0.0440 / 0.0067 | 273 | 0.9191 | 0.0362 |
| 10. One token's experts, rows and hyper-connections | 2,565.4 / 2,559.7 | 24.49 / 24.45 | prefill unchanged | | | |

KL, tokens and NLL are of the 256-token steps. No round moves the engine away from the source beyond what a chunk size does.

## 1. One attention block per token

At 64K a 4,096-token chunk took 3,929 ms. The attention tile held 20.1 ms of a ratio-4 layer and 14.1 ms of a ratio-128 layer, plus 4.3 ms for a separate pass that normalised and turned F32 queries. The tile served four tokens at a time from the union of their keys in F16. The picks of neighbouring tokens differ, so most of a union is masked for each of them, and building it cost a sort.

`flash_attn::tile` gives a block one token, its 64 heads and its own key list. Keys and values are one 512-wide row, so half a warp's tile serves both products. Queries are normalised and turned on the way in, and outputs turned back on the way out as F16 for the output projection. The codes already sit at powers of two; a working copy moves them to one scale per layer. The 448 coded channels divide by the sum of the probabilities as rounded to E4M3, which takes that rounding's bias out.

| Layer | Before | After | Arithmetic floor |
|---|---:|---:|---:|
| Ratio 4, 512 picks | 24.4 ms | 5.1 ms | 1.8 ms |
| Ratio 128, every row | 18.4 ms | 3.7 ms | |

`tests/test_flash_attn` compares it with an F64 evaluation. `DS4_FLASH_ATTN=0` restores the old kernels.

## 2. Dense matrices in E4M3

Seven dense products of a layer took 14.7 ms of a 4,096-token chunk's 70 ms: q_a, q_b, kv, out_b and the shared expert, Q8_0 blocks times 8-bit activations. The source stores these matrices in E4M3, one power of two per 32 columns, and Q8_0 is only how the GGUF carries them. Rounded to E4M3 at load, nine in ten values land on the source's own code again.

| Distance from the source, relative | E4M3 | Q8_0 |
|---|---:|---:|
| Over the seven matrices of several layers | 0.24–0.47% | 0.55–0.69% |

cuBLASLt multiplies E4M3 by E4M3 on the FP8 tensor cores and takes one factor per product, so weights and activations need one scale each. E4M3 keeps full precision over fifteen binades: every matrix fits at 64 units per 1.0. An activation's scale comes from a bound rather than a pass over the data. A row leaves an RMS norm of *n* channels, so none exceeds √n times the norm's largest weight; the shared expert's hidden values are bounded by its clamp squared, and out_b's input by out_a's longest row.

| Product, 4,096 tokens, F32 out | q_a | kv | q_b | out_b | shared up | shared down |
|---|---:|---:|---:|---:|---:|---:|
| Time | 0.24 ms | 0.14 ms | 3.30 ms | 1.98 ms | 0.51 ms | 0.55 ms |

One scale for all activations is coarser than the 32-column blocks it replaces. The whole source model over 27,346 held-out positions, with only the activation format of these products changed, separates that cost from everything else:

| Activations | NLL | KL to BF16 | Same top token |
|---|---:|---:|---:|
| BF16 | 1.1004 | 0 | 100% |
| 8-bit, a scale per 32 | 1.0985 | 0.0058 | 98.3% |
| E4M3, a scale per 128 | 1.0991 | 0.0071 | 97.8% |
| E4M3, a scale per row | 1.1000 | 0.0079 | 97.8% |
| E4M3, one scale | 1.0991 | 0.0078 | 97.9% |

The conversion itself stands at 0.055. NLL does not move. Up to eight tokens keep F32 activations and read E4M3 weights, a warp per output row.

The codes replace the raw blocks and their aligned copies: 301 matrices, 3.95 GiB, and 4.45 GiB less device memory (99.19 to 94.74 GiB). One matrix more than 1% away keeps them all in blocks. `tests/test_flash_dense` checks codes, products and the expand step. `DS4_FLASH_DENSE=0` restores the blocks and their kernels.

## 3. Hyper-connections in one visit

After round 1 a 4,096-token chunk spent 645 of 3,014 ms around the hyper-connection state: 309 on expanding it, 127 on mixing it into a block's input, 75 on norms, 69 on the mix products and the norms before them, 50 on summing the experts and 15 on quantising their input. The state is 16,384 values a token. It crossed DRAM five times a visit, three times as F32 and twice as an F16 copy.

`flash_hc::step` takes all of that in two passes over a BF16 state, which is what the source uses. [How it works, and what was rejected](../../../knowledge/kernels/hyper-connections.md) It leaves the next block's input as E4M3 codes and F16, so q_a, kv and the shared expert skip their encoding pass, the expert tiles skip theirs, and out_a writes codes for out_b. Block outputs stay BF16.

| Per 4,096-token chunk | Round 1 | Round 3 |
|---|---:|---:|
| Hyper-connections, norms, expert sum | 645 ms | 233 ms |
| out_a | 267 ms | 233 ms |
| Whole chunk | 3,014 ms | 2,232 ms |

Every layer has to take these paths, so the graph checks them all before a chunk and otherwise runs round 2's kernels: the last layer closes the state into F32 for the output head. Banks admit prompts the same way. `tests/test_flash_hc` compares a chain of visits with an F64 evaluation. `DS4_FLASH_HC=0` returns round 2's logits bit for bit.

## 4. Experts by input step

The routed experts were 1,016 of a 4,096-token chunk's 2,232 ms, and SwiGLU's pass between their products another 43. Both the products (4.1 ms a projection at the tensor cores' peak) and the weights (234 experts, 2.7 ms at 241 GB/s) leave room under 7.8 ms.

**The products waited for their inputs.** Weights were asked for in L2 ahead of their copies, input rows were not: 17 MB for gate and up, 50 MB for down, every line a DRAM wait. One `prefetch.global.L2` per row and 128 channels, two stages ahead, repairs that.

**Weights of crowded experts streamed twice.** 18 to 27 experts of a layer take more than 256 of its 24,576 pairs and hold half of them, and an item ended at 64 pairs because a stage's codewords had to stay in registers. `flash_tiles::project` runs the input channels outermost: a step of 32 channels goes over all pairs, then its codewords die. An item holds 128 pairs and eight warps multiply.

Replay of six layers' routes at 4,096 tokens, a layer's three projections with SwiGLU:

| Kernel | Time |
|---|---:|
| Before | 23.9 ms |
| Before, input rows prefetched: same bytes out | 22.9 ms |
| Input channels outermost | 23.2 ms |
| Both | 19.8 ms |
| Both, SwiGLU and its rounding inside up | 18.9 ms |

The order alone gains little and was rejected as even before the prefetch existed. Two stages ahead is the best distance; sixteen lose 1.6 ms.

Down's input now has one E4M3 scale instead of one per 128 channels, which lets every product add straight into its sum. The source model over 27,346 held-out positions, with only the experts' activations rounded, says what that costs:

| Experts' inputs, down's inputs | NLL | KL to unrounded | Same top token |
|---|---:|---:|---:|
| Unrounded | 1.1004 | 0 | 100% |
| A scale per 128 channels, both | 1.0995 | 0.0089 | 97.6% |
| One scale; a scale per item and 128 channels | 1.1000 | 0.0093 | 97.6% |
| One scale, both | 1.1002 | 0.0089 | 97.6% |

Rejected: a scale per 128 channels of down's input, found in up's epilogue and multiplied over in down's sums (+0.8 ms a layer); weights two or three units ahead instead of one (+5.4 and +7.7 ms, they push each other out of L2); an item order that mixes small and crowded experts (even).

`tests/test_flash_hvq` checks every token of a 640-token batch, with items of every size, against the one-token kernels. Twenty runs of each replay gave the same bytes. `DS4_FLASH_HVQ_TILES=0` runs a batch token by token.

## 5. Queries, heads and out_a in 8 bits

Between q_b, the attention tile and out_a, 4,096 tokens carried 537 MB of F32 queries and 268 MB of F16 heads: 3.3 ms a layer at the DRAM rate. out_a itself ran in F16, at half the 8-bit rate: 5.6 ms.

- q_b's product leaves cuBLASLt as E4M3 codes, one power of two for the layer from the same kind of bound as in round 2. Alone on the GPU that takes 1.78 ms; F32 out takes 3.05.
- The tile leaves heads in S8 with a BF16 scale per 128 channels.
- out_a is BF16 in the source and heads have no bound, so E4M3 rounds both more than S8 does: KL 0.0115 against 0.0087. S8 with a scale per row is 1.0 to 1.4% away from the source's out_a, Q8_0 0.5 to 0.6%. `flash_out::project` multiplies heads by it in S8 and writes the E4M3 codes out_b reads.

| 4,096 tokens, a layer | Round 4 | Round 5 |
|---|---:|---:|
| q_b | 3.34 ms | 1.75 ms |
| Attention tile, first chunk | 4.37 ms | 2.97 ms |
| out_a | 5.64 ms | 1.86 ms |
| Whole chunk | 2,009 ms | 1,727 ms |

The source model over 27,346 held-out positions, against its unrounded self; every row also rounds what rounds 2 to 4 round:

| Rounded besides | NLL | KL | Same top token |
|---|---:|---:|---:|
| Nothing | 1.1004 | 0.0074 | 97.9% |
| Heads and out_a in S8 | 1.1005 | 0.0085 | 97.7% |
| Queries in E4M3 | 1.0991 | 0.0091 | 97.7% |
| Both, as shipped | 1.0970 | 0.0104 | 97.6% |

Now 344 matrices, 5.29 GiB, are in 8 bits, and device weights fall from 94.74 to 93.52 GiB. Rejected: a scale per row and 128 channels for out_a (0.7% away, but every sum would need a multiplication per stage and row) and the tile's outputs gathered in shared memory for whole-line stores (even).

`tests/test_flash_out` compares the product with an F64 evaluation, `tests/test_flash_attn` the tile's codes. Runs under 128 rows encode F32 heads first; up to eight tokens read the S8 rows directly.

## 6. Gate and up in one S8 pass

The experts still held 846 of 1,727 ms: 19.2 ms a layer, where the products alone need 5.7 and the weights, streamed once per item, 9 to 11.

- **One product per codeword pair.** A weight is C1[i] + C2[j], and round 4 multiplied both. In S8 the two codewords add in registers: both books sit in shared memory at one unit in which no sum passes 127, with biases that add to 128, so one 32-bit addition sums four values without a carry and an XOR with `0x80808080` takes the bias off. On the shipped books that rounds a weight by 0.0002 to 0.003 of its squared size.
- **Gate and up together.** They share books, routes and input. A unit takes 64 rows of each, its epilogue applies SwiGLU and writes down's input, and gate's rows, 200 MB of BF16, no longer cross DRAM.
- **One S8 scale per row.** Down's input gets its scale only once an item's last unit is done. Units write codes at their own scales; each later unit moves four pairs of the item two before it to the common one.

| Replay of six layers' routes, a layer | 2,048 tokens | 4,096 | 8,192 |
|---|---:|---:|---:|
| Round 4 | 12.95 ms | 19.2 ms | 32.5 ms |
| S8, gate and up apart | 12.83 ms | 17.7 ms | 28.7 ms |
| S8, gate and up together | 11.2 ms | 15.9 ms | 25.9 ms |

A chunk fell from 1,727 to 1,571 ms, its experts from 846 to 687.

S8 follows the data with one scale per row where E4M3 had three mantissa bits. The source model over 27,346 held-out positions, only the experts' inputs rounded:

| Experts' inputs, down's inputs | NLL | KL to unrounded | Same top token |
|---|---:|---:|---:|
| E4M3, as in rounds 4 and 5 | 1.1006 | 0.0094 | 97.6% |
| S8, a scale per 128 channels | 1.1010 | 0.0080 | 97.8% |
| S8, a scale per row, as shipped | 1.1017 | 0.0087 | 97.5% |

**What bounds it now.** A unit of eight tiles takes 110,000 clocks where its products need 65,500. Taking one resource away at a time says why: without input copies 90,000, without index copies 100,300, without either 88,000. Table lookups, `ldmatrix` and barrier waits do not show.

| Rejected | A layer, 4,096 tokens |
|---|---:|
| As shipped | 15.9 ms |
| An item's last unit rescales all of it: the slowest block gets it every time | 18.3 ms |
| Whole 128-byte input lines per tile, twice as fast to copy in a microbenchmark | 17.2 ms |
| Input rows split between tiles of 16 channels, for conflict-free `ldmatrix` | 21.2 ms |
| Eight warps that copy, look up and multiply | 22.5 ms |
| `setmaxnreg` between producers and products | 1.7 to 3.4 times slower |
| Rescale slices that never wait; one item of lag | 16.7 ms; 16.5 ms |
| Spinning instead of sleeping on barriers; deeper input rings | even |

`tests/test_flash_hvq` now lands at a relative error of 0.033 to 0.036 a token, from 0.049 to 0.051. `tests/test_flash_hc` checks that every S8 code is within half a step of the input it stands for.

## 7. Index picks without score rows

The table stops at 64K, and past it the sparse layers' key index takes over: scoring and top-k held 9% of prefill up to 64K, 17% from there to 128K and 24% to 256K. At 64K a 4,096-token chunk wrote 268 MB of scores a layer and read them back for the selection.

`flash_index::run` keeps the scores in registers. It scores one key in 32, takes each token's 56th best as a floor, scores every key again and writes the 1,600 to 1,800 pairs that reach the floor; an exact selection takes 512 of those. Queries and keys are E2M1 codes at powers of two, so MXF4 products are exact and both passes agree. A total order, score and then the lower key, lets the floor cut a text of one repeated token, whose keys all tie. A token whose pairs do not fit, by estimate one in 10¹¹, computes its scores inside the selection.

| 4,096 tokens, a layer; keys | 1,024 | 4,096 | 8,192 | 24,576 | 65,536 | 262,144 |
|---|---:|---:|---:|---:|---:|---:|
| Scores, then top-k | 3.75 ms | 4.69 ms | 6.17 ms | 15.0 ms | 31.9 ms | 114.5 ms |
| Floor, pairs, selection | 0.62 ms | 1.54 ms | 2.48 ms | 5.64 ms | 13.65 ms | 52.6 ms |
| Products at the MXF4 peak | | | 1.28 ms | 3.83 ms | 10.21 ms | 40.86 ms |

These are replays of a 256K prompt's queries and keys; every token got the set of keys the old path gives it. Whole prefill, one run each with `--ctx-alloc 262208` and seventeen times the story:

| Step | Round 6 | Round 7 |
|---|---:|---:|
| 0 to 64K | 2,421 tok/s | 2,541 tok/s |
| 64K to 128K | 2,140 tok/s | 2,349 tok/s |
| 128K to 256K | 1,844 tok/s | 2,143 tok/s |

The path takes runs of 64 tokens and more of one sequence. `tests/test_flash_index` compares it with a plain selection, floors that keep too few and too many pairs included. `DS4_FLASH_INDEX=0` restores the score rows: 2,371.8 tok/s over 2K–8K against 2,424.9 and 2,404.8.

Rejected: warp tiles of other shapes than 16 tokens by 48 keys on twelve warps (2 to 42% slower at 65,536 keys), and, before this round, `DS4_METAL_PREFILL_CHUNK=7936`, the longest chunk the raw ring holds. That gained 2% at 64K and lost 17% at 8K, 4% over the sweep.

## 8. A decoded token's rows in spans

Decode had kept V4's shared kernels, whose cost grows with the context: 21.9 tok/s after 2K, 17.2 after 64K, 13.0 after 256K. In a sparse layer one token took 217 µs to attend to its 640 rows, 25–39 µs to score 2,048 keys and 23 to select from them. Dense matrices, by contrast, already run at the memory's speed.

`flash_attn::decode` splits a token's rows over twelve spans and its heads over four groups. A block turns 64 rows at a time to F16 once, for both products, and each warp owns 64 channels; `merge` puts the spans under one softmax with the sink. `flash_index::few` scores with the 64 heads as MMA rows, held in registers while the keys stream past, and one block selects, on the floor of round 7. A thread loads 16 values at once there: with one token the wait for memory is the cost, not the arithmetic.

| One token, a layer | Before | After |
|---|---:|---:|
| Attention, window and 512 picks | 217 µs | 14.5 µs |
| Attention, window and every row after 8K / 64K / 256K | 17 / 48 / 150 µs | 9.7 / 14.7 / 26.6 µs |
| Score 2,048 / 16,384 keys | 25–39 / 267 µs | 2.1 / 4.4 µs |
| Select from them | 23 / 74–94 µs | 5.3 / 10.6 µs |

These are launches inside a captured graph, the keys in L2; from memory 16,384 keys take 5.4 µs and 262,144 take 87. The same traces as in round 7 now decode at 21.1, 21.0 and 20.8 tok/s after 64K, 128K and 256K, against 16.9, 15.5 and 13.0.

Read the counts where a captured graph finds them, not from its arguments. `ds4-bench` runs one session's lane and `ds4-server` the banks', also with one bank: each needed its own call, and a trace of the bench alone showed the server's half of the gain as done.

`DS4_FLASH_ATTN=0` and `DS4_FLASH_INDEX=0` cover these kernels too: over 2K–8K 20.47 and 21.57 tok/s against 21.86. `tests/test_flash_attn` compares them with F64, `tests/test_flash_index` with a plain selection, banks and stale launch counts included.

Rejected: six and eight spans (faster for the window alone, 5 to 60% slower from 512 rows up) and sixteen warps for the scores (faster only past 8,192 keys, 0.9 µs slower below).

## State fix: a wrong compressed row after every chunk

Two faults in one helper, found while round 9 moved its inputs. After a prefill chunk `metal_graph_refresh_ratio4_compressor_state` rebuilt the ratio-4 compressors' eight-row state from the chunk's last four tokens. The next compressed row pools that state, in all 21 sparse layers, for keys and values and for the index.

- Since round 3 a chunk's attention input is E4M3 codes. The helper still read F32 rows there, so the state came from memory that held something else.
- Since `d997b56c`, for every V4 artifact, a prompt whose length is no multiple of four had its last four tokens put into the rows of a finished window, and the open window's tokens were dropped.

The chunk's own kernels had already left the right state, so the helper, its six calls and its GPU entry are gone. The relative distance of that one row to the same text prefilled in one piece, median of the 21 layers:

| Text, tokens | Keys and values, before | After | Index, before | After |
|---|---:|---:|---:|---:|
| 101 / 102 / 103 prefilled, 12 decoded | 0.34 / 0.50 / 1.02 | 0.08 / 0.07 / 0.09 | 0.28 / 0.40 / 0.83 | 0.11 / 0.10 / 0.12 |
| 1,000 to 1,003 prefilled, 12 decoded | 1.00 to 1.11 | 0.01 to 0.02 | 0.84 to 0.98 | 0.00 to 0.04 |
| 2,048 in chunks of 1,024 | 0.85 | 0 | 0.79 | 0 |

Its neighbours lie at 0.05 to 0.12 where decode meets prefill, and at 0 between chunks. One row in 64 of a 256-token step did not show in the KL column of rounds 3 to 8, whose logits were measured with the fault. Compare cache rows across a chunk's end, not only logits, and search every reader of a tensor before its format changes.

## 9. Compressors and the index query in E4M3

The compressors of 41 layers and the sparse layers' index query were the last dense products in F16: 0.96 of the 9.33 GB a decoded token reads. What they make is rounded to E4M3 or E2M1 right after. Round 2's code takes them: F16 values become E4M3 at load, at most 2.7% away for a compressor and not at all for the index query, which the source had already rounded.

The source model over 27,346 held-out positions, only these products rounded, weights and inputs:

| In E4M3 | NLL | KL to unrounded | Same top token |
|---|---:|---:|---:|
| None: F16 weights, BF16 inputs, as before | 1.0998 | 0.0042 | 98.4% |
| Index query | 1.1005 | 0.0026 | 98.8% |
| Compressors | 1.0988 | 0.0053 | 98.2% |
| Both, as shipped | 1.0989 | 0.0053 | 98.1% |

Unrounded NLL is 1.1004. In one decoded token's sparse layer the compressors fell from 92 to 45 µs and the index query from 81 to 33. 489 matrices, 5.74 GiB, are now in 8 bits; device weights fall from 93.52 to 92.96 GiB. `DS4_FLASH_DENSE=0` covers them.

## 10. One token's experts, rows and hyper-connections

A decoded token now read 8.85 GB in 44 ms, 201 GB/s where the memory gives 245. Three kernels waited where they should have read.

| One token, a layer | Round 9 | Round 10 |
|---|---:|---:|
| Experts, gate and up | 172 µs | 154 µs |
| Experts, down and their sum | 96 µs | 86 µs |
| out_a | 150 µs | 139 µs |
| out_b, into the state | 149 µs | 133 µs |
| Shared expert, gate and up | 71 µs | 66 µs |
| Hyper-connections, twice | 14.4 µs | 8.8 µs |

**Experts.** `glmvq_decode_*` copied 66 KB of codebooks into shared memory with a loop of loads and stores: 15 µs for gate and up, 9 for down. `cp.async` with every piece in flight takes 3. Each warp then summed 2,048 weights with only the next 2,048 asked for; now three such blocks are on their way. Down hands out single products, not a row's six, so that no warp ends with an eleventh row. Outputs are identical byte for byte.

**Dense rows.** Rows of 2,048 columns and more are split over a block's warps. What a sum meets, a row's scale, the experts' sum and the state it lands on, is now loaded with the weights and not after them.

**Hyper-connections.** One token's step ran as a cooperative grid that met three times. `hc4_decode::step` has 48 blocks post half a mix row each, and one more that holds the state in its registers, collects the posts and finishes. DeepSeek V4 Flash and Pro use it as well. [How it works](../../../knowledge/kernels/hyper-connections.md)

`tests/test_flash_hvq`, `tests/test_flash_dense` and `tests/test_flash_hc` compare them with F64. `DS4_FLASH_HVQ_ROW=0`, `DS4_FLASH_DENSE=0` and `DS4_CUDA_NO_HC_STAGE_FUSED=1` turn them off.

**Decoded output.** Rounds 8 to 10 together, held-out rows decoded a token at a time. Captured graphs and eager launches gave the same 12,291 values.

| | Three long rows, 12,291 positions | 21 rows, 1,418 positions |
|---|---:|---:|
| NLL, source | 1.1505 | 0.9602 |
| NLL, the conversion in PyTorch | 1.1806 | 0.9962 |
| NLL after round 5 | 1.1787 | 1.0004 |
| NLL after round 10 | 1.1785 | 0.9927 |
| Same top token as the source, round 5 | 93.27% | 93.30% |
| Same top token as the source, round 10 | 93.20% | 94.08% |

Timing hid two of the three. A loop over four copies of a matrix keeps its pages mapped and ran the 33 MB products 10 µs faster than the engine did; buffers reused in every launch kept the second wait in L2. Rotate through tens of GB.
