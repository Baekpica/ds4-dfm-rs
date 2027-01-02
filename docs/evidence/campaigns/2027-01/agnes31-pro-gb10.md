# Agnes-3.1-Pro hVQ on GB10

Port and optimization of
[Baekpica/Agnes-3.1-Pro-VQ-GGUF](https://huggingface.co/Baekpica/Agnes-3.1-Pro-VQ-GGUF)
(`release.json` SHA-256 `0d8a68670337d3de47d883fb4d92f946a26e76da487cb00fa4b272da5c1fa4bf` at revision `e462b0eb`) on one DGX
Spark: GB10, CUDA 13.5, SM 121a, clock service at 300–2,200 MHz. Every speed is
from a fresh process with a 2 GiB host reserve. Family facts are on the
[model page](../../../models/agnes31-pro-vq.md).

**Speed.** `ds4-bench` on `speed-bench/promessi_sposi.txt`. Rounds compare the
mean of two frontiers, a 32K prompt and 4,096 tokens more; the sweep is 32
frontiers of 2,048 tokens.

**Output.** This model amplifies small differences: its original weights in
BF16 instead of FP32 arithmetic agree with themselves on 94.1 % of the best
tokens, at the same NLL. KL and top-1 therefore cannot judge a change. Each
round is scored by the change of the teacher-forced NLL against Qwen's loop
over the same weights, on 53,235 held-out tokens and, from the fourth round
on, 176,085 tokens of public text. Changing only the chunk size moves the
held-out NLL by −0.0006 to +0.0050 (± 0.0023).

## Result

| | First port | Now |
|---|---:|---:|
| 2K–64K, drafter off, prefill / decode tok/s | | 2,962.9 / 26.96 |
| 2K–64K, DFlash 2, prefill / decode tok/s | none | 2,946.9 / 33.03 |
| 32K prompt and 4,096 more, mean prefill / decode tok/s | 1,344 / 19.4 | 4,038.1 / 26.96 |
| Sixteen chat prompts, sampled / greedy tok/s | 19.4 | 36.8 / 40.7 |
| First token behind a 2048 × 2048 image | 17.3 s | 2.1 s |
| Next turn of a 12K conversation | 3.4 s | 0.2 s |

## Port checks

| Check | Result |
|---|---|
| 48 parts, 128 lines of `SHA256SUMS` | pass |
| Token IDs of seven chats and eight texts | equal to the source's template and tokenizer |
| Every block against the source modules in FP32, two documents of 4,096 tokens | relative error of recurrent blocks 0.017, of sparse-attention blocks with FP8 K/V 0.041; the source modules in BF16 0.045 and 0.051 |
| Held-out NLL | 1.8641; the release's files in the reference forward 1.8667 |
| `make gate-agnes` | pass |

## Rounds

| Round | Prefill tok/s | Decode tok/s | NLL change, held-out / public |
|---|---:|---:|---:|
| First port, Qwen's loop | 1,344 | 19.4 | |
| Sparse attention on tensor cores | 1,556 | 19.0 | +0.0003 ± 0.0022 |
| Experts repacked, S8 products | 1,728 | 20.8 | −0.0033 ± 0.0025 |
| Hyper-connections in two passes, FP16 streams; GDN tiles | 2,187 | 21.3 | +0.0020 ± 0.0024 / −0.0002 ± 0.0005 |
| Dense matrices as S8 tiles | 2,665 | 21.4 | +0.0094 ± 0.0025 / +0.0005 ± 0.0005 |
| The same, no short opening chunk | 2,822 | 21.3 | |
| S8 index keys, attention of every width | 3,232 | 22.3 | +0.0046 ± 0.0026 / +0.0003 ± 0.0005 |
| One graph for every width, S8 hyper-connections | 3,523 | 26.4 | −0.0205 ± 0.0032 / −0.0013 ± 0.0007 |
| 8,192-row chunks, table reads through io_uring | 4,294 ¹ | 26.4 | −0.0164 ± 0.0032 / −0.0021 ± 0.0007 |
| Launches of a lone token | 4,294 ¹ | 26.7 | as above |
| Table callbacks off the kernels' stream | 4,294 ¹ | 27.3 | as above |

¹ A whole 32K prompt; 3,639 before that round.

The held-out set's sign follows a few sensitive documents; the public set is
the better judge.

### Sparse attention

Each query row picks its own 2,048 tokens, so rows share no key tile: 16
neighbouring rows select 3.9 times 512 blocks. The scalar kernel took 36.4 ms a
layer for 4,096 rows. One warp now owns a row and KV head, its twelve query
heads are the M of FP16 MMAs, and 16 slots a step come straight from the E4M3
rows: 7.3 ms. Index keys went from 512 B of F32 to 132 B of S8 a block. Above
4,096 blocks one key in 32 gives a row's score floor and only blocks at or above
it leave the registers: 4,096 rows over 65,536 blocks take 3 ms, over 250,000
blocks 11 ms, one row 0.2 ms.

### Experts

The release stores a matrix plane by plane, so a tile gathered its weights from
256 places. Loading reorders each matrix in place, without changing a bit, into
records of 128 rows by 128 columns that a tile reads front to back. Gate, up and
down multiply in S8. A chunk of 8,192 rows reaches nearly all 512 experts, half
of them with under 50 routed rows, so reading weights dominates: eight warps
multiply while four look up codes and copy inputs, and experts of a single
batch lie among the hot ones. A layer takes 11.4 ms for 8,192 rows, 15.3 ms for
4,096 rows before. One token takes 140 µs, 240 GB/s.

Rejected: adding rows into the block output from the expert kernel (the adds
took as long as the products), a mixed expert order for gate and up (+9 % DRAM
fills), cache eviction hints for inputs (no gain), chunks of 16,384 rows (7 %
slower).

### Hyper-connections

Four streams of 2,560 channels are normalized and mixed 113 times a pass. One
visit now adds the last block's output, normalizes, projects down and up and
leaves the next block's input. 512 tokens go through at a time, so that the
second pass finds the streams in L2: 0.79 ms for 2,048 rows, 4.2 ms for 4,096
before. In-place updates of DRAM reach 220 GB/s if all blocks walk one 512-token
region side by side, 167 GB/s with a region each.

Streams in BF16 were 13 % faster than F32 and cost 0.0056 ± 0.0005 nats on public
text, the largest loss of any change here. FP16 keeps the speed and the NLL.
Rejected: scaling a whole row of 320 (1.0–1.3 % rounding against 0.74–0.9 %),
S8 routers (ties between experts), writing streams every second visit (~1 %).

### Gated DeltaNet

Sixteen tokens a step: the state enters through two matrix products and changes
in a third; what tokens of a tile do to each other needs only their keys.
Convolution, recurrence and output norm share one kernel: 6.5 ms to 0.95 ms a
layer for 4,096 rows, 0.66 ms of it DRAM.

### Dense products

Q8_0 keeps a scale for every 32 columns between its codes, and wide passes used
a second, aligned copy of 3.45 GiB. Loading repacks each matrix in place to
tiles of 128 rows with one scale for 128 columns, which rounds weights by
another 0.7 %. Wide products reach 88 % of the S8 peak, one row 240–250 GB/s.

### The n-gram table

A prompt's first chunk of 2,048 tokens waits for 32,768 random pages. 64
blocking readers fetched 470K pages a second, two io_uring threads 740K of the
drive's 790K for a third of the CPU time: lone 2,048-row chunks 2,865 to
2,935 tok/s. A short opening chunk, which Qwen's loop uses to overlap reads,
lost at every length (8K prompt: 3,902 tok/s without, 3,727 with 4,096 rows).

### One token

A host callback returns the table's pages once the GPU has read them. In the
default stream, or in any other blocking one, kernels wait 0.5 ms for its
thread; in a non-blocking stream behind an event they do not: 26.70 and 26.77
to 27.31 and 27.33 tok/s.

Rejected: sending the next kernel's first weights to L2 from the current one.
1 MB of lookahead changed nothing, 8 MB cost 2.5 %: the sender loses more than
the receiver gains.

## DFlash 2

The checkpoint ships no MTP weights. Two drafters were compared on Agnes's own
greedy answers to six prompts:

| Drafter | First draft kept, mean | Size |
|---|---:|---:|
| [Dyluhn/Agnes-3.1-Pro-DFlash2](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2) | 0.78 | 0.76 GB |
| The MTP block of Qwen3.8-Flash-Next | 0.80 | 2.9 GB |

DFlash 2 proposes seven tokens in one pass of 4.9 ms, the MTP block one at a
time. A target pass takes 35.2 ms + 6.9 ms a row, so a proposal is verified
while the chance that it and all before it are kept is at least 25 %. The
chance comes from how far the drafter's choice was ahead, fitted to 5,926
trials, half greedy and half sampled.

| 16 prompts, 400 tokens | tok/s | Tokens a pass |
|---|---:|---:|
| No drafts | 26.9 | 1 |
| Sampled, the model's temperature 1.0 | 36.84 | 2.00 |
| Greedy | 40.71 | 2.28 |

A pass over drafts looks at the recurrent state and leaves it. The kept rows
advance it afterwards, 42 blocks in one launch, 1.4 ms. Against plain passes of
the same row grouping all 51 steps of one document agree bit for bit; passes of
other widths round differently, and the model amplifies that.

Rejected: a low-rank copy of the output head for the drafter (saves 2.3 of 56
ms, loses up to 7 % of its first choices on unseen text), correcting the
fit online (no gain).

## Images

Qwen's tower encoded all images of a request in one F32 pass. Agnes's run one by
one through Ling-3.2's fused BF16 passes; the largest image sets the scratch.

| First token | Before | Now |
|---|---:|---:|
| 1024 × 1024 | 1.83 s | 0.81 s |
| Chart, 1980 × 1440 | 8.51 s | 1.52 s |
| 2048 × 2048 | 17.3 s | 2.1 s |
| 4096 × 4096 | 252.6 s | 13.5 s |

Features move by 0.35–0.66 % (row median), what BF16 rounds, and the answers
read the same values. An attention tile of 192 queries instead of 64, from
4,096 rows on, returns the same bits: 65,536 rows 340 to 285 ms, L2 load 82 to
32 %. Tiles of 64 to 128 and of 256 queries were slower.

## Reuse

The recurrent state cannot go back, so every conversation that the client did
not continue byte for byte started over. Four changes, first token in seconds:

| 131,072-token context, two banks | Before | Now |
|---|---:|---:|
| Next turn of a 2K / 6K / 12K chat | 0.74 / 1.79 / 3.40 | 0.18 / 0.30 / 0.20 |
| The same 12K prompt again | 3.04 | 0.27 |
| Its last message edited | 3.29 | 0.17 |
| Tool result on 2K | 0.92 | 0.60 |
| Two 9K chats taking turns on one bank, over disk | 2.6–2.8 | 0.4 |
| 9K chat after a restart | 2.6 | 0.5–0.95 |
| Tool turn at 120K with a disk directory, whole turn | 2.98 | 0.77 |

- The last pass over a prompt copies the state at the last multiple of 16 rows.
  Cutting one row before the end instead moved the recurrence's tiles, and a
  resumed bank gave other tokens than the cold run.
- Records carry that copy, and restoring one drops the bank's old copies.
- The server compares a record's own tokens with what live banks keep.
- Records are written after the answer, once a conversation has grown by 10,240
  tokens and an eighth, instead of before it and after every tool call.
- A record goes to the drive once, with direct I/O, instead of as a payload file
  and again behind its header through the page cache: 2.1 GB, 120K tokens, in
  0.41 s instead of 2.24, and back in 0.49 s instead of 0.91.

Long prompts also take the graph's 8,192 rows a pass on the server, not the
common 4,096: 120,031 tokens in 28.0 and 28.2 s instead of 31.7 and 31.8.

## Long context

One session with the drafter, a 2 GiB floor and a disk directory, over HTTP:

| Prompt of 989,684 tokens | |
|---|---:|
| Prefill | 251.2 s, 3,940 tok/s |
| Five codes hidden between its start and end | all returned |
| Next turn, decode | 27.4 tok/s |
| Its first token, right behind the answer | 4.8 s, the record is written first |
| First token of the turn after that | 1.2 s |
| Least free memory | 10.9 GiB |
| Its record on disk, written after the answer | 15.0 GB |

K and V in E4M3 and S8 index keys make that possible: 14.8 KB a token instead
of 57 KB in F32.

## Final measurement

Commit `79fdea36`, `ds4-bench` SHA-256 `d2076761734365f3422336940be3130f4baccfaa089753967bcca3def6012974`; three fresh processes a mode,
alternating:

```sh
ds4-bench --cuda -m "$release/common/body-q8_0.gguf" \
  --mtp "$release/drafter/Agnes-3.1-Pro-DFlash2-Q8_0.gguf" --mtp-draft 7 \
  --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 65536 --step-incr 2048 --gen-tokens 128 --csv run.csv
```

[CSVs](../../../../speed-bench/) · [receipt](../../../../speed-bench/gb10_spark_agnes31_pro_hvq_d2076761.meta.txt)

Server figures: commit `502d8c6c`, `ds4-server` SHA-256
`5cb817925b56d25a4917965d96a0ca272cc12011761d569819dab5ff65e0fc93`. It changes record
files and the server, no inference source. After it the choice of the verify width
moved to the Rust host: same tokens on the sixteen chats, sampled and greedy, and
2,926.2 / 33.13 in one more sweep with the drafter.

## Next

- A pass of 2,048 rows spends most of its expert time on reading weights, not
  on products.
- Two sessions that decode at once run without drafts.
