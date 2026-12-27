# Ling-3.3-flash VQ on GB10

Port and optimization of
[Baekpica/Ling-3.3-flash-VQ-GGUF](https://huggingface.co/Baekpica/Ling-3.3-flash-VQ-GGUF)
(recipe `ling33-hvq8-r12x60-r13x8-q4k-dspark3-visbf16-embssd-v1`) on one DGX
Spark: GB10, CUDA 13.5, SM 121a, clock service at 300–2,200 MHz. Each speed
number is from a fresh process with a 2 GiB host reserve. Family facts are on
the [model page](../../../models/ling33-flash-vq.md).

**Speed.** `ds4-bench` on `speed-bench/promessi_sposi.txt`. "4K–16K" is four
frontiers 4,096 tokens apart with 128 greedy tokens each; the
[sweep](../../../benchmarks/ling33-flash-vq-spark-64k-2026-12-27/README.md) is 32
frontiers of 2,048. The first reports harmonic means, the sweep arithmetic ones.

**Output.** A change of prefill arithmetic is scored by the KL between the
next-token logits of two runs at the same frontiers. The noise floor is a run
that only changes the chunk size. Reference logits are the release
converter's PyTorch forward of the packed weights.

## Result

| | First complete port | Now |
|---|---:|---:|
| 2K–64K, drafter off, prefill / decode tok/s | 1,216.3 / 18.69 | 1,346.7 / 19.42 |
| 2K–64K, DSpark, prefill / decode tok/s | 1,209.5 / 19.19 | 1,341.8 / 25.85 |
| First token of a 713-token image prompt | 2.0–2.9 s | 0.92–0.95 s |
| Prefill rows of a default 1M boot | 512–1,024 | 4,096 |

The first column verified five drafts of the release's first drafter in every
call. Its default boot is the earliest one with media, DSpark and 1M together.

## Port checks

| Check | Result |
|---|---|
| Text, photo and video goldens | best token kept; KL 0.010, 0.020, 0.001 |
| Prefixes of a 1,048,576-token row, twelve up to 1,048,575 | twelve best tokens, mean KL 0.0024, median 0.0002 |
| 29 prefixes of 2,040–2,056 and 60,339–60,350 tokens | 29 best tokens, median KL 0.019, none past 0.5 |
| Drafter against its PyTorch forward, two positions | the same five drafts |
| `ling31_mtp_gate`, 18 prompts, five drafts | 1,007 tokens in 349 calls; worst verify KL 0.173, floor 0.200 |
| `ds4 --serving-check` | ten of ten items; with the drafter loaded the five session items, two banks do not fit beside it |

One of the 29 prefixes, 2,044 tokens, is unstable: its KL is 0.005 with
4,096-row chunks and 2.9 with 1,536-row ones on every kernel version. The
golden tool therefore gates the median, the share past 0.5 and the share of
best tokens, not the mean.

## Decode and verify rows

A verify pass spent most of its time in Q4_K products whose blocks waited for
memory while they multiplied. Two eight-warp blocks now share an SM, one
loading while the other multiplies, the five KDA projections share a launch,
and BF16 products stay on the SIMT kernel up to eight rows.

| Rows a pass | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Before, ms | 53.5 | 66.7 | 72.3 | 79.7 | 93.5 | 101.2 |
| After, ms | 50.8 | 61.9 | 67.3 | 74.8 | 82.7 | 89.8 |

Tried and rejected: a wider shared-memory carveout for the decode experts (no
change), other weight placements against TLB misses (no change).

A missing `griddepcontrol.wait` in the drafter's router cut drafts from 3.1 to
2.2 tokens a call while every verified token stayed right. Gate the drafter on
tokens a call, not on output alone.

## Choosing how many drafts to verify

Five drafts always lose on hard text: rows past the second or third are mostly
read for nothing. The drafter's confidence head rates each proposal. The host
verifies them while the chance of reaching one and being right stays above a
quarter, about what a 6–11 ms row costs of a 51 ms pass, and scales the ratings
by what lately held.

| 4K–16K, 128 greedy tokens a frontier | tok/s |
|---|---:|
| No drafts | 19.4 |
| Five drafts always | 19.4 |
| Rated drafts, four runs | 24.36–24.46 |

A timed controller that measures both modes, as MiniMax runs, cost 4.5% on top
of this rule. A rest of up to 16 tokens where nothing pays replaced it.

## The corrected drafter

Upstream replaced its drafter checkpoint after this release was converted:
1,201 of 1,204 tensors differ between `5f452e19` and `75169994`. The parts were
fitted again on features tapped from this engine (635 rows, 1,499,971 tokens,
746,019 anchors), with the release's tools and format.

| Held-out rows, mean accepted of five | `5f452e19` | `75169994` |
|---|---:|---:|
| Source BF16 | | 2.052 |
| Released parts | 2.000 | 2.010 |
| `ling31_mtp_gate`, tokens a call | 2.63 | 2.86 |

## Prefill rounds

| Change | 4K–16K prefill | KL to the path before | Chunk-size noise |
|---|---:|---:|---:|
| E4M3 attention tile for the sparse rows | +6% | 0.0091 | 0.0074 |
| Routed sum, residual and next norm in one pass | +2.1–2.5% | 0.0110 | 0.0113 |
| BF16 queries, heads and gated outputs | +1.5% | 0.0124 | 0.0113 |
| Chained KDA products | +0.6–0.9% | bit-identical | |
| KDA records in F16, inputs read ahead | +0.6–2.0% | 0.0126 | 0.0129 |

- **Attention tile.** 27.5 to 11.4 ms per 4,096 rows and layer. A row's 512
  block ids and exponents reach shared memory first; tiles are staged two
  ahead.
- **Rotary.** The kernel ran a double-precision sincos for each of 64 heads that
  share a row's angles. One block a row computes them once, for every Ling
  family.
- **Chained products.** At 256 rows an 8,192 × 4,096 matrix is 128 tiles for 48
  SMs. One launch for all five matrices gave 3.1% at 256 rows and nothing at
  4,096; launching each while the last one drains gave 4.8% and 2.2%.
- **KDA records.** The first kernel writes a record for each 64 rows and head,
  the second reads it at DRAM speed (196 GB/s), so a record's size is its time.
  U in F16 instead of F32 cut 371 MB to 304 and the scan from 2.57 to 2.28 ms
  per 4,096 rows. Against the row-by-row recurrence the state error rose from
  2.1e-4 to 2.9e-4 and the output error from 1.38e-3 to 1.51e-3. Prefetching a
  unit's q, k, v and decay together took the first kernel from 4.54 to 4.29 ms.
- Tried and rejected: another register layout for the E4M3 Q4_K tile, which
  already runs at 62% of the FP8 peak.
- Tried and rejected for KDA, per 4,096 rows against 7.19 ms: records of a few
  chunks at a time through one buffer that stays in L2 (7.59 ms at best), blocks
  that stay on their SM (4.73 against 4.62 ms for the first kernel), and the scan
  in chained spans to fill 48 SMs with 64 heads (no change; DRAM is the limit).

A 256-row append to 16K tokens takes 0.36 s: 191 ms stream the experts it
touches and 93 ms are KDA products.

## Rows past the ring

At 1,048,576 tokens the sparse layers' rows and keys take 6.2 GiB. Each layer
keeps its newest rows in a device ring and writes older blocks to an unlinked
file.

| 200,000 tokens | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| Every row resident | 1,399 | 19.21 |
| Ring of 131,072 rows | 1,395 | 18.08 |
| Ring of 65,536 rows | 1,388 | 18.28 |

A rewind restores ring rows that later ones overwrote. Its first version rounded
the start down to a block of four and wrote old rows over the newest rows kept,
which share their places; and two rewinds without a forward between them left
rows that neither restored. `test_ling33_kv` runs appends, cut verifies and
rewinds to any row on plain memory and checks every row a forward can read.

The ring's length hardly matters once it is passed. A boot short of memory
therefore halves the ring before it halves the prefill chunk: 1,024-row chunks
are 20% slower than 4,096-row ones and 512-row chunks 35%.

## A full context over HTTP

One server at 1,048,576 tokens with media, DSpark, disk KV, 4,096-row chunks and
a 131,072-row ring (`--mtp-mode on --mem-floor-gb 3`,
`DS4_LING33_RING_ROWS=131072`) first answered thirteen chat, tool and image turns.
Then it got a 1,040,115-token chat: the sweep's novel and this repository's
documents and sources, with a code planted near token 399,600.

| Turn | Reused | First token | Decode |
|---|---:|---:|---:|
| "What is the code?" The code came back exactly | 0 | 868 s, 1,198 tok/s | |
| The next question, about the novel's first scene | 1,040,128 | 1.12 s | 21.2 tok/s over 188 tokens |

At least 3.32 GiB stayed available.

## Images

A 713-token image prompt took 2.0–2.9 s to its first token, 1.0–1.1 s of it in
the tower. Its matrix products took 830–1,030 ms there and 37 ms in a
model-free replay. The difference was the state of the file mapping's pages:

| State of the 0.85 GiB mapping | Products |
|---|---:|
| Read once by the GPU, or by the CPU | 36 ms |
| Unmapped, or mapped ahead with `MADV_POPULATE_READ` | 480–580 ms |
| Read by the CPU first (one byte a page, 3–24 ms) | 36 ms |

The kernel maps file pages ahead with their access flag clear, and clears it
again when it ages pages on a full host. Each first GPU access is then a fault.
The tower now reads a byte of every page of a block before the block runs.
Reading the whole file at once made a server at its cgroup's `memory.high`
evict pages as fast as it read them: one request made no progress for ten
minutes.

| Image prompt, tokens | 713 | 2,729 | 4,019 |
|---|---:|---:|---:|
| First token, pages read ahead | 0.95 s | 2.77 s | 4.24 s |
| … and three fused passes a block | 0.92 s | 2.65 s | 4.05 s |

The tower's F32 query, key and value rows now run 4,096 patches at a time: 0.71
GiB of scratch for the largest frame pair instead of 1.21. Its buffers lie in the
prefill's row buffers as far as they fit, all of them with 4,096-row chunks; the
rest is 0.14 GiB with 2,048-row chunks and 0.42 with 1,024.

### Beside two banks

A media graph beside live banks was meant to borrow their workspace, but did so
only at the banks' own context, and the server sizes a media session to its
request. Each image therefore allocated 0.9–2.0 GiB that the bank fit had not
counted. The tower's old scratch reserve had hidden this. Without it, Ling-3.2 at
`-c 65536 --mtp-mode on --mtp-draft 2` fell to 3.61 GiB available, under its 4 GiB
floor, and answered 503 to a 4,007-token image and to an image's second turn. A
graph of any size up to the banks' now borrows (`ling31_serial_owner`).

One text stream and an image chat at once, greedy; each answer equals the one
given alone:

| Server | Banks | Least available |
|---|---:|---:|
| Ling-3.2 `-c 65536 --mtp-mode on --mtp-draft 2` | 2 | 4.73 GiB (3.61 before) |
| Ling-3.2, defaults (262,144 tokens) | 1 | 6.35 GiB (4.22 before) |
| Ling-3.3 `-c 65536 --max-seqs 2` | 2 | 5.21 GiB |
| Ling-3.3 `-c 131072 --max-seqs 2 --mem-floor-gb 3` | 2 | 4.98 GiB |

An image that arrives while a bank generates waits for that answer to end.

## Default boot

The first fits at the default 4 GiB floor ended at 512 or 1,024-row chunks at
1M with media and drafting. With the smaller tower and the shorter ring the
same command keeps 4,096-row chunks and leaves 4.05 GiB available.

## Ling-3.2 on the shared kernels

The decode rows, the residual pass, the rotary kernel, the chained products, the
KDA records and the tower serve Ling-3.2 too. The build before this campaign
(`b947d502`) against the final kernels, same host and prompts:

| 4K–16K | Before | After |
|---|---:|---:|
| Plain prefill, two pairs | 1,371.0, 1,370.7 | 1,438.0, 1,428.9 |
| Plain decode, two pairs | 18.10, 19.16 | 19.64, 19.63 |
| Two MTP drafts, prefill / decode | 1,361.2 / 22.76 | 1,416.9 / 24.75 |

Over 48 frontiers of 1K to 48K the KL between the builds is 0.0145 in the mean
and 0.0048 in the median; 512-row chunks move the earlier build by 0.0098 and
0.0050. On 1,000 target tokens after prompts of 8K to
32K the NLL is 2.472 against 2.501 before (paired −0.029 ± 0.024; 512-row chunks
−0.014 ± 0.024).
