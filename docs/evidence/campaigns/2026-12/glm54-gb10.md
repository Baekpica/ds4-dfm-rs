# GLM-5.4 hVQ on GB10

GLM-5.4 holds 734 billion expert weights, 131 GiB at 1.5 bits, and a GB10 has 121 GiB for everything. This record covers how the experts share memory with the SSD, the rounds that set the speed, and the release's fidelity and serving checks on one DGX Spark. [Release](https://huggingface.co/Baekpica/GLM-5.4-VQ-GGUF/tree/94bedcf2143d21b8e5d5d0191fc53cf17b406e57) · [Model contract](../../../models/glm54-vq.md)

Driver 620.70.10, CUDA 13.5.79, SM 121a, clock service at 300–2,200 MHz, model on the local NVMe SSD. Every process starts with the page cache dropped.

## The pool

One record is a whole expert: 6.8 MiB with 12-bit indices, 7.3 MiB with 13-bit. 94–95.5 GiB of them fit at short contexts, up to 73% of the release.

| | |
|---|---:|
| Random record reads, `O_DIRECT`, 8 threads, 1 MiB pieces | 6.4 GB/s |
| One absent expert | 1.1 ms |
| GPU over `cudaHostAlloc` pages | 190 GB/s |
| GPU over host-NUMA VMM pages | 232 GB/s |
| GPU re-reading 4 MiB in pinned host pages | 231 GB/s |
| GPU re-reading 4 MiB in device memory | 1,600 GB/s |

**Page type.** `cudaHostAlloc` memory is shmem to the kernel. With 96 GiB of it pinned, compaction kept trying to migrate those pages, and the memory guard ended the process at 7 GiB free. Host-NUMA VMM pages stay out of compaction and read faster.

**Growth.** The pool grows in 32 MiB blocks. Without whole 2 MiB pages a block makes the kernel compact, and whole 512 MiB segments taken that way held memory pressure at 46–48%. Stopping at the first block over 0.1 s was too strict: right after a build the pool ended at 70.5 GiB, and decode fell to 4.2 tok/s. The pool now rests three times as long as a slow block took and stops once they add up to 5 s. After a build, and after another process had used 90 GiB in small pages, it reached 95 GiB with pressure at 24% and 9%.

**K/V rows.** Rows and records share one budget. A growing history takes segments from the pool as its rows are mapped, 4,096 at a time.

## Rounds

Warm 8K prefill has its experts settled in the pool; decode is given with every expert resident, then with a cold tail.

| Change | Before | After |
|---|---:|---:|
| Expert sums in id order, 8K prefill | 295 tok/s | 306 |
| Crowded records copied to device memory, 8K | 303 | 422 |
| Gate and up in one S8 tile, 32,768 pairs a batch, 8K | 422 | 468 |
| BF16 queries, values and FFN inputs, warm 8K | 471 | 508 |
| A decoded row's attention on every SM, resident decode | 7.85 | 8.63 |
| Three index blocks in flight, resident decode | 8.59 | 8.76 |
| Absent experts read a layer ahead, cold tail | 5.4 | 6.1 |
| The same for 256- and 512-row prompts, time | | −12 to −20% |
| Drafts gated, one-row kernels in the verify, 2K–64K decode | 4.89 | 6.79 |
| Index keys picked without score rows, 256K → 512K prefill | 305.6 | 402.4 |

Prompts of 512 rows and more visit nearly every absent expert, so a cold 2K or 4K prompt reads 62 GB and waits about 10 s for it. That bounds 2K at about 200 tok/s; from 8K on the GPU is the limit.

**Index picks.** Each of 22 layers scores every new row against every key. Past 64K keys the score rows leave the L2 cache, and the ranking read them five times. A sample of one key in 32 now gives a row its floor, and only the 3,800 or so pairs above it reach memory. Over 393,216 keys, 2,048 rows took 47.0 ms instead of 110.6, with the same picks.

**Rejected.** Reading two layers ahead: its routers cost what it saved. More 13-bit slots for the loop: 9% less read in a prompt, 2% slower decode. Fetching by route from 512 rows on: 12.1 s against 10.8 for the stream. Reading in, after a long prompt, the absent experts its last 128 tokens used most: decode averaged 7.02 tok/s with it and 7.08 without.

**Staging slots.** The last batches of every prompt used to keep their staging slots, 2 to 74 of about 7 MiB a call: 1.8 GiB over a sweep to 64K. They now go back to the pool.

**Pages after a long request.** A graph kept every K/V page it had mapped, so short requests after a long one ran with its smaller pool. A reset or rewind now returns them: 77,824 rows in 0.1 s, and the pool grew from 89.5 to 93.5 GiB over the next replies.

**Small calls.** Kernels work in whole tiles, so scratch sized for a few rows was written past: a prefill chunk of 8 answered with noise. The scratch now holds at least 256 rows.

## MTP

The predictor's block runs its own routed experts, and a verified row reads eight more records a layer. Two fixed drafts decoded slower than none. Now a draft continues while the product of the predictor's top probabilities stays over 0.65, and a verify takes the one-row kernels row by row: 286 ms for three rows instead of 407.

| Held-out chat | Plain | Up to 2 drafts |
|---|---:|---:|
| 1 | 7.53 tok/s | 7.77 |
| 2 | 6.79 | 7.05 |
| 3 | 6.74 | 7.73 |

Greedy output matched plain decode for 192 of 192 tokens in all three.

## Images

GLM-5.4 turns rotary pairs by time, height and width in rotation. Laid end to end the sections left width almost no resolution at a theta of 8e6: text and shapes read well, and the values of a bar chart came back shuffled. With the pairs dealt in turn the chart, text and shape questions were answered correctly.

The tower runs on the flash ViT tile, 0.26 s for 5,888 patches instead of 8 s, in memory the pool lends it. Each chat remembers its images by place and pixels: a follow-up on a 1,493-token image chat took 2.2 s instead of 12.4 and gave the cold answer. An image swapped for another was encoded again.

## Fidelity

The engine over eight held-out texts, 27,561 positions, against the logits of the release's own PyTorch evaluation:

| | |
|---|---:|
| KL, reference ‖ engine | 0.2251 |
| Same top token | 90.3% |
| NLL, reference → engine | 1.8671 → 1.8753 |

Accepted arithmetic switches of the engine span 0.2146–0.2264 in KL. The release's distance from the original weights is on its [card](https://huggingface.co/Baekpica/GLM-5.4-VQ-GGUF).

At `Reasoning Effort: Max` with the think span closed, the model repeated itself in Korean, greedy or sampled. At `Low` it answered the same prompts, so disabled thinking now asks for `Low`.

## Throughput

`ds4-bench` at `eb8101b4`: `tests/long_context_story_prompt.txt` repeated, 16,384-row chunks, 64 greedy tokens a point, a fresh process per run. Each point adds its new tokens to the context before it.

| Context | New tokens | Prefill tok/s, MTP 2 | Decode tok/s, MTP 2 | Prefill, plain | Decode, plain |
|---:|---:|---:|---:|---:|---:|
| 2K | 2K | 197.2 | 7.20 | 209.1 | 5.93 |
| 4K | 2K | 199.9 | 8.55 | 210.9 | 5.51 |
| 8K | 4K | 379.9 | 8.71 | 389.0 | 6.10 |
| 16K | 8K | 495.8 | 5.46 | 502.5 | 6.12 |
| 32K | 16K | 529.4 | 6.11 | 533.3 | 4.92 |
| 64K | 32K | 518.4 | 6.58 | 525.0 | 5.21 |
| 128K | 64K | 500.5 | 7.17 | | |
| 256K | 128K | 463.9 | 7.12 | | |
| 512K | 256K | 396.9 | 3.27 | | |

The first six average 386.76 and 7.10 tok/s with drafts, 394.96 and 5.63 without. Two more runs with drafts gave 387.36 / 7.03 and 385.63 / 7.10, one without 394.95 / 5.67. At `003a4f59`, whose changes this sweep does not reach, three runs with drafts gave 382.5–386.7 and 6.90–7.01; the difference sits in the 2K–8K points, which wait for the SSD. The last three rows come from one process with a 1M allocation, which read 524,288 tokens in 20.0 minutes, 437 tok/s. An earlier run at `83930a2a` went on to 1M: the host lost power 35 minutes in, with 5.6 GiB free, no memory pressure and the GPU at up to 83 C. The step was not repeated, so 1M is allocated but unmeasured.

Past 256K the K/V rows leave the pool too little room for the experts decode needs.

[Records](../../../../speed-bench/gb10_spark_glm54_hvq_eb8101b4_mtp2.meta.txt) · [Long contexts](../../../../speed-bench/gb10_spark_glm54_hvq_eb8101b4_mtp2_long.meta.txt)

## Serving checks

`ds4 --serving-check --mtp-draft 2` at `003a4f59`, a prompt of 8,292 tokens: works 11, FAIL 0, WRONG 0, undeclared 0. It covers prefix, rewind and continued reuse, disk, snapshot, two banks (warm, fork, partial, disk, width) and MTP replay, greedy and sampled.

`ds4-server` with `--mtp-mode on --mtp-draft 2` and a disk KV directory, at `b6eca6f8`:

- A second text turn reused 2,972 of 2,974 tokens, and a turn with an edited past resumed at the edit.
- A tool call came back as an OpenAI call, and the turn with its result was answered.
- After a restart the conversation, without thinking, resumed from disk with 3,032 of 3,043 tokens.
- Chart, text and shape images were read correctly, on a first turn and in follow-ups.

At `2e6af7eb` a key placed 40% into a prompt of 119,981 tokens was returned exactly.

## Limits

- K/V rows and index keys stay in memory: about 53 GiB at 1M tokens. The pool gives that up, and decode follows the pool: with 68 GiB instead of 95.5 the 2K–64K sweep decoded at 3.8 tok/s instead of 7.1.
- 1M tokens were allocated and never filled.
- The release needs a local NVMe SSD that reads several GB/s.
- Short prompts are bound by the SSD. A new 2K–4K prompt waits about 10 s.
- Image chats are kept in memory only.
- Video, distributed runs and the weight server were not tested.
