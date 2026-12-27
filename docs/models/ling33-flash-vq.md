# Ling-3.3-flash VQ: format, execution and serving

Ling-3.3-flash VQ (family `Ling31Vq`, variant `Ling33FlashVq`, release
architecture `ling33_vq`) converts
[inclusionAI/Ling-3.3-flash](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/dc830a57e4d00d675978946b7a48f33115a6af6c)
and its [DSpark drafter](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/tree/75169994ab632375fed7c84011b090390ab04abc).
The artifact is
[Baekpica/Ling-3.3-flash-VQ-GGUF](https://huggingface.co/Baekpica/Ling-3.3-flash-VQ-GGUF)
(recipe `ling33-hvq8-r12x60-r13x8-q4k-dspark3-visbf16-embssd-v1`). This page
covers what differs from [Ling-3.2](ling32-flash-vq.md); the recurrent
layers, experts, banks and disk KV are [Ling-3.1's](ling31-flash-vq.md).

## Model and format

| Part | Ling-3.3 | Ling-3.2 |
|---|---|---|
| Attention | 63 KDA + 9 CSA layers (7, 15, …, 71) | 63 KDA + 9 MLA |
| Routed experts | 512 per layer, top-8; 12-bit hVQ on 60 layers, 13-bit on 27, 32–37 and 40 | 12-bit on all 68 |
| Context | 1,048,576 trained positions, no YaRN | 262,144, 1M with YaRN |
| Drafter | DSpark: three blocks of 128 experts, five proposals | one MTP block |
| Video | up to 512 frames, 36,864 media rows a request | 32 frames, 16,384 |
| Release | 83 parts: 69 trunk (113,486,743,424 bytes), four drafter (1,614,602,880), the host-read embedding, the `vision` part and eight 12-bit alternates | 73 |

The host checks each part's role, layer and index width. The alternates
replace the 13-bit layers under `DS4_LING33_PROFILE=all12`, which saves
0.94 GiB and moves the KL to the source by 0.005 nats a position; the
default is the mixed profile.

Two drafter revisions load: `75169994` and the release's first,
`5f452e19`. The trunk does not depend on which.

### Sparse attention

A CSA layer pools one 128-wide key for every four rows and scores the
complete blocks before a query with 32 heads. The query attends the 512
best blocks and its unfinished block, at most 2,051 rows. Until row 2,047
that is every row, so [MLA's dense kernels](../knowledge/attention/mla.md)
serve those. [Mechanism](../knowledge/attention/dsa.md)

## Execution on GB10

- **Block selection.** Past 4,096 blocks a prefill chunk picks by a score
  floor instead of materializing score rows. Decode scores and picks one
  row at a time ([cuda/l33_csa.cuh](../../cuda/l33_csa.cuh)).
- **E4M3 attention tiles.** The stored FP8 rows are the operand of both
  products, with a row's block ids and exponents in shared memory first:
  27.5 to 11.4 ms per 4,096 rows and layer
  ([cuda/l33_fa8.cuh](../../cuda/l33_fa8.cuh)).
- **One pass per residual.** The eight routed outputs, the shared expert's
  row, the residual and the next norm take one pass a row
  ([cuda/l31_residual.cuh](../../cuda/l31_residual.cuh)). Queries, heads
  and branch outputs stay BF16.
- **Chained products.** The five KDA projections of a chunk start on the
  SMs the previous one's last round leaves idle.
- **Decode and verify rows.** Two eight-warp blocks share an SM, one
  loading while the other multiplies ([cuda/glm_vq_q4m.cuh](../../cuda/glm_vq_q4m.cuh)).
  A pass of 1 to 6 rows takes 50.8, 61.9, 67.3, 74.8, 82.7 and 89.8 ms.
- **Vision tower.** Three passes write each product's BF16 rows directly
  ([cuda/l32_vit_rows.cuh](../../cuda/l32_vit_rows.cuh)), and the CPU
  reads a byte of each weight page before the GPU does. A 2,760-patch
  image encodes in about 0.1 s.

[Campaign record](../evidence/campaigns/2026-12/ling33-gb10.md)

## Memory

One session at 1,048,576 tokens. The newest 262,144 rows of each CSA layer
stay on the device; older blocks live in an unlinked file under
`DS4_KV_OFFLOAD_DIR` (5.62 GiB at 1M). A prefill chunk reads a layer's
older rows while the seven KDA layers before it run. Decode reads the
picked blocks that a cache of older blocks lacks.

| Plan at 1,048,576 tokens | GiB |
|---|---:|
| Weights: trunk 105.69, vision 0.85, drafter 1.50 | 108.05 |
| Rows, keys and KDA state | 2.74 |
| Drafter state | 0.42 |
| Prefill workspace, 4,096-row chunks | 2.18 |
| Media at the request limit | 0.49 |
| Floor | 4.00 (default) |
| **Total** | **117.88** |

That is a 4,096-row chunk beside 262,144 resident rows. Where less is free the
plan shortens the resident rows, then the chunk (see [Limits](#limits)). On the
reference host the default boot kept 131,072 resident rows and 4,096-row chunks
and left 4.05 GiB available after text and image requests.

## Serving

```sh
hf download Baekpica/Ling-3.3-flash-VQ-GGUF --exclude "alt-r12/*" --local-dir Ling-3.3-flash-VQ-GGUF
ds4-server --cuda -m Ling-3.3-flash-VQ-GGUF --kv-disk-dir ~/.cache/ds4/ling33-kv
```

The defaults are the native context, media on the text session, prefix
reuse and DSpark. Without room for the drafter's 1.9 GiB an automatic boot
serves without it; `--mtp-mode on` refuses instead. Two text banks are
opt-in and turn drafting off: `--max-seqs 2` fits 65,536 tokens each on the
reference host, or 131,072 with `--mem-floor-gb 3`. Media then runs on a third
graph that borrows the banks' workspace.

`ds4 --serving-check` passes all ten items on the artifact: rewound, extended
and shared prefixes, disk KV, snapshots, two banks and forks. With the drafter
loaded (`--mtp-draft 5`) the five session items pass and two banks do not fit,
a pair the server never plans.

- **Reuse.** KDA state cannot rewind, so a session keeps two checkpoints of
  276 MiB, at the final chunk's start and at the prompt's end. An edited or
  re-rendered answer resumes at the prompt's end; other edits resume at the
  chunk start. The next turn of an 11,391-token chat answered after 0.29 s.
- **Media.** A frame pair carries an ID of its source file, so a later turn
  encodes only new images. The second turn of a 713-token image chat takes
  0.25 s to its first token.
- **Disk KV.** After a restart an 11,472-token turn read 10,240 tokens from
  disk and answered after 1.9 s.

### DSpark

The drafter reads the residuals after layers 55, 63 and 71 and proposes
five tokens. Its confidence head rates each; a pass verifies a proposal
while the chance of reaching it and being right stays above
`DS4_LING33_DRAFT_FLOOR` (0.25), scaled by what lately held. Where not even
the first pays, drafting rests for up to 16 tokens. Verification samples
the target's rows, so it runs at every temperature
([sampled speculation](../serving/speculative-sampling.md)).

A verify writes its recurrent state to a twin and keeps the raw KDA rows; a
partial accept reruns only the kept ones (3 ms).
`ling31_mtp_gate` on 18 prompts: 2.89 tokens a call, worst verify KL 0.173
against 0.200 for the same tokens prefilled at the verify width.

## Performance

32 frontiers from 2K to 64K of an Italian novel, 2,048 new tokens and 128 greedy
tokens each, medians of three fresh run means at `c45751be`:

| Configuration | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| DSpark, five proposals | 1,341.8 | 25.85 |
| Drafter off | 1,346.7 | 19.42 |

![Ling-3.3-flash VQ prefill and decode on one DGX Spark](../benchmarks/ling33-flash-vq-spark-64k-2026-12-27/throughput.png)

[All frontiers](../benchmarks/ling33-flash-vq-spark-64k-2026-12-27/README.md)

A 1,040,115-token chat over HTTP prefilled at 1,198 tok/s, returned a code
planted near token 399,600, and answered its next turn after 1.1 s at 21.2
tok/s. [Session](../evidence/campaigns/2026-12/ling33-gb10.md#a-full-context-over-http)

| First token over HTTP | Time |
|---|---:|
| 11,391-token prompt | 9.2 s |
| Its next turn, 11,472 tokens reused | 0.29 s |
| 713, 2,729 and 4,019-token image prompts | 0.92 s, 2.65 s, 4.05 s |
| The next turn about a 713-token image | 0.25 s |

## Quality

- Logit goldens (`ling32_goldens`, the converter's PyTorch forward of the
  packed weights): the text, photo and video cases keep the best token at KL
  0.010, 0.020 and 0.001. Twenty-nine prefixes of a long row, at 2,040–2,056
  and 60,339–60,350 tokens, keep every best token at a median KL of 0.019.
- Source fidelity of the weights, by input kind and profile: the
  [model card](https://huggingface.co/Baekpica/Ling-3.3-flash-VQ-GGUF).

One golden row (2,044) moves between KL 0.005 and 2.9 with the prefill
chunk size alone, on every kernel version. Judge arithmetic by the median
and tail over many frontiers.

## Limits

- Banks serve text without drafting. Media and DSpark run on the serial
  session.
- Prefill chunks shrink before a boot is refused:
  the plan first halves the resident rows of the sparse layers (to 131,072,
  then 65,536), then the 4,096-row chunk. Decode past the resident rows is
  about 6% slower.
- The E4M3 tiles need an sm_1xxa build; others attend with BF16 tiles.

## Diagnostic switches

Ling-3.2's [switches](ling32-flash-vq.md#diagnostic-switches) apply, plus:

| Variable | Effect |
|---|---|
| `DS4_LING33_PROFILE=all12` | Serve the 12-bit alternates of the eight 13-bit layers |
| `DS4_LING33_DRAFT_FLOOR=P` | Least chance a verified proposal needs; 0 verifies all five |
| `DS4_LING33_RING_ROWS=N` | Rows per CSA layer kept on the device (a power of two from 8,192) |
| `DS4_LING33_FLOOR=0` | Score rows instead of a floor at every length |
| `DS4_LING33_FA8=0` | BF16 attention tiles |
| `DS4_LING33_FOLD=0` | F32 branch rows, separate sum and residual passes |
| `DS4_LING33_Q4_ROWS=0` | Ling-3.2's one- to eight-row Q4_K kernels |
| `DS4_LING32_VIT_FUSED=0` | A pass per step in the vision tower |
| `DS4_LING32_VIT_PREFETCH=0` | Leave the tower's page faults to the GPU |
| `DS4_MTP_SPEC_LOG=1` | Print each call's proposals and ratings |
