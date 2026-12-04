# Gemma-4 26B A4B hVQ: format, execution and serving

Gemma-4 26B A4B hVQ (family `Gemma4Vq`, architecture `gemma4_vq`) is a GVQ1
conversion of
[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
and its assistant drafter (`google/gemma-4-26B-A4B-it-assistant`, revision
`6e5aaaf4`):
[Jlfn/gemma-4-26b-a4b-hvq-gguf](https://huggingface.co/Jlfn/gemma-4-26b-a4b-hvq-gguf)
(recipe `gemma-4-26b-a4b-hvq`). The same family runs the R13+8 payload at
[Jlfn/gemma-4-26b-a4b-vq-gguf](https://huggingface.co/Jlfn/gemma-4-26b-a4b-vq-gguf)
(recipe `gemma-4-26b-a4b-family-r8`). The port is jlFN's
([Baekpica/ds4-dfm-rs#141](https://github.com/Baekpica/ds4-dfm-rs/pull/141)).
This page describes how the CUDA backend runs it on one DGX Spark (GB10) and
on a 12 GiB card, how serving fits it, and what was measured; the rounds
behind the kernels are in the
[optimization log](../evidence/campaigns/2026-11/gemma4-vq-optimization-2026-11-05.md).
The expert kernels reuse [GLM's GVQ1 runtime](glm53-vq.md).
Only R13+8 adds a residual codebook. The E4M3 full-layer rows follow Beam and MiMo.

## Model and format

```
embed × √2816 ─▶ [ rms ─▶ GQA (sliding 1,024 or full) ─▶ +h
                   rms ─▶ dense FFN 2,112 ─▶ +h
                   rms ─▶ top-8 of 128 experts (FF 704) ─▶ +h
                   × layer_scalar ] × 30 ─▶ rms ─▶ tied head ─▶ 30·tanh(x/30)
```

| Part | Shape | Storage |
|---|---|---|
| Attention | 25 sliding layers: 16 query and 8 KV heads × 256, window 1,024, RoPE θ 1e4 on all 128 pairs. 5 full layers (5, 11, 17, 23, 29): 16 query and 2 KV heads × 512, proportional RoPE θ 1e6 on 64 of 256 pairs, `attention_k_eq_v` (V is the key projection). Per-head q/k RMSNorm; no attention sink | Q4_K q/k/v/o, BF16 norms |
| Dense FFN | 2,112 wide, tanh-GELU, in every layer beside the experts | Q4_K gate/up, Q8_0 down |
| Routed experts | 128 × top-8, FF 704, tanh-GELU, F32 routing weights | A 13-bit index per 8 weights into an 8,192-word E4M3 book. Gate/up share a book per layer and down has its own. R13+8 adds an 8-bit index into a 256-word residual book. |
| Router | 128 × 2,816 with a per-dimension and a per-expert scale | BF16 |
| Norms and scalars | seven RMSNorms per layer (eps 1e-6) and one layer scalar | BF16 |
| Embedding and head | 262,144 × 2,816, tied | BF16 `embedding` part, device-mapped: the gather and the head read one table |
| Drafter (`mtp` part) | 4 layers at hidden 1,024 (3 sliding, 1 full), FF 8,192, own 262,144 × 1,024 head, 5,632→1,024 and 1,024→2,816 projections; it reads the trunk's KV of layers 28 and 29 | Q4_K, BF16 norms |

Each release declares the role, SHA-256, source revision and recipe of its
three GGUF parts in `release.json`. Both use a 1,476,395,648-byte embedding
part and a 621,995,136-byte assistant. The hVQ trunk is 5,730,270,592 bytes
(12,225 tensors across all parts). The R13+8 trunk is 8,588,461,824 bytes
(23,805 tensors across all parts). The trunk contains the tokenizer and the
official chat template. The loader checks each part's format version and
recipe against its release, then verifies the digest and GVQ1 headers.
The residual stage lowers the
converter's expert weight error from 39.29% to 23.38% mean relL2 at the cost
of one byte per 8 weights.

### hVQ build

`gemma-4-26b-a4b-hvq` is the same version 1 container as the plain 13-bit
build (`gemma-4-26b-a4b-family`), with the routed experts' code indices and
row gains refitted from each expert's input second moment. It keeps `dim`,
`nc`, the 13-bit index width, the codebooks and the whole tensor set, so the
loader, the kernels and the tensor inventory are unchanged; only
`gemma4_vq.recipe_id` distinguishes it from the iVQ part. The id is refused
under format version 2, which means the R13+8 payload with a residual tensor
per expert matrix, because an hVQ build carries no residual tensors. The
host accepts it in `gemma4_vq.rs::part_metadata` and
`gemma4_vq/release.rs::version_recipe`.

## Execution

**Decode (one row).** Q4_K projections run the shared direct kernels and
the Q8_0 dense down the batched warp-8 kernel. The family's router
projection, a parallel top-8 and the persistent layer-book MoE kernel
(`cuda/gemma4_moe_persist.cuh`: persistent CTAs walk every routed expert of
the layer with its book in shared memory, one launch per pass instead of 48
launches per layer) keep routing on the device. Attention is split-K: each KV head's visible keys split into 64-key
spans, one CTA each, joined by a combine kernel; the full layers run it on
tensor cores (`cuda/gemma4_attn_split_mma.cuh`). The tied head is the
family's own BF16 GEMV, with the 30·tanh cap.

**Decode capture.** A decode or verify step is recorded as one CUDA graph per
row width and 1,024-position bucket, after that width has walked a direct
step; the body reads each row's own position on the device, so one instance
replays the whole bucket. A failed capture retires only its lane, the
one-row decode graph or the verify widths, and that step re-runs direct.
`DS4_GEMMA4_NO_GRAPH=1` runs every step direct.

**Prefill (512-row chunks; `--native-chunk` up to 8,192).** The Q4_K
projections and the expert routes are grouped over the chunk, so each expert
matrix is decoded once per chunk (`cuda/gemma_vq_prefill.cuh`). Attention
runs on tensor cores from 16 rows (`cuda/gemma4_attn_mma.cuh`: one CTA per KV
head and row tile, 32-key tiles, F32 online softmax, P in BF16); the 2–8-row
verify blocks of the drafter keep the tile kernel.

**FP8 gate/up (opt-in).** `DS4_GEMMA4_VQ_FP8=1` feeds the 13-bit E4M3
codewords to `mma.m16n8k32.e4m3` through the family's own copy of MiniMax's
warp-specialized kernel (`cuda/gemma4_mma8w.cuh`), with the 64-row partial
tile handled in the copy so the shared kernel stays untouched. Activations
quantize to E4M3 with one amax scale per 128. On an RTX 4070 SUPER at prefill
chunk 1024, a matched BF16 arm against FP8 reads 1,344 to 1,809 tok/s at 2K
(+34.6%), 1,729 to 2,600 at 8K (+50.4%) and 1,786 to 2,737 at 16K (+53.2%);
the 128K lane reads 1,742. The arm also carries FP8 full-layer rows, and its
layer-0 GLU measures 2.1% relL2 against the WMMA GLU on GB10. Draft
acceptance pays for it: at 8K the verifier keeps 2.13 tokens per round on the
FP8 arm against 2.67 on BF16, so decode reads 86.4 against 107.2 tok/s. It
stays opt-in until the family has a teacher-forced NLL/KL gate. The record is
`speed-bench/rtx4070_super_gemma4_hvq_fp8_172e5384.csv`.

**KV.** A sliding layer keeps `window + max(chunk, 7)` rows (at most the
context) written at `position % rows`, so a chunk never overwrites a slot one of its earlier
rows still reads; a full layer keeps the context. BF16 rows are 8,192 bytes
per token on a sliding layer and 4,096 on a full one: 5.29 GiB per bank at
262,144 positions and 512-row chunks. `DS4_GEMMA4_FULL_KV=fp8` stores the full layers as one
E4M3 row per token with an F16 scale per KV head (2,056 bytes; 2.80 GiB per
bank) and runs the same tensor-core kernels on F16 tiles. A serial rewind or
a bank fork at k is exact while the ring, counted from the newest row
written, still holds the 1,024 positions under k, and never below a restored
snapshot (`gemma4_ring_keeps`, `make test-gemma4-ring`); otherwise the
prompt re-prefills.

**Numerics.** Every kernel rounds where the reference does (transformers
`cc1451df`, transcribed in `ds4_gemma4_ref.h` and gated by
`tests/test_gemma4_primitives`). The grouped prefill and the tensor-core
attention change the summation order; `DS4_GEMMA4_EXACT_PREFILL=1` restores
the one-row path, byte-identical across chunks 1–22. The tensor-core
attention measures 1.4e-3 max error against the reference on synthetic
cases and relL2 4e-4 against the tile kernel on the model.

**12 GiB cards.** Without pageable memory access, the engine copies the
trunk and embedding to the device (6.71 GiB for hVQ, 9.37 GiB for R13+8). Three opt-in
placements trade VRAM for speed: `DS4_GEMMA4_MOE_CACHE_MIB=N` keeps the
experts host-cold and fills an N MiB slot pool from the page cache as the
router asks. On x86-64 AVX2, `DS4_GEMMA4_MOE_MISS=cpu` computes a decode miss
on the host. GB10 uses the default eviction policy. `DS4_GEMMA4_MOE_CPU_LAYERS=N` and `DS4_GEMMA4_CPU_MOE=1`
run the first N or all layers' experts on an x86-64 AVX2 host
(`cuda/gemma4_cpu_moe.cuh`). `--ssd-streaming` streams expert records from
the artifact through the same slot pool. A wide prefill keeps its grouped
arithmetic when the pool stages only one row at a time. Decode and verify
forwards up to eight rows can use persistent MoE. [Eight-slot comparison](../evidence/campaigns/2026-12/gemma4-hvq-review.md#eight-slot-expert-cache)

## Output protocol

The chat template is the official one the trunk part carries under
`tokenizer.chat_template` (the checkpoint's `chat_template.jinja` plus one
trailing blank line), rendered by the shared Jinja engine; Gemma has no
imperative renderer. `tests/fixtures/gemma4/server-vectors.json` holds the
reference renders it must reproduce. Reasoning is the
`<|channel>thought\n … <channel|>` channel, which the template opens only
when thinking is requested: a request thinks when it asks (any
`reasoning_effort` but `none`, or Anthropic `thinking`), and an omitted
effort does not. All three stream protocols keep a template-form thought
channel out of `content`, including when a tool turn opens it after visible
text. A header naming another channel is dropped. Tool calls are
`<|tool_call>call:NAME{args}<tool_call|>`
with the template's argument syntax (bare keys, `<|"|>`-quoted strings);
`crates/ds4-server/src/tools/gemma4.rs` turns them into JSON arguments. A
call that does not parse is returned as text: the shared malformed-call
retry writes DeepSeek markup, so Gemma skips it. `<turn|>`, `<eos>` and
`<|tool_response>` stop a reply (`generation_config.json` `eos_token_id`
[1, 106, 50]), and requests that omit sampling take its temperature 1.0,
top-k 64 and top-p 0.95.

The tokenizer is the release's SentencePiece-style BPE (normalizer
`Replace(" " → U+2581)`, byte fallback, no pre-split): `tok/gemma4.rs` merges
as tokenizers' `merge_all` does and prints pieces as UTF-8, so a re-rendered
prompt reproduces its bytes and the disk KV text key matches.

## Serving

The serving surface is the sibling VQ families': persistent banks, partial
prefix reuse, disk KV and session snapshots, qualified by `ds4
--serving-check`, and the drafter on the serial lane, present but not
qualified ([capabilities](../serving/capabilities.md)). The check passes on
GB10 with draft 2 and FP8 full-layer rows, while the caps declaration stays
`present`, so pass `--mtp-mode on`. The native context
default is `max_position_embeddings` = 262,144. Each command is the common
`ds4-server` one; only the model path and the card's limits change.

The check runs 11 declared items at `-c 8192` with
`DS4_GEMMA4_FULL_KV=fp8` and `--mtp-draft 2`: reuse prefix/rewind/continue,
disk, snapshot, banks warm/fork/partial/disk/width and MTP lossless (streams
equal, max accepted 3, max_abs 1.188). On a 12 GiB card the same check
passes six and fails the five bank items on free memory at `max_seq=2`, which
is the card's placement limit, not a capability gap.

The original sampler check compared different verify widths. At a 7,168-token
prompt the greedy stream still matches exactly, but the temperature-0.8 draws
flip between arithmetic variants: the bf16 and E4M3 plain streams already
differ at token 4, E4M3 and bf16 with the Q8_0 dense-down tile 32 pass
(max_abs 8.75e-1 and 6.875e-1), E4M3 with Q4 decode passes (max_abs 0), and
the default E4M3 and bf16 lanes and a 6,000-byte prompt each report one
flipped id. The current gate checks the greedy and seeded target draws and
the spent RNG at the actual offered width. It also checks the next frontier
against a live fork after a cut inside an accepted block.
[GB10 integration results](../evidence/campaigns/2026-12/gemma4-hvq-review.md)

GB10, native context, the chunk the sweep below measured:

```bash
./ds4-server --cuda -m gemma-4-26b-a4b-hvq-gguf --native-chunk 2048
```

The same with disk KV and the serial drafter. Leave `--max-seqs` on auto. An
explicit `--max-seqs 1` selects a continuous bank and is refused with
`--mtp-mode on`.

```bash
./ds4-server --cuda -m gemma-4-26b-a4b-hvq-gguf --native-chunk 2048 \
  --kv-disk-dir /var/lib/ds4/kv --mtp gemma-4-26b-a4b-hvq-gguf/gemma4-hvq8-mtp.gguf \
  --mtp-mode on --mtp-draft 2
```

A 12 GiB card running R13+8 at 128K uses E4M3 full-layer rows, a 5,856 MiB expert pool
(3,130 of the 3,840 expert records) and the shared session headroom off;
the family keeps its own 384 MiB floor:

```bash
DS4_GEMMA4_FULL_KV=fp8 DS4_GEMMA4_MOE_CACHE_MIB=5856 DS4_SESSION_GRAPH_HEADROOM_MB=0 ./ds4-server --cuda -m gemma-4-26b-a4b-vq-gguf -c 131072
```

Device-resident at 64K, the faster decode where the card has the room:

```bash
DS4_GEMMA4_FULL_KV=fp8 DS4_SESSION_GRAPH_HEADROOM_MB=0 ./ds4-server --cuda -m gemma-4-26b-a4b-vq-gguf -c 65536
```

**Memory.** On a 12 GiB RTX 4070 SUPER the pool arm peaks at 10,916 MiB of
12,282. The resident arm booted with 10.12 GiB in use and 11.45 GiB with the
session graph (833 MiB free); 32,768 and 49,152 used 11.11 and 11.28 GiB,
98,304 is refused by the plan, and with a desktop compositor resident the
65,536 arm is refused at boot (94.2 MiB short). The plan
prices the weights, the slot pool, the KV and the graph workspace; the
engine then checks the session graph against the memory actually free and
the server refuses to listen, naming the terms, when it would leave less
than 384 MiB:

```
ds4: Gemma-4 session does not fit: ctx=8192 chunk=4096 need=2.61 GiB
     (KV 1.05 GiB + workspace 1596.5 MiB: activation 594.3 + linear 32.1
     + moe 970.1) + margin 384 MiB > free 2823.75 MiB (deficit 237.1 MiB)
```

**Checklist.** `ds4 --serving-check` on the R13+8 artifact, ctx 2,048,
prompt "Hello" (sm_89, 2026-11-03):

| Category | Item | Declared | Result | Detail |
|---|---|---|---|---|
| reuse | prefix / rewind | qualified | works | kept 21, top-1 17/17, exact |
| reuse | continue | qualified | works | kept 38, top-1 17/17, exact |
| disk / snapshot | session | qualified | works | kept 38, top-1 17/17, exact |
| banks | warm / fork / partial / disk | qualified | works | kept 21, tokens 16/16 |
| banks | width | qualified | works | tokens 16/16 + 16/16 |

With a drafter bound, the checklist runs the MTP gate on greedy and
temperature-0.8 sampling, prefix reuse, snapshot restore and a stop inside
an accepted block. Build `make tests/gemma4_mtp_gate` to run it separately.

## Performance

The current 12 GiB record is the
[2K–16K full-prompt campaign](../benchmarks/gemma4-hvq-4070-16k-2026-11-29/README.md):
three fresh processes per frontier, one process per
frontier, no `--ssd-streaming` flag, a 4 GiB device expert cache, MTP draft 2
and 128 greedy tokens. Decode peaks at **109.6 tok/s at 8K**; the median of
the three run means is **2,440.34 tok/s prefill / 87.88 tok/s decode**, and
prefill reaches 2,787.8 tok/s at 16K.

![Gemma-4 26B A4B hVQ prefill and decode on one RTX 4070 SUPER](../../speed-bench/rtx4070_super_gemma4_hvq_bf16_834d4136_ts.png)

| Frontier | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 2K | 1,797.2 | 97.1 |
| 4K | 2,273.4 | 71.7 |
| 8K | 2,629.2 | 109.6 |
| 12K | 2,752.4 | 84.9 |
| 16K | 2,787.8 | 79.2 |

Every row prefills its whole prompt (`prefill_tokens == ctx_tokens`), so no
frontier reused a prefix. The whole routed expert set fits the card: 2.35 GiB
of resident spans plus the 4 GiB pool is 6.7 GB, and the 8K run logs
1,996,343 cache hits against 3,337 misses, so expert reads are served from the
card rather than per-token host traffic. The 4K decode dip is the verifier's
kept tokens per round on that continuation, not a kernel change; decode rate
tracks draft acceptance and therefore the text. Clocks were unpinned (2,505
MHz median). With `DS4_GEMMA4_FULL_KV=fp8` the server fits 128K on the card:
the full-layer rows fall from 2.89 to 1.65 GiB at that context, the drafter
reads them through the trunk's split FP8 attention, and a 4,096 MiB expert
pool leaves the session its 2.07 GiB at a 1,024-row chunk; the
[128K bench record](../benchmarks/gemma4-hvq-4070-fp8-128k-2026-11-29/README.md)
carries the rates.
The native 262,144-token context is measured on GB10: one process prefills
exactly 262,144 tokens (chunk 2,048, session 6.41 GiB) at 929.37 tok/s and
writes a sharp frontier (argmax -1.594, next -2.969) over the full vocabulary;
[record](../benchmarks/gemma4-hvq-spark-native-262k-2026-11-30/README.md).
A full prompt leaves no room to generate. With 262,135 prompt tokens and
eight output tokens, the integrated GB10 build decoded at 18.12 tok/s
plain and 5.27 tok/s with draft 6. The 12 GiB placement with the drafter
remains unqualified. [Near-window generation](../evidence/campaigns/2026-12/gemma4-hvq-review.md)

```bash
DS4_GEMMA4_VQ_WMMA=1 DS4_GEMMA4_FULL_KV=fp8 DS4_GEMMA4_MOE_CACHE_MIB=4096 DS4_GEMMA4_PREFILL_CHUNK=1024 \
  DS4_GEMMA4_Q8_DOWN_TOK=32 ./ds4-server --cuda -m gemma-4-26b-a4b-hvq-gguf -c 131072 \
  --mtp gemma-4-26b-a4b-hvq-gguf/gemma4-hvq8-mtp.gguf --mtp-mode on --mtp-draft 2
```

### 128K with E4M3 full-layer rows

The [2K–128K campaign](../benchmarks/gemma4-hvq-4070-fp8-128k-2026-11-29/README.md)
runs the lane above through the bench: three fresh processes per
frontier, whole prompts, zero KV reuse, 128 greedy tokens. The median of the
three run means is **2,153.06 prefill / 82.88 decode** tok/s; decode peaks at
**107.9 tok/s at 8K** and reads **58.1 at 128K**, where prefill is 1,668.3.
SM clocks were unpinned (2,775 MHz median).

![Gemma-4 26B A4B hVQ 2K-128K with E4M3 full-layer KV](../../speed-bench/rtx4070_super_gemma4_hvq_fp8_e583f87f_ts.png)

The 4070 SUPER run measured throughput. The [paired GB10 quality
checks](../evidence/campaigns/2026-12/gemma4-hvq-review.md) compare the FP8
target and assistant at fixed teacher positions. The 1,024-row chunk
also costs prefilling against the 2,048-row bf16
lane (8K 2,433.5 against 2,629.2) and is what lets 128K fit beside the same
expert pool. Decode tracks draft acceptance, so 32K (68.4) reads below 64K
(73.9) on its continuation.

### DGX Spark / GB10

With resident hVQ weights, BF16 KV and plain decode, three fresh processes
measured median prefill/decode rates of **1,115.47 / 40.94 tok/s** at 7,168
prompt tokens and **882.13 / 25.61** at 131,072. Each run prefilled the
whole prompt in 2,048-row chunks and generated 128 tokens.
[Paired measurements and numerical controls](../evidence/campaigns/2026-12/gemma4-hvq-review.md)

The contributor's [2K–128K campaign](../benchmarks/gemma4-hvq-spark-128k-2026-11-29/README.md)
used the whole release in unified memory, 2,048-row prefill, WMMA expert
tiles, `DS4_GEMMA4_Q8_DOWN_TOK=32`,
`DS4_GEMMA4_DRAFTER_DEVICE=1`, MTP draft 2, 128 greedy tokens and three
fresh processes per frontier. Decode
peaks at **62.4 tok/s at 8K**; the median of the three run means is **1,540.02
prefill / 44.30 decode** tok/s, with 1,236.9 prefill and 22.9 decode at 128K.
Busy SM clocks held 2,190 MHz under the 300–2,200 MHz policy.

![Gemma-4 26B A4B hVQ prefill and decode on one DGX Spark](../../speed-bench/gb10_spark_gemma4_hvq_bf16_28ff2df3_ts.png)

The bench arm keeps bf16 full-layer raw KV; the server's 128K lane stores
those five layers as E4M3 and returns 1.25 GiB to the expert pool. The Spark
is slower per token than the 4070 for this family (62.4 against 109.6 at 8K);
its advantage is the resident 128K context.

#### DGX Spark, E4M3 full-layer rows

The [Spark FP8 campaign](../benchmarks/gemma4-hvq-spark-fp8-128k-2026-11-29/README.md)
runs the same 2K–128K sweep with E4M3 full-layer rows: **1,354.26 prefill /
44.06 decode** median of run means, peaks of **1,636.0 prefill at 8K** and
**59.9 decode at 4K**, and **799.2 / 21.5 at 128K**. The rows save 1.34 GB at
128K (1.98 against 3.32 GB) and cost prefill against bf16 (128K 1,236.9), so
the Spark serves bf16 rows and E4M3 remains the 12 GiB enabler.

A dedicated 2K–16K campaign on the same binary and knobs reads **1,554.92
prefill / 52.80 decode** median of run means, with peaks of **1,647.5 at 8K**
and **60.6 at 4K**
([record](../benchmarks/gemma4-hvq-spark-fp8-16k-2026-11-30/README.md)). It costs
about 2.7 % prefill against the bf16 2K–16K subset (1,597.99) and its decode
median is within acceptance noise; the 2K–128K record remains the long-range
arm.

![Gemma-4 26B A4B hVQ 2K-128K with E4M3 full-layer KV on one DGX Spark](../../speed-bench/gb10_spark_gemma4_hvq_fp8_e583f87f_ts.png)

The [2K–64K sweep](../../speed-bench/gb10_spark_gemma4_1a8c5199.csv) (server

binary `1a8c5199`, R13+8 parts of the release's byte sizes, 2,048-row
chunks, 128 generated tokens per frontier) ran on a GB10 **outside the clock
policy**: busy SM clocks were 2,437–2,450 MHz, above the 300–2,200 MHz range
every other family's GB10 row is measured in, and the record carries no
power or thermal samples. Its absolute rates are therefore not comparable
with those rows; only ratios measured in one session are.

| Frontier | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 2K | 1,061.5 | 35.7 |
| 8K | 1,077.9 | 34.9 |
| 16K | 1,044.3 | 33.7 |
| 32K | 929.2 | 31.8 |
| 63K | 833.9 | 28.1 |
| mean of 31 frontiers | 957.2 | 31.75 |

Each row prefills the next ~2,048 tokens over the cached prefix. The 65,536
frontier is missing: the byte-estimated prompt landed a few tokens over the
booted context and was refused.

Whole cold prompts through `/v1/chat/completions` (build `8137cb52`, 32
greedy tokens, the response's `timings`): the GB10 with BF16 rows and
2,048-row chunks at 2,398 MHz, again outside the policy; the 4070 SUPER with
the 128K pool arm above (512-row chunks):

| Host | Prompt tokens | TTFT | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| GB10 | 8,725 | 7.95 s | 1,098.5 | 35.2 |
| GB10 | 35,547 | 34.24 s | 1,039.7 | 31.5 |
| GB10 | 63,832 | 65.44 s | 976.9 | 28.0 |
| GB10 | 137,101 | 160.99 s | 853.0 | 22.1 |
| 4070 SUPER | 8,725 | 8.86 s | 989.4 | 36.6 |
| 4070 SUPER | 35,547 | 35.09 s | 1,014.9 | 34.4 |
| 4070 SUPER | 63,832 | 68.19 s | 937.6 | 31.9 |
| 4070 SUPER | 125,666 | 161.79 s | 777.7 | 32.9 |

On the 12 GiB card (ctx 8,192–65,536, default chunk, a cold server per
arm, 32 greedy tokens) the device-resident lane decodes 51.8–54.8 tok/s and
prefills a 31,909-token prompt in 26.4 s; a 4 GiB slot pool with host misses
decodes 26.9–28.5 tok/s, and the all-CPU expert lane 17–19 on a host shared
with other jobs
([R8 and R9](../evidence/campaigns/2026-11/gemma4-vq-optimization-2026-11-05.md#r8-expert-placement-on-a-12-gib-card)).

The dense-down Q8_0 twin (`cuda/gemma4_q8_down.cuh` with the tile in
`cuda/gemma4_q8_down_kernel.cuh`) removes the shared entry's runtime 32-wide
dot test and selects the dp4a sequence at compile time; 2,112 is 66 whole
Q8_0 blocks. The tile-4 path is checked bit-for-bit by
`tests/gemma4_q8_down_gate.cu` in `make gate-gemma4`. The
[4070 SUPER full-prompt record](../../speed-bench/rtx4070_super_gemma4_hvq_72e0a0fc.meta.txt)
(two fresh passes, 2K–64K, one process per request) measures 2,635.61 tok/s
prefill and 42.61 tok/s decode at tile 32, the opt-in fast setting: 8K
2,676.7 and 64K 2,480.2. Tile 4, the branch default, measured 2,515.6 at 8K
against 1,942.9 for the shared kernel in the same session. Tile 32 moved the
8K frontier by rel-RMS 0.10 and flipped its argmax. It stays opt-in.
The [integration comparison](../evidence/campaigns/2026-12/gemma4-hvq-review.md)
records its teacher-forced NLL and top-1 agreement. The GB10 sweep on the
same code is
[speed-bench/gb10_spark_gemma4_hvq_16ecf327.meta.txt](../../speed-bench/gb10_spark_gemma4_hvq_16ecf327.meta.txt):
median prefill 1,223.36 tok/s against 1,056.59 before the twin (+15.8%),
8K 1,433.7 and 64K 1,029.8, decode 25.69.

The 4070 SUPER draft-2 run used multi-row split attention (rows 2–8),
multi-row persistent MoE, a fused vocabulary head and argmax, a device-side
drafter token chain and `DS4_GEMMA4_DRAFTER_DEVICE=1`.
A 24-token greedy check at ctx 8,192 is
identical with `DS4_GEMMA4_DRAFTER_DEVICE` off and on (peak 5,270 against
5,864 MiB). On the 8K raw prompt with the 4.3 GB
pool and tile 32, plain decode measures 63.47 tok/s and draft 2 109.20
(2.72 kept tokens per round); draft 6 is 82.50. Draft 2 measures 92.78 at
2K and 88.65 at 16K, where plain decode is 61.39. The multi-row kernels are
covered by `tests/gemma4_moe_persist.cu` and `tests/gemma4_q4_decode.cu`
(rows 3 against three one-row passes, bit-identical) and by the rows3
attention primitives. The Q4_K decode stays opt-in: its arithmetic lowers
the 8K acceptance from 2.72 to 2.42 kept tokens and costs 13 percent. The
clocks were not pinned and this is one prompt on one card, so it is not
GB10 adoption evidence.

A direct `mma.sync` prefill variant, staging the layer's 64 KiB main book in
shared memory and decoding into `ldmatrix` fragments, was measured and left
out. With the gain folded into each decoded weight it is bit-identical to
WMMA: 1,199.8 against 1,178.5 tok/s at 8K chunk 512 on GB10 (+1.8%), parity
at chunk 2,048, and two matched 4070 SUPER passes between -0.5 and +2.2
percent. The faster epilogue-gain form moved the 8K logits by rel-RMS 0.146
against the 0.044 chunk-size floor and changed the greedy stream, so it needs
a family quality gate. Direct WMMA remains opt-in after the
[GB10 numerical comparison](../evidence/campaigns/2026-12/gemma4-hvq-review.md).

## Quality

The reference gate on the GB10 compared post-softcap full-vocabulary
distributions at the last position against transformers `cc1451df` (F32
reference, same ids, thinking off):

| Probe | ids | Reference argmax | Port argmax | Cosine | KL ref‖port | Top-10 |
|---|---:|---:|---:|---:|---:|---|
| A short, R13+8 | 28 | 818 | 818 | 0.9906 | 0.000548 | — |
| B long, R13+8 | 1,243 | 1509 | 1509 | 0.9901 | 0.419508 | — |
| A short, 13-bit | 28 | 818 | 818 | 0.9879 | 0.002371 | 6/10 |
| B long, 13-bit | 1,243 | 1509 | 1509 | 0.9873 | 0.003730 | 8/10 |
| C window edge, 13-bit | 1,024 | 1509 | 1509 | 0.9801 | 0.00038 | 8/10 |
| D first eviction, 13-bit | 1,025 | 1509 | 1509 | 0.9800 | 0.00038 | 8/10 |

B's R13+8 KL comes from one token's 0.6-nat deficit at the sampled position.
The hVQ integration also compares [paired teacher-forced loss and
full-vocabulary frontiers](../evidence/campaigns/2026-12/gemma4-hvq-review.md).
The tensor-core attention keeps the eight design greedy
tokens of the 256-token gate prompt (KL against the tile kernel 8.6e-5 on
BF16 rows, 1.7e-3 on E4M3 rows) and diverges on a longer prompt at a near
tie (frontier KL 0.026 at 256 tokens, 0.10 at 2,048), routing propagation
through 30 MoE layers.

## Diagnostic switches

Kernel paths the family enables by default; `=0` restores the reference
path the gates compare against:

| Variable | `=0` restores |
|---|---|
| `DS4_GEMMA4_ATTN_FAST`, `DS4_GEMMA4_ATTN_PREFILL` | the one-warp-per-head oracle attention (decode, prefill) |
| `DS4_GEMMA4_ATTN_MMA` | the tile prefill attention instead of tensor cores |
| `DS4_GEMMA4_ATTN_SPLIT`, `DS4_GEMMA4_ATTN_SPLIT_MMA` | the single-CTA decode attention; the scalar split kernel |
| `DS4_GEMMA4_MOE_PERSIST` | the per-expert decode loop |
| `DS4_GEMMA4_VQ_GEMV`, `DS4_GEMMA4_VQ_PREFILL` | BF16 restore plus cuBLAS for the expert projections |
| `DS4_GEMMA4_ROUTER_DOT`, `DS4_GEMMA4_ROUTER_PAR` | the shared router linear; the serial top-8 scan |
| `DS4_GEMMA4_HEAD_GEMV`, `DS4_GEMMA4_Q8_BATCH`, `DS4_GEMMA4_FUSE_ROPE` | the shared head linear; the shared Q8_0 dispatcher; separate norm and RoPE kernels |
| `DS4_GEMMA4_Q8_DOWN` | the shared dense-down Q8_0 entry instead of the 32-wide twin |

Values and opt-ins:

| Variable | Effect |
|---|---|
| `DS4_GEMMA4_VQ_WMMA=1` | BF16 tensor-core tiles for direct expert prefill. The default uses scalar FMA. See the [paired quality results](../evidence/campaigns/2026-12/gemma4-hvq-review.md). |
| `DS4_GEMMA4_VQ_FP8=1` | opt-in E4M3 tensor-core gate/up for the routed experts (`cuda/gemma4_mma8w.cuh`); unset keeps the BF16 WMMA GLU |
| `DS4_GEMMA4_VQ_FP8_VERIFY=1` | print the layer-0 FP8 GLU's relL2 and max error against the WMMA GLU |
| `DS4_GEMMA4_NO_GRAPH=1` | run every decode and verify step by direct dispatch instead of replaying its captured graph |
| `DS4_GEMMA4_GRAPH_NODE_DUMP=<prefix>` | write each captured graph's node list to `<prefix>.<n>.txt` (diagnostic; off by default) |
| `DS4_GEMMA4_READ_LOGITS=1` | copy the full logits vector to the host after every forward instead of reading the device argmax; also implied by `DS4_GEMMA4_DEBUG=1` |
| `DS4_GEMMA4_PREFILL_CHUNK` | prefill rows per forward, 1–8,192 (default 512; `--native-chunk` sets it) |
| `DS4_GEMMA4_Q8_DOWN_TOK` | dense-down token tile: 4 (default, bit-identical), 8, 16 or 32 (opt-in; reassociates the fp32 sum) |
| `DS4_GEMMA4_EXACT_PREFILL=1` | one-row calls per route, the chunk-exactness gate |
| `DS4_GEMMA4_FULL_KV=fp8` | E4M3 full-layer rows; the drafter reads them through the same split FP8 attention |
| `DS4_GEMMA4_ATTN_SPLIT_SPAN` | keys per split-K CTA, 16–4,096 (default 64) |
| `DS4_GEMMA4_MOE_CACHE_MIB`, `DS4_GEMMA4_MOE_MISS=cpu` | the expert slot pool and its x86-64 AVX2 host-miss policy |
| `DS4_GEMMA4_MOE_CPU_LAYERS`, `DS4_GEMMA4_CPU_MOE=1`, `DS4_GEMMA4_CPU_MOE_THREADS` | host experts for the first N or all layers (AVX2), pool width (default 20) |
| `DS4_GEMMA4_MOE_STAGING_MIB`, `DS4_GEMMA4_MOE_STAGING_PREAD=1`, `DS4_GEMMA4_MOE_STAGING_QUEUED=0`, `DS4_GEMMA4_MOE_WARM=0` | the slot pool's pinned ring (default 256 MiB), its pread source, the blocking fill, no expert warm at open |
| `DS4_GEMMA4_MOE_FUSED=1` | the unadopted fused gate/up kernel |
| `DS4_GEMMA4_Q4_DECODE=1` | the multi-row Gemma Q4_K decode for rows 1–8; opt-in because it lowers the 8K MTP acceptance from 2.72 to 2.42 kept tokens |
| `DS4_GEMMA4_VQ_GEMV_VARIANT`, `DS4_GEMMA4_VQ_GEMV_THREADS` | GEMV mapping (0 auto, 1 warp, 2 block) and width (128, 256, 512) |
| `DS4_GEMMA4_MOE_TRACE=1`, `DS4_GEMMA4_MOE_STAGING_TRACE=1` | routing histogram at exit; the mapping's read rate |
| `DS4_GEMMA4_VQ_VERIFY`, `DS4_GEMMA4_MOE_PERSIST_VERIFY`, `DS4_GEMMA4_Q4_DECODE_VERIFY`, `DS4_GEMMA4_ATTN_CMP` | compare a fast path with its reference in the running model |
| `DS4_GEMMA4_DEBUG=1`, `DS4_GEMMA4_HASH_LAYER=N`, `DS4_GEMMA4_HASH_LAYERS=all` | stage probes and row hashes (each a host readback) |
| `DS4_GEMMA4_DRAFTER_DEVICE=1` | copy the mapped assistant to device memory per MTP graph (0.58 GiB). The default uses the existing map. |

Set diagnostic switches before starting a fresh process.

## Limits and next levers

- hVQ can emit malformed control text. A space in place of the newline
  after `<|channel>thought` can put reasoning in the visible answer.
  A premature `<tool_call|>` inside a function name can leave a turn
  without a structured call. The contribution's 128K trace exhibited
  both. Their frequency relative to the original weights is unmeasured.
  [Trace and replay](../evidence/campaigns/2026-12/gemma4-hvq-review.md#malformed-model-output)
- The drafter is qualified on the 4070 SUPER at 2K–16K: draft 2 beats plain
  decode (8K 109.20 against 63.47 tok/s, 16K 88.65 against 61.39), the MTP
  lossless gate passes (streams equal, max accepted 3, max_abs 0), and the
  verify widths use the multi-row split attention, persistent MoE and head
  kernels. Draft 6 reached 82.50 tok/s at 8K. On GB10 with the mapped
  assistant, draft 2 raised median decode from 40.94 to 61.92 tok/s at
  7,168 tokens and from 25.61 to 28.68 at 131,072. Draft 6 kept one
  token per round on the eight-token near-window run. The exactness
  switch keeps the one-row reference path for
  rows 2–8, so the exact-path byte gate does not cover the batched verify.
- The qualified context is unset. Servers booted at 262,144 and answered
  prompts to 137K (GB10) and 126K (12 GiB card). GB10 completed a full
  262,144-token prefill and generated eight tokens from a 262,135-token
  prompt. The near-window generation test covers one text and leaves
  answer quality at that width open. [Full-window prefill](../benchmarks/gemma4-hvq-spark-native-262k-2026-11-30/README.md) · [Near-window generation](../evidence/campaigns/2026-12/gemma4-hvq-review.md)
- With `DS4_GEMMA4_MOE_CPU_LAYERS` between 1 and 29, or a slot pool, at ctx
  8,192, a 7,555-token prompt was refused as exceeding the context while
  N = 0 and N = 30 accepted it: the session context is right-sized below the
  advertised one on those lanes.
- Disk KV parks the whole cache, sliding rings included (989 MB at 65,536),
  writes it twice (a staged native payload copied into the KVC file, both
  fsynced; 1.10 s per checkpoint), and a request that restored a checkpoint
  stores nothing deeper, so a growing chat restores one turn behind.
- The tokenizer splits every GGUF control and user-defined token, where
  tokenizers splits only the release's 23 added tokens: raw text that spells
  another control token can encode differently.
- The paired hVQ quality fixture covers 32 assistant tokens and 80
  fixed-text positions. Interpreting it as a general capability or
  perplexity benchmark would require a broader evaluation.
