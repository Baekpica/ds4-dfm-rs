# Ling-3.2-flash VQ: format, execution and serving

Ling-3.2-flash VQ (family `Ling31Vq`, variant `Ling32FlashVq`, release
architecture `ling32_vq`) converts
[inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash/tree/e3042e5f03c61d012b1574a0956bb03b16f464fc):
the [Ling-3.1-flash-1019](ling31-flash-vq.md) trunk with image and video
input. The artifact is
[Baekpica/Ling-3.2-flash-VQ-GGUF](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF)
(recipe `ling32-hvq8-all12-q4k-visbf16-embssd-v1`): 12-bit hVQ routed experts
on every MoE layer, a Q4_K body, the BF16 embedding read from SSD by row and
a BF16 CLIP mmproj. This page covers what differs from Ling-3.1; the trunk's
kernels, banks, disk KV and MTP are [that page's](ling31-flash-vq.md).

## Model and format

| Part | Ling-3.2 | Ling-3.1-1019 |
|---|---|---|
| Trunk | 63 KDA + 9 MLA layers, 512 experts top-8, the same shapes and formats | same |
| Routed SwiGLU clamp (limit 10) | layers 64–71 | 65–71 |
| Rotary | M-RoPE `[8, 12, 12]` over the 64 rotary dimensions: frequencies 0–23 alternate height and width, 24–31 carry time; text rows share one position | 1-D |
| Vision | 27-block ViT (1,152 wide, 16-pixel patches, temporal pair, 2×2 merge) and a 4,608 → 4,096 → 4,096 projector, 912,789,536 bytes | none |
| Release | 73 parts: 69 trunk (112,269,871,360 bytes on the device), two MTP (1,673,964,032), the host-read embedding and the `vision` part | 72 |

The host validates every part as Ling-3.1's loader does and selects the
mmproj by its `vision` role; it maps the part for reads while media encodes
and never copies it to the device. The config contract pins the nested
`text_config`, the clamp list, the rotary sections and the vision
geometry ([model.rs](../../crates/ds4-core/src/ling31_vq/model.rs)).

## Media

[media.rs](../../crates/ds4-core/src/ling31_vq/media.rs) follows the pinned
processor: a still up to 8K UHD resizes with Pillow bicubic to at most 4,194,304 pixels
and becomes one frame doubled by the tower; an MP4/MOV video (frames up to
8K UHD, decoded from memory) samples 2 fps, at most
32 frames, OpenCV cubic to the shared pixel budget, and pairs frames, an odd
count repeating the last. Each still and frame pair is one run of
(H/32)(W/32) placeholders (157157 image, 156909 video) and one tower call;
video timestamps are text. On the release converter's vision goldens the
processed patches match exactly (448×448 and 320×640 stills, an 8-frame
video) and so do the expanded prompt ids.

The tower is Ling-3.0-VL's
([ds4_ling3vl_vision.inc](../../ds4_ling3vl_vision.inc)) at width 4,096: a
pair's two frames feed the two Conv3D halves and form one attention segment.
The largest pair (a one-frame clip doubled at 2,304 × 4,096) has 36,864
patches and 9,216 rows; its MLP and QKV rows run in 4,096-patch chunks. The
tower works in the prefill's row buffers and takes its own memory only where a
pair needs more than they hold (0.71 GiB at the largest). Each run carries an
ID of its source, so a prompt that repeats the live media at the same rows
resumes at the common prefix and encodes only the runs after it
([ds4_ling31_session.inc](../../ds4_ling31_session.inc)); native re-checks
that each span is exactly its grid of one placeholder kind.

Media runs on the serial graph. Beside text banks it borrows graph 0's
workspace and adds one bank of rows plus the media reserve
(`ling32_media_bytes`: the largest pair's tower, 16,384 feature rows and the
host's packed frames). Above the native context a text session and that
reserve do not fit together, so a boot past 262,144 serves text only
(`media_text_only`).

## Execution on GB10

Ling-3.1-1019's [execution](ling31-flash-vq.md#execution-on-gb10), with
three prefill changes:

- **Q4_K on E4M3 tensor cores.** q4p's Q4_K prefill projections (KDA and
  MLA, dense FFN and shared-expert gate/up) take per-token E4M3
  activations: an E4M3 byte `0x0q` is `q/512` for every nibble, so a masked
  Q4_K word is the A operand of an FP8 MMA, at twice the FP16 rate. The down
  projections, whose input the fused SwiGLU prepares, stay FP16
  ([cuda/glm_vq_q4f8.cuh](../../cuda/glm_vq_q4f8.cuh),
  [mechanism](../knowledge/kernels/fused-dequant.md)). 2K–64K prefill
  887.5 → 992.3 tok/s.
- **MLA prefill attention.** The last K/V tile prefetches the running heads
  and log-sum-exp into L2, and fully unmasked tiles skip the causal mask
  (bit-identical; 992.3 → 1,006.5).
- **SSD embedding rows.** Each chunk queues `madvise(MADV_WILLNEED)` for all
  its rows before widening them: a cold 2,048-row chunk waited 50–220 ms on
  single page faults, now 5–12 ms (1,006.5 → 1,028.8). Ling-3.1-1019 runs the
  same path.

Decode is Ling-3.1-1019's (18.58 tok/s); see [Performance](#performance)
for what limits it.

## Serving

The surface is Ling-3.1's: banks, partial reuse, disk KV, snapshots and
embedded MTP, qualified by `ds4 --serving-check`
([capabilities](../serving/capabilities.md)). After the trunk loads,
11.60–12.02 GiB are free on the 121.6 GiB reference host, by boot. Fits keep
the floor plus a 1 GiB first-request allowance (Ling-3.1: 640 MiB).

Media needs a graph of its own beside a bank lane: one more bank of rows,
the tower's scratch for the largest pair (1.37 GiB), 16,384 feature rows
and packed frames (0.63 GiB) and the mapped tower (0.85 GiB). At 262,144
not even one bank fits beside that, so the default boot serves text and
media on one serial graph. The boot quote plans banks before the model
opens; the native fit, which also counts the CUDA runtime, refuses them,
and the server prints the serial plan it runs.
The table retains the initial serving measurements with F32 vision
attention. See [Performance](#performance) for the current GB10 timings.

| Command (plus `-m` and the release directory) | What runs | Measured |
|---|---|---|
| default (262,144 context) | serial lane, 4,096-row chunks, exact reuse | a 2,048-pixel document (4,126 tokens) in 23.4 s, a 512 × 384 clip (1,229 tokens) in 4.1 s, the largest pair (a 4,096 × 2,304 frame, 9,253 tokens) in 88.9 s, 9,955 text tokens in 10.7 s; 5.7 GiB free after |
| `--mtp-mode on --mtp-draft 2` | serial lane at 512-row chunks beside the 1.56 GiB MTP block | 1,992 text tokens in 5.3 s, the document in 25.1 s, 9,955 text tokens in 14.5 s |
| `-c 131072` | serial lane: not even one bank fits beside the media graph | 11.87 GiB free after load |
| `-c 65536` | two text banks beside the media graph; no checkpoint slot fits, so reuse is exact | 0.20 GiB spare after the fit |
| `-c 32768` | two text banks, three checkpoint slots, partial reuse | 0.89 GiB spare after the fit |
| `-c 65536 --mtp-mode on --mtp-draft 2` | serial lane: with the MTP block no bank fits beside the media graph | 10.45 GiB free after load |
| `-c 1048576` | text only, MTP off | [1M context](#1m-context-yarn) |

### MTP

Two embedded drafts, the Ling-3.1 MTP block. `ling31_mtp_gate` scores the
verify logits and the same tokens prefilled at the verify width against a
one-row decode; the verify's worst per-step KL must stay within that floor's.
On the release's 18 evaluation cases (1,434 tokens: Korean, English and
Chinese chat, code, math, JSON, thinking on and off, tool calls, image and
video wrapper prompts) two drafts emit 2.40 tokens per speculative call;
the worst KL is 0.111 against the floor's 0.149. Top-logit gaps (at most 1.0, the floor's 0.5) are
reported, not gated.

### 1M context (YaRN)

`-c 1048576` selects the upstream recipe: YaRN factor 4 over 262,144 trained
positions, θ 6,000,000, attention factor `1 + 0.1 ln 4` (`mscale` 1,
`mscale_all_dim` 0), applied to the M-RoPE frequencies. One 1M session holds
5.63 GiB of FP8 latent rows and 276 MiB of KDA state; it serves text only,
MTP off.

| Floor | Plan | Measured |
|---|---|---|
| 4 GiB (default) | serial lane (the bank's 5 GiB headroom does not fit), 1,024-row chunks at 12.02 GiB free after load, 512 at 11.61 | 1,016,938-token needle found in 7,756.5 s (131 tok/s, 1,024 rows); the next turn reused 1,016,948 tokens in 3.0 s, then an unrelated request was answered; CUDA free memory then read 3.71 GiB. At 512 rows a 133,765-token needle took 387.5 s (345 tok/s) |
| `--mem-floor-gb 2` | one bank, two checkpoint slots, 4,096-row chunks, 0.60 GiB spare | 1,016,938-token needle found in 4,187.5 s (243 tok/s); the next turn reused 1,016,948 tokens in 3.1 s; CUDA free memory then read 1.82 GiB, under the floor |

The first long 1M request grew 0.92 GiB past its graph, hence the 1 GiB
allowance. Ling-3.1's 640 MiB chose 1,024-row serial chunks: a
332,945-token prompt prefilled in 1,059.5 s, then the next request got 503,
below the floor. SSD embedding rows also sit in the page cache, which GB10
counts against device memory (up to 0.41 GiB here).

## Performance

The December 12 sweep used three fresh processes per mode on GB10 at
`11fcbd0d`. Each frontier appends 2,048 prompt tokens, generates 128
greedy tokens and restores the prefix. [All 32 frontiers and run ranges](../benchmarks/ling32-flash-vq-spark-64k-2026-12-12/README.md)

| Configuration (median of three run means) | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| MTP off, 2K–32K | 1,211.1 | 19.22 |
| MTP off, 2K–64K | 1,089.4 | 19.06 |
| Two embedded MTP drafts, 2K–32K | 1,202.2 | 24.55 |
| Two embedded MTP drafts, 2K–64K | 1,081.7 | 24.66 |

![Ling-3.2 Flash VQ prefill and decode on one DGX Spark](../benchmarks/ling32-flash-vq-spark-64k-2026-12-12/throughput.png)

From an empty session, 64K prefill rose from 1,148.4 to 1,170.6 tok/s.
Four 2K appends through 72K rose from 820.5 to 852.3 tok/s. Both compare
the same binary with all three MLA changes disabled and enabled, MTP off.

On a 16K session, BF16 vision attention cut time to first token from
3.675 to 1.600 s for a warm invoice and 2.758 to 1.719 s for a warm
four-frame clip. On first use, reading the vision weights ahead cut a
256 × 256 image from 2.499 to 1.285 s with a cold page cache. Storage
and cache state affect this result. [Measurements and limits](../evidence/campaigns/2026-12/ling32-long-vision.md)

Ling-3.3's shared kernels came on December 27. At 4K–16K, paired with the
build before them, plain prefill rose from 1,371 to 1,429–1,438 tok/s and
decode from 18.1–19.2 to 19.6; with two drafts decode rose from 22.76 to 24.75.
[Comparison and output checks](../evidence/campaigns/2026-12/ling33-gb10.md#ling-32-on-the-shared-kernels)

The December 9 sweep recorded 1,025.5 / 18.58 tok/s with MTP off and
1,020.8 / 23.49 with two drafts. The follow-up measured each additional change
against its own control. [Original sweep](../benchmarks/ling32-flash-vq-spark-64k-2026-12-09/README.md) · [Follow-up rounds and numerical gates](../evidence/campaigns/2026-12/ling32-followup.md)

The ordinary step reads about 10.64 GB per token, including 7.13 GB of KDA
projections. Measured streaming bandwidth of 241–246 GB/s implies a
43–44 ms weight-read floor. [Initial kernel measurements](../evidence/campaigns/2026-12/ling32-optimization.md)

## Quality

With 10,240-key segments at 64K–72K, four of five first choices matched
the previous path. The control tied at 64K. Four 16-token continuations
changed. Mean KL was 0.01892 against chunk controls of 0.01717 and 0.02234.
NLL rose by 0.00148 nats/token on 195 assistant targets and 0.00535 on
128 corpus targets. Vision attention preserved all 68 teacher-forced
top choices. Both paths missed the 3 → 9 → 3 video transition.
[Fixed histories and controls](../evidence/campaigns/2026-12/ling32-long-vision.md#wider-key-segments)

The December 10 MLA change matched all five next-token choices at 32K–40K.
Mean / maximum frontier KL was 0.00481 / 0.01387. With three long fixed
histories, mean target NLL changed from 0.71503 to 0.71390 nats/token and
192 of 195 top predictions matched. [Chunk controls and generated-sequence differences](../evidence/campaigns/2026-12/ling32-followup.md#longer-mla-key-segments)

- Logit goldens (`ling32_goldens`, the release converter's BF16 forward of the
  packed weights on the same ids and frames): [top-20 overlaps](../benchmarks/ling32-flash-vq-spark-64k-2026-12-12/goldens.json)
  of 17, 18 and 16 and largest gaps of 1.25, 1.4375 and 1.50 logits
  for the text, image and video cases respectively on December 12.
  The engine's own FP8-to-BF16 latent switch moves the text case by up to 2.7.
- Prefill arithmetic is judged against chunk-size noise: 2K–32K frontier KL
  of 1,024- and 512-row chunks against 2,048 rows, 0.0081 and 0.0093 mean
  (top-1 14/16 each).

| Change against the FP16 q4p path | Mean KL | Max KL | Top-1 | Prefill |
|---|---:|---:|---:|---:|
| 1,024-row chunks (noise) | 0.0081 | 0.030 | 14/16 | |
| 512-row chunks (noise) | 0.0093 | 0.062 | 14/16 | |
| E4M3 Q4_K, every projection | 0.0138 | 0.070 | 14/16 | |
| **E4M3 Q4_K, down projections FP16 (adopted)** | 0.0104 | 0.038 | 13/16 | 992.3 |
| E4M3 with a scale per 64 values | 0.0117 | 0.090 | 16/16 | 13% slower kernel |

## Limits

- At 262,144 and 131,072 media leaves no room for a bank lane (see
  [Serving](#serving)).
- GB10 uses [BF16 tensor-core attention](../evidence/campaigns/2026-12/ling32-long-vision.md#tensor-core-vision-attention)
  for each complete frame pair. Attention work grows quadratically with
  patch count. The original 88.9 s largest-pair run used F32 attention.
- Latent rows are FP8 at every context; the release card's NVFP4 layout for
  1M is not implemented. Above 262,144 the server serves text with MTP off.

## Diagnostic switches

Ling-3.1's [switches](ling31-flash-vq.md#diagnostic-switches) apply, plus:

| Variable | Effect |
|---|---|
| `DS4_LING31_Q4F8=0` | FP16 q4p for Ling-3.2's dense prefill projections (arch-specific builds; others always FP16) |
| `DS4_LING32_MLA_SEGMENT=0` | Limit an expanded MLA key segment to the query chunk size |
| `DS4_LING32_SHARED_ROPE=0` | Replicate rotary keys per head in [expanded prefill](../evidence/campaigns/2026-12/ling32-long-vision.md#shared-rotary-keys) |
| `DS4_LING32_FLAT_K=0` | Use strided batches for [K expansion](../evidence/campaigns/2026-12/ling32-long-vision.md#single-k-projection) |
| `DS4_LING32_WIDE_K=0` | Keep the [full-key segment budget](../evidence/campaigns/2026-12/ling32-long-vision.md#wider-key-segments) with compact keys |
| `DS4_LING32_VIT_FLASH=0` | Restore F32 [vision attention](../evidence/campaigns/2026-12/ling32-long-vision.md#tensor-core-vision-attention) on GB10 |
| `DS4_LING32_VIT_FUSED=0` | A pass per step in the [vision tower](../evidence/campaigns/2026-12/ling33-gb10.md#images) |
| `DS4_LING32_VIT_PREFETCH=0` | Leave the tower's page faults to the GPU ([before each block](../evidence/campaigns/2026-12/ling33-gb10.md#images)) |
| `DS4_LING33_FOLD=0`, `DS4_LING33_Q4_ROWS=0` | Separate residual passes; the earlier one- to eight-row Q4_K kernels |
| `DS4_LING32_GROUP_ROUTER=0` | Use the serial expert-group selection |
| `DS4_LING32_Q4_VERIFY=0` | Use the original Q4_K verification tile and shared-memory allocation |
