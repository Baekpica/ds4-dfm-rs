# Tencent Hy4.1-flash VQ

Hy4.1-flash keeps Hy4-flash's trunk: 42 layers, four residual streams, sparse MLA with IndexPool on twelve layers and a 512-token window on thirty, 512 routed experts per layer with 16 per token, four Engram tables and a SigLIP2 tower. The CUDA hosts run the [Hy4 graph](hy4-flash-mxq.md) on it and replace three parts: the routed experts, stored as a 4-dimensional sign-split hVQ at 5.125 bits a weight; the Engram rows, kept in BF16; and the drafter, DFly2.1. [VQ release](https://huggingface.co/Baekpica/Hy4.1-flash-VQ-GGUF) · [Tencent source at `e0835510`](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff)

## Model and format

| Part | Size | Access |
|---|---:|---|
| `common/body-q8_0-all.gguf`: the trunk without routed experts, Q8_0 dense projections and head, BF16 routers | 6.72 GiB | Resident on the GPU |
| `hVQ/layer-01-experts.gguf` to `layer-41-experts.gguf`: 512 experts each | 88.89 GiB | Resident on the GPU |
| `common/engram/engram-bf16-layer-{01,11,21,31}.bin` | 119.89 GiB | SSD page reads at layers 1, 11, 21 and 31 |
| `common/embed-tokens-bf16.gguf` | 0.69 GiB | Host reads the sampled and prompt rows |
| `common/mmproj-Hy4.1-flash-BF16.gguf` | 0.87 GiB | Host mapping, staged per layer during visual requests |
| `common/dfly21-q8_0.gguf` / `dfly21-bf16.gguf` | 0.91 / 1.59 GiB | One optional `--mtp` file |

Pass the release directory or a body file as the model. `release.json` selects the release by its SHA-256 and names `common/body-q8_0-all.gguf` as the default body. Passing `common/body-q8_0.gguf` runs the alternative that keeps the head and the dense projections in BF16: 2.13 GiB more memory and 2.28 GB more weight per token. The host checks the manifest, the source revision, the body's tensor layout and every expert part's tensor directory and first matrix header. It does not hash the payload: run `sha256sum -c --ignore-missing SHA256SUMS` in the release directory. `hVQ/dense-overlay.gguf` is not served.

An expert part aligns its tensors to 4 KiB. Six books come first, a magnitude book `[4096, 4]` and a residual book `[16, 4]` of E4M3 values for each of gate, up and down. Then follow 1,536 `HSS4` matrices (GGUF type `0x48535334`) in the order expert, then gate, up, down. A matrix is a 128-byte header, one F16 gain per row and 128 columns, one 16-bit word per four weights and one nibble per four weights:

```
W[r, 4j + d] = gain[r, 4j / 128] · (±C[word & 4095][d] + R[nibble][d])      bit 12 + d of the word is the sign of weight d
```

The host binds a layer's matrices as one span, so the kernel finds expert `e`'s gate at `e · 4,546,560` bytes. [Format checks](../../crates/ds4-core/src/hy4/vq.rs)

Engram rows are the checkpoint's 96 BF16 values, 192 bytes each, 21 to a 4 KiB page. The source sets `engram_fp8_embedding` to false, so a row is normalized once from those values. Hy4-flash's rows hold E4M3 codes and a scale.

## Execution on GB10

A layer's routed pairs are grouped by expert and run on the Hy4 FP16 tile kernel at every width, one token included: `HSS4` has no MMQ form. Producer warps look the magnitude word up in a book staged in shared memory as E4M3, flip its four signs with one XOR, convert to FP16, add the residual codeword and multiply with the gain, which carries the 2^6 tile scale. Consumers, the fused SwiGLU and the BF16 down rows are Hy4's. The gate and up tile stages two books (33 KiB) and keeps two tile stages; the down tile keeps three.

In the [original port](../evidence/campaigns/2026-12/hy41-flash-gb10.md), on a layer with skewed routes, 2,048 tokens take 14.8 ms for gate, up and down. One token with fresh experts takes 0.40 ms a layer, 184 GB/s; eight rows reach 255 GB/s. Against the conversion's FP32 expert outputs the relative error is 0.4 %: 0.05 % from FP16 weights and operands, the rest from Hy4's BF16 SwiGLU boundaries.

DFly2.1 proposes up to seven tokens from one forward of `N` rows: the last accepted token and `N − 1` mask tokens. The fusion of the target's hidden row and the token embedding enters rows 0, 1 and 2 through three gates. After the five blocks one head pass gives base logits for all rows. Slot `s` adds a rank-128 correction, `slot_scale[s] · out_proj · down(silu(gate z) ⊙ up z)` with `z = [hidden_norm(H[s]); embed_norm(E(previous))]`, and takes the argmax as the next draft. At configured depth two the Q8_0 drafter scores the normalized hidden row and raw rank-128 correction with its BF16 confidence head. Stop before the first score below 0.30. The target verifies the initiating token and every retained proposal with the request sampler. The BF16 sidecar and other depths keep their full proposed width. [Confidence measurements](../evidence/campaigns/2026-12/hy41-optimization.md#dfly21-confidence)

## Output protocol

The release ships Hy4-flash's tokenizer and a template with two reasoning efforts, `no_think` and `high`. Every enabled effort renders `high`. Thinking, grouped tool calls, images and MP4 video follow the [Hy4 page](hy4-flash-mxq.md). [Reference renders](../../tests/fixtures/hy41/chat-input.json)

## Serving

```sh
model=Hy4.1-flash-VQ-GGUF
./ds4-server --cuda -m "$model" --check-config
./ds4-server --cuda -m "$model" --mtp "$model/common/dfly21-q8_0.gguf" --mtp-mode on --mtp-draft 2 --host 127.0.0.1
```

Context defaults to the source's 1,048,576 tokens. Text banks, prefix reuse, snapshots and disk KV use the common `--max-seqs`, `--prefix-reuse`, `--kv-disk-dir` and `--kv-disk-space` options and Hy4's payloads; a snapshot's identity includes the manifest, the Engram tables, the chat template and the tokenizer configuration.

Visual requests use the serial lane. Once text banks drain, a matching serial graph shares their workspace and keeps its own history. GB10 queues file reads on the first frame and uses tiled attention from 1,024 patches. Consecutive frames with identical decoded pixels share a projection. A retained prefix can skip projection only when it covers all visuals and matches their positions and pixels. The media lane still reports zero cached tokens. [HTTP checks](../evidence/campaigns/2026-12/hy41-optimization.md#http-comparison)

`--mtp` takes one DFly2.1 file and `--mtp-draft` one to seven drafts. Depth two is the measured configuration on GB10. Each extra verify row can add 2.98 GB of expert reads before reuse. The Q8_0 file is 0.68 GiB smaller than BF16 and reproduced the reference's draft slots within 3 %.

The original port fit one native-context history beside the weights. A 1,048,147-token request returned a reference string planted near token 262,274: cold prefill 762.0 tok/s, 20.1 decode tok/s, at least 8.61 GiB available. That run set `DS4_CUDA_NO_Q8_ALIGNED=1`, which drops the 5.76 GiB of aligned Q8 projection copies (plan 118.85 GB against 125.04 GB with them). The throughput records below keep the copies at 64K context. [Original run](../evidence/campaigns/2026-12/hy41-flash-gb10.md)

At 4,096 context `ds4 --serving-check` passed 11 items with the Q8_0 drafter and ten without. The server still reports `mtp_unverified`, qualified context 8,192 and prompt 1,439. [Serving checks](../evidence/campaigns/2026-12/hy41-optimization.md#serving-checks)

## Performance

At the 4,096-row default, 32 full prompts from 2K to 64K averaged **1,347.2 prefill and 21.32 decode tok/s** with Q8_0 DFly2.1. In a separate server run, 320 growing prompts reached 1,048,320 tokens with 319 exact reuse hits. New text in the final 20 requests ran at 832.4 tok/s, up from 620.9 before the [index changes](../knowledge/attention/dsa.md). Minimum host availability was 4.84 GiB with a 4 GiB floor. [Both curves and limits](../benchmarks/hy41-vq-spark-64k-2026-12-26/README.md)

The earlier 2K-cap sweep added 2,048 new tokens at each of 32 frontiers and generated 128 greedy tokens.

| Configuration | Prefill tok/s | Decode tok/s | Tokens per verify |
|---|---:|---:|---:|
| Q8_0 DFly2.1, up to 2 drafts | 1,170.21 | 21.69 | 1.57 |
| Target alone | 1,171.91 | 18.56 | |

A decoded token reads 10.20 GB of weights, which bounds plain decode near 23.5 tok/s at GB10's 240 GB/s. [Graph and receipts](../benchmarks/performance.md#hy41-flash-vq) · [Speed and numerical gates](../evidence/campaigns/2026-12/hy41-optimization.md)

Hy4.1 now defaults to a 4,096-token prefill cap. A 512-token suffix runs immediately in one pass. A 5,000-token suffix takes 4,096 then 904 rows. At 16K this raised cold prefill 8.5%. With shared buffers the extra rows cost 1.09 GiB per workspace. Chunk boundaries can change logits and generated tokens. Use `DS4_HY4_PREFILL_CHUNK=2048` for the previous cap.

The server prices one bank first in auto mode. It can keep a second if memory permits. If reserving a media history would shrink the cap, automatic width and reuse can share one serial history. An explicit bank count or partial reuse takes priority. The planner halves the default down to 512 rows if needed. Check the effective `native_chunk` and `sched_chunk` with `--check-config`. The CLI and benchmark use the standalone cap, bounded by context. Hy4 MXQ stays at 2,048. [Sizing and limits](../evidence/campaigns/2026-12/hy41-optimization.md#chunk-size)

## Quality

The conversion measured this configuration against the original weights in an FP32 forward: top-token agreement 93.1 %, NLL +0.0116 ± 0.0038 over 26 held-out documents. On the same 50,159 positions the original port's teacher-forced NLL was 2.85840, against 2.86214 for that reference and 2.85053 for the original weights. The difference from the reference, −0.0037, is the size of the arithmetic noise the conversion reports (±0.0035). [Reference measurements](https://huggingface.co/Baekpica/Hy4.1-flash-VQ-GGUF#whole-model-measurements) · [Engine measurements](../evidence/campaigns/2026-12/hy41-flash-gb10.md#engine-against-the-reference)

The single-row reduction, adaptive verification widths and large-frame attention can change token choices. The [GB10 checks](../evidence/campaigns/2026-12/hy41-optimization.md) cover 387 teacher positions and 14 visual prompts. The full quality run above predates these changes.

`make tests/hy4_quality` builds the teacher-forcing gate of the [Hy4 page](hy4-flash-mxq.md#reproducing-the-checks); with a DFly2.1 file and a depth it also records the accepted drafts.

## Diagnostic switches

The [Hy4 switches](hy4-flash-mxq.md) apply. `DS4_HY4_FP16_MOE=0` and the MMQ expert switches have no effect on `HSS4` experts.

- `DS4_HY41_Q8_PREFILL=1` keeps aligned Q8 copies for 170 dense prefill matrices. The CUDA server selects this for a local serial history under [memory pressure](../evidence/campaigns/2026-12/hy41-optimization.md#fitting-native-history). Set it to `0` for all 377 or use `DS4_CUDA_NO_Q8_ALIGNED=1` for none.
- `DS4_HY41_INDEX_WALK=0` disables query reuse at 512 or more rows. [GB10](../evidence/campaigns/2026-12/hy41-optimization.md#reuse-indexpool-queries)
- `DS4_HY41_INDEX_INSERT=0` always sorts 1,024 new groups, even when at most 32 can enter the top 511. [GB10](../evidence/campaigns/2026-12/hy41-optimization.md#update-a-short-list-of-winners)
- `DS4_HY41_INDEX_WIDE=0` restores serial slices for one to eight rows from 8,192 groups. [GB10](../evidence/campaigns/2026-12/hy41-optimization.md#select-once-for-decode)
- `DS4_HY41_HSS_FIXED=0` restores runtime HSS4 strides. [Measurements](../evidence/campaigns/2026-12/hy41-optimization.md)
- `DS4_HY41_HSS_PREFETCH=0` disables HSS4 activation lookahead from 64 rows.
- `DS4_HY41_GATE_OUT=0` restores the float intermediate for [Q8 output projections](../knowledge/kernels/fused-dequant.md).
- `DS4_HY41_EMBED_READAHEAD=0` disables Linux page hints for embedding gathers of at least 64 rows.
- `DS4_HY41_HC_ROW=0` restores the single-row warp mix. The [block reduction](../knowledge/kernels/hyper-connections.md) changes F32 rounding.
- `DS4_HY41_NORM=0` disables the single-load RMSNorm at one to four rows.
- `DS4_HY41_HEAD_TILE=0` restores 64-row Q8 K/V tiles on GB10.
- `DS4_HY41_CONFIDENCE=0` restores fixed-width verification with Q8_0 DFly2.1 at depth two.
- `DS4_HY41_VISION_READAHEAD=0` restores per-frame page drops and skips the first projector read ahead.
- `DS4_HY41_VISION_FLASH=0` uses dense attention even for large frames.
- `DS4_HY41_REPEAT_FRAME=0` encodes every video frame.
- `DS4_HY41_MEDIA_REUSE=0` projects visuals before checking the live prefix.

## Limits

- One row of routed experts streams below the DRAM rate (163–184 GB/s). The [direct one-row trial](../evidence/campaigns/2026-12/hy41-optimization.md#single-row-hyper-connections) was slower.
- Depths above three are untuned: verify rows of five and more use cuBLAS for the BF16 projections.
- `common/body-q8_0.gguf` loads but was not measured. `hVQ/dense-overlay.gguf` is not served.
- Linux video input requires FFmpeg and FFprobe with the `fd` input protocol.
