# Agnes-3.1-Pro VQ

Agnes-3.1-Pro is [Qwen3.8-Flash-Next's](families.md#qwen-release-scope) architecture with 56 blocks, a hidden size of 2,560, 512 routed experts a block and a native context of 1,000,000 tokens. Blocks 24–31 repeat blocks 20–23 twice. The family is `Qwen4Exp`, the variant `Agnes31ProVq`; the CUDA hosts run it on a graph of its own. [VQ release](https://huggingface.co/Baekpica/Agnes-3.1-Pro-VQ-GGUF) · [Source at `dee00f89`](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro/tree/dee00f89ec797912d6edc350e737b75887aa23d1)

## Model and format

| Part | Size | Access |
|---|---:|---|
| `common/body-q8_0.gguf`: everything but experts and table, Q8_0 matrices, BF16 routers | 6.79 GiB | Resident on the GPU, the embedding read by the host |
| `hVQ/layer-NN-experts.gguf`: 48 parts of 512 experts | 79.32 GiB | Resident on the GPU |
| `common/ple-fp8/`: the n-gram table, 320,001,536 rows of 160 E4M3 bytes | 47.68 GiB | SSD page reads at block 1 |
| `common/mmproj-Agnes-3.1-Pro-BF16.gguf`: vision tower | 0.84 GiB | Host mapping, read by image requests |
| `drafter/Agnes-3.1-Pro-DFlash2-Q8_0.gguf` | 0.71 GiB | Optional `--mtp` file |

Pass `common/body-q8_0.gguf` as the model and keep the directory layout. The host checks the body's tensors, the block-to-part map, the source revision of each part, every tensor's span and every matrix header. It does not hash payloads: run `sha256sum -c --ignore-missing SHA256SUMS` in the release directory. The table is byte for byte that of [Qwen's FP8 sidecar](qwen38-ple-fp8.md).

| Blocks | Attention | State a session |
|---|---|---|
| 42 | Gated DeltaNet: 48 heads, each a 128 × 128 matrix, and four rows of convolution | 132.9 MiB, of any length |
| 14 (3, 7, … 55) | Sparse: 24 query heads over two K/V heads, 512 blocks of four tokens a query | 14.8 KB a token: E4M3 K and V, S8 index keys |

Four residual streams run beside the blocks ([hyper-connections](../knowledge/kernels/hyper-connections.md)). Ten of 512 experts and one shared expert serve a token. Experts are stored in [`HSS4` version 3](https://huggingface.co/Baekpica/Agnes-3.1-Pro-VQ-GGUF/blob/main/FORMAT.md): a 12-bit magnitude codeword with four sign bits and a 6-bit residual codeword for four weights, an F16 gain for 128, 5.625 bits a weight.

## Execution on GB10

Loading reorders experts and dense matrices in place for the kernels, so the first load of a process takes a few seconds longer and the model file stays as it was. There is no kernel for the release's own order.

- **Experts.** Records of 128 rows by 128 columns, read front to back, multiplied in S8. A layer takes 11.4 ms for 8,192 rows and 0.14 ms for one. [Expert batching](../knowledge/moe/expert-batching.md)
- **Sparse attention.** One warp owns a query row and a K/V head and multiplies FP16 straight from the E4M3 rows. Index keys are S8, and a score floor keeps most blocks out of memory. [QSA](../knowledge/attention/qsa.md)
- **Gated DeltaNet.** Sixteen tokens a step on the tensor cores. [GDN](../knowledge/recurrent/gdn.md)
- **Hyper-connections.** One visit between two blocks adds, normalizes and projects, 512 tokens at a time, over FP16 streams.
- **N-gram rows.** Read through io_uring, a chunk ahead. [PLE on SSD](../knowledge/memory/ssd-ple.md)

The same graph runs prefill, one token, a draft's rows and the rows of several sessions. [Rounds and rejected variants](../evidence/campaigns/2027-01/agnes31-pro-gb10.md)

## Output protocol

Prompts render through the release's own [Jinja template](../serving/chat-templates.md): Qwen3.8's think span and XML tool calls under Agnes's system text. `reasoning_effort` takes `xhigh` (default; `high` and `max` map to it), `medium`, `low` and `none`. The template repeats the reasoning a client returns. Images are accepted in user messages as base64 PNG or JPEG, at most four a request; video is not supported. [Reference renders](../../tests/fixtures/agnes/chat-input.json)

## Serving

```sh
release=Agnes-3.1-Pro-VQ-GGUF
./ds4-server --cuda -m "$release/common/body-q8_0.gguf" \
  --mtp "$release/drafter/Agnes-3.1-Pro-DFlash2-Q8_0.gguf" \
  --kv-disk-dir ~/.cache/ds4/agnes-kv --host 127.0.0.1
```

Context defaults to 1,000,000 tokens, where one session and the drafter fit; from 262,144 tokens down there are two.

`ds4 --serving-check` passes on the artifact, eleven items with the drafter and ten without: prefixes, rewinds and continuations, disk KV, snapshots, two banks, forks, and the drafter's rows replayed one by one.

- **Reuse.** The recurrent state cannot go back, so a session keeps up to 32 copies of it. The last pass over a prompt leaves one up to sixteen rows before the prompt's end: an identical prompt, a changed last message, a tool result or a re-rendered answer resumes there. [Partial reuse](../knowledge/memory/partial-reuse.md)
- **Disk KV.** A record holds the rows, the state, the prompt's copy and the drafter's window. Without a free bank a stored conversation takes the one a cold turn would evict.
- **Images** run in the same banks as text. A reused prefix is not encoded again.

| First token, 131,072-token context | |
|---|---:|
| Next turn of a 2K / 6K / 12K conversation | 0.18 / 0.31 / 0.20 s |
| The same 12K prompt again | 0.17 s |
| Tool result on 2K | 0.60 s |
| 9K conversation back from disk | 0.5–0.95 s |
| Image of 1024 × 1024 / 2048 × 2048 / 4096 × 4096 | 0.78 / 2.4 / 14.1 s |

### DFlash 2

The checkpoint ships no MTP weights. `--mtp` takes [Dyluhn/Agnes-3.1-Pro-DFlash2](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2) (Apache-2.0), a [DFlash 2](https://inco.ai/blog/dflash2/) drafter fine-tuned on Agnes's answers from [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2). The release carries it converted to GGUF; [`tools/agnes_dflash2.py`](../../tools/agnes_dflash2.py) reproduces the file:

```sh
hf download Dyluhn/Agnes-3.1-Pro-DFlash2 --revision 192efa07c2bf435f97929196131a57e446f7c0c6 --local-dir dflash2
python3 tools/agnes_dflash2.py dflash2 Agnes-3.1-Pro-DFlash2-Q8_0.gguf --revision 192efa07c2bf435f97929196131a57e446f7c0c6
```

Five layers read the target's streams behind blocks 5, 15, 33, 43 and 53 and propose seven tokens in one pass. A proposal is verified while the chance that it and all before it are kept is at least 25 %. Verification samples the target's rows, at any temperature ([sampled speculation](../serving/speculative-sampling.md)). `--mtp-draft` lowers the seven. While two sessions decode at once they run without drafts.

Sixteen chat prompts of 400 tokens: 36.8 tok/s at the model's own temperature, 40.7 greedy, 26.9 without drafts. It costs 0.47 GiB, 0.24 GiB of mapped codebooks and 80 MB a session.

## Performance

One GB10, 32 frontiers from 2K to 64K in one session, 2,048 new tokens and 128 greedy outputs each, medians of three fresh processes:

| | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| DFlash 2 | 2,946.9 | 33.03 |
| No drafter | 2,962.9 | 26.96 |

Whole prompts use passes of 8,192 rows: 120,031 tokens over HTTP take 28 s (4,270 tok/s), 989,684 tokens 251.2 s (3,940 tok/s). Behind the longer one a turn starts after 1.2 s and decodes at 27.4 tok/s. [Conditions](../benchmarks/performance.md#agnes-31-pro-hvq)

## Quality

Teacher-forced NLL of this engine on the release's 26 held-out documents (53,235 tokens): 1.8446. The [release's own measurement](https://huggingface.co/Baekpica/Agnes-3.1-Pro-VQ-GGUF#whole-model-measurements) of the same files in an FP32 forward is 1.8667, and 1.8562 for the original weights. On 176,085 tokens of public text the engine's own graph differs from Qwen's loop over the same weights by −0.0021 ± 0.0007.

Agnes amplifies small differences: top-1 agreement of two correct evaluations is 92–95 %. Judge a change by NLL on enough tokens, not by KL, top-1 or text. Over two public texts of 65,536 tokens FP8 K/V moved the NLL by −0.0010 ± 0.0008 against F32 rows, the whole graph by −0.0055 ± 0.0011.

## Diagnostic switches

| Switch | Effect |
|---|---|
| `DS4_AGNES_GRAPH=0` | Qwen's loop over the same packed weights and FP8 K/V; no drafter |
| `DS4_AGNES_FP8_KV=0` | F32 K/V rows, and with them Qwen's loop: 53 GiB at 1,000,000 tokens |
| `DS4_AGNES_VISION=0` | Qwen's vision tower, all images in one pass |
| `DS4_PLE_IO_URING=0` | 64 blocking readers for the n-gram table, also for Qwen3.8 |
| `DS4_QWEN_PREFILL_CHUNK=N` | Rows of a prefill pass, 8,192 by default |

[Qwen's PLE settings](qwen38-ple-fp8.md) (`DS4_QWEN_PLE_*`) apply.

## Limits

- GB10 only (`make cuda-spark`): the kernels read E4M3 and multiply in formats of SM 121a.
- Two sessions at most, one at 1,000,000 tokens.
- An edit far back in a conversation resumes from the nearest copy of the state, up to 45,056 tokens before it at full context.
- A record of 989K tokens is 15 GB. It is written after the answer. A request right behind that waits for it: 4.8 s to the first token instead of 1.2.
- At most four images a request, and no video.
