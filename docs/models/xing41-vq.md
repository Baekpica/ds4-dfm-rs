# Xing4.1-Preview R13+8 hVQ

The Rust CLI and HTTP server open the `xing41_vq` release directory on CUDA. The text model accepts chat messages, tool definitions and tool results through its released tokenizer and Jinja template. The checkpoint specifies 1,048,576 positions. [Release](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-GGUF) · [Measured workloads](../evidence/campaigns/2026-12/xing41-gb10.md)

## Checkpoint contract

The host pins the source revision, config, tokenizer and template. It verifies the local part lengths and SHA-256 digests against `release.json`. The config declares `DeepseekV32ForCausalLM`, 4,096 hidden units, 128 MLA heads, a 1,536-wide query adapter and a 512-wide latent. Each decoder layer has a 64-head, 128-dimensional DSA indexer selecting up to 2,048 positions. Three dense layers precede 42 MoE layers. Each MoE layer uses eight of 256 routed experts and one shared expert. YaRN scales the original 32,768 positions by 32 with `rope_theta=100000`. [Pinned source config](https://huggingface.co/XingChen-AGI/Xing4.1-Preview/blob/0b056837dd19d4348e8d71395b340e7af0236382/config.json)

The official Python helper specifies interleaved trunk RoPE, RMS epsilon `1e-6` at the two low-rank adapters and `1e-5` at the decoder norms. Its router ranks corrected sigmoid scores and weights the selected experts with their original scores, normalizes and applies the factor 2.5. The helper implements dense attention. The checkpoint supplies the extra per-layer indexer tensors and the separate predictor block at layer 45. The runtime catalog follows the source tensor names and dimensions. [Official modeling code](https://huggingface.co/XingChen-AGI/Xing4.1-Preview/blob/0b056837dd19d4348e8d71395b340e7af0236382/modeling_deepseek.py) · [Checkpoint weight map](https://huggingface.co/XingChen-AGI/Xing4.1-Preview/blob/0b056837dd19d4348e8d71395b340e7af0236382/model.safetensors.index.json)

The Rust inventory maps the Q8_0 or Q4_K trunk with its source-precision tensors, layers 03–44 and the BF16 input embedding. An embedded predictor adds the MTP body and layer 45, taking the inventory from 44 target parts and 65,448 tensors to 46 parts and 67,009 tensors. Each expert projection has one GVQ1 13-bit stage, one GVR8 residual stage, eight-wide E4M3FN codewords and a per-output-row gain. The two layer-local codebooks resolve by name, ID and digest. Each trunk contains a separate output head in its body precision.

The Q8_0 and Q4_K releases have separate manifests. Their 45 shared parts contain identical routed experts, embedding and predictor weights. [Q8_0](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-GGUF) · [Q4_K](https://huggingface.co/Baekpica/Xing4.1-Preview-VQ-Q4K-GGUF) On the same 256 next tokens, the weight change moved mean NLL from 2.01426 to 1.94518. The paired SD was 0.75119 and 228 top picks agreed. The Q8_0 chunk control measured 0.45869 and 236 agreements. Each throughput measurement identifies the body it used. [Body digests and numerical comparison](../evidence/campaigns/2026-12/xing41-optimization.md#q4_k-body)

## Serving on Spark

Build the Rust CUDA hosts and point `MODEL` at the complete release directory. The server accepts OpenAI chat completions, including streamed tool calls. The client executes each tool and sends its result in the next request.

```sh
make cuda-spark
./ds4-server --cuda -m "$MODEL" --ctx 256 --max-seqs 1 --mtp-mode on --mtp-draft 1 --port 8000
```

With one serial history, automatic MTP enables the embedded one-token predictor. The throughput sweep sets `--mtp-mode off`.

For two independent text histories, use `--max-seqs 2 --mtp-mode off --prefix-reuse partial`. The banks share forward scratch. Each owns its index, latent cache, token history and logits. Add `--kv-disk-dir` and `--kv-disk-space-mb` to enable persistent session checkpoints. `--check-config` prints the memory quote and effective options. [Common flags](../serving/contract.md) · [Bank and disk gates](../evidence/campaigns/2026-12/xing41-gb10.md#bank-state-and-disk-payloads)

## Cache and predictor

Every layer retains a 132-byte DSA index key per token. A 656-byte MLA row contains 512 E4M3 codes, four F32 scales and 64 BF16 rotary coordinates. The index includes the current position. Before 2,049 positions it selects the whole causal prefix. Thereafter it selects the highest 2,048 scores, resolving cutoff ties by position.

Each layer keeps up to 196,608 latent rows in memory. At larger capacities the runtime reserves a local spill file of `layers × context × 656` bytes per history and fetches selected older rows on demand. Set `DS4_KV_OFFLOAD_DIR` to an existing NVMe directory to choose the live spill location. At the native context the target reserves 28.83 GiB per history. The serial predictor raises this to 29.47 GiB. Persistent checkpoints have their own operator-configured budget. BF16 input embeddings are read by token from the embedding part. [DSA](../knowledge/attention/dsa.md) · [MLA](../knowledge/attention/mla.md) · [Disk KV](../knowledge/memory/disk-kv.md)

A single-bank GB10 request processed 1,048,480 uncached tokens on the Q4_K body with MTP off. The model returned the correct middle code inside the quoted archive sentence and failed the code-only answer check. A 4,096-token control on the same server returned the code alone. [Cold HTTP response and workload](../evidence/campaigns/2026-12/xing41-optimization.md#cold-1m-http)

The published Q8_0 and Q4_K bodies passed the 256-position common checklist at 22 input tokens. Q8_0 also passed at 93. The single-bank 4K HTTP gate covered JSON, SSE, a streamed tool call and its continuation. [Serving gates](../evidence/campaigns/2026-12/xing41-optimization.md#q8-prefix-arithmetic-at-bank-forks)

The embedded predictor proposes one token. At target position `t`, it combines embedding `t` with the final normalized target hidden state at `t − 1` and advances its own KV at position `t − 1`. The target verifies the proposal with the request's sampler. A rejected or cut proposal restores both cache frontiers and the retained hidden state. `tests/xing41_mtp_logits` exports aligned target and predictor vocabulary rows for an exact token-ID input. [Sampling contract](../serving/speculative-sampling.md)

The six-frontier graph compares both weight bodies on one GB10 with MTP off. [Measured throughput](../evidence/campaigns/2026-12/xing41-optimization.md#published-2k64k-throughput)

## Runtime controls

The Rust planner and CUDA allocator default to 4,096 prefill rows, capped by the requested context. The server selects the bank and predictor lanes through the common serving flags. The CUDA diagnostics below isolate operations in a fresh process. [Default chunk measurement](../evidence/campaigns/2026-12/xing41-optimization.md#default-prefill-chunk)

| Variable | Setting and effect |
|---|---|
| `DS4_XING41_PREFILL_CHUNK` | Request 1–8,192 rows per append. |
| `DS4_XING41_BATCH` | The planner enables the target bank lane for an admitted multi-sequence request. |
| `DS4_XING41_BATCH_LINEAR` | Set to 0 to use row-wise index projection and router kernels. |
| `DS4_XING41_PREFILL_Q8` | Set to 0 to disable shared quantized MMQ and MMVQ prefill inputs on their fallback path. |
| `DS4_XING41_Q4P` | Set to 0 to send wide Q4_K projections through MMQ. |
| `DS4_XING41_Q4P_KV` | Set to 0 to use MMQ for the 576-output Q4_K KV projection at prefill widths of 768 or more. |
| `DS4_XING41_EXPERT_MMA` | Set to 0 to disable grouped routed experts in prefill. |
| `DS4_XING41_MLA_NARROW` | Set to 0 to restore batched MLA for short Q8_0 appends. |
| `DS4_XING41_MLA` | Set to 0 to run attention row by row in prefill. |
| `DS4_XING41_DENSE_PREFIX` | Set to 0 to disable shared per-head K/V expansion for short prefixes. |
| `DS4_XING41_MASKED_PREFIX` | Set to 0 to disable the selected-key bitmap for wide prefixes through 4K. |
| `DS4_XING41_FA8` | Set to 0 to use the BF16 sparse attention tile. |
| `DS4_XING41_FA8_COMMON` | Set to 0 to read each canonical latent row at its four original scales. |
| `DS4_XING41_INDEX4` | Set to 0 to score all long-prefix keys in FP8. The default screens eligible spans from 45,056 keys in NVFP4 and rescores the best 4,096 in FP8. |
| `DS4_XING41_SPLIT_Q` | Set to 0 to restore the separate BF16 conversion after the wide Q4_K query projection. |
| `DS4_XING41_S8_OUTPUT` | Set to 0 to run wide Q4_K attention output projections through the prepared FP16 path. |
| `DS4_XING41_SPILL_BATCH` | Set to 0 to restore row-wise prefill at hot-ring wrap. |
| `DS4_XING41_MLA_EXPAND` | Set to 0 to gather packed rows directly in BF16 sparse attention. |
| `DS4_XING41_PREFILL_PHASES` | Set to 0 to recompute rotary angles in each consumer. |
| `DS4_XING41_EMBED_PREFETCH` | Set to 0 to disable readahead for wide gathers of mapped embedding rows. |
| `DS4_XING41_DECODE_ABSORB` | Set to 0 to disable the sliced Q4_K key/value projections in decode. |
| `DS4_XING41_DECODE_MLA` | Set to 0 to disable the indexed MLA tile for eligible decode and verify rows. |
| `DS4_XING41_DECODE_EXPERT` | Set to 0 to run individual routed projection kernels in decode. |
| `DS4_XING41_DECODE_Q8` | Set to 0 to run scalar quantized projections in decode. |
| `DS4_XING41_TRACE_CACHE` | Set to 1 to print native cache diagnostics to stderr. |
| `DS4_XING41_VERIFY_MTP` | Set to 1 to map the predictor for the aligned-logit diagnostic. |
