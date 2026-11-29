# DwarfStar / ds4-dfm-rs

**DwarfStar** (`ds4`) runs a deliberately limited set of large open-weight
models on local machines. Model loading, chat templates, tool calls, KV reuse
and the HTTP server are built and tested together.

`ds4-dfm-rs` is the independent Rust-host continuation of
[`Baekpica/ds4`](https://github.com/Baekpica/ds4). Rust owns the host and serving
policy; the optimized C/CUDA/Metal backend remains native. The release reference
is the 128 GB NVIDIA DGX Spark / GB10. Support is specific to the
[listed model artifacts](#supported-model-families) and their recorded gates.

[Quick start](#quick-start) · [Models](#supported-model-families) ·
[API](#http-compatibility) · [Documentation](docs/README.md)

## What you can do

<a id="so-what-can-i-do-with-this-software"></a>

- Serve OpenAI Chat, Completions and Responses, or Anthropic Messages.
- Connect agents and tool frameworks over those APIs; the server frames tool
  calls and never executes them.
- Use official [chat templates](docs/chat-templates.md), tool history and REPL turns.
- Keep conversations through persistent banks, prefix reuse and disk checkpoints
  where the model's state contract supports them.
- Use family-specific MTP, drafters and media input within their verified limits.
- Profile prefill and decode with [ds4-perf](docs/ds4-perf.md).

Experimental [MiniMax-H3](docs/minimax-h3/README.md) video/audio generation
uses a separate CUDA CLI and local video API with BF16 safetensors. Its
workload limits and validation are separate from the LLM serving contracts.

## Performance and release evidence

The native paths are tuned for prefill and decode on the reference hardware.
These are recorded examples in **tokens/second**, with different workloads;
the row links explain the artifact, hardware and measurement. Models without
documented whole-model results are omitted.

| Model / artifact | Prefill | Decode | Workload / evidence |
|---|---:|---:|---|
| Qwen3.8 Flash Next Q5, FP8 PLE | 1,323.1 | 28.93 | [2K–64K sweep, MTP 2](docs/performance.md#qwen) |
| Tencent Hy4-flash MXQ | 1,170.10 | 20.97 | [2K–64K incremental, MQ-Q5-Q8, Q8_0 DFly2 depth 2](docs/performance.md#hy4-flash-mxq) |
| Baidu ERNIE 5.5 Flash Preview hVQ | 627.93 | 16.26 | [2K–64K incremental, plain target, six frontiers](docs/performance.md#ernie-55-flash-preview-hvq) |
| Qwen3.8 Uncensored Q5, FP8 PLE | 1,310.8 | 28.96 | [2K–64K sweep, MTP 2](docs/performance.md#qwen-uncensored) |
| Solar Open2 250B MXQ-v1 | 1,095.61 | 17.43 | [8K + 64, plain](docs/performance.md#solar) |
| Motif-3 MQ87-88 | 627.19 | 15.06 | [8K + 64, historical C](docs/performance.md#motif) |
| dots3-note MQ87 | 604.3 | 16.78 | [8K + 64, plain](docs/performance.md#dots3) |
| K2-Horizon MQ87 | 641.94–644.78 | 13.07–13.34 | [8K + 64, two samples](docs/performance.md#k2) |
| K2-Horizon hVQ (13-bit GVQ1 + Q8_0) | 711.9 | 13.96 | [2K–64K sweep, plain; 8K + 64: 1,060.8–1,064.6 / 15.40–15.72](docs/performance.md#k2-horizon-hvq) |
| Gemma-4 26B A4B hVQ (13-bit GVQ1) | 1,223.36 | 25.69 | [2K–64K sweep, plain; RTX 4070 SUPER full prompt: 2,635.6 / 42.6](docs/performance.md#gemma-4-26b-a4b-hvq) |
| Inkling Small MQ85GB | 452.58 | 13.07 | [8K + 64, plain](docs/performance.md#inkling) |
| Step 3.7 Flash MQ83 | 1,194.64 | 22.77 | [2K + 64, MTP 3](docs/performance.md#step) |
| Ling-3.0-flash-VL MQ-Q5 | 1,889 | 24.65 | [8K + 64, plain](docs/performance.md#ling) |
| MiMo-V2.6-Flash-RL mixed quant | 1,217.76 | 24.44 | [8K + 128, plain](docs/performance.md#mimo) |
| MiMo-V2.6-Flash-MOPD mixed quant | 1,206.29 | 24.18 | [8K + 128, plain](docs/performance.md#mimo-mopd) |
| GLM-5.3 Flash Uncensored mixed quant | 137.31 | 14.70 | [8K + 64, raw owner, SSD/MTP off](docs/glm53-uncensored.md#measured-performance) |
| GLM-5.3 Flash VQ R13+8 + Q4_K | 1,101.3 | 30.93 | [2K–64K sweep, MTP 2](docs/performance.md#glm-53-flash-vq) |
| Sage-S2.1-Flash hVQ | 1,230.3 | 32.51 | [2K–64K incremental sweep, gated MTP 3](docs/performance.md#sage-s21-flash-hvq) |
| Ling-3.1-flash VQ v2 + Q4_K/FP8 | 774.1 | 17.70 | [2K–64K sweep, plain; MTP 2 to 32K: 23.58](docs/performance.md#ling-31-flash-vq) |
| Beam-1.0 VQ (12/13-bit GVQ1 + Q4_K) | 830.4 | 15.86 | [2K–64K sweep, plain; DFlash2 on chat: 30.9](docs/performance.md#beam-10-vq) |
| MiniMax-M3.1 Flash VQ (13-bit GVQ1 + R8 + Q4_K) | 1,011.0 | 22.10 | [2K–64K sweep, DSpark 3 gated, 512K session](docs/performance.md#minimax-m31-flash-vq) |
| A.X-K2 VQ (9/10-bit GVQ1 + Q4_K/Q8_0) | 387.4 | 15.25 | [2K–64K sweep, plain](docs/performance.md#ax-k2-vq) |
| MiMo-V2.6-Flash VQ (13-bit GVQ1 + R8 + Q8_0) | 1,294.9 | 23.96 | [2K–64K sweep, plain; MTP 2: 26.35](docs/performance.md#mimo-v26-flash-vq) |
| Inkling-2-Small VQ (12-bit hVQ + Q4_K) | 1,428.9 | 31.53 | [2K–64K sweep, plain](docs/performance.md#inkling-2-small-vq) |
| Naive-N0.5-Flash MQ87 | 518.85 | 18.85 | [8K + 32, plain](docs/performance.md#naive) |
| IQuest-Q1 mixed quant | 132.72 | 6.77 | [8K + 32, cold KV, plain](docs/benchmarks/2026-10-01-iquest-q1-optimization-gb10.md) |
| DeepSeek V4.1 Flash VQ + code GR | 1,039.65 | 38.17 | [2K–64K full-prefill sweep, MTP auto](docs/performance.md#deepseek-v41) |
| Prism Bonsai 2 27B PQ2_0 | 1,023.3 | 17.50–18.00 | [2,140 + 64, RTX 4070 SUPER](docs/performance.md#bonsai) |

![Qwen3.8 Flash Next Q5 paired BF16 and FP8 PLE throughput](docs/qwen38-ple-fp8-base.png)

*Qwen on one DGX Spark. [Results, conditions and raw evidence](docs/performance.md#qwen).*

![DeepSeek V4.1 Flash prefill and decode on one DGX Spark](docs/benchmarks/ds41-spark-64k-2026-10-13/throughput.png)

*DeepSeek-v4.1-Flash on one DGX Spark. [Results, conditions and raw evidence](docs/performance.md#deepseek-v41).*
*DeepSeek V4.1 Flash ported to ds4-dfm-rs by [JLFN](https://github.com/JLFN) ([#80](https://github.com/Baekpica/ds4-dfm-rs/pull/80)), using [YoungAi's VQ model artifacts](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash).*

![GLM-5.3 Flash VQ prefill and decode on one DGX Spark](docs/benchmarks/glm53-vq-spark-64k-19-layers-2026-10-19/throughput.png)

*GLM-5.3-Flash VQ on one DGX Spark. [Results, conditions and raw evidence](docs/performance.md#glm-53-flash-vq).*

The [performance guide](docs/performance.md) collects these references and the
other published curves. The [release ledgers](docs/README.md#release-ledgers)
record qualification separately from throughput.

## Quick start

### Build

The repository pins Rust 1.100.0, `rustfmt` and `clippy` in
[`rust-toolchain.toml`](rust-toolchain.toml). CUDA builds require the local
CUDA toolkit, C/C++ build tools and CMake (ds4-core builds libjpeg-turbo).

```sh
git clone https://github.com/Baekpica/ds4-dfm-rs.git
cd ds4-dfm-rs
make cuda-spark
```

| Target | Backend |
|---|---|
| `make cuda-spark` | DGX Spark / GB10, `sm_121a` |
| `make cuda-generic` | Detected local NVIDIA GPU |
| `make cuda CUDA_ARCH=sm_N` | Explicit CUDA architecture |
| `make` on macOS | Inherited Metal backend |
| `make cpu` | CPU reference and diagnostics |

Production binaries are `ds4`, `ds4-server` and `ds4-bench`, all Rust hosts.
The `*-c` binaries and `ds4-eval` remain C behavior oracles.
The old `*-rs` names are compatibility aliases.

### Run and verify

Models are downloaded separately. Use a [supported artifact](#model-zoo),
provide its template and required sidecars, and pass the first shard with `-m`.
For a named release such as ERNIE 5.5 hVQ, pass the directory containing
`release.json`.
This short text example uses a 2,048-token context; select longer contexts and
additional features from the [family guide](docs/ds4-dfm-model-families.md).

```sh
MODEL=/path/to/supported-model-00001-of-000NN.gguf

./ds4-server --cuda -m "$MODEL" -c 2048 -n 128 \
  --host 127.0.0.1 --port 8000 --model-id local-model --no-update-check
```

Check discovery, runtime state and a real generation:

```sh
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/stats
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","messages":[{"role":"user","content":"Hello"}]}'
```

The four production binaries' `--help` output is the authoritative flag
reference. Use `--check-config` to inspect requested, effective and qualified
settings; see the [serving contract](docs/serving-contract.md#inspect).

<a id="weight-owner-and-worker"></a>
<a id="qwen-yarn-long-contexts"></a>

For shared weights and longer sessions, follow the
[owner/worker launch](docs/serving-contract.md#weight-owner-and-worker),
[Qwen cache and YaRN setup](docs/ds4-dfm-model-families.md#qwen-release-scope)
and [memory guard](docs/host-memory-guard.md).

## Supported hardware and backends

| Backend | Scope |
|---|---|
| NVIDIA DGX Spark / GB10 | Release reference; see each artifact's recorded workload gates. |
| Other NVIDIA CUDA GPUs | Build path retained; qualification requires device-specific checks. Bonsai has recorded RTX 4070 SUPER evidence. |
| macOS Metal | Inherited build and source path; separate live checks required. |
| CPU | Reference and debugging. |

Large models, active KV and workspaces must fit together. Disk KV persists
checkpoints; it does not offload live banks. Inspect ownership and memory before
loading a model, and preserve unrelated servers and resident owners.

## Supported model families

<a id="model-zoo"></a>

The LLM table lists explicit GGUF/VQ layouts and execution paths. It combines
the supported artifacts and Model Zoo. Feature and context limits apply to
the artifact named in each runtime guide. Browse the releases in the
[VQ collection](https://huggingface.co/collections/Baekpica/ds4-vq-for-dgx-spark)
and the [mixed-quant collection](https://huggingface.co/collections/Baekpica/ds4-mxq-for-dgx-spark).

| Model | GGUF architecture | Artifact | Runtime guide / scope |
|---|---|---|---|
| DeepSeek V4 Flash / PRO | `deepseek4` | [antirez GGUF](https://huggingface.co/antirez/deepseek-v4-gguf/tree/main) | Flash live oracle, DeepSeek MTP and DSpark |
| DeepSeek V4.1 Flash | `deepseek4` (V4.1 shape) | [YoungAi VQ GGUF + GR/RB sidecars](https://huggingface.co/wenzhouwu/YoungAi-DeepSeek-V4.1-Flash) + [DeepSeek Engram](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | [Port by JLFN (#80)](https://github.com/Baekpica/ds4-dfm-rs/pull/80); [serial CUDA, embedded MTP and limits](docs/deepseek41-flash.md) |
| DeepSeek V4.1 Flash 1017 | `deepseek4` (V4.1 shape) | [VQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-VQ-GGUF) / [iVQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-iVQ-GGUF) / [hVQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-hVQ-GGUF) | [2K–64K sweep measured on the 1017 hVQ release](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-hVQ-GGUF#speed) |
| DeepSeek V4.1 Flash 1017 UNCENSORED | `deepseek4` (V4.1 shape) | [Baekpica UNCENSORED VQ](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-UNCENSORED-VQ-GGUF) | Release card records a loader check. Artifact-specific Spark serving is unmeasured. |
| Solar Open2 250B | `solar-open2` | [Baekpica mixed quant](https://huggingface.co/Baekpica/Solar-Open2-250B-Mixed-Quant-GGUF) | KDA/GQA state and persistent banks |
| K-EXAONE 236B A23B | `exaone-moe` | [Baekpica mixed quant](https://huggingface.co/Baekpica/K-EXAONE-236B-A23B-Mixed-Quant-GGUF) | LLLG KV; [partial reuse limits](docs/ds4-dfm-model-families.md#partial-prefix-reuse) |
| Motif-3 | `motif3` | [Baekpica mixed quant](https://huggingface.co/Baekpica/Motif-3-Mixed-Quant-GGUF) | Latent KV, SWA rings and persistent banks |
| dots3-note Preview | `dots3note` / `dots3-note` | [Baekpica mixed quant](https://huggingface.co/Baekpica/dots3-note-prev-Mixed-Quant-GGUF) | [Serial default; opt-in banks and MTP](docs/ds4-dfm-model-families.md#dots3-serving) |
| Qwen3.8 Flash Next | `qwen4exp` | [Baekpica Q5 + SSD-PLE](https://huggingface.co/Baekpica/Qwen3.8-Flash-Next-Mixed-Quant-SSD-PLE-GGUF) | [BF16/FP8 PLE, embedded MTP, banks and images](docs/ds4-dfm-model-families.md#qwen-release-scope) |
| Tencent Hy4-flash | `hy_v4_flash` | [Baekpica Q5 and Q5-Q8 + SSD Engram](https://huggingface.co/Baekpica/Hy4-flash-Mixed-Quant-GGUF) | [CUDA, SSD embeddings and Engram, visual inputs and DFly2](docs/hy4-flash-mxq.md) |
| Baidu ERNIE 5.5 Flash Preview | `ernie55_vq` | [Baekpica hVQ R13+8](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF) | [CUDA, HCA/DSA, host-read embedding and DSpark](docs/ernie55-vq.md) |
| Qwen3.8 Flash Next Uncensored | `qwen4exp` | [Baekpica Q5 + SSD-PLE](https://huggingface.co/Baekpica/Qwen3.8-Flash-Next-Uncensored-Mixed-Quant-SSD-PLE-GGUF) | [Separate Base/Uncensored gates](docs/qwen38-ple-fp8.md) |
| Swift1.5-Qwen3.8 Flash Next | `qwen4exp` | [Baekpica Q5 + FP8 SSD-PLE](https://huggingface.co/Baekpica/Swift1.5-Qwen3.8-Flash-Next-Mixed-Quant-GGUF) | [Qwen runtime; bounded serving, throughput unmeasured](docs/ds4-dfm-model-families.md#qwen-derivatives) |
| Darwin-180B-RSI | `qwen4exp` | [Baekpica Q5 + FP8 SSD-PLE](https://huggingface.co/Baekpica/Darwin-180B-RSI-Mixed-Quant-GGUF) | [Rust hosts: 8K two-bank CUDA, MTP, images and disk restore; throughput unmeasured](docs/ds4-dfm-model-families.md#darwin-180b-rsi) |
| ThinkingCap-Qwen3.8 Flash Next | `qwen4exp` | [Baekpica Q5 + FP8 SSD-PLE](https://huggingface.co/Baekpica/ThinkingCap-Qwen3.8-Flash-Next-Mixed-Quant-GGUF) | [Rust hosts: 8K two-bank CUDA, MTP, thinking, images and disk restore; throughput unmeasured](docs/ds4-dfm-model-families.md#thinkingcap-qwen38-flash-next) |
| Prism Bonsai 2 27B | `qwen35` | [Pinned PQ2_0](docs/BONSAI.md) | Serial CUDA text and CPU reference; [limits](docs/BONSAI.md) |
| GLM 5.3 Flash | `glm5-next` | [antirez Q2](https://huggingface.co/antirez/glm-5.3-flash-gguf/blob/main/GLM-5.3-Flash-Q2.gguf) + [vision](https://huggingface.co/antirez/glm-5.3-flash-gguf/blob/main/GLM-5.3-Flash-Vision-Encoder.gguf) | [Historical 2K text/image qualification](docs/ds4-dfm-model-families.md#glm-53-flash-release-scope) |
| GLM 5.3 Flash Uncensored | `glm5-next` | [Baekpica mixed IQ2_XXS/IQ2_XS/Q2_K + BF16 vision](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-Mixed-Quant-GGUF) | [Optional SSD streaming, banks, MTP, native 1M and cached HTTP/image gates](docs/glm53-uncensored.md) |
| GLM 5.3 Flash VQ | `glm5-next` (GVQ1 parts) | [Baekpica VQ experts (R13+8 on 19 layers) + Q4_K nonexperts](https://huggingface.co/Baekpica/GLM-5.3-Flash-VQ-GGUF) | [GVQ1 v2 format, embedded MTP (two drafts) and vision tower, native 1M context, partial reuse and disk KV; 2K–64K measured](docs/glm53-vq.md) |
| GLM 5.3 Flash Uncensored VQ | `glm5-next` (GVQ1 parts) | [Baekpica VQ experts + Q4_K](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-VQ-GGUF) | GVQ1 v2 with R13+8 on 19 layers. [Release-specific speed and quality evidence](https://huggingface.co/Baekpica/GLM-5.3-Flash-Uncensored-VQ-GGUF#speed-and-quality). |
| Sage-S2.1-Flash hVQ | `glm5-next` (GVQ1 parts) | [Baekpica Sage hVQ](https://huggingface.co/Baekpica/Sage-S2.1-Flash-VQ-GGUF) | [Native 1M serving, 900K-token retrieval, Sage template, images, projected video and MTP 3](docs/glm53-vq-optimization-2026-11-18.md#serving-and-memory) |
| Swift1.5-GLM-5.3-Flash hVQ | `glm5-next` (GVQ1 parts) | [Baekpica Swift1.5 hVQ](https://huggingface.co/Baekpica/Swift1.5-GLM-5.3-Flash-VQ-GGUF) | [Native 1M serving with MTP 2, images, OCR, projected video and tool follow-up](docs/glm53-vq-optimization-2026-11-18.md#serving-and-memory) |
| Nex-N2.6 hVQ | `glm5-next` (GVQ1 parts) | [Baekpica Nex hVQ](https://huggingface.co/Baekpica/Nex-N2.6-VQ-GGUF) | [GLM VQ family layout and template](docs/glm53-vq.md#derivatives). Spark execution on this release is unverified. |
| K2-Horizon 375B A23B | `k2-horizon` | [Baekpica MQ87](https://huggingface.co/Baekpica/K2-Horizon-375B-A23B-Mixed-Quant-GGUF) | [32K one bank, IFM tools, no MTP](docs/ds4-dfm-model-families.md#k2-horizon-375b-release-scope) |
| K2-Horizon 375B A23B hVQ | `k2_horizon_vq` (GVQ1 release directory) | [Baekpica 13-bit hVQ experts + Q8_0 nonexperts](https://huggingface.co/Baekpica/K2-Horizon-375B-A23B-hVQ-GGUF) | [NVFP4 K/V; 425,984 tokens in one bank on a 128 GB Spark (the native 524,288 do not fit), IFM tools, partial reuse, disk KV, snapshots and banks, no drafter; 2K–64K measured](docs/k2h-vq.md) |
| Inkling Small | `inkling` | [Baekpica MQ85GB](https://huggingface.co/Baekpica/Inkling-Small-Mixed-Quant-GGUF/tree/main/MQ85GB) + [MTP-BF16](https://huggingface.co/Baekpica/Inkling-Small-GGUF/tree/main/MTP-BF16) | [Serial text/image/audio input](docs/inkling-small.md) |
| Step 3.7 Flash | `step35` | [Baekpica MQ83 + MTP + vision](https://huggingface.co/Baekpica/Step-3.7-Flash-Mixed-Quant-GGUF) | [Opt-in text banks/MTP, disk KV; images serial](docs/step37-serving-2026-09-13.md) |
| Ling-3.0-flash-VL | `bailingmoe3` | [Baekpica MQ-Q5 + BF16 mmproj](https://huggingface.co/Baekpica/Ling-3.0-flash-VL-Mixed-Quant-GGUF) | [Images, persistent banks, disk KV and YaRN](docs/ling3-flash-vl.md) |
| Ling-3.1-flash VQ | `ling31_vq` (GVQ1 release directory) | [Baekpica VQ experts + Q4_K/FP8 nonexperts](https://huggingface.co/Baekpica/Ling-3.1-flash-VQ-GGUF) | [Embedded MTP (two drafts), FP8 latent KV, native 262K in two banks or one MTP bank; 2K–64K measured](docs/ling31-flash-vq.md) |
| Ling-3.1-flash-1019 VQ | `ling31_vq` (GVQ1 release directory) | [Baekpica 1019 all-12-bit VQ](https://huggingface.co/Baekpica/Ling-3.1-flash-1019-VQ-GGUF) | [MTP, serving recipe and measured 2K–64K sweep](https://huggingface.co/Baekpica/Ling-3.1-flash-1019-VQ-GGUF#measured-on-dgx-spark-gb10) |
| Beam-1.0 VQ | `beam_vq` (GVQ1 release directory) | [Baekpica VQ experts + Q4_K nonexperts](https://huggingface.co/Baekpica/Beam-1.0-501B-A23B-VQ-GGUF) | [Harmony output, FP8 full-layer KV, native 1M in one bank, serial DFlash2 drafting; 2K–64K measured](docs/beam-vq.md) |
| MiniMax-M3.1-Flash VQ | `minimax_vq` (GVQ1 release directory) | [Baekpica VQ experts + Q4_K](https://huggingface.co/Baekpica/MiniMax-M3.1-Flash-VQ-GGUF) | [Sparse attention, vision/video tower and DSpark](docs/minimax-vq.md). [GB10 measurements](https://huggingface.co/Baekpica/MiniMax-M3.1-Flash-VQ-GGUF#dgx-spark-performance). |
| A.X-K2 VQ | `axk2_vq` (GVQ1 release directory) | [Baekpica 9/10-bit VQ experts + Q4_K/Q8_0 nonexperts](https://huggingface.co/Baekpica/A.X-K2-VQ-GGUF) | [MLA with the DSA indexer, FP8 latent and key rows, native 262K in one bank, Hermes tools, no drafter; 2K–64K measured](docs/axk2-vq.md) |
| MiMo-V2.6-Flash-RL | `mimo2` | [Baekpica mixed quant](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-Mixed-Quant-GGUF) | [256K two-bank text and serial media; longer-context limits](docs/mimo2-serving-2026-09-25.md) |
| MiMo-V2.6-Flash-MOPD | `mimo2` | [Baekpica mixed quant](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-MOPD-Mixed-Quant-GGUF) | [Own text/performance gates; drafting remains separate](docs/ds4-dfm-model-families.md#mimo-mopd) |
| MiMo-V2.6-Flash VQ (RL, UNCENSORED, MOPD) | `mimo2_vq` (GVQ1 release directory) | [Baekpica RL VQ](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-VQ-GGUF) / [UNCENSORED VQ](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-RL-UNCENSORED-VQ-GGUF) / [MOPD VQ](https://huggingface.co/Baekpica/MiMo-V2.6-Flash-MOPD-VQ-GGUF) experts (R13+8 on 32 layers) + Q8_0 nonexperts | [FP8 full-layer KV, Q8_0 vision/audio, embedded MTP or DFlash, native 1M on the serial lane; 2K–64K measured](docs/mimo2-vq.md) |
| Gemma-4 26B A4B hVQ | `gemma4_vq` (GVQ1 release directory) | [Jlfn R13+8](https://huggingface.co/Jlfn/gemma-4-26b-a4b-vq-gguf) and [13-bit hVQ](https://huggingface.co/Jlfn/gemma-4-26b-a4b-hvq-gguf) experts + Q4_K nonexperts | [Sliding and full GQA, optional FP8 full-layer KV, native 262K, banks, partial reuse and disk KV, opt-in drafter, 12 GiB placement; GB10 2K–64K at 1,223.4 / 25.7 in policy, RTX 4070 SUPER full prompt at 2,635.6 / 42.6 on the opt-in tile](docs/gemma4-vq.md) |
| Inkling-2-Small VQ | `inkling2_vq` (GVQ1 release directory) | [Baekpica 12-bit hVQ experts + Q4_K nonexperts](https://huggingface.co/Baekpica/Inkling-2-Small-VQ-GGUF) | [NVFP4 full-layer K/V, native 1M with K/V past 262K on the SSD, images, partial reuse, disk KV and snapshots, opt-in banks and DSpark drafter; 2K–64K measured](docs/inkling2-vq.md) |
| Naive-N0.5-Flash | `naive_n05_flash` | [Baekpica MQ87](https://huggingface.co/Baekpica/Naive-N0.5-Flash-Mixed-Quant-GGUF) | [Banks, partial reuse and disk KV; draft acceleration unqualified](docs/naive-n05-flash.md) |
| IQuest-Q1 | `iquest_q1` | [Baekpica mixed quant](https://huggingface.co/Baekpica/IQuest-Q1-Mixed-Quant-GGUF) | [Hybrid Q8 KV, banks and embedded MTP; bounded Spark thinking-mode gates](docs/iquest-q1.md) |

<a id="qwen-release-scope"></a>
<a id="glm-53-flash-release-scope"></a>
<a id="k2-horizon-375b-release-scope"></a>

Detailed [Qwen](docs/ds4-dfm-model-families.md#qwen-release-scope),
[GLM](docs/ds4-dfm-model-families.md#glm-53-flash-release-scope) and
[K2](docs/ds4-dfm-model-families.md#k2-horizon-375b-release-scope) artifact and
release scopes live in the [model-family guide](docs/ds4-dfm-model-families.md).
The [generated capabilities](docs/serving-capabilities.md) describe the runtime
plan; dated family gates retain their narrower workload boundaries.

### Video and audio generation

| Model | Format | Artifact | Runtime guide / scope |
|---|---|---|---|
| MiniMax-H3 | BF16 safetensors, FL2VA + Ref2VA | [Official checkpoint at 42ed227](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe) | [Experimental CUDA CLI and local video API](docs/minimax-h3/README.md); text, frame anchors and image/video/audio references |

H3 uses `h3-rs` and `h3-server-rs`. The selected download is **210.3 GB**;
see the [GB10 validation and timings](docs/minimax-h3/validation-2026-10-26.md)
for the tested workloads and their limits. Diffusion generation has its own
frame, resolution and denoise-step contract.

## HTTP compatibility

| Surface | Endpoint |
|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions` |
| OpenAI Completions | `POST /v1/completions` |
| OpenAI Responses | `POST /v1/responses` |
| Anthropic Messages | `POST /v1/messages` |
| Model discovery | `GET /v1/models` |
| Runtime state | `GET /v1/stats`, `GET /metrics` |

Buffered and SSE responses retain each surface's tool, reasoning, finish and
error forms. Native state and serial/continuous/static routing stay
family-specific. The [API matrix](docs/ds4-api-surface-matrix.md) documents
supported fields, media shapes, routing and explicit refusals.

The separate `h3-server-rs` implements MiniMax-H3's [local video API](docs/minimax-h3/local-v1-contract.md):
create, poll and download under `/v1/videos`. Its request body and job lifecycle
are documented in the [H3 operator guide](docs/minimax-h3/api-usage.md).

<a id="compatibility-boundary"></a>

The server is one trust domain and has no authentication or tenant isolation.
Use an authenticating proxy or a separate server per trust domain. See the
[compatibility boundary](docs/ds4-api-surface-matrix.md#compatibility-boundary)
for CLI, HTTP, cache and distributed contracts.

## Architecture

```text
CLI / HTTP → ds4-core → ds4-sys → native CUDA / MMQ / VMM
            Rust host policy      native compute and GPU state
```

Rust owns catalog validation, rendering, admission, scheduling, model/session
lifetime and KV policy. GGUF loading remains mmap-backed; device handles stay
behind the opaque [native bridge](native/bridge/ds4_bridge.h).
See [architecture](docs/rust-migration/ARCHITECTURE.md) and
[FFI rules](docs/rust-migration/FFI_CONTRACT.md).

## Documentation

| Guide | Use it for |
|---|---|
| [Documentation index](docs/README.md) | Find current guides, releases and dated reports |
| [Serving contract](docs/serving-contract.md) | Options, resolved plans, owner/worker and reuse |
| [Model families](docs/ds4-dfm-model-families.md) | Artifacts, media, context and state limits |
| [MiniMax-H3](docs/minimax-h3/README.md) | BF16 video/audio generation, model files, CLI/API and measured limits |
| [DeepSeek V4.1 Flash (ds41)](docs/deepseek41-flash.md) | Artifact, 40-layer shape, serving contract, gates and recorded benchmarks |
| [Chat templates](docs/chat-templates.md) | Official assets and continuation |
| [Performance](docs/performance.md) | Representative results and measurement conditions |
| [Qwen benchmark reference](docs/qwen38-benchmark-reference.md) | Consolidated Qwen limits, protocols, campaign numbers and optimization target |
| [Memory guard](docs/host-memory-guard.md) | Large-model admission and operational limits |
| [Changelog](CHANGELOG.md) | Independent and inherited release history |

<a id="status"></a>

The current repository version is **v0.1.6**. Its release ledger covers
Gemma-4 and Inkling-2 VQ, GLM hVQ derivatives, prefix reuse and the
measured DGX Spark throughput changes since v0.1.5.
[Release ledger and upgrade notes](docs/releases/v0.1.6.md).

Earlier ledgers preserve the Rust baseline, performance workflow, shared
Jinja and serving qualification. Dated reports retain their recorded
build, artifact and workload.

## Contributing

<a id="testing"></a>
<a id="repository-layout"></a>
<a id="design-philosophy"></a>
<a id="how-to-use-this-project"></a>

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).
The contribution guide owns the ordered host-parity checks and native gates;
the [architecture guide](docs/rust-migration/ARCHITECTURE.md) maps the crates.
Family additions need explicit artifact/state contracts. Inference changes
need correctness and measured prefill/decode evidence on the affected path.

## Lineage

<a id="motivations"></a>
<a id="why-this-repository-exists"></a>
<a id="ai-full-disclosure"></a>

```text
antirez/ds4 → Entrpi/ds4 → Baekpica/ds4 (DFM) → Baekpica/ds4-dfm-rs
```

The project follows useful open weights that fit personal and workstation
machines. It keeps model mechanics explicit and adds only the abstractions
shared by proven families. DFM refers to 독자 파운데이션 모델 (독파모).
The split preserves Git ancestry, authorship and the native backend;
[LINEAGE.md](docs/LINEAGE.md) records the exact refs and port policy.

Development uses coding-agent assistance, with humans owning scope, ideas,
testing and debugging. See the [development context](docs/LINEAGE.md#development-context).

## License and acknowledgements

MIT; see [LICENSE](LICENSE). Existing notices are preserved. This project
builds on [antirez/ds4](https://github.com/antirez/ds4),
[Entrpi/ds4](https://github.com/Entrpi/ds4),
[Baekpica/ds4](https://github.com/Baekpica/ds4), and the engineering and
selected kernels of [llama.cpp](https://github.com/ggml-org/llama.cpp) / GGML.
The [MMQ vendor record](cuda/mmq/VENDOR.md) retains the upstream pin and notices.
