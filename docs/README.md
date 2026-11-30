# Documentation

Start from the property you know. A mechanism page explains what transfers
between families. A model contract gives the tensor shapes, defaults and
qualified limits for one artifact. A dated report records what happened on a
particular build, artifact, host and workload.

<a id="current-guides"></a>

| Starting point | Read |
|---|---|
| I know the attention, recurrence, expert, cache or quantization scheme | [Mechanism index](knowledge/README.md), including [rejected techniques](knowledge/README.md#prior-rejections) |
| I know the model | [Model-to-mechanism index](models/README.md), [family contracts](models/families.md) and the [Model Zoo](../README.md#model-zoo) |
| I am porting a model | [Architecture fingerprint and porting sequence](playbooks/model-porting.md) |
| I need to build or run the engine | [Quick start](../README.md#quick-start), [serving options and plans](serving/contract.md), [generated capability matrix](serving/capabilities.md) |
| I need the measurements behind a claim | [Campaigns and experiments](evidence/README.md), [benchmark results](benchmarks/performance.md) and [release ledgers](#release-ledgers) |

## By phase

| Question | Playbook |
|---|---|
| What dominates a prompt append at this frontier? | [Prefill](playbooks/prefill.md) |
| Why is the first streamed token late on a cold or returning request? | [TTFT](playbooks/ttft.md) |
| What is the cost per target token, then per accepted draft token? | [Decode and speculation](playbooks/decode.md) |
| What fits at the requested context and bank count? | [Long context](playbooks/long-context.md) and [host memory guard](serving/host-memory-guard.md) |
| Which measurement distinguishes the candidate paths? | [Profiling with ds4-perf](playbooks/profiling.md), [optimization method](playbooks/optimization.md), [GB10 limits](hardware/gb10.md) |
| How much can the changed arithmetic move the output? | [Numerical validation](playbooks/numerical-validation.md) |

## Architecture and operation

- **Runtime and ownership.** [Architecture and crate map](architecture/runtime.md), [FFI contract](architecture/ffi-contract.md), [native backend and C continuation](architecture/native-backend.md), [lineage](architecture/lineage.md).
- **Serving.** [HTTP API matrix](serving/api.md), [input templates](serving/chat-templates.md), [sampled speculation](serving/speculative-sampling.md), [SSD expert streaming](serving/ssd-streaming.md), [MiniMax-H3 video API](models/minimax-h3/api-usage.md).
- **Conversion.** [Quantization methods and calibration pipeline](knowledge/quantization/calibration.md).
- **Development.** [Agent instructions and knowledge feedback](../AGENTS.md#knowledge-feedback), [contribution checklist](../CONTRIBUTING.md), [hardware field notes](hardware/field-notes.md).
- **Design proposals.** [W2A16 fused-dequant GEMM](architecture/proposals/w2a16-fused-dequant-gemm.md), [DeepSeek port plan](architecture/proposals/deepseek41-port-plan.md), [post-training plan](architecture/proposals/ds41-posttrain-plan.md), [Qwen image input](evidence/experiments/qwen38-image-input-spec.md).

## Recorded evidence

The [evidence index](evidence/README.md) covers dated campaigns, experiments,
migration history and benchmark receipts. For chart protocols and raw sweep
files, use the [speed benchmark guide](../speed-bench/README.md). The
[upstream model card](../MODEL_CARD.md) describes the original model.

## Release ledgers

| Release | Scope |
|---|---|
| [v0.1.6](releases/v0.1.6.md) | Gemma-4 and Inkling-2 VQ, GLM hVQ derivatives, prefix reuse and Spark throughput |
| [v0.1.5](releases/v0.1.5.md) | VQ families and sampled speculation |
| [v0.1.4](releases/v0.1.4.md) | Model support, inference, audit repairs and bounded GB10 smoke |
| [v0.1.3](releases/v0.1.3.md) | Common serving controls, P0–P4 and [K2/GLM gates](releases/v0.1.3-k2-glm-gates.md) |
| [v0.1.2](releases/v0.1.2.md) | Shared Jinja and Inkling checkpoint |
| [v0.1.1](releases/v0.1.1.md) | Performance workflow and FP8 PLE |
| [v0.1.0](releases/v0.1.0.md) | Independent Rust-host production baseline |
