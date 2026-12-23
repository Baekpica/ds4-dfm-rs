# Mechanism index

Identify what each layer reads and writes, how many rows run together and what
grows with the prefix. Use those properties to select a page. The
[model index](../models/README.md) maps named artifacts back to the same
mechanisms. The [phase guides](../README.md#by-phase) start from an observed cost.

| Inspect the artifact or trace | Mechanisms |
|---|---|
| Query heads per KV head, rotary dimensions, full vs bounded window | [Grouped-query attention](attention/gqa.md) · [Sliding-window attention and RoPE](attention/swa.md) |
| Latent row plus rotary key, head absorption, index representation and selector | [MLA](attention/mla.md) · [DSA](attention/dsa.md) · [MSA](attention/msa.md) · [QSA](attention/qsa.md) |
| Per-head window plus compressed history, grouped output projection | [HCA](attention/hca.md) |
| Fixed-size recurrent state, gates, convolution history and valid rewind points | [GDN](recurrent/gdn.md) · [KDA](recurrent/kda.md) · [Recurrent state management](recurrent/state-management.md) |
| Top-k per token, route skew, rows per expert, residency | [Routing](moe/routing.md) · [Expert batching](moe/expert-batching.md) · [Grouped GEMM](moe/grouped-gemm.md) · [Expert streaming](moe/expert-streaming.md) |
| Tensor types by role, codebook geometry, gain layout and fitting objective | [Mixed quantization](quantization/mixed-quant.md) · [VQ](quantization/vq.md) · [iVQ](quantization/ivq.md) · [hVQ](quantization/hvq.md) · [Calibration](quantization/calibration.md) |
| Weight ownership, KV row width, prefix lifetime, on-disk state | [VMM](memory/vmm.md) · [FP8 KV](memory/fp8-kv.md) · [NVFP4 KV](memory/nvfp4-kv.md) · [Disk KV](memory/disk-kv.md) · [Partial reuse](memory/partial-reuse.md) |
| Sparse lookup tables on storage | [PLE](memory/ssd-ple.md) · [Engram](memory/ssd-engram.md) |
| Operand fragments, conversion, tile copy size, reduction and replay | [Tensor-core MMA](kernels/tensor-core-mma.md) · [Fused dequantization](kernels/fused-dequant.md) · [TMA](kernels/tma.md) · [Split-K](kernels/split-k.md) · [CUDA graphs](kernels/cuda-graphs.md) |
| Several residual streams mixed around each block | [Hyper-connections](kernels/hyper-connections.md) |
| Draft head or sidecar, target taps, accepted state | [MTP](speculation/mtp.md) · [DFlash](speculation/dflash.md) · [DSpark](speculation/dspark.md) |
| Media encoder, placeholder spans, request or output layout | [Vision](multimodal/vision.md) · [Audio](multimodal/audio.md) |

## Prior rejections

| Before trying this | Check the failed shape and the cost |
|---|---|
| TMA for short copies or a deeper pipeline for codebook gathers | [TMA](kernels/tma.md) and the [Beam campaign](../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md) |
| Changing cache precision to fit another bank | [FP8 KV](memory/fp8-kv.md), [NVFP4 KV](memory/nvfp4-kv.md) and the [long-frontier numerical gate](../playbooks/numerical-validation.md) |
| Moving dense KV or routed weights to SSD | Compare the bytes each token actually reads in [expert streaming](moe/expert-streaming.md), [MSA](attention/msa.md) and [disk KV](memory/disk-kv.md) |
| Increasing draft depth after a good short smoke | [DSpark](speculation/dspark.md), [MTP](speculation/mtp.md) and the [fixed-continuation ERNIE measurements](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md#dspark-depth-on-a-fixed-continuation) |

## Updating a mechanism

Record the applicable families and predicates (tensor shape, row count,
dtype, cache layout, architecture), state lifetime and costs in prefill and
decode. Give the dominant byte or FLOP term and the relevant hardware ceiling.
For each adopted or rejected technique, give the measured scope and cost,
the numerical reference, the implementing symbol, the test and a link to the
original evidence. State when a bound is only an estimate, a gate is missing,
or the only evidence is for a related shape. Keep a dated experiment intact
and link it from every affected mechanism. Use the
[GB10 measurements](../hardware/gb10.md) and [field notes](../hardware/field-notes.md)
to locate measured limits and earlier negative results.
