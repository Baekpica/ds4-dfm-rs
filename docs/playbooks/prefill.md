# Diagnose prefill throughput

Measure prompt tokens per second, wall time, and time per chunk on a fixed token stream. Record whether the run prefills the entire prompt or appends to a previous frontier. A 2K append at 64K reads a different history from a cold 64K prefill. Use the [measurement procedure](optimization.md) and [ds4-perf](profiling.md).

| Trace observation | Inspect next |
|---|---|
| GPU gaps coincide with gathers or file reads | [SSD PLE](../knowledge/memory/ssd-ple.md), [SSD Engram](../knowledge/memory/ssd-engram.md), [expert streaming](../knowledge/moe/expert-streaming.md) |
| Routed projections dominate, or small expert groups fall back | [Routing](../knowledge/moe/routing.md), [expert batching](../knowledge/moe/expert-batching.md), [grouped GEMM](../knowledge/moe/grouped-gemm.md), [hVQ](../knowledge/quantization/hvq.md) |
| MMA issue or tile staging dominates | Check [fragment layout](../knowledge/kernels/tensor-core-mma.md) and [bulk-copy size](../knowledge/kernels/tma.md) against the measured shape. |
| Attention time grows with the prefix | Match [MLA](../knowledge/attention/mla.md), [GQA](../knowledge/attention/gqa.md), [QSA](../knowledge/attention/qsa.md), [MSA](../knowledge/attention/msa.md), [DSA](../knowledge/attention/dsa.md) or [HCA](../knowledge/attention/hca.md) to the actual cache and head layout |
| Image or video dominates time to first token | Separate first-use weight reads from [vision attention](../knowledge/multimodal/vision.md) on warm frames. Check [both paths](../evidence/campaigns/2026-12/ling32-long-vision.md#multimodal-input). |
| Time per layer stays flat as the frontier grows | Look for per-row work in [GDN](../knowledge/recurrent/gdn.md), [KDA](../knowledge/recurrent/kda.md), projections and [fused dequantization](../knowledge/kernels/fused-dequant.md) |

For the largest recoverable cost, replay real routing, widths, cache depth and placement in an isolated profile. Compare off/on in matched fresh processes, then measure plain decode and [frontier numerics](numerical-validation.md). Re-profile the retained baseline before choosing another change. The [Qwen 64K campaign](../evidence/campaigns/2026-09/qwen38-long-context-prefill-2026-09-04.md) shows how a trace distinguished SSD waits from recurrent kernel time.
