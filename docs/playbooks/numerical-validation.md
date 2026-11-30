# Validate numerical changes

| Change | Isolated check | Whole-model comparison |
|---|---|---|
| Scheduling, copies, packing the same values | Check inputs, layout and output for the exact changed shape. Compare bytes when the arithmetic stays identical. | Verify committed state and frontier outputs, including any snapshot, restore or ring transition touched. |
| Reduction order, projection grouping, different accumulation | Compare the kernel against F32/F64 or a trusted implementation, including tails and production routes. | Measure the baseline's own variability at the same width and frontier. Compare logit distance, KL and top-1, then paired teacher-forced NLL over representative assistant tokens. |
| Cache or weight quantization | Verify the codec, scales, rounding and row readback. For a candidate cache format, try quantize/dequantize in the old layout first. | Compare at long frontiers and across repeated decode. Include quality-sensitive prompts and reuse, with an accepted configuration or arithmetic switch on this host as the noise reference. |

Pin the artifact and input tokens, align teacher positions and keep raw paired results. A fixed threshold from another model or context cannot establish the noise floor for this one. Separate sampler randomness and near-tie route changes from wrong positions, corrupt state or an aliased buffer. [Change classes and fixtures](optimization.md) · [Mixed-quant tensor roles](../knowledge/quantization/mixed-quant.md) · [iVQ fitting](../knowledge/quantization/ivq.md) · [Calibration](../knowledge/quantization/calibration.md)

For drafts, replay the target at verify width with the same history, sampler and cut, then test the restored or committed prefix in a continuation. Inspect both kept tokens and cache state. Compare throughput on fixed tokens if a candidate changes acceptance. [Sampling contract](../serving/speculative-sampling.md) · [Decode](decode.md)

Examples include the [ERNIE teacher and chunk reference](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md), [KDA Q4 assessment](../evidence/experiments/glm53-vq-kda-q4-2026-10-16.md), and [matched VQ/iVQ/hVQ evaluation](../evidence/experiments/deepseek41-hvq-evaluation-2026-11-11.md). Each result belongs to the artifact, data and workload in its report.
