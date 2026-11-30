# Tensor Memory Accelerator (TMA) bulk copies

## Applicability and state

Consider asynchronous bulk copies when a CTA consumes a contiguous global-memory tile together. Verify hardware support, alignment, transaction size and shared-memory capacity. Beam's sm_90+ path copies one complete 2,080-byte FP8 KV row to shared memory and tracks completion with an mbarrier.

## Prefill and decode

For long-context decode, serve the eight KV heads of a key split from one block. A three-stage ring overlaps copies with query-key and probability-value MMAs. For prefilling expert rows, evaluate the actual copy size, scatter pattern and available independent work. Small transfers have little payload over which to amortize barriers.

## Validated and rejected techniques

In Beam R3, lane loads had fetched each 32-byte sector twice. At 64K, model-free bandwidth rose from 136 to 229 GB/s and decode improved from 21.0 to 22.3 tok/s. GLM's FP8 expert prefill experiment copied 128-byte rows with TMA and ran 31% slower despite byte-identical results.

## Numerical constraints and performance bound

Check the transferred bytes, barrier phases, last partial tile and lifetime until consumption. When also changing dot instructions or softmax reduction, gate the whole kernel numerically. Beam's achieved DRAM bandwidth approached the 241–246 GB/s measured ceiling. Check L1/shared carveout effects on the following kernels.

## Implementation and evidence

[Beam bulk copy and decode dispatch](../../../ds4_beam_gpu.cuh) · [Quality driver](../../../crates/ds4-cli/examples/beam_quality.rs) · [Beam campaign at b764c296](../../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md) · [GLM small-copy rejection](../../models/glm53-vq.md)
