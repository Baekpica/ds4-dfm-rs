# Splitting attention over keys

## Applicability and state

A short append can have too few query rows and KV heads to fill the GPU. Partition each head's visible keys into spans. Keep an unnormalized output, maximum and exponential sum per span. At merge, rescale each numerator and denominator by the exponential of its maximum minus the global maximum, then normalize.

## Prefill and decode

Wide prefill already exposes parallelism across query rows. Use separate dispatch for small appends, verify rows and one-row decode. Estimate work from live visible keys, including windows. Select enough spans to cover the SMs while keeping partial-output storage and the final merge affordable.

## Validated and rejected techniques

In Beam R2, the previous one-key-per-warp walk reached about 25 GB/s. Tiling each KV head into about 48 splits and serving six query heads together raised 8K decode from 21.1 to 25.6 tok/s, and 64K from 11.3 to 21.0. Benchmark span and merge overhead again for another head count or shorter history.

## Numerical constraints and performance bound

Merge order changes the sums. Gemma-4's scalar split synthetic gate had maximum error 6.6e−7, yet the last of 24 greedy tokens flipped near a tie. Use a held-out decode gate. A long split walks approximately its visible KV bytes once before reading/writing partials. Short splits can be limited by launch and merge latency.

## Implementation and evidence

[Gemma partials and merge](../../../cuda/gemma4_attn_split.cuh) · [K2 split fixture](../../../tests/test_k2h_attn.cu) · [Beam R2 at ac00aea0](../../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md) · [Gemma-4 R4](../../evidence/campaigns/2026-11/gemma4-vq-optimization-2026-11-05.md)
