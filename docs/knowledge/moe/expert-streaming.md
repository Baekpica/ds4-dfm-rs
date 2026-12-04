# SSD-backed expert weights

## Applicability and state

Use this when the fixed weights, active banks and workspace fit but all routed weights do not. GLM-5.3 CUDA keeps mandatory spans resident and caches expert gate/up/down triplets in a bounded device pool. Gemma-4 VQ has a separate slot driver. Rust admits the configured workload before sizing an automatic pool. File page cache, transfer staging and device slots have different lifetimes. [Supported families, flags and fitting](../../serving/ssd-streaming.md)

## Prefill and decode

A wide layer touches many experts. Fund two staging groups when possible, process multiple chunks of activations layer by layer, and overlap reading the next layer with GPU work. Narrow appends and single-token decode resolve selected experts. Retain recently used distinct routes in already-funded slots at the last prefill window to reduce first-decode misses. Active attention and recurrence still occupy their own memory.

## Validated and rejected techniques

On the mixed GLM 2K fixture with a 24 GiB expert pool, retaining recent routes moved first decode latency from 1.38–1.46 s to 0.51–0.53 s and decode from 2.14–2.21 to 2.47–2.48 tok/s. With a 10,000-slot pool, copying hot experts after *every* window reduced 8K prefill and made the whole 8K + 64 workload about 0.9% slower. Copy only at the final frontier and include its cost in the comparison. [GLM partial-offload campaign based on d96840cb](../../evidence/campaigns/2026-10/glm53-prefill-2026-10-08.md)

## Numerical constraints and performance bound

Use the logical forward width when dispatching arithmetic for staged experts. An eight-slot Gemma pool split wide prefill into one-row transfers. Selecting the decode kernel at each transfer moved 80-position NLL from 3.934 to 4.330. Keeping prefill arithmetic across the transfers brought it to 3.981 and restored the 96-token frontier. [Dispatch](../../../ds4_gemma4_graph.inc) · [Regression](../../../tests/test_gemma4_mix.py) · [GB10 controls and workload](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

For identical weight bytes and execution width, compare outputs between mapped and padded-cache paths, including eviction and failure cases. The ideal supply time is missed bytes divided by measured storage throughput, plus unhidden I/O latency. Observe logical reads, actual storage bytes, initial file residency and time to first token. A hit in the OS page cache can conceal a cold-file bottleneck. [Verification conditions](../../serving/ssd-streaming.md)

## Implementation and evidence

[Rust admission and sizing](../../../crates/ds4-core/src/ssd.rs) · [GLM native supply](../../../ds4_glm53_stream.inc) · [Effective capacity check](../../../tests/test_glm53_ssd_stats.py) · [Resident index with SSD attention pages](../attention/msa.md)
