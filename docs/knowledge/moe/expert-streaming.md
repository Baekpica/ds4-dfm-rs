# SSD-backed expert weights

## Applicability and state

Use this when the fixed weights, active banks and workspace fit but all routed weights do not. GLM-5.3 CUDA keeps mandatory spans resident and caches expert gate/up/down triplets in a bounded device pool. Gemma-4 VQ has a separate slot driver. Rust admits the configured workload before sizing an automatic pool. File page cache, transfer staging and device slots have different lifetimes. [Supported families, flags and fitting](../../serving/ssd-streaming.md)

## Prefill and decode

A wide layer touches many experts. Fund two staging groups when possible, process multiple chunks of activations layer by layer, and overlap reading the next layer with GPU work. Narrow appends and single-token decode resolve selected experts. Retain recently used distinct routes in already-funded slots at the last prefill window to reduce first-decode misses. Active attention and recurrence still occupy their own memory.

## Validated and rejected techniques

On the mixed GLM 2K fixture with a 24 GiB expert pool, retaining recent routes moved first decode latency from 1.38–1.46 s to 0.51–0.53 s and decode from 2.14–2.21 to 2.47–2.48 tok/s. With a 10,000-slot pool, copying hot experts after *every* window reduced 8K prefill and made the whole 8K + 64 workload about 0.9% slower. Copy only at the final frontier and include its cost in the comparison. [GLM partial-offload campaign based on d96840cb](../../evidence/campaigns/2026-10/glm53-prefill-2026-10-08.md)

GLM-5.4 hVQ keeps about 96 of 131 GiB of experts resident. What its pool taught:

- **Do not back the pool with `cudaHostAlloc`.** Those pages count as shared memory. `kcompactd` keeps trying to migrate them, and the host stalled until the memory guard ended the run. `cuMemCreate` at `CU_MEM_LOCATION_TYPE_HOST_NUMA` gives 2 MiB pages that stay out of it, reads at 232 instead of 190 GB/s on the GPU, and still takes `O_DIRECT` reads. Allocate in 32 MiB blocks. One that takes 0.1 s instead of 3 ms made the kernel compact memory: rest three times as long, and stop once such blocks add up to 5 s. Stopping at the first one left 25 GiB unused after a build and cost 40% of decode. Lower the shared budget to what the pool reached. Otherwise later K/V rows count on memory the pool never took and ask the same host for it.
- **The GPU's L2 does not hold host memory.** Reading 4 MiB again and again runs at 231 GB/s from either kind of host page and at 1,500–1,640 from device memory. A record that several work items read is copied to device memory first: 8K prefill 306 → 422 tok/s.
- **Add experts in one order.** Resident experts first and streamed ones after makes the sum depend on what the last request left behind. The same prompt then moved a logit by up to 3, and every reuse check compared two different answers. In id order two runs agree bit for bit.
- **Look one layer ahead.** Run the next layer's router on the current hidden rows and request the experts it names. A decoded token waited 42 ms for the SSD instead of 65 (5.4 → 6.1 tok/s). Prompts of 256 and 512 rows took 12–14% less time cold and 17–20% less warm. Two layers ahead gained nothing: the second router costs what it saves.
- **Stream only from the width that visits every absent expert.** From 512 rows, reading all of them once in layer order beats fetching by route on a cold pool, 10.8 against 12.1 s. That read, 62 GB at 6.4 GB/s, is the floor of any shorter prompt too.
- **Decode follows the pool.** With 68 GiB resident instead of 95.5, GLM-5.4 decoded a 2K–64K sweep at 3.8 tok/s instead of 7.1. Price K/V rows, scratch and reserve in lost expert slots. Refilling the pool with the prompt end's favourites after a stream changed nothing (7.02 against 7.08).
- **More 13-bit slots do not help.** The layers GLM-5.4 runs twice hold 42% of the slots. Raising the share cut the prompt's stream by 9% and lost 2% of decode.

[Rounds](../../evidence/campaigns/2026-12/glm54-gb10.md#rounds) · [Pool](../../../ds4_glm54_pool.cuh) · [Family](../../models/glm54-vq.md)

## Numerical constraints and performance bound

Use the logical forward width when dispatching arithmetic for staged experts. An eight-slot Gemma pool split wide prefill into one-row transfers. Selecting the decode kernel at each transfer moved 80-position NLL from 3.934 to 4.330. Keeping prefill arithmetic across the transfers brought it to 3.981 and restored the 96-token frontier. [Dispatch](../../../ds4_gemma4_graph.inc) · [Regression](../../../tests/test_gemma4_mix.py) · [GB10 controls and workload](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

For identical weight bytes and execution width, compare outputs between mapped and padded-cache paths, including eviction and failure cases. The ideal supply time is missed bytes divided by measured storage throughput, plus unhidden I/O latency. Observe logical reads, actual storage bytes, initial file residency and time to first token. A hit in the OS page cache can conceal a cold-file bottleneck. [Verification conditions](../../serving/ssd-streaming.md)

## Implementation and evidence

[Rust admission and sizing](../../../crates/ds4-core/src/ssd.rs) · [GLM native supply](../../../ds4_glm53_stream.inc) · [Effective capacity check](../../../tests/test_glm53_ssd_stats.py) · [Resident index with SSD attention pages](../attention/msa.md)
