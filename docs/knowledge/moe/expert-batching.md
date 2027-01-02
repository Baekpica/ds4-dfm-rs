# Batching expert assignments across tokens

## Applicability and state

Count token/expert pairs, their histogram and the number of distinct matrices touched. ERNIE routes ten assignments per token across 512 experts in each of its 42 MoE layers. Build a worklist with token rows and inverse slot indices, run batched gate/up/down on the selected weights, then combine in the model's slot order. [ERNIE shapes](../../models/ernie55-vq.md)

## Prefill and decode

Wide prefill amortizes each streamed expert over many rows. For decode or short verify, use a separate schedule that stages the codebooks once per persistent CTA. Let the groups processing different rows advance through expert slots in the same order so weights for common routes meet in L2. Price larger prefill chunks against their added workspace and per-bank ring storage.

## Validated and rejected techniques

On ERNIE's 2,048-token fixture, routed projections accounted for 19.06 of 27.86 s. Batching them on FP8 tensor cores raised prefill from 73.00–73.21 to 206.49–207.37 tok/s. A layer-one replay with real routes and synthetic activations took 9.20 ms vs 117.74 ms. The later 418.82–419.97 tok/s comparison also changed the HCA projection. For decode, persistent CTAs (`c4cde402`) took the experts from 12.9 to 8.94 ms per token. At ERNIE's three DSpark verify rows, 82% of a layer's 30 (row, expert) pairs name distinct experts. Walking each matrix in order instead of interleaving the slots lost the shared rows' L2 meetings: DSpark-2 decode fell 1.4–2.5%. A bit-identical kernel decoding each shared expert once for all its rows then ran 4–5% slower at that sharing: the per-row kernels already meet shared experts in L2 and wait on DRAM latency, so it wins only below two-thirds distinct pairs. Asking L2 for the next task's rows at two and three rows gained 0.5% at DSpark-2; one row, which streams each expert in order, lost 16% in a reproducer. [Shared experts and prefetch](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r4.md) [Verify order and overlap](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md#rejected-rounds) In a separate Step 3.7 verify trial, forcing 32 Q4 assignments onto vector kernels lowered MTP decode from 22.43 to 20.34 tok/s. Small row count alone is insufficient to choose vector dispatch. [ERNIE prefill](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md) · [ERNIE decode](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md) · [Step rejected trial](../../evidence/campaigns/2026-09/step37-optimization-2026-09-13-r2.md)

For Xing’s 256 experts, eight assignments, hidden size 4,096 and expert width 2,048, the same worklist lifted 256-token prefill from 15.83 to 109.43 tok/s. Its SwiGLU has no clamp. A zero clamp erased the entire routed branch. Validate the combined output norm with real weights and compare held-out NLL against a same-host arithmetic control. [Xing comparison](../../evidence/campaigns/2026-12/xing41-gb10.md#routed-r138-prefill)

For one through eight rows, ERNIE reduces ten expert projections
and normalizes the 2,048-channel latent in one CTA per row. Keep
the BF16 round before the sum of squares. Wide tensor batches already
reduce during gather. `ernie_latent_norm` raised GB10 plain decode
0.41% at 64K and 0.36% at 68K. `test_ernie55_routes` checks all
eight widths against the separate operations.
[Expert latent measurements](../../evidence/campaigns/2026-12/ernie55-long-context.md#reduce-and-normalize-the-expert-latent)

Ask L2 for the input rows too. `mw_kernel` prefetches weights but leaves each `cp.async` of an activation row to wait for DRAM, and the products for the copy. One `prefetch.global.L2` per row and 128-byte line, two stages ahead, took 4% off INTELLECT-4's three projections with identical bytes. With that wait gone, running the input channels outermost pays: a step's codewords die with it, so an item holds 128 pairs instead of 64, a crowded expert's weights stream half as often, and products add straight into sums under one scale per row. Together 23.9 → 18.9 ms a layer at 4,096 tokens, +10.6% prefill over 2K–64K. Without the prefetch the same order gained 3%, and earlier trials had called it even. Families on `mw_kernel` (MiniMax, ERNIE 5.5, Xing 4.1, NemoChonk) have not been measured with either. [Round 4](../../evidence/campaigns/2026-12/intellect4-optimization.md#4-experts-by-input-step) · [Kernel](../../../cuda/flash_tiles.cuh) · [Test](../../../tests/test_flash_hvq.cu)

Gate and up take the same input under the same routes. When they also share books, run them as one unit: 64 rows of each, SwiGLU in the epilogue, codes for down as the only output. On INTELLECT-4 that took 17.7 to 15.9 ms a layer at 4,096 tokens and 28.7 to 25.9 at 8,192, from traffic alone: gate's 200 MB of BF16 rows, the second pass over x and up's reread are gone. A scale per row of down's input is known only when an item's last unit ends. Do not give that unit the rescaling: it belongs to the slowest block every time (18.3 ms). Let later units do a slice each. [Round 6](../../evidence/campaigns/2026-12/intellect4-optimization.md#6-gate-and-up-in-one-s8-pass)

The same tiles run GLM-5.4's 12- and 13-bit experts, 6,144 wide and without a residual book, as a second shape. Against `mw_kernel`'s E4M3 items of 64 pairs, 8K prefill rose from 422 to 468 tok/s and KL to the release fell from 0.2264 to 0.2217 over 27,561 held-out tokens. Its activations peak at four times their RMS, so one S8 scale per row costs about 1% noise; check that ratio before choosing one scale. The first version passed `clamp = 0` for an activation without a limit, which silenced every expert. Throughput looked fine; only the held-out KL showed it. `test_glm54_cuda` now calls the launch the engine calls. Keep a few rows off the tiles when the records sit in host memory: three rows verify in 286 ms as three one-row passes and in 407 as a batch, since few rows share an expert (80% of three rows' picks are distinct). [Kernel](../../../cuda/flash_tiles.cuh) · [Test](../../../tests/test_glm54_cuda.cu)

One token's experts wait for DRAM, not for arithmetic, when eight warps an SM keep one block of indices in flight each. Two repairs took INTELLECT-4's three projections from 263 to 236 µs a layer with identical bytes. Copy the codebooks with `cp.async`, all pieces in flight, instead of a loop of loads and stores: 66 KB took 15 µs, a tenth of the kernel, and now take 3. Then keep three blocks ahead in a ring of four, indexed statically: a run-time index sends the ring to local memory. Hand out single products instead of whole rows of six where a block's warps would otherwise finish unevenly. GLM-5.4's eight 12- and 13-bit experts took the same scheme (8.59 → 8.76 tok/s, identical logits). `glmvq_decode_gu` and `glmvq_decode_down` still stage with the loop and keep one block ahead. Xing 4.1 runs them at eight warps, the other families at 32, where the loop is four times shorter; not measured there. [Round 10](../../evidence/campaigns/2026-12/intellect4-optimization.md#10-one-tokens-experts-rows-and-hyper-connections) · [Kernel](../../../cuda/flash_hvq.cuh) · [Test](../../../tests/test_flash_hvq.cu)

Store an expert the way a tile reads it. Agnes-3.1-Pro's sign-split matrices keep gains, words and residual indices in separate planes, and a tile gathered its columns from 256 places. Loading reorders each matrix in place, without changing a bit, into records of 128 rows by 128 columns. With S8 products and S8 output rows a layer of 4,096 rows fell from 15.3 to 9.5 ms. [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#experts)

At 8,192 rows nearly all 512 experts run, half of them with under 50 rows, and looking weights up takes as long as multiplying them. Let four warps of a block decode and copy while eight multiply, and lay experts of a single batch, which wait for DRAM, among the hot ones, which wait for products: 11.4 ms a layer for 8,192 rows, 14.4 before. Chunks of 16,384 lost 7%. Rejected there: adding rows into the block output from the tile (the adds took as long as the products), cache eviction hints for input rows. One token of ten experts runs a block a tile over all SMs: 140 µs a layer, 240 GB/s. [Kernel](../../../cuda/agnes_experts.cuh) · [Test](../../../tests/test_agnes_cuda.cu)

## Numerical constraints and performance bound

The 1.739 GB of ERNIE selected codes and gains per one-row decode step have a 7.4 ms streaming floor at 235 GB/s. The persistent layout reached 195 GB/s with unchanged frontier logits and greedy IDs. The prefill MMA path changes arithmetic. Use real route traces, branch-specific gates and held-out NLL to distinguish those two changes. [Initial held-out comparison](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md)

A mixed CPU/GPU expert pool must remove missed routes from the GPU worklist. Duplicate zero-weight placeholders still allocate persistent accumulator slots. Gemma’s partial-pool test covers one free slot, partial hits, all CPU and all GPU. Its diagnostic compares to the per-expert path at the same width. [Gemma hVQ integration](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

## Implementation and evidence

[Worklist and inverse map](../../../cuda/minimax_mma8w.cuh) · [ERNIE gather](../../../cuda/ernie55_moe.cuh) · [Family CUDA dispatch](../../../ds4_ernie55_gpu.cuh) · [Routing fixture](../../../tests/test_ernie55_routes.cu) · [Grouped GEMM](grouped-gemm.md)

Four real expert rows take 0.429–0.501 ms versus 1.36–1.39 ms. [Xing narrow decode](../../evidence/campaigns/2026-12/xing41-optimization.md#narrow-decode)

Hy4.1 HSS4 with top-16 routing over 512 experts averages one 64-pair tile per expert at 2,048 rows. Doubling the chunk gained 8.5% on cold 16K prefill. The [smaller workspace](../../evidence/campaigns/2026-12/hy41-optimization.md#reusing-attention-storage-in-the-ffn) now costs 1.09 GiB extra at 4K. The first choice matched but subsequent tokens changed. Use the fitted 4,096-row cap on Hy4.1. Measure full prompts or sufficiently large appends. Adding 2,048 tokens to a cached prefix never fills a 4K chunk. `hy41_fits_chunk_before_banks` checks auto and fixed bank budgets. [Paired runs and KL](../../evidence/campaigns/2026-12/hy41-optimization.md#chunk-size)

For wide Xing workspaces, raising chunk 4,096 to 8,192 cost 2.83 GiB for 1.3–1.7% more long-context throughput. [Xing campaign](../../evidence/campaigns/2026-12/xing41-optimization.md#default-prefill-chunk)

For R13+8, joining two layer-local codebooks into one signed dot saved 55.49 ms of routed GEMMs per 2,048 new tokens at 64K on Xing. Its 16K code NLL dispersion exceeded the measured chunk control, so the original E4M3 expert path remains the default. [Actual routes, counters and fixed targets](../../evidence/campaigns/2026-12/xing41-optimization.md#wide-routed-expert-arithmetic)

On Xing’s 4,096-row R13+8 expert path, changing the prefetch step or fixing the matrix shape left the E4M3 output identical but slowed six or more of eight pairs. Signed single-product experts lost six correct next-token hits on a second selector configuration. [Source-row errors, schedules and target counts](../../evidence/campaigns/2026-12/xing41-optimization.md#r21-expert-precision-and-scheduling)

For NemoChonk's ten routes across 512 experts, 2,048 input rows average
40 assignments per expert in 64-row tiles. Doubling the chunk improves
amortization at the cost of 1.03 GiB shared scratch. The [paired GB10 runs](../../evidence/campaigns/2026-12/nemochonk-optimization.md#chunk-size)
gained 4–5% on 4K and larger additions with matching greedy outputs.
See [the grouped path](../../../ds4_nemochonk_gpu.cuh) and
`nemochonk_chunk_env_bounds` for the override.

When a one-matrix expert feeds its activation to an E4M3 down product,
activate and quantize in the gate product's epilogue. A 64-row tile's
peak is known once its 16 columns finish, so the kernel writes codes and
scales and the BF16 gate rows are never stored. On NemoChonk this removed
127 ms of quantization per 4,096-row chunk and gained 2.1–3.8% from 4K to
32K with identical rows. See the `ACT` parameter of `mw_kernel`,
`make test-minimax-mma8w` and the
[paired runs](../../evidence/campaigns/2026-12/nemochonk-optimization.md#fused-expert-activation).
