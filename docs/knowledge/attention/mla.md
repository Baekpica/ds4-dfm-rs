# Multi-head latent attention (MLA)

## Applicability and state

Identify the shared latent rank, rotary-key slice, cache scales and per-head expansion matrices. Absorb the non-rotary key projection into Q, attend to compact latents, then expand the latent output per head. Ling-3.0 has a rank-512 latent, 64 rotary dimensions and 32 heads. ERNIE's sparse layers use a 656-byte latent/rotary row plus separate index rows. [Ling layout](../../models/ling3-flash-vl.md) · [ERNIE layout](../../models/ernie55-vq.md)

## Prefill and decode

When both key absorption and value expansion use slices of one Q8 matrix, decode its weights once into existing scratch for the wide grouped GEMMs. Tile the attention walk over the selected latents. At verify/decode width, split the selected keys across SMs when a per-head walk leaves the device underfilled. Check the split's combine cost at the short frontier.

## Validated and rejected techniques

Hy4.1 reuses the absorbed and attended projections after V expansion for its gate and FFN. Its Q buffer fits both the dense F32 intermediate and the routed HSS4 half values. MXQ needs wider F32 rows. At 4K this saved 1.375 GiB on GB10, with matching answers and cache counts over 20 HTTP requests. Price the views once in both allocators. [Layout and serving check](../../evidence/campaigns/2026-12/hy41-optimization.md#reusing-attention-storage-in-the-ffn)

On GB10 at one to four input rows, Hy4.1 stages 32 Q8 output rows per block for K/V projection. At K=512 this needs 17,408 bytes. An isolated stack took 2.69 ms per token against 2.96 with 64 rows. Plain decode gained 0.80%. The FP64 projection test and full frontier logits passed. `head_q8` leaves wide prefill and Hy4 MXQ unchanged. [Tile measurements](../../evidence/campaigns/2026-12/hy41-optimization.md#per-head-kv-projections)

In ERNIE's 512-row layer-seven replay, key and value projections dropped from 6.31–7.99 and 25.67–27.25 ms to 1.25–1.31 and 1.11–1.19 ms. The cold 8K pair rose from 516.04 to 626.05 prefill tok/s. Each scalar CTA's repeated weight loads had produced 97.2% L2 hits yet poor issue utilization. For fewer than 32 rows, commit `c650bec0` split the MLA tile. Its six sparse layers' decode attention fell from 2.06 to 0.21 ms/token. Decode key absorption and value expansion then read 34-byte Q8_0 blocks in strided pieces, again for each verify row; staging each weight slice once per CTA (`DS4_ERNIE55_MLA_ROWS`) cut value expansion from 67 to 44 µs per layer, bit-identically (+0.3% decode, [rounds](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md#decode-rounds)). [Projection and tile evidence](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md) · [Decode split and long-prefix checks](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md)

Xing has 128 heads, 512 latent channels with four independent scales, and 64 rotary channels. Two groups of 64 heads share the existing flash tile with a distinct causal policy. At a 2,304-token frontier the two projections plus scalar MLA scores and value sums consumed 88.8% of prefill wall time. Fused attention and strided projections raised prefill from 38.82 to 391.87 tok/s. [Xing attention replay and frontier](../../evidence/campaigns/2026-12/xing41-gb10.md#sparse-mla-and-index-scoring)

For a stack with the same YaRN parameters, cache the 32 phase pairs per position across attention heads, index heads and layers. Give shifted predictor positions a separate table. Xing’s 512-row replay preserved every rotated element and removed 1.45 ms from the repeated query rotation. [YaRN replay and full prefill](../../evidence/campaigns/2026-12/xing41-gb10.md#reusing-yarn-phases)

Above eight rows ERNIE feeds the sigmoid-gated attention output directly
to the Q8_0 projection as MMQ D4 blocks. Keep the HCA input round and
the unrounded DSA head mix distinct. `ernie_gate_q8` saved an F32
store and load per element. The combined change raised 32K cold prefill
1.35% on GB10. `test_ernie55_group` compared every scale and code.
[Gate measurements](../../evidence/campaigns/2026-12/ernie55-long-context.md#gate-and-quantize-the-attention-output)

Once every ERNIE query sees 128 recent and 2,048 selected keys, the
unsplit tile needs no mask. `ax_fa_keys::ernie_full` uses that space
for the next tile’s IDs and copies each row’s four scales asynchronously.
At 32K, prefill rose 2.24%. The attention fixture checks the first
eligible position and exact F32 outputs. A chunk crossing the transition
still needs the mask. [GB10 profile and timing](../../evidence/campaigns/2026-12/ernie55-long-context.md#stage-selected-ids-in-full-sparse-attention)

## Numerical constraints and performance bound

The layer's two 512-row projections require 15.03 GFLOP, about 0.14 ms at GB10's 108 BF16 TFLOP/s before packing and dispatch. BF16 rounding of the value input moved replay RMS by 0.00148 relative. Check paired NLL and top-1 on long prefixes when rounding Q or probabilities or changing the merge order. Preserve the rotary slice exactly through cache layout conversions.

## Implementation and evidence

[ERNIE attention and grouped GEMM](../../../cuda/ernie55_attn.cuh) · [Attention comparison](../../../tests/test_ernie55_attention.cu) · [Grouped projection fixture](../../../tests/test_ernie55_group.cu) · [Sparse index selection](dsa.md)

The 512-query, 64K-key replay saves 2.62 ms including conversion. [Xing expanded latent rows](../../evidence/campaigns/2026-12/xing41-optimization.md#expanded-latent-rows)

The 2K dense-prefix replay takes 5.85 ms versus 14.53 ms. [Xing dense causal prefix](../../evidence/campaigns/2026-12/xing41-optimization.md#dense-causal-prefix)

The scalar-reference operator and 64K plain decode exercise this path. [Xing q4_k absorbed decode](../../evidence/campaigns/2026-12/xing41-optimization.md#q4_k-absorbed-decode)

At 64K the same binary moves from 665.35 to 686.64 prefill tok/s. [Xing e4m3 sparse mla](../../evidence/campaigns/2026-12/xing41-optimization.md#e4m3-sparse-mla)

The 4096-row sweep reaches 724.70/20.30 at 64K. [Xing transposed value loads](../../evidence/campaigns/2026-12/xing41-optimization.md#transposed-value-loads)

Two matched fresh-process pairs improve 4K and 64K prefill. [Xing layer-wide e4m3 scaling](../../evidence/campaigns/2026-12/xing41-optimization.md#layer-wide-e4m3-scaling)

In wide short prefixes with at least 50% key density, a per-query selection bitmap lets the expanded BF16 attention tile share the K/V projection. The complete 4K layer replay saved 1.4–2.5 ms. At 8K a 4,096-row Q4_K append took 6.1–7.2 ms longer with the joined mask in all six pairs. [Xing campaign](../../evidence/campaigns/2026-12/xing41-optimization.md#selected-keys-in-short-prefixes)

Read per-head K and V from their projection layout and share the rotary suffix. Eliminating the split copies saved 121.57 ms in the 4K trace. [Xing campaign](../../evidence/campaigns/2026-12/xing41-optimization.md#joined-short-prefix-projections)

On Xing’s 512-channel latent at 64K, swapping the PV operands cost 0.09–0.28 ms per 2,048 queries. Keeping the whole latent in each eight-head warp or splitting the work among 16 warps cost 3.5–6.3 ms on the common-scale tile. The reference maps a 16-head group to two warps, each holding half the latent. [Tile shapes and replay receipts](../../evidence/campaigns/2026-12/xing41-optimization.md#sparse-attention-tile-comparisons)

On 128 heads selecting 2,048 keys, count the 512-channel E4M3 QK and PV and the 64-channel BF16 rotary QK on the same tensor pipe. Across 45 layers, the GB10 arithmetic floor was 258.18 ms per 2,048 queries. The 64K trace took 549.67 ms. [Xing arithmetic and counters](../../evidence/campaigns/2026-12/xing41-optimization.md#sparse-mla-and-index-work-at-64k)

For Q8_0 MLA, a bank can reuse rows originally computed at a different matrix width. On Xing the 22-token prompt reproduced only 2/16 generated tokens after a partial fork with batched MLA. Running appends below 64 rows through the decode arithmetic restored all 16 and passed a second prompt crossing the cutoff. [Width comparison, cost and common serving checks](../../evidence/campaigns/2026-12/xing41-optimization.md#q8-prefix-arithmetic-at-bank-forks)

When the Q4_K projection feeds separate BF16 non-rotary and FP32 rotary query operands, direct stores remove a wide conversion. Both full-model pairs matched every frontier logit. [GB10 measurements](../../evidence/campaigns/2026-12/xing41-optimization.md#release-prefill-paths)

Ling's pipelined prefill attention merges each key segment into running heads. Prefetching those heads into L2 during the last K/V tile (their loads were 11% of a 4,096-key segment) and running full tiles below a warp's first query without the mask was bit-identical and raised Ling-3.2's 2K–64K prefill from 992.3 to 1,006.5 tok/s; a 32-key softmax block gained nothing. [Ling-3.2 campaign](../../evidence/campaigns/2026-12/ling32-optimization.md#mla-prefill-attention)

When all heads expand the same latent rows and their value weights and outputs have contiguous head columns, use one BF16 GEMM across heads. Ling’s 64 × 128 outputs at 4,096 keys took 0.55 ms versus 0.84 ms with a zero-stride batched input. All five full-model frontiers agreed in three pairs. [Fixture and GB10 results](../../evidence/campaigns/2026-12/ling32-followup.md#one-mla-value-projection-across-heads)

When expanded K/V borrow larger KDA projection buffers, size key segments from their physical capacity independently of the query chunk. On Ling-3.2 the 34K append took 54 attention calls instead of 81 without a new allocation. Four long appends gained 0.98%; compare frontier KL and fixed-history NLL against query-chunk noise because the softmax merge boundaries move. [GB10 measurements and gates](../../evidence/campaigns/2026-12/ling32-followup.md#longer-mla-key-segments)

For a shared rotary row, stage it from the cache alongside compact per-head
keys in `ling31_fattn_pipe_kernel`. Ling-3.2 removed 64 copies per row and
gained 1.74% on 2K appends past 64K. Keep the segment offset on both
planes. `test_ling31_prefill_attn` covers tails and merges, and all 15
frontier comparisons matched. [GB10 evidence](../../evidence/campaigns/2026-12/ling32-long-vision.md#shared-rotary-keys)

When split K and V have the same width, reuse V's single GEMM for K.
Ling-3.2 transposes the absorbed K weights once per layer into idle
`latent_out` for ≥2K keys. Charging the transpose, append K fell from
125 to 89 ms and append throughput gained 1.29%. The 15 frontiers matched.
`test_ling3vl_mla_expand` covers offset reuse and bounds.
[Measurements](../../evidence/campaigns/2026-12/ling32-long-vision.md#single-k-projection)

With equal compact K and V widths, the V view sets the segment count.
Borrow KDA's gate buffer for dequantization when the pipelined merge
leaves it idle. On Ling-3.2 the 10,240-key prefix and causal tail passed
`test_ling31_prefill_attn`. Appends gained 0.96%. Greedy sequences
changed, with KL and fixed-history loss shifts inside the chunk controls.
[Measurements](../../evidence/campaigns/2026-12/ling32-long-vision.md#wider-key-segments)

A decoded row's sparse attention should not run on the prefill tile, which gives a row one block and so one SM of 48. On GLM-5.4 (64 heads, 2,048 selected FP8 rows) that took 162 µs a layer. A SIMT version over all SMs took 147 µs: its warps spend their time waiting for scattered rows. Gathering the rows into a BF16 matrix once and taking `K Qᵀ` and `P K` as two cuBLAS GEMMs raised decode with every expert resident from 7.85 to 8.63 tok/s, with KL 0.004 against 0.007 for an accepted arithmetic switch. [Kernels](../../../cuda/glm54_kernels.cuh) · [Test](../../../tests/test_glm54_cuda.cu)

A wide call should keep queries and values in BF16 when the tile rounds them anyway. GLM-5.4 wrote both in F32 and read them back to round them. With BF16 in and out, and one kernel that adds the attention output, normalizes it and writes the experts' S8 rows, warm 8K prefill rose from 471 to 508 tok/s. KL to the release stayed inside the range of accepted switches (0.2251 in 0.2146–0.2264). [Rounds](../../evidence/campaigns/2026-12/glm54-gb10.md#rounds)
