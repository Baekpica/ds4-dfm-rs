# Tensor-core matrix multiply-accumulate

## Applicability and state

On GB10, map the tile to an available warp-level `mma.sync` instruction. Match codeword, activation and output layouts to the lane fragments. In Beam's 12-bit expert kernel, an eight-byte E4M3 codeword already has the layout of a B fragment for `m16n8k32` when computing tokens × weightsᵀ.

## Prefill and decode

Prefill supplies enough rows per expert to reuse weight tiles. Replay real route skew before choosing tile sizes. For one-row decode, compare a direct streaming dot. With six or eight query heads sharing one KV head, attention can occupy MMA rows across heads even at decode width one.

## Validated and rejected techniques

Beam R7 used producer warps, a three-stage ring and activations in the matching K order. On a real-route 2,048-row chunk, gate time fell from 6.01 to 3.96 ms and cold 8K prefill rose from 1,209.4 to 1,385.2 tok/s. In contrast, GLM's one-row expert MMA reached only 97 GB/s vs 212 for SIMT due to lane gathers and spills.

Hy4's routed Q4_K/Q5_K kernel uses a parity barrier on SM80 and later.
SM90 adds a suspend hint and bulk L2 prefetch. Keep both behind the device
target guard so other families can share the CUDA compilation unit on Ada.
Xing's transposed 16×16 byte load needs a Blackwell family-specific target.
Its fallback gathers the same four bytes per register from the supplied row
addresses. Both layouts matched all 512 bytes on GB10, including the
compute_89 PTX path. See [issue #164](https://github.com/Baekpica/ds4-dfm-rs/issues/164).

cuBLASLt multiplies dense E4M3 matrices by E4M3 activations on GB10, with F32 or BF16 out and one factor per product. That suits a matrix whose source was E4M3, whatever the GGUF stores: INTELLECT-4's Q8_0 projections return to E4M3 at load, nine codes in ten exactly, and end closer to the source. One power of two serves all 301 matrices, and a norm's weights bound the activations without a pass over them. Prefill rose from 1,309 to 1,399 tok/s, decode from 18.59 to 19.05, and 4.45 GiB of device memory came free. The coarser activation grid costs KL 0.008 against BF16 with NLL unchanged. The first product of a new length spends 5 ms on planning, later ones under 0.2 ms. F16 matrices can follow where the next step rounds their product anyway: INTELLECT-4's compressors and index query cost KL 0.001 and gave decode 5%. DeepSeek V4 Flash and V4.1 share these matrices and were not measured. [INTELLECT-4 round 2](../../evidence/campaigns/2026-12/intellect4-optimization.md#2-dense-matrices-in-e4m3) · [Round 9](../../evidence/campaigns/2026-12/intellect4-optimization.md#9-compressors-and-the-index-query-in-e4m3) · [Kernels](../../../cuda/flash_dense.cuh) · [Test](../../../tests/test_flash_dense.cu)

S8 products run at the E4M3 rate and round less where a scale can follow the data: a peak scale per 128 values against E4M3's three mantissa bits. INTELLECT-4 multiplies attention heads by out_a that way. Four findings carry over:

- **Sums stay in S32 registers read as F32.** Start an accumulator from the bits of 12582912.0 (1.5·2²³); read as F32 it is that bias plus the sum while the sum is below 2²². One FMA then moves a sum into the next stage's units: `v = fma(v, turn, fma(-BIAS, turn, BIAS))`. Code norms of at most 2,000 on both sides bound the sum.
- **F32 work after a product takes tensor time.** With eight warps an E4M3 or S8 product costs 16.0 clocks in a chain; one F32 operation a value after every fourth product makes it 17.0, two make it 19.7, and a subtraction and an FMA after every product 25.4. Lengthen the chain, not the tail.
- **A burst of `cp.async` holds its warp until the memory pipe took it all.** Twelve copies of a stage at once: 3.2 ms for out_a; one after every fourth product: 2.0.
- **Blocks that walk several items**, load the next one during the last stage of this one and gather codes for whole-line stores: 1.89 to 1.68–1.78 ms.

Building `flash_tiles` added five more, all on GB10:

- **Registers are a sub-core's.** Warps w and w + 4 share one of four; each gets 255 registers up to 8 warps, 168 up to 12, 127 up to 16. Producers cost the products their registers even while they sleep, and `setmaxnreg` to rebalance ran 1.7 to 3.4 times slower.
- **Find the bound by removing one resource at a time.** Stall samples blamed barriers; dropping the input copies, then the index copies, then both, showed 20,000 and 10,000 of 110,000 clocks.
- **Copies land by 32-byte sector, one wavefront each.** Eight warps move 4.8 B a clock when they take 16 bytes of a line, 10.7 at 32, 34 at 64 or more. Whole lines per tile still lost in the kernel (17.2 against 15.9 ms): test such a promise in place.
- **`ldmatrix` on 32-byte rows hits every other bank half.** Swap the two halves of every other four rows: conflicts fell from 155 to 54 million. Keep copied sectors whole; a layout that split them took 21.2 ms.
- **`ncu` raises clocks to boost unless told `--clock-control none`.** On this host that overrides the clock policy.

MXF4 with block scales (`mma.sync … kind::mxf4.block_scale … m16n8k64`) adds three, from `flash_index`:

- **Store fragments in register order.** An A fragment is rows r and r + 8 at words q and q + 4: laid out as `[half row][lane][4 words]` in shared memory, one 16-byte load a lane fills it.
- **relu, a weight and a sum after every product** cost 19 clocks where the product takes 16. With exact products there is nothing to fuse, so that is the floor of such a loop.
- **ptxas merges identical MMAs.** A microbenchmark that repeats one product measures nothing; vary an operand.

cuBLASLt also writes E4M3 (`CUDA_R_8F_E4M3` for D, BF16 for C with a null pointer and beta 0), with the scale in alpha: 1.78 ms against 3.05 in F32 for 4,096 × 1,024 × 32,768. [INTELLECT-4 round 5](../../evidence/campaigns/2026-12/intellect4-optimization.md#5-queries-heads-and-out_a-in-8-bits) · [Kernel](../../../cuda/flash_out.cuh) · [Test](../../../tests/test_flash_out.cu)

## Numerical constraints and performance bound

Gemma's grouped 13-bit hVQ prefill can feed decoded BF16 tiles to WMMA
with F32 accumulation. Its 128×64×64 tile changed the reduction order.
At 7,168 and 131,072 input tokens, full-vocabulary KL was 0.406 and 0.714
against the recipe-only build. Changing the baseline chunk gave 0.191 and
0.627. The scalar expert tile reproduced both baseline frontiers. The
80-position teacher comparison also exceeded the measured loss variation,
so WMMA is opt-in. [Gemma integration and timings](../../evidence/campaigns/2026-12/gemma4-hvq-review.md)

Record operand precision, accumulator promotion interval and gain placement. E4M3 storage also admits BF16 or FP32 arithmetic. The 2.19 GHz GB10 ceilings are 215.6 TFLOPS E4M3 and 107.8 TFLOPS F16/BF16. Use the larger time of FLOPs/peak and touched bytes/streaming bandwidth. Beam's 627 MB expert projection had a 2.57 ms traffic floor.

## Implementation and evidence

[Beam MMA layout](../../../cuda/beam_mma8w.cuh) · [GLM MMA gate](../../../tests/test_glm_vq_mma.cu) · [Beam campaign including a5ca7007](../../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md) · [GLM rejected kernels](../../models/glm53-vq.md) · [GB10 peak measurements](../../hardware/gb10.md)

R6 reaches 700.04 prefill tok/s at 64K with 244/256 matching top picks. [Xing prepared q4_k projections](../../evidence/campaigns/2026-12/xing41-optimization.md#prepared-q4_k-projections)

For a 576-output Q4_K KV projection sharing a prepared 4,096-channel input, bound the last output tile from 768 input rows. At 2,048 rows the projection fell from 0.422–0.424 to 0.146 ms. [Xing campaign](../../evidence/campaigns/2026-12/xing41-optimization.md#partial-tiles-for-the-kv-projection)
