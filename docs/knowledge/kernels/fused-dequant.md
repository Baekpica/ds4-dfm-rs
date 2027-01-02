# Fusing dequantization with matrix products

## Applicability and state

Use a packed source tensor and the consumer's operand layout to avoid an expanded copy in device memory. GLM's wide Q4_K projection stages FP16 fragments in shared memory. Separate producer warps decode each weight once and consumer warps load the fragments directly for MMA.

## Prefill and decode

For wide GEMMs, overlap unpacking with compute across stages. GLM uses this path from 256 tokens and retains MMQ below that width. In one-token VQ decode, fusing lookup, gain and dot saves an entire restored expert write/read even when the dot runs on SIMT. Measure both widths on the target matrices.

## Validated and rejected techniques

Price optional Q8 layouts by the projections that use them. At 1M, Hy4.1 retains 170 aligned copies for dense prefill on the serial lane under memory pressure. Raw blocks still cover every shape. The set saves 2.84 GiB over all 377 copies and gained 3.48% over none on 20 growing prompts at a 4K cap. Test the quote against the uploaded inventory and compare narrow-row outputs against both layouts. [Selection and checks](../../evidence/campaigns/2026-12/hy41-optimization.md#fitting-native-history)

Hy4.1's Q8_0 output projection consumes a packed sigmoid-gated activation. Pass it directly to MMQ from 64 rows when the original F32 output has no other reader. Keep the source valid on decline and invalidate any old association with the reused Q8 scratch. This removes 4.76 GB of stores per 2K tokens on GB10. Gate time fell 73.87 to 48.92 ms, prefill gained 1.86%, and the 65-row `gate_output` test and frontier logits matched. [Hy4.1 gate](../../evidence/campaigns/2026-12/hy41-optimization.md#pack-the-gate-for-the-output-projection)

On NemoChonk the 5,632-column GDP key projection used 90 of 108 FP16
TFLOP/s. E4M3 per input row reduced total Q4_K preparation and projection
time by 26% and lifted 4K–16K prefill by 9.9–11.4%. The largest story
KL exceeded the chunk control. Over 285 teacher positions the absolute
NLL change averaged 0.132 versus 0.148 for that control. See `nemo_lin`,
the 15,360-row case in `tests/test_glm_vq_q4f8.cu` and the
[GB10 record](../../evidence/campaigns/2026-12/nemochonk-optimization.md#q4_k-body-projections).
Its squared-ReLU down products later took E4M3 too: 2.4–4.0% from 2,048
rows, frontier KL 8.9e-7 against 2.7e-6 for 96-row chunks
([record](../../evidence/campaigns/2026-12/nemochonk-optimization.md#squared-relu-inputs)).
Below 128 rows keep MMQ: E4M3 lost 4.6% at 96 rows and 21.8% at 8.

Let the producer of a Q4_K input write its E4M3 bytes, sub-block sums and
row scale, and fold an elementwise activation into the preparation that
remains. On NemoChonk the stream reads, routed norm and GDP output norm
now write 204 of the 216 inputs prepared per 4,096-row chunk. With the
folded squared ReLU, prefill gained 5.2–6.2% from 2,048 rows with
identical logits. Where the reader rounds a product's rows to BF16
first, write BF16: 0.8–1.5% from 512 rows. The CUDA tests compare each
with the two-pass bytes. See `norm_out`, `gdp_out8`, `nemo_rows16` and
the [record](../../evidence/campaigns/2026-12/nemochonk-optimization.md#producers-write-the-inputs).

For GLM's 8,192 × 4,096 × 4,096 projection, the packed FP16 path reduced time from 4.48 to 3.37 ms. The MMQ baseline spent 74% of its instructions on per-k32 scales. A fourth pipeline stage ran 3–5% slower than three. Prefetching raw rows two stages ahead cost 2% relative to one ahead.

Q8_0 interleaves a scale with every 32 codes, so wide products kept a second, aligned copy. Repack such a matrix in place when loading: tiles of 128 rows, stages of 64 columns, one F32 scale for 128 columns. That rounds weights by another 0.7% (Q8_0 itself 0.6%), frees the copy (3.45 GiB for Agnes-3.1-Pro) and lets a tile read front to back: 149 of 169 S8 TFLOPS for 2,560 columns, 240–250 GB/s for one row of any shape. Prefill gained 22%; 176,085 tokens of public text moved by +0.0005 ± 0.0005 nats. Let the kernel ahead write its rows as S8 input tiles. [Kernel](../../../cuda/agnes_dense.cuh) · [Test](../../../tests/test_agnes_cuda.cu) · [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#dense-products)

Sending the next kernel's first weights to L2 from the running one lost on Agnes' single-token pass: 1 MB changed nothing, 2 MB cost 1.2%, 8 MB 2.5%. Both kernels already read at the DRAM rate, so the sender waits for what the receiver gains. [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#one-token)

## Numerical constraints and performance bound

Switching from Q8_1 activations to FP16 changes values. Check scale range, intermediate rounding and accumulation against the reference. On four long prompts (76 teacher-forced targets), KL vs BF16-restored Q4_K weights was 0.0024 for fused FP16 vs 0.0045 for MMQ. Wide kernels reached 82–84 TFLOPS of GB10's 107.8 TFLOPS F16 peak at 2.19 GHz.

## Implementation and evidence

[Q4_K producer and consumers](../../../cuda/glm_vq_q4p.cuh) · [Arithmetic fixture](../../../tests/test_glm_vq_q4p.cu) · [GLM measurements and rejected pipeline depths](../../models/glm53-vq.md) · [One-row direct VQ decode](../../evidence/experiments/glm53-vq-decode-2026-10-16.md)

R2 measures the Q4_K body, parallel router and paired projections together. [Xing shared prefill activations](../../evidence/campaigns/2026-12/xing41-optimization.md#shared-prefill-activations)

R4 plain decode reaches 20.22 tok/s at 64K with chunk 4096. [Xing shared decode activations](../../evidence/campaigns/2026-12/xing41-optimization.md#shared-decode-activations)

R8 reaches 751.92/20.30 at 64K with 254/256 matching top picks. [Xing fused prefill inputs](../../evidence/campaigns/2026-12/xing41-optimization.md#fused-prefill-inputs)

An E4M3 byte `0x0q` is `q/512` for every nibble, so a masked Q4_K word is an FP8 MMA operand at twice the FP16 rate; activations take one E4M3 scale per token. Copy warps hand registers to the MMA warps with `setmaxnreg`, so only arch-specific `sm_121a` builds run it. On Ling-3.2 prefill the 2K–32K frontier KL was 0.0104 (512-row chunk noise 0.0093) with SwiGLU-fed down projections kept FP16, 0.0138 without; 2K–64K prefill 887.5 → 992.3 tok/s. A scale per 64 values cost 13% kernel time without lowering the KL. [E4M3 Q4_K GEMM](../../../cuda/glm_vq_q4f8.cuh) · [Fixture](../../../tests/test_glm_vq_q4f8.cu) · [Ling-3.2 campaign](../../evidence/campaigns/2026-12/ling32-optimization.md#q4_k-on-e4m3-tensor-cores)

When a Q4_K copy warp reads one k64 block from many tokens, store both the E4M3 payload and its FP16 sub-block sums contiguously across tokens at each stage. On Ling-3.2 the same-size layout cut global load sectors by 20%, GEMM and pack time by 6.0%, and increased 2K–8K prefill by 2.0% with identical frontier logits. [GB10 measurements and fixture](../../evidence/campaigns/2026-12/ling32-followup.md#stage-contiguous-q4_k-activations)

Products of one prepared input do not depend on each other: launch the later
ones early and their blocks start on the SMs the last round leaves idle. Five
8,192 × 4,096 products took 4.8% less time at 256 rows, 13.7% at 512 and 2.2%
at 4,096, bit for bit. One launch over all five matrices was worse at both ends
(3.1%, 0.3% slower). End the chain with a plain launch. On Ling-3.3 prefill
gained 0.6–0.9% and 256-row appends 0.8–1.7%.
[Rounds](../../evidence/campaigns/2026-12/ling33-gb10.md#prefill-rounds)

For one to eight decode or verify rows from 4,096 columns on, let two
eight-warp blocks share an SM so that one loads while the other multiplies, and
put the matrices of one input in one launch: 102 to 76 µs a KDA projection at
six rows, a six-row Ling-3.3 pass 101.2 to 89.8 ms.
[Kernel](../../../cuda/glm_vq_q4m.cuh) ·
[Passes](../../evidence/campaigns/2026-12/ling33-gb10.md#decode-and-verify-rows) ·
`DS4_LING33_Q4_ROWS=0`

For short Q4_K verify rows of 5 or 6 blocks, stage one complete row with a warp per block. A 16-block row can keep its kernel and halve the dynamic allocation. Ling-3.2's five-block shared-down gained 21.43 → 17.08 µs and its 4K two-draft decode median gained 1.49%, with identical F32 logits and cycles. [GB10 evidence and fixture](../../evidence/campaigns/2026-12/ling32-followup.md#right-sized-q4_k-verification-tiles)
