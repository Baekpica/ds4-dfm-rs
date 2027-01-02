# Hyper-connections

## Applicability and state

DeepSeek V4 Flash and V4.1, INTELLECT-4, Hy4 and ERNIE 5.5 carry four residual streams instead of one. Between two blocks a token needs

```text
S'[k] = post[k] f + sum_j comb[j][k] S[j]     f: the output of the block that ran
m     = fn . norm(S')                         24 mixes over all 4 x 4,096 values
pre, post, comb = sigmoid, sigmoid, Sinkhorn of m
x     = norm(sum_h pre[h] S'[h]) * w          the input of the block to come
```

Two such visits a layer read and write the widest rows in the model. The arithmetic is small: the cost is how often the state crosses DRAM and in what format. The sources run it in BF16.

## Prefill and decode

As separate kernels over an F32 state (expand, norm, mix product, split, weighted sum, norm) one visit moves 1.4 GB for 4,096 tokens. One token has little to move, 0.9 MB, and spends its time in round trips.

## Validated and rejected techniques

For Hy4.1's single 12,288-element row, the eight-warp F32 projection occupied only one SM. Give each coefficient a block and unroll the fixed width. Split the four independent residual streams across 48 blocks. On GB10, 84 mixes fell from 1.72 to 0.42 ms per token. Plain decode gained 2.03% across two pairs and 3.10% on fixed tokens. `tests/test_hy4_cuda` checks the FP64 dot. Top-1 changed at 6 of 387 teacher positions against 14 under the existing F32 fallback. [Hy4.1 single-row measurements](../../evidence/campaigns/2026-12/hy41-optimization.md#single-row-hyper-connections)

For the 3,072 and 1,024 channel RMS norms at one to four rows, keep inputs live through the sum. Finish the 256-way reduction with warp shuffles. Hy4.1's norm time fell from 1.67 to 1.32 ms per plain token on GB10. Plain decode rose 0.81%, depth-two DFly2.1 rose 0.28%. `narrow_norm` in `tests/test_hy4_cuda` checks in-place BF16 results. [Narrow RMSNorm](../../evidence/campaigns/2026-12/hy41-optimization.md#narrow-rmsnorm)

`flash_hc::step` does a whole visit in one kernel and rewrites a BF16 state in place. Its first pass forms S', multiplies it by `fn` on the F16 tensor cores and sums the ten products S'[j] . S'[k]. Both norms follow from those ten numbers, the second one before x exists. So the second pass reads S' once more, from L2, and writes x in each format its readers take: F16, E4M3 at one scale, E4M3 at a scale per 128 channels. After the routed experts it also adds their six rows a token, straight from the tiles. The adjacent matrices then read codes and write BF16, and no F32 row of the state's width is left between the first and the last layer.

| INTELLECT-4, 4,096 tokens on GB10 | Separate kernels | One visit |
|---|---:|---:|
| After attention | 6.7 ms | 2.2 ms |
| After the routed experts | 8.3 ms | 3.3 ms |
| 2K–64K prefill | 1,399 tok/s | 1,731 tok/s |

Eight tokens and twelve warps a block: 48 blocks keep 13 MB of state live for the second pass. Rejected: sixteen tokens overflow L2; sixteen warps spill, eight and ten are slower; two blocks a processor and an L2 prefetch of the next block gain nothing.

It needs every reader and writer of the state on such a path, so the graph checks all layers before it starts and falls back as a whole. [Round and output gate](../../evidence/campaigns/2026-12/intellect4-optimization.md#3-hyper-connections-in-one-visit) · [Kernel](../../../cuda/flash_hc.cuh) · [Test](../../../tests/test_flash_hc.cu)

Agnes-3.1-Pro's streams (4 × 2,560, projected to 320 and back) go through 512 tokens at a time, so the second pass finds in L2 what the first wrote: 0.79 ms a visit for 2,048 rows, where Qwen's F32 kernels took 4.2 ms for 4,096. Lay the streams of those 512 tokens out so that all blocks walk them side by side: in-place updates of DRAM then reach 220 GB/s, 167 GB/s with a region a block. FP16 streams are as fast as BF16 and keep the NLL; BF16 cost 0.0056 ± 0.0005 nats over 112 visits on 176,085 tokens. The projections pack to S8 with a scale for 64 columns and the norm weight folded in. Rejected: one scale a row of 320 (1.0–1.3% rounding against 0.74–0.9%), writing the streams every second visit (~1%). [Kernel](../../../cuda/agnes_hc.cuh) · [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#hyper-connections)

DeepSeek V4 Flash and V4.1 have the same shapes and still run separate kernels in prefill; not measured there. Hy4 fuses the mix, combine and norm of a row and found the same kernel 3% slower for one token. [Playbook cases](../../playbooks/optimization.md) · ERNIE stores its four streams in BF16 for +5.2% on a cold 8K prefill. [Field notes](../../hardware/field-notes.md)

One decoded token: `hc4_decode::step`. Forty-eight blocks sum half a mix row each and post the value. The last block holds the state in its registers, waits for the posts and finishes alone: 7.7 µs. The cooperative kernel before it met three times in `grid.sync()` and took 14.4 µs, twice a layer. The waiting block is the launch's last, so what it waits for always runs. A post must never equal the pattern that means "not made yet", or the wait has no end: cap the bits one below it. V4 Flash and Pro use it on both decode lanes. [Kernel](../../../cuda/hc4_decode.cuh) · [Test](../../../tests/test_flash_hc.cu) · [Round 10](../../evidence/campaigns/2026-12/intellect4-optimization.md#10-one-tokens-experts-rows-and-hyper-connections)

## Numerical constraints and performance bound

A BF16 state is the source's own arithmetic, not an approximation of it. Products with `fn` need F32 accumulation, and F16 operands need the state scaled into range: INTELLECT-4 has channels in the thousands. At 240 GB/s a visit's floor for 4,096 tokens is 1.1 ms for the state in and out, 0.3 ms for x, 0.14 ms for f and 0.8 ms for the routed rows.
