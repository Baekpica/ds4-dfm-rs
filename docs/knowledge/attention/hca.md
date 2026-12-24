# HCA compressed-window attention

## Applicability and state

ERNIE's 37 HCA layers combine a raw sliding window with one compressed BF16 row per 128 positions. The retained ring includes room for the live append. Price the raw ring per bank and compressed history per context length. Preserve the attention sink and the separate head mixing and grouped output projection. [ERNIE family contract](../../models/ernie55-vq.md)

## Prefill and decode

Stage both raw and compressed rows in shared memory for reuse across heads. Run wide grouped projections as BF16 GEMMs with transiently decoded Q8 weights in existing scratch. At one row, use a grouped Q8 vector product. Long decode rows have enough compressed history for a split attention walk. The six-key-tile cutoff keeps short decode on the scalar path.

## Validated and rejected techniques

After expert batching, the grouped projection raised 2K cold prefill from 206.49–207.37 to 418.82–419.97 tok/s across two fresh processes per arm. In a later round (`92f8d2e0`), tiling both row sets cut the 512-query attention replay at 65,024 past tokens from 12.42 to 1.22 ms. Cold 8K prefill rose from 477.02 to 517.58 tok/s. At a 135,168-token frontier, split HCA decode raised throughput from 17.53 to 18.20. The retained policy restricts this dispatch to sufficiently long rows. Later rounds ran q_up for chunks of at least 1,024 rows as one BF16 GEMM over Q8 weights decoded into idle expert scratch, with one head-norm and RoPE pass storing BF16 queries (cold 8K +2.9%, then +3.0% when the tile read them as BF16). Decode fused both latent norms with the kv RoPE (+0.5%) and staged the grouped projection's 4,352-byte rows with 16-byte copies (228 → 250 GB/s, +1.1%; 16-byte input reads added 0.3% at three verify rows). A 16-warp decode key walk below the split cutoff gained nothing at 2K. [Prefill, decode and DSpark rounds](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md) · [Grouped projection and window replay](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md) · [Split cutoff and frontier tests](../../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md)

Above eight rows ERNIE feeds the sigmoid-gated attention output directly
to the Q8_0 projection as MMQ D4 blocks. Keep the HCA input round and
the unrounded DSA head mix distinct. `ernie_gate_q8` saved an F32
store and load per element. The combined change raised 32K cold prefill
1.35% on GB10. `test_ernie55_group` compared every scale and code.
[Gate measurements](../../evidence/campaigns/2026-12/ernie55-long-context.md#gate-and-quantize-the-attention-output)

When the window fills whole tiles and the compressed prefix has no holes,
wrap the window start once and mask only the tail. ERNIE uses this for
BF16 prefill from position 32,768. On GB10, median append throughput
after 128K rose 0.60%. `test_ernie55_attention` compares the rounded
output across ring wraps and compressor boundaries. Leave sparse and
split tiles on their own indexing paths.
[HCA span measurements](../../evidence/campaigns/2026-12/ernie55-long-context.md#read-hca-as-two-spans)

DeepSeek V4 uses one 512-wide latent per position as key and value for
all 64 heads, over 128 raw rows and either 512 picked or every compressed
row. Give a block one token with all its heads and its own key list. A
four-token union was mostly masked, because neighbours pick different
rows. Recode the cached E4M3 blocks, whose scales are powers of two, to
one scale per layer, and divide the coded channels by the sum of the
rounded probabilities. On GB10 a 4,096-token chunk fell from 24.4 to
5.1 ms in a 512-pick layer, and 2K–64K prefill rose 21%. Output distance
equalled the chunk-size floor. See `cuda/flash_attn.cuh` and
`tests/test_flash_attn.cu`.
[INTELLECT-4 round 1](../../evidence/campaigns/2026-12/intellect4-optimization.md#1-one-attention-block-per-token)

One decoded token splits the same rows over twelve spans and its heads over
groups of 16, a warp per 64 channels: `flash_attn::decode`. Rows become F16
once for both products. A sparse layer's token fell from 217 to 14.5 µs, and
with round 8's index decode after 256K rose from 13.0 to 20.8 tok/s.
[INTELLECT-4 round 8](../../evidence/campaigns/2026-12/intellect4-optimization.md#8-a-decoded-tokens-rows-in-spans)
· [General rule](../kernels/split-k.md)

## Numerical constraints and performance bound

The scalar prefill replay hit L2 on 99.3% of requests yet issued 686 million global-load sectors. Estimate traffic at the cache level supplying the kernel. The BF16 probability/value tile with FP32 normalization showed relative RMS 0.0021–0.0043 on synthetic rows. The later fused inverse-RoPE and head-mix kernel exceeded its reference mean absolute NLL change at 32K and 64K even though mean NLL improved. Carry that measured cost when considering it for another family.

## Implementation and evidence

[HCA kernel](../../../cuda/ernie55_hca.cuh) · [Attention tests](../../../tests/test_ernie55_attention.cu) · [Held-out quality harness](../../../crates/ds4-cli/examples/ernie55_quality.rs) · [Rust family layout](../../../crates/ds4-core/src/ernie55_vq/layout.rs)
