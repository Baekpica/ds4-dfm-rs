# Vision encoders and media prefill

## Applicability and state

For each artifact record the processor, patch ordering, merge ratio, per-image or per-frame segments, feature width, and where projected rows replace prompt placeholders. Bind cached state to the media identity and layout. Refer to each family's media forms and lane limits. [Qwen input specification](../../evidence/experiments/qwen38-image-input-spec.md) · [MiMo VQ parts](../../models/mimo2-vq.md) · [API matrix](../../serving/api.md)

## Prefill and decode

Time image preprocessing, the vision tower, projected-row prefill and first token separately. Preserve segment boundaries and positional indices across multiple images and frames. Compare a cold encode to an exact repeated request, a changed image and a restored prefix. Measure text decode after prefill as a control.

## Validated and rejected techniques

When a serial forward consumes projected rows only during prefill, free them
after the last synchronized chunk. Keep media signatures through both KV
checkpoints. V4.1 releases 132.3 MiB for seven 968-row images before decode.
Keep reusable tower scratch warm until admission would refuse a request.
Recheck available memory after releasing the vision-only slots. Exclude
the dense BF16 workspace shared with the language model. See the
[lifetime test](../../../tests/test_ds41_generate_boundary.c),
[CUDA release](../../../cuda/ds41_vision.cuh) and
[1214 logits and memory measurements](../../evidence/experiments/ds41-vision-memory-2026-12-26.md).

For a Pixtral tower with a 2 × 2 patch merger, each 28-pixel image cell
holds four 14-pixel patches. Index the underlying patch plane with the
14-pixel grid stride. Check rectangular images, row separators and alpha
over white. The
NemoChonk [input fixtures](../../../tests/fixtures/nemochonk/README.md)
and `make gate-nemochonk` cover these boundaries. The release forward
matched all 17 image top choices on [GB10](../../evidence/campaigns/2026-12/nemochonk-optimization.md#input-and-state-checks).

For Darwin on GB10, 16 heads × 72 dimensions, packing shared K/V reduced shared-load instructions from 226.5M to 75.5M at 3,072 rows. Four-image TTFT fell from 5.569 to 5.092 s. In a separate MiMo mixed-quant/BF16 projector campaign, padded coalesced key tiles helped 512–3,072 rows. Larger shapes regressed and kept the previous path. [Darwin counter and HTTP comparisons](../../evidence/campaigns/2026-10/qwen-vision-followup-2026-10-02.md) · [MiMo video round](../../benchmarks/mimo2-media-2026-09-26/README.md)

At long context, check whether a separate media history would force a narrower prefill. For automatic width and reuse, Hy4.1 tries one serial history first. At 512K this kept 4K chunks instead of 1K. Explicit partial reuse still gets a bank. [Quote regression and HTTP results](../../evidence/campaigns/2026-12/hy41-optimization.md#keeping-one-history-before-shrinking-the-cap)

When the scheduler drains text banks before media, the serial graph can use the first bank's workspace. Hy4.1 checks engine, context, cap and sole borrower in `hy4_workspace`. Both graphs keep private KV, draft seeds and host logits. At 4K this recovered about 3 GiB of measured free memory. Test alternating text and visual requests and both teardown orders. [Server and quote checks](../../evidence/campaigns/2026-12/hy41-optimization.md#one-workspace-for-text-and-media)

On Hy4.1, hint the 0.87 GiB mapped projector once and keep clean pages reclaimable. First-image TTFT fell 42.8% with matching features and logits. Dropping pages after each pass increased warm video latency. [Mapping replay and HTTP pairs](../../evidence/campaigns/2026-12/hy41-optimization.md#first-image-and-repeat-vision-reads)

For a single full-frame 16 × 72 segment on GB10, Hy4.1 uses the Ling-3.2 BF16 tiled path from 1,024 patches. Reuse the FFN scratch. Invoice TTFT fell 35.1%. Smaller frames exceeded the prefill KL control. [Tail test and prompt logits](../../evidence/campaigns/2026-12/hy41-optimization.md#large-frame-attention)

When the tower processes frames independently, reuse the preceding projection on an exact RGB match. Preserve every separator and position. Four frames in two runs of color cut Hy4.1 TTFT 15.7% with matching features. [Last-byte regression and MP4 pairs](../../evidence/campaigns/2026-12/hy41-optimization.md#repeated-frames)

Check pixel and layout identity plus actual token and ring coverage before encoding a repeated visual prefix. Hy4.1 saved 73.6% on an invoice resend. The changed screenshot missed and the count changed from 3 to 9. [Hit and miss checks](../../evidence/campaigns/2026-12/hy41-optimization.md#covered-visual-prefixes)

Encode a request's images one by one: scratch then follows the largest image, not the sum of four. Agnes-3.1-Pro runs Ling-3.2's fused BF16 passes that way, with the wide feed-forward rows in slices of 1,024 patches. A 4096 × 4096 image fell from 252.6 to 14.1 s and from 3.6 to 1.6 GiB, features moved by 0.35–0.66% (row median). [Tower](../../../ds4_agnes_vision.inc) · [Record](../../evidence/campaigns/2027-01/agnes31-pro-gb10.md#images)

From 4,096 rows on a flash ViT tile of 192 queries beats one of 64: K and V come from L2 a third as often (L2 load 82% → 32%), 65,536 rows take 285 ms instead of 340, and the bits are the same. Eight and sixteen warps, 128 and 256 queries, were slower than twelve. Ling-3.2 and Ling-3.3 share the tile. [`l32_vit_planes`](../../../cuda/inkling2_vit_attn.cuh) · [Test](../../../tests/test_inkling2_vit_attn.cu)

## Numerical constraints and performance bound

Compare processor output geometry and positions, projected rows, logits and task responses on the identical bytes. Include segment-crossing tiles, multiple inputs, a cache hit and a changed-pixel miss. At Darwin's measured shape, baseline LSU utilization was 92.78% with few bank conflicts. The gain came from fewer shared-load instructions; apply this result only after profiling the actual tile. [Darwin source 7d5ba917 plus recorded diff and gates](../../evidence/campaigns/2026-10/qwen-vision-followup-2026-10-02.md)

## Implementation and evidence

[Qwen attention tests](../../../tests/test_qwen_vision_attention.c) · [MiMo media kernels](../../../cuda/mimo2_media.cuh) · [MiMo window test](../../../tests/mimo2_vision_window.cu) · [Model-free and HTTP evidence](../../benchmarks/mimo2-media-2026-09-26/README.md)

Ling-3.2 feeds a video's two frames of each pair to the two Conv3D halves as one attention segment and doubles a still. Its largest pair (2,304 × 4,096 pixels, 36,864 patches) runs the ViT MLP in 4,096-patch chunks, the tower's scratch is sized per request and freed before the prefill, and media runs on the serial graph beside text banks. The media graph borrows the banks' workspace at any request size; when it did so only at the banks' own context, each image added 0.9–2.0 GiB that no quote counted and the server refused later turns. Boots above the native context serve text only. [Ling-3.2 contract](../../models/ling32-flash-vq.md#media) · [Tower](../../../ds4_ling3vl_vision.inc)

A Ling-3.2 frame pair is one dense 16 × 72 segment. The GB10 path packs
BF16 planes in idle tower buffers and extends the 64-wide Inkling flash
tile by eight columns. Zero the unused Q half before the final MMA.
The six warm TTFTs fell 42.86%. `test_inkling2_vit_attn` covers both
widths against F64. Converter goldens passed and the 68 fixed-history
top choices matched. [Trace, chunk controls and video miss](../../evidence/campaigns/2026-12/ling32-long-vision.md#tensor-core-vision-attention)

On a coherent GB10 mapping, GPU page faults in a cold tower can dominate
its first GEMMs. Ling-3.2 issues 128 KiB WILLNEED hints once at first
media use. The first small TTFT fell 48.58%. One whole-file hint missed
most pages. Recheck the window for other storage and keep pages
reclaimable. Endpoint logits matched on all 21 pairs including repeats
and changed pixels. [SSD control and gates](../../evidence/campaigns/2026-12/ling32-long-vision.md#read-ahead-on-first-media-use)

Reading ahead is not enough on a full host. The kernel maps file pages ahead
with their access flag clear and clears it again when it ages them, and the
GPU's first read of such a page is a fault: 480–580 ms over a 0.85 GiB tower
whose products take 36 ms. `MADV_POPULATE_READ` leaves the flag clear. A CPU
read of one byte per page sets it in 3–24 ms. Ling-3.3 reads each block's range
just before the block, for every media request; the first token of a 713-token
image fell from 2.0–2.9 to 0.95 s. Touching the whole file at once instead
made a server at its cgroup's `memory.high` reclaim pages as fast as it read
them. The same applies to any tower the GPU reads through the file mapping.
[States of the mapping](../../evidence/campaigns/2026-12/ling33-gb10.md#images)

Between products, write the next product's BF16 rows. Ling's tower moved 175 KB
a patch and layer through separate residual, norm, bias, rotary, packing and
GELU passes, a third of a 10,752-patch encode. Three fused passes move 79 KB
and save 2.6–4.5% of an image prompt's first-token time. Running the QKV
product 4,096 patches at a time cut the largest pair's scratch from 1.21 to
0.71 GiB. [Passes](../../../cuda/l32_vit_rows.cuh) ·
[Test](../../../tests/test_ling32_vit.cu) · `DS4_LING32_VIT_FUSED=0`

Check how a text model deals M-RoPE axes to rotary pairs. GLM-5.4 gives pairs to time, height and width in turn. With the three sections laid end to end instead, width kept almost no resolution at a theta of 8e6: text and shapes still read well, but a chart's values came back shuffled. `test_glm54_cuda` compares the phases with a plain evaluation. The same tower took 8 s for 5,888 patches until it ran on the flash ViT tile (0.26 s, GLM-5.3 as well). [GLM-5.4](../../evidence/campaigns/2026-12/glm54-gb10.md#images)

Reuse a chat's images by naming them. Placeholder tokens do not say which pixels they stand for, so keep each live image's start, length and pixel hash (with the grid) and cut the common prefix at the first one that differs. GLM-5.4's follow-up on a 1,493-token image chat fell from 12.4 to 2.2 s and gave the cold answer; Inkling-2 uses the same rule. [Session](../../../ds4_glm54_session.inc)
