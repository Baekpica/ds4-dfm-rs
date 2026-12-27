# GB10 implementation field notes

These observations retain the shapes, measurements and failed attempts previously
collected in the repository instructions. Start with the [mechanism index](../knowledge/README.md)
to select the relevant cases. Use the [hardware measurements](gb10.md) for a roofline
at the recorded clock and the [campaign records](../evidence/README.md) for the artifact and workload.
The early GLM CUDA 13.4 measurements ran at 2,184–2,190 MHz on sm_121.
Later campaigns carry their own toolchain and clock records.

## Attribution and reproducible measurement

[Beam replay and profiling](../evidence/campaigns/2026-10/beam-vq-optimization-2026-10-21.md) · [GB10 measurement methods](gb10.md)

- **Attribute first.** Export the Nsight trace to SQLite and sum kernels inside
  the `ds4.prefill` / `ds4.decode` NVTX ranges; divide by tokens. For each
  decode kernel compute bytes moved / time: anything far below ~235 GB/s is a
  target, anything near it only shrinks with fewer bytes.
- **Noise.** With the model's page cache evicted, the first prefill chunk's
  lazy workspace allocation can stall (PSI spike) and cost 4–7% of prefill.
  Record load time and PSI; prefer repeated fast-load runs.
- **Run trace pairs in both orders.** The first of two back-to-back ERNIE
  DSpark traces ran the unchanged routed experts 8% slower per cycle, which
  hid a 1.9 ms gain in the changed kernels twice. Reversed, the same pair
  showed the gain. Judge by repeated untraced runs and use traces only to
  attribute ([ERNIE DSpark rounds](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md#dspark-rounds)).
- **Peaks.** Per SM and clock `mma.sync` does 1,024 F16/BF16 FLOP, 2,048
  FP8/INT8 and 4,096 NVFP4: ~108 / 215 TFLOPS at the 2.19 GHz cap, 128 / 255
  / 509 at ~2.5 GHz; cuBLAS BF16 65–90 TFLOPS. Streaming reads 231–246 GB/s
  (spec 273). Details: [docs/hardware/gb10.md](gb10.md).
- **Diff the SASS of paths a refactor keeps.** Adding an epilogue template
  to the verify Q4_K kernel moved its row address math into the load loop:
  identical results, MTP decode 0.9% slower. Compare `cuobjdump -sass` of
  the old and new kernels (constant-bank offsets masked) before an A/B.
- **Replay real routes in MoE reproducers.** Beam's 2,048-row prefill
  chunks send a median 1,011 pairs to the busiest expert (count CV
  0.6–3.4). A uniform-random harness put a warp-specialized gate at 4.6 ms
  against 5.4 ms in the model; replaying routes dumped from one prefill
  (temporary hook) reproduced the model. With all-128-token units the same
  kernel reached 81% of the FP8 peak, on real routes 55%: skewed routes
  leave many units latency-bound on their index stream.
- **Attribute NCU stalls to source lines.** Export
  `ncu --page source --print-source sass --csv`, map each address minus
  the kernel's first address through `nvdisasm -g` line tables, and sum
  stall reasons per line (the CUDA-source CSV view carried no metrics).
  Split mbarrier waits by the barrier offset in `SYNCS.PHASECHK` (full vs
  empty) to see which role starves.
- **Every included header belongs on the object's rule.** A new .cuh
  pulled in by `ds4_beam_gpu.cuh` but missing from the `ds4_cuda.o`
  dependency line left the object stale, and an unchanged binary was
  measured as a variant. Check the object's timestamp after each edit.
- **Run ncu with `--clock-control none`.** Its default locks the base
  clock for the profile (2.40 GHz on GB10, above the 2,200 MHz policy).
- **Run a borrowed kernel's test at the borrower's shape first.**
  MiniMax's expert kernel indexed its 13th-bit plane ring by the unit's
  stage number; ds41's 2,304 columns (18 stages, 4n + 2) rewrote an
  entry two stages early and 0.7% of down outputs were wrong. MiniMax's
  24 and 48 stages never reached it.
- **A speedup no kernel explains is a bug until the gate says otherwise.**
  A widened-weight path made Hy4's 32K append 19% faster while its GEMMs
  were ~6% of the chunk; NLL read 9.98 against 2.98. `cuda_tmp_alloc`
  hands every caller the same scratch, and a second call aliased the first.
- **Count CUDA graph executions as busy.** nsys' default graph trace puts
  a graph launch in `CUPTI_ACTIVITY_KIND_GRAPH_TRACE`, not the kernel
  table: a Hy4 verify step looked 29% idle from kernels, 11% with graphs,
  copies and memsets.
- **Flush the L2 with reads.** A 64 MiB memset between timed calls left
  dirty lines whose write-back halved the next kernel's bandwidth; a read
  kernel leaves the L2 as a decode step's weight stream does.
- **Pick an ncu template instance by launch index.** `-k` matches the
  kernel's base name: a regex on the mangled instantiation matched nothing;
  `--launch-skip` selected it.
- **Time a borrowed kernel at the borrower's shape.** GLM's verify Q4_K
  MMA stages 16 blocks; Inkling-2's 18-block rows ran a second stage of two
  blocks for the same 16 warps (187 GB/s). One stage of the whole row and a
  warp per block: 237, and 24-block rows gained from no shape tried.

## Memory traffic and allocation

[Inkling-2 chunk, placement and bank costs](../evidence/campaigns/2026-11/inkling2-optimization-2026-11-25.md) · [MiniMax live SSD tier](../models/minimax-vq.md)

- **Decode is bytes per token.** Streaming kernels reach ~250 GB/s (BF16
  dot), 233–237 (FP8 dot), 216 (Q4_K stream). Below ~5 µs a kernel is
  latency-bound: launch, tail and exposed DRAM latency dominate.
- **Batch loads in single-block kernels.** One load per dependent add exposes
  ~1 µs per iteration: a one-block 16K RMS took 19 µs, 6.8 µs with 16 loads in
  flight per thread and the same accumulation order.
- **No host syncs on the hot path.** Any `ds4_gpu_tensor_read/write`
  (`cudaMemcpy`) drains the stream; per-layer routing readback plus an item
  upload cost ~1.3 ms per decoded token. Keep routing and tables on device.
- **L2 is small for MoE streams.** Bulk-prefetching each row's 384-byte chunks
  helps; prefetching the next work unit early made the FP8 kernel slower.
- **Allocate large host copies after the CUDA weights.** A 1.65 GB host
  copy of ERNIE's embedding made before the device weight binding slowed
  prefill and decode by 6–10% for the whole process; made after it, the
  copy cost nothing measurable. The cause was not isolated
  ([ERNIE resident embedding](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r4.md#resident-input-embedding-ds4_ernie55_embed_resident)).
- **Store BF16-rounded rows as BF16.** F32 buffers of values already rounded
  at a BF16 boundary doubled GLM residual and expert-output traffic; BF16
  storage is lossless (prefill 1042 → 1121 tok/s). ERNIE's four mHC streams
  as BF16 gave cold 8K prefill +5.2% with identical values.
- **Name predicates need HF spellings.** The Q8 aligned repack skipped
  `token_embd` but copied Ling-3.1 v2's `model.word_embeddings` (0.64 GiB of
  an ~8 GiB margin). Read the repack log when a tensor type changes.
- **L2 holds CTAs × (current + prefetched) blocks.** 48 CTAs prefetching
  240 KB next-unit blocks beside a 10.5 MB activation overflowed the 24 MB
  L2 (1.65 GB DRAM for a 1.3 GB minimum); 120 KB blocks fit. Pace the
  next-unit L2 prefetch one piece per stage: front-loading it lost 5–10%,
  none lost 45%. A global tile-major unit order lost 20% (activation reuse
  distance); tile-major over one expert's items saved 14% on a 64-token
  fused kernel (concurrent CTAs share each block).
- **systemd-oomd acts on pressure, not on available memory.** A +1.6 GiB
  pinned pool left 3.6 GiB available, yet a 60 s cold prefill drove the
  user slice's memory pressure to 58% (> 50% for 20 s) and oomd killed
  the run. Budget pinned and device allocations against reclaim pressure.
- **CUDA free memory excludes the page cache.** During a 1M Ling-3.2
  prefill the SSD embedding rows' cache took up to 0.41 GiB of it, and the
  first long request grew 0.92 GiB past its graph: a serial lane priced
  with 640 MiB fell under its 4 GiB floor and refused the next request
  (503). A cache drop returns only the cache's share. [Ling-3.2 1M](../evidence/campaigns/2026-12/ling32-optimization.md#1m-context)
- **Drop caches before a model launch.** A previous run's page cache and
  the driver's freed-page pool stalled a 107 GiB A.X-K2 server at the
  guard's MemoryHigh (PSI 45%); the same launch after `clear_cache` came
  up at PSI 0. Then check `MemAvailable` itself: a reading 7 GiB low after
  the drop put a Ling-3.2 serving check's scope at MemoryHigh, where it
  re-read 975 GB of mapped weights in 27 minutes with the GPU idle, at PSI
  18%, under the 40% trip. A build just before a launch leaves memory
  fragmented, which the drop does not compact: after `make ci` two Ling-3.2
  loads stalled in direct compaction (2,700 stalls; PSI full 42% at 13.7 GiB
  available, where the guard stopped the first, then 35%), and the third
  loaded at PSI 0.
- **Finish downloads before a model launch.** A 31 MB/s `hf download`
  writing beside a 106 GiB ds41 load kept the page cache churning: the load
  peaked at PSI full 26.6%, and the first 2,048-row prefill's workspace
  growth reached 47.7% within 8 s, where the guard stopped it
  ([1214 record](../evidence/experiments/deepseek41-1214-spark-2026-12-15.md#serving)).
  Without a download the same model served a 66K prefill at PSI 0
  ([1017 record](../evidence/experiments/deepseek41-hvq-evaluation-2026-11-11.md#serving)).
- **Touch mapped file pages before the GPU reads them.** The kernel maps
  pages ahead with a clear access flag and clears it again when it ages
  them; the GPU's first read of each is then a fault. Products over a 0.85
  GiB mapping took 480–580 ms after `MADV_POPULATE_READ` and 36 ms after a
  CPU read of one byte a page (3–24 ms). Host-to-device copies from a
  mapping crawl the same way: PyTorch's `.to("cuda")` moved a mapped
  safetensors tensor at 4 MB/s until it was cloned first
  ([Ling-3.3](../evidence/campaigns/2026-12/ling33-gb10.md#images)).
- **A profiler shares the model's memory limit.** `nsys` inside the guard's
  scope took a 1M Ling-3.3 server past MemoryHigh, and the profile showed
  evicted file pages the plain server never pays for. Profile at a shorter
  context, and compare a surprising trace with an unprofiled run.
- **Probe a decode access pattern's read-only ceiling.** 240-byte rows per
  warp capped a read-only probe at 191 GB/s; the expert down kernel ran
  within 10% of it, so no prefetch variant could win.
- **Size a buffer a server keeps at each use.** ds41's Engram prefetch
  buffer kept the size of the first block declared; a 464-token tail
  declared first left every later 2,048-token block without a prefetch
  (0.25 s per block, 10-12% of prefill, for the life of the process).
  One prompt per CLI process never showed it: when a server runs slower
  than the CLI, diff the per-layer times of the same prompt.
- **Check 2 MiB blocks before a load that fills the host.** After two days
  up, 110.0 of 119.2 free GiB sat in order-9 blocks or larger and a 108 GiB
  load stalled in compaction at PSI 40%
  ([guard notes](../serving/host-memory-guard.md#fragmented-free-memory)).
- **Page out what a token rarely reads.** Dense full layers read every
  paged K/V block per token (7.17 GB at 1M: 0.86 tok/s), while a session's
  coldest 6.9 GB of experts took 0.01–0.15% of its routes. Replay a
  session's routes through an LRU before choosing what leaves the device.
- **A larger chunk is a memory change in every lane.** Inkling-2's 4,096-row
  default took 1.06 GiB of workspace and 0.31 GiB of each bank's rings from
  what funds the bank lane's checkpoint slots: `banks/partial` passed or
  failed on 0.3 GiB of free memory, and the two-bank server plan was refused
  after the open. Rerun `ds4 --serving-check` at the final head and start
  each documented plan; an earlier build's pass does not carry over.

## Attention and recurrent state

[Qwen GDN and QSA](../evidence/campaigns/2026-09/qwen38-long-context-prefill-2026-09-04.md) · [K2 NVFP4 attention](../evidence/campaigns/2026-11/k2h-vq-optimization-2026-11-25.md)

- **Check short appends on persistent kernels.** GLM's index walk gave a
  block sixteen rows. Four verify rows left 47 SMs idle and cost 1.37 ms
  per layer at 64K. The four-row fused tile took 19 µs. A 128-row append
  filled the GPU by splitting the pool tiles across blocks (0.22 ms).
- **Simulate a cache format first.** A writer switch storing
  quantize→dequantize values in the old layout measured Ling-3.1's FP8
  latents before any reader changed. Pick scales that keep values exact in
  the old type (E4M3 × 2^k is a BF16): real storage then matched the
  simulation bit for bit and every BF16 kernel stayed.
- **Raw tiles may not fit beside a decoded double buffer.** FP8 K/V
  attention tiles staged raw (2 × 17 KB) plus decoded halves (2 × 35 KB)
  needed 103 KB; producers loading the next tile into registers (LDG.128)
  and decoding into the halves fit in 68 KB and made Beam's 64K-frontier
  prefill attention 1.49× faster, byte-identical. When two 16-byte stores
  per lane share a bank group, alternate which one each lane issues first.
- **Select a large top-k by radix, not by sorting.** A decode row's
  top-2,048 of 8K keys took ~0.2 ms per layer in a chunk-sort-and-merge
  tree; one block of four 8-bit digit passes (per-warp histograms), then a
  counting and a writing pass, took 11 µs, and 2,048 prefill rows of 8K
  keys 0.44 ms against a block sort's 1.9 ms. Ties go by index.
- **Hold a recurrent state column in registers across verify rows.**
  Ling-3.1's KDA verify re-read and re-wrote its F32 state per row through
  L2: three rows 127 → 97 µs per layer, MTP decode +4.5%.
  One decode row at 255 registers lost 1.5%: dispatch by rows.
- **GQA decode attention is an MMA.** MiMo's 16 query heads per KV head are
  the m16 rows of an f16 MMA over one row of FP8 codes; choosing the k order
  per lane (dims 48t..48t+47 of a key, values 16g..16g+15) makes fragments
  contiguous. Lanes loading their own 16-byte segments capped a read-only
  probe at 150 GB/s; a block staging whole rows with contiguous cp.async
  reached 182-191 (64K-256K), 4.4x the per-key shuffle walk.
- **Widen an FP8 KV tile once per head pair.** Eight warps over two query
  heads of one KV head, the next tile's codes in registers during the MMAs:
  MiMo's prefill attention 8.9 -> 68-74 TFLOPS. A second f16 component of Q
  and P bought nothing against E4M3 keys; against exact f16 keys it did.
  E4M3 Q (one scale per row and head) makes the stored keys MMA fragments
  without widening: 69 -> 95 TFLOPS at 64K. Its error on random rows was
  100x f16 Q's, yet NLL pairs after 32K and 131K prompts stayed inside the
  accepted switches' band: gate operand formats on the model.
- **Ping-pong two head groups over a decoded tile pair.** K2-Horizon's NVFP4
  prefill tile (eight warps, two heads) decoded, scored and summed in step,
  idling the tensor pipe through each decode and softmax: 62 TFLOPS. Two
  decoded buffers, one head's warps decoding the next keys before consuming
  and the other's decoding the values after, overlapped them: 82 TFLOPS,
  tensor pipe 77.5% busy.
- **Store MMA partials as vectors.** A C-fragment lane's scalar stores touch
  a sector per row (24 per warp store): K2's decode split lost ~30 µs a
  call to them until the partial was padded to 16 bytes and stored as
  float4.
- **A low-rank table is a GEMM.** Inkling-2's sliding bias, `r · proj[:, d]`
  over 16 values, was written as 2 KB per row and head (201 MB per 2,048
  rows) and read once: 60% of the attention's warp cycles waited on those
  loads (13 TFLOPS). Ten BF16 MMAs per warp and tile into shared memory:
  3.75 → 2.15 ms, 8K prefill +10%. Rows of an odd length (87 entries)
  aligned every pair load and put a warp's lanes on 32 banks.
- **Stored NVFP4 keys are an MMA operand.** Inkling-2's 4-bit K pages feed
  `mxf4nvf4` unconverted; the query is three NVFP4 rows, each coding what
  the rows before miss (two left 4.6e-2 of the output's RMS, three 3.9e-3,
  beside 1.5e-3 for the BF16 score roundings): a prefill tile 53 → 88
  TFLOPS at 262K keys, with only the values decoded.
- **A norm over a split row comes from a Gram matrix.** Spreading a one-row
  attention residual over 24 CTAs needed the outputs' sum of squares before
  any output existed: the weights' quadratic form of the states' Gram
  matrix, reduced with the dots (16–42 → 8–14 µs a call, decode +5%).

## MoE, quantization and kernel scheduling

[GLM VQ register MMA](../evidence/experiments/glm53-vq-mma-2026-10-15.md) · [ERNIE worklists and grouped projections](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md)

- **Never leave a serial loop on one thread.** A one-thread top-8 over 288
  experts cost 56 µs per layer; a one-thread 20-iteration Sinkhorn 25 µs. Use
  warp argmax / one lane per element with the same operation order.
- **Fuse conversion chains.** Convert → cuBLAS GEMV → convert is three launches
  and ran at 147–178 GB/s; one direct kernel reading the F32 row reached 250.
- **Shared memory caps tiling.** 99 KiB opt-in per block (101,376 B). A 64 KiB
  E4M3 codebook leaves ~35 KiB for staging, so one CTA per SM; stage sizes and
  pipeline depth must be budgeted against it (BT=64 BF16 staging does not fit).
- **Tensor-core VQ is fragment-bound, not FLOP-bound.** Rebuilding BF16 weights
  per fragment cost 23 issued instructions per MMA (28% tensor use). E4M3
  codewords feed `mma.m16n8k32.e4m3` unconverted; promote every 128 K to FP32
  (tensor-core accumulation truncates). Choose the k order freely when A and B
  agree so each lane loads whole codewords. Next limits: MIO queue, barriers,
  operand-register MOVs (`"+f"` constraints), and the weight stream DRAM floor.
- **Dependent launch.** A GLM token runs ~1,300 kernels; PDL with weights
  staged before the wait gave +1.8% decode, bit-identical. CUPTI durations
  then include the wait: attribute with PDL off. ERNIE's ~430 Q8_0 MMVQ
  launches per token gained 1.6% with an L2 prefetch of their first two
  iterations before the wait; PDL on the persistent expert kernels gained
  nothing.
- **Keep copies inside the dependent-launch chain as kernels.** A driver
  `cudaMemcpy` D2D between two PDL launches hung the GLM VQ MTP prefill in
  ~60% of CLI runs (GPU idle, host spinning in the next copy; never under
  nsys or gdb). A copy kernel that waits like its neighbours fixed it.
- **Small copies and gathers lose.** TMA copies of 128-byte rows and
  register-prefetched indices made the FP8 prefill kernel 31–50% slower;
  tensor-core decode experts lost to SIMT (97 vs 212 GB/s, per-lane gathers).
- **Multi-token SIMT GEMV is load-latency bound.** At three tokens the Q4_K
  dot stalls on each token's input loads (long scoreboard, 40% issue); the
  vendored MMQ/MMVQ stay at 150–190 GB/s. A BF16 MMA over the exact 4-bit
  integers runs 2–8 tokens at the one-token cost; stage 2,304-byte row
  segments (576-byte ones lost DRAM locality).
- **Time a one-token product with everything cold.** INTELLECT-4's 33 MB
  E4M3 products lost 8–10 µs of 137 to weights whose pages a loop over a few
  copies keeps mapped: rotate through tens of GB. And a value read after the
  sum, a row scale or the residual the row lands on, is a second DRAM wait
  that a reused buffer hides: load it with the weights (41 → 33.5 µs for an
  8 MB product). Rows of 2,048 columns and more split over a CTA's warps
  keep every SM busy to the end.
- **Apply the VQ gain after the dot.** Rounding gain·codeword to BF16 per
  weight was half the expert dot's instructions; one FP32 multiply after
  the dot made 2–4-row verify experts 10–13% faster (one row is DRAM-bound).
- **Read ptxas spills before tuning.** Sixteen warps of 128 registers
  spilled the GLM flash kernel's O and Q (34 GB of local traffic per 8K
  call, L2 at 84%); eight warps of 255 registers held them: 32.3 → 18.2 ms,
  bit-identical. 16-byte cp.async copies 64 bytes apart fetch each 32-byte
  sector twice; copy rows as contiguous 512-byte warp spans.
- **Mixed-input GEMMs: dequantize in producer warps.** HMMA saturates with
  four warps per SM on an MMA-dense stream. Consumers that convert 4-bit
  weights between MMAs, synchronized per stage, alternate conversion and
  MMA bursts: 62% tensor pipe. Producer warps writing dequantized A
  fragments (full/empty mbarriers, persistent CTAs) leave consumers LDS +
  HMMA: 82–84 TFLOPS of the 108 FP16 peak, against MMQ's 61 TOPS of INT8,
  whose per-k32 scale epilogue was 74% of its instructions.
- **Keep dependent loads off unit boundaries.** Per-stage `map[]` loads
  and divisions in producers and `map → scale` chains in epilogues were
  the largest stall of a warp-specialized VQ gate. A tiny kernel writing
  each pair's token row and scale, metadata loaded one unit ahead, and the
  unit record passed to consumers inside the ring (a 16-byte cp.async in
  stage 0) took it from 5.0 to 4.0 ms, bit-identical.
- **ptxas reorders `mma.sync`.** `asm volatile` orders only NVVM; with two
  A fragments alternating across MMAs ptxas rebuilt one A register quad
  with four MOVs per QMMA. For VQ codewords (8 bytes = k 4q..4q+3,
  16+4q..16+4q+3) compute tokens × weights^T: a codeword is exactly an
  m16n8k32 B fragment (one LDS.64, no MOVs) and tokens are A via
  ldmatrix.x4 once their rows are stored in the matching k order. Results
  stayed bit-identical: the k32 reduction is symmetric in A and B.
- **Runtime indices into struct arrays go to the stack.** `item.main[m]`
  with a runtime `m` gave an 80-byte stack frame and local loads in a copy
  loop (13.7 → 10.8 ms after a ternary select). Read ptxas stack sizes,
  not only spill counts.
- **mbarrier waits need a suspend hint.** `try_wait` spin loops were 19% of
  a kernel's issued instructions; the suspend-time operand (CUTLASS uses
  0x989680) parks the warp in hardware.
- **Verify rows meet in L2 when every row walks the same order.** One
  launch with a CTA group per verify row (each stages only its row) and
  one task order across groups streamed each shared expert about once:
  MiniMax's 4-row expert verify ran 1.3-1.6x faster per layer. An
  input-union kernel did not fit (three 6,144-wide rows beside a 66 KiB
  book exceed 99 KiB). One row keeps the expert-major order.
- **L1 bank conflicts also hit `cp.async.ca`.** Rows 1,152 B (9 x 128 B)
  apart put all 32 lanes of an 8-byte copy on one bank pair (32
  wavefronts); rotating each lane's piece order spread them over three
  and cut MiniMax's R13 expert gate 6%, bit-identical.
- **Probe an estimate before building on it.** A model of the expert
  kernel projected 25-35% from a k-outer loop with per-row activation
  scales; the harness ran it even, and loading the next stage's codewords
  between a stage's MMA halves ran 11% slower (consumers holding two of
  three ring slots starve the producers).
- **Decode Q4_K by block, not by element.** A column pass (`W^T x`) that
  decoded one Q4_K value per thread and row ran at 25 GB/s; lanes decoding
  whole 256-blocks (`glmvq_q4_acc`'s layout) with partial rows summed in
  warp order ran 4.5x faster.
- **Give a one-row kernel more than one SM.** A gated RMSNorm with two
  rank-16 BF16 projections (458 KB) in one block took 42 µs per row;
  recomputing the norm in 16 blocks for `W_down` and splitting `W_up` over
  28 took 13 µs, bit-identical.
- **TF32 is exact for BF16 values.** An F32 GEMM whose operands are
  BF16-rounded (norm rows, widened BF16 weights) runs on TF32 tensor cores
  with exact products: Ling-3.1's router 1.43 → 0.66 ms per 4,096 rows
  (BF16 rows on BF16 MMA: 0.36 ms).
- **Group decode launches only where PDL cannot overlap them.** One token's
  five KDA projections in one stream launch: decode +3.3%; the same grouping
  on q4m at verify widths: 7% in a harness, 0% in the model.
- **Share a kernel across element types as a kernel template.** Moving
  GLM VQ's flash tile into a `__forceinline__` device body for an F16
  sibling changed the BF16 kernel's SASS (1,728 → 1,704 instructions, two
  more spills); a templated `__global__` plus `static constexpr auto
  name = kernel_t<T>` kept it identical and its call sites unchanged.
- **Port a sibling family's kernels before writing new ones.** GLM's
  mixed artifact ran SIMT attention, index scores, mHC and KDA beside the
  VQ path's tensor-core versions of the same algebra: reusing them on F16
  caches took 8K prefill 216 → 806 tok/s and decode 15.2 → 19.1.
- **Read-time guards make write-side scrubs dead.** Every routed MMQ
  ended with a non-finite scrub of its F32 output while its consumers
  (weighted SwiGLU, moe_sum) already zero non-finite values at read: 0.5
  of an 8K GLM prefill's 12.7 s, byte-identical once removed.
- **Fit chunk effects before raising the chunk.** GLM mixed routed MMQ
  fit a + b/rows (b = the 1.95 GB/layer expert stream), yet 4,096-row
  chunks lost 6.4% at 8K and doubled the 2.9 GiB workspace (cause not
  isolated). Measure the whole prefill before moving the chunk cap.
- **4-bit mantissas times power-of-two scales are an exact INT8 MMA.**
  ds41's index scores (E2M1 q and keys, one scale per 32 dims) on s8
  tensor cores are exact per block in s32: a 2,048-row block at 59K took
  841 -> 50 ms of scores, logits identical in the model.
- **Read the official activation format before keeping BF16.** DeepSeek
  V4.1 quantizes GEMM inputs to FP8. E4M3 activations on unconverted
  codewords took ds41's prefill experts 30.1 -> 16.8 ms per 2,048-row
  layer; KL to the original stayed at 0.277 and the pairwise KL (0.020)
  beside the chunk-size switch (0.015).
- **Prefetch in storage order, not read order.** A routed FP16 GEMM read
  32 bytes of each of 128 Q5_K rows (1 KB apart) per stage: L2 hit 62 %.
  `cp.async.bulk.prefetch.L2` of each 176-byte super-block two blocks ahead
  made it 26 % faster; the next work item's contiguous tile, one piece per
  stage, another 4-8 %
  ([playbook 2.6](../playbooks/optimization.md#26-kernel-tuning-last)).
- **A rotated prefetch register waits at the move.** `w = w1; w1 = wn` at a
  stage's end stalls on the load into `wn` issued at its start; index the
  sets by the unrolled stage number instead (-11 %).
- **Round where the value is written.** A BF16 scrub after MMQ re-read
  2,048-row outputs far larger than L2 (0.64 s of a 9.65 s ERNIE 8K
  prefill). The same finite-then-BF16 boundary in MMQ's write-back (after
  the last stream-k partial) and in MMVQ's write produced identical
  values and improved prefill by 7% and decode by 3.4%.
- **Compare one-row Q8_0 GEMV with MMVQ.** An F32-input GEMV over
  shared-memory rows left two to four warps per CTA at K >= 8,192.
  It reached 60–116 GB/s against MMVQ's 247 and reduced ERNIE decode
  throughput by 18%.
- **Keep MMVQ's one-row grid at verify widths.** For two to eight columns
  the vendored MMVQ gives each CTA two rows, halving the grid. At ERNIE's
  three DSpark verify rows q_up fell from 253 to 223 GB/s and the 2,048-row
  matrices from 223 to 192. One row per CTA keeps each row's lane and warp
  split (bit-identical) and recovered 1.5 ms per cycle (+1.5–2.9% DSpark
  decode); only the 512-row matrices lost 0.04 ms.
- **Prefetch to L2 where tasks hop between matrices.** ERNIE's persistent
  expert kernels lost 16% when one decode row asked L2 for the next task's
  rows (tasks stream one expert in order) and gained 4–13% at two to four
  verify rows, whose tasks interleave experts; end to end DSpark-2 gained
  0.5% and four rows lost 0.4%. More warps per CTA at fewer registers
  lost 3–12% at 20 warps and doubled gate/up at 24 ([ERNIE verify levers](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r4.md)).
- **Stage byte-granular Q8_0 rows with 16-byte copies.** Lanes reading
  34-byte blocks a byte at a time held ERNIE's grouped decode projection at
  228 GB/s and its Markov head, in a loop the compiler left rolled, at
  146 GB/s. Warp or CTA staging by 16-byte copies before the same dot reached
  250 GB/s and cut the Markov head by a third, bit-identically.
- **Stage decode codebooks once per SM.** ERNIE's per-pair expert CTAs each
  staged 66 KiB of books before their rows (134 GB/s). One persistent CTA
  per SM staging them once, the next task's block loaded under the current
  dot, reached 195 GB/s bit-identically (decode +6.8%).

## Numerics, speculation and cache reuse

[Ling-3.1 numerical gates](../evidence/campaigns/2026-10/ling31-optimization-2026-10-28-followup.md) · [DeepSeek prefill and draft acceptance](../evidence/campaigns/2026-11/deepseek41-optimization-2026-11-12.md)

- **Numerical tolerance.** Use an existing configuration change as the noise
  reference (GLM 8K frontier, 512 vs 1024 chunks: logit RMS 0.23, KL 2.3e-7).
  Pure scheduling changes come out bit-identical for free, which makes their
  A/B trivial; never pay speed or effort for bit identity elsewhere.
- **Noise grows with context.** Ling-3.1's 1,024- vs 2,048-row chunk KL is
  0.0002 at 32K and 0.08 at 128K (argmax flip). Gate KV and weight formats
  against it at the same long frontiers, plus teacher-forced NLL after
  32K–128K prompts; short receipts cannot see cache precision.
- **MTP verify widths are their own regime.** A 2-4 row forward falls off
  every one-row direct kernel onto convert + cuBLAS unless each kernel takes
  rows; that fallback was 15 of 70 ms per GLM one-draft step. Give direct
  kernels a token loop that reuses each weight load.
- **Expert overlap decides draft depth.** Consecutive GLM tokens share few of
  their top-8 experts (4 rows: ~26 unique of 32), so routed-expert bytes grow
  almost linearly with verify rows; an expert-union kernel saved under 10%.
  Prefer one or two drafts; measure the expert union before deeper drafts.
- **Drafts need the prompt.** A draft layer whose KV starts at decode drafts
  blind at first (GLM one-draft acceptance 0.63 → 0.97 within one run).
  Fill its KV during prefill. Check generated text for loops: a repeating
  bench continuation accepts ~100% and overstates MTP gains. Sliding-window
  draft blocks see only their window: MiMo's (128 positions) gained 5-8%
  acceptance from the prompt and verify rows.
- **Frontier logits are chaotic in a 60-layer MoE.** Two accepted MiniMax
  attention paths (F32 vs BF16 P) differ by logit rel-RMS 0.15-0.76 and KL
  up to 14 at single frontiers, greedy tokens within a few tokens. Gate
  value changes on paired NLL and top-1 over many assistant positions
  (`tests/minimax_quality`), not on single-position logits.
- **Host sampling is decode time once drafts verify sampled rows.** Sorting
  MiMo's 152,576 logits for top-p took 13 ms per draw on a Grace core, and a
  sampled MTP2 step draws up to four times: 127 ms against 79 greedy.
  Sorting the head first (tokens ≥ 1e-3 of the top probability, the full
  order's prefix) took the step to 83 ms: sampled code 18.4 → 32.7 tok/s.
  Time a sampled request whenever drafting or the sampler changes.
- **cuBLAS is not a GEMV at verify widths.** Hy4's BF16 projections of
  2-4 rows ran cuBLAS' sm80 wmma GEMM (16x16 tiles, one warp per CTA) at
  217-235 GB/s; a warp per output row loading each weight once for all
  rows, in the one-row order, ran 233-258 and made verify rows equal
  decode rows.
- **A value change moves greedy text, and with it MTP decode.** After
  FP8 prefill experts, 5 sweep frontiers decoded 34.1 -> 32.0 tok/s with
  equal round times: other continuations, other draft acceptance. 32
  prompts showed no change (32.09 vs 31.94, se 0.24). Compare decode
  after a prefill change over many prompts, and read rounds, accepted
  drafts and round time, not tok/s alone.
- **Price a draft trial in bytes first.** A two-draft Inkling-2 trial reads
  1.81 plain tokens' weights (three verify rows route to 1.93 rows' experts;
  the drafter and a second head read add 2.3 GB): no kernel pays below 1.81
  kept tokens. It took 2.14 tokens' time; that gap is what kernels can give.
- **Check the bank fork when changing prefill chunks.** At 2,048-row
  chunks ERNIE's 852-token prompt forked at 426, off the prefill grid.
  The bank checks agreed on 2 of 16 greedy tokens across the two
  chunkings. A 2,750-token prompt forked at 2,048 and passed.
- **Replay drafted states at the capture's widths.** The MTP gate reached
  a drafted block by one-row decode and cut a step's budget mid-stream.
  Where verify rows round apart from one-row rows (Hy4, ERNIE), a
  prefill-only rounding change flipped the item while the width-matched
  target replay stayed exact. Replaying the captured steps fixed it.
