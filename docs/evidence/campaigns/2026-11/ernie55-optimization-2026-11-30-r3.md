# ERNIE 5.5 Flash Preview hVQ on GB10: prefill, decode and DSpark rounds

This campaign runs from main `1feba973` to `02d451e4` on the artifact of the earlier reports (release manifest SHA-256 `fdd0677983509765036d4e585a72c6e638307b49f0c68271f2f1c9ab1b39a958`). Seven prefill rounds, five plain-decode rounds and three DSpark verify and proposal rounds were adopted; six decode rounds were rejected.

Across six 2K–64K story frontiers, mean prefill rose from 1,029.67 to 1,173.73 tok/s and plain decode from 19.04 to 19.92 tok/s on the same boot. A cold 8K prefill rose from 1,018.28 to 1,172.44 tok/s. With two DSpark proposals, a cold 2K story with 128 greedy outputs decoded at 23.46 instead of 21.42 tok/s. [Final comparison](#final-comparison)

Each comparison used fresh processes on cores 5–9 and 15–19 of one binary, with each round's `DS4_ERNIE55_*` switch at `0` alone, a 2 GiB host reserve and trip point, a 40% full-PSI limit and a page-cache drop before loading. The 3,976 busy SM clock samples of the session's runs read 2,177–2,190 MHz. On boot `d1c5b5bb`, `nvidia-clocks.service` applied the 300–2,200 MHz policy; its systemd enablement state was `disabled`. The final profiling-enabled Rust benchmark had SHA-256 `99745e04c37a5964f072028666891294385bfe5fd72a63bc2eb08e18d0ac4751`, built with CUDA 13.5.37 and driver 620.70.10. Nsight Systems 2026.5.2 captured the full model.

Prefill rounds timed a cold 8,192-token story prefix with 16 greedy outputs. Decode rounds timed a cold 2,048-token prefix with 128 greedy outputs, plain and with two DSpark proposals. The decode rate includes the first step. Each prefix starts at the beginning of the same input, four copies of `tests/long_context_story_prompt.txt` each followed by one LF.

## Prefill rounds

The base trace of a cold 8,192-token prefill (7.98 s, GPU busy 95.0%) put routed experts at 25.5%, dense Q8 MMQ at 21.0% and the three mHC kernels (`ernie_hc_dots`, `ernie_hc_split`, `ernie_hc_post`) at 13.3%. The query head norm took 4.5% and BF16 packs 2.6%.

**P1 · BF16 mHC streams (`DS4_ERNIE55_HIDDEN_BF16`).** The four residual streams are BF16-valued: the embedding is BF16 and `ernie_hc_post` rounds every write. Stored as F32 they cost 128 MB per 2,048-row pass, read by the dots and the split and read and written by the post, twice per layer. BF16 storage halves those bytes with the same values.

**P2 · The block mix's BF16 operand (`DS4_ERNIE55_MIX_PACK`).** Six cuBLAS projections per HCA, DSA and MoE block (compressor, index key and weight, routers) each packed the same mHC input to BF16 again. The split now writes the input's BF16 copy beside it once.

**P3 · The shared expert added in the mHC post (`DS4_ERNIE55_POST_ADD`).** `ernie_add` read the MoE branch and the shared expert's output and wrote the sum (96 MB per 2,048-row layer) before `ernie_hc_post` read it again. The post now adds the shared output as it reads the branch.

**P4 · Embedding rows read ahead (`DS4_ERNIE55_EMBED_PREFETCH`).** The host gathered each chunk's 2,048 BF16 rows from the mapped SSD part one page fault at a time, and the GPU idled 184 ms before the first cold chunk. `MADV_WILLNEED` on each gather's rows and on the next chunk's rows ports Beam's read-ahead.

**P5 · Mapping slices shared by eight rows (`DS4_ERNIE55_HC_ROWS`).** Each `ernie_hc_dots` CTA staged a 49 KB slice of the F32 mapping for eight rows, 8,192 stagings per 2,048-row mix. Prefill warps now take eight rows each.

**P6 · q_up on BF16 tensor cores (`DS4_ERNIE55_QUP_BF16`).** The 32,768 × 1,024 Q8_0 projection ran on MMQ at 37.6 TOPS and wrote 268 MB of F32 per chunk, which the head norm read and wrote again (2.18 ms) before a RoPE pass (0.33 ms). Chunks of at least 1,024 rows decode q_up to BF16 in the idle expert intermediate, run one BF16 GEMM storing BF16 rows, and apply the head norm and RoPE in one pass. The activations stay BF16 instead of MMQ's Q8_1.

**P7 · BF16 queries in the HCA tile (`DS4_ERNIE55_QUERY_BF16`).** The tile packed F32 queries to BF16 A fragments on load. On the P6 path the fused norm stores BF16 queries directly, halving the tile's query reads.

| Round | Cold 8K prefill tok/s, switch off → all on | Gain | Values |
|---|---:|---:|---|
| All prefill rounds off → on (P1–P6) | 1,024.42, 1,023.06 → 1,126.69, 1,132.27 | +10.3% | KL 2.47e-7 (P6) |
| P1 | 1,077.83, 1,070.40 | +5.2% | Identical |
| P2 | 1,114.90, 1,120.17 | +1.1% | Identical |
| P3 | 1,120.52, 1,120.81; later 1,159.07, 1,154.05 → 1,159.46, 1,161.18 | +0.8%, +0.3% | Identical |
| P4 | 1,108.81, 1,108.75 | +1.9% | Identical |
| P5 | 1,119.38, 1,115.57 | +1.1% | Identical |
| P6 | 1,096.38, 1,099.79 | +2.9% | KL 2.47e-7 |
| P7 | 1,127.35, 1,125.92 → 1,159.46, 1,161.18 | +3.0% | Identical |

The all-rounds row and P1–P6 come from one binary's second round (all on 1,126.69 and 1,132.27); P7 and the P3 repeat ran on a later binary. P3 also measured 1,027.26 and 1,034.75 → 1,046.02 and 1,050.51 tok/s on the 2K prefix and left plain decode unchanged (20.17, 20.19 → 20.17, 20.17).

## Decode rounds

The base trace of 63 plain decode steps after a cold 2,048-token prefix took 53.2 ms per token with the GPU busy 97.5% of the range. A step reads about 10.6 GB: 6.89 GB of Q8_0 body matrices through MMVQ (28.5 ms, 241 GB/s), 1.32 GB through the grouped HCA projection (5.86 ms), 0.68 GB of BF16 routers and compressors (cuBLAS GEMVs 3.10 ms and their packs 0.18 ms) and 1.74 GB of selected expert codes (9.06 ms, 192 GB/s). That is a 44 ms floor at 240 GB/s.

**D1 · BF16 projections read F32 rows in place (`DS4_ERNIE55_BF_GEMV`).** The compressor, index and router projections (170 per token) each packed the BF16-valued input, ran a cuBLAS GEMV and, for the index rows, a rounding pass. Rows 1–4 now use the GLM VQ BF16 dot (`glmvq_bf16_decode`), which reads the F32 input once and keeps each row's FMA order at every width.

**D5 · Latent norms with their RoPE (`DS4_ERNIE55_NORM_FUSE`).** Each HCA layer launched the q and kv latent norms, the query head norm and two RoPE passes. One launch now normalizes both latents and rotates kv; the query head norm and RoPE share another, in place at decode widths.

**D7 · Decode Q8 GEMVs launched with PDL (`DS4_ERNIE55_Q8_PDL`).** About 430 MMVQ launches per token each waited for their predecessor before loading a weight. A Q8_0-only instantiation of the vendored MMVQ, launched with programmatic dependence, prefetches its first two iterations' weight blocks into L2, opens its own dependents and then waits for the activation. With every decode round on, idle time between kernels fell from 1.34 to 0.85 ms per token.

**D9 · Staged rows for the grouped decode projection (`DS4_ERNIE55_GROUP_ROWS`).** The grouped Q8 kernel read each lane's 34-byte blocks a byte at a time: 156 µs for 35.65 MB per layer (228 GB/s). A warp now stages its 4,352-byte row with 16-byte copies; lane l still takes blocks l + 32j, so every integer dot, its F32 order and the shuffle reduction are unchanged. The projection took 5.29 instead of 5.87 ms per token (250 GB/s).

**D10 · Staged MLA decode projections (`DS4_ERNIE55_MLA_ROWS`).** Key absorption and value expansion read 34-byte blocks in strided pieces and again for each verify row (48 and 67 µs per DSA layer). A CTA stages its weight slice once and serves every row with the same FMA order; value expansion fell to 44 µs.

| Round | 2K decode tok/s, switch off → all on | Gain | Values |
|---|---:|---:|---|
| All decode rounds off → on | 19.34, 19.35 → 20.15, 20.18 | +4.2% | Changed |
| D1 | 20.04, 20.00 | +0.7% | Changed |
| D5 | 20.06, 20.07 | +0.5% | Changed |
| D7 | 19.84, 19.83 | +1.6% | Identical |
| D9 | 19.94, 19.95 | +1.1% | Identical |
| D10 | 20.10, 20.09 | +0.3% | Identical |

D1 and D5 change FP32 order: with every decode round off and on, the 128-token streams first differ at token 81. Both passed the gate below. Traces of 63 steps fell from 52.99 to 50.71 ms per token.

## DSpark rounds

With two proposals, a trace of 64 tokens after a 2K prefix on the round-4 build took 78.3 ms per cycle for 1.94 kept tokens: 8.8 ms proposing and 69.5 ms verifying three rows. The proposal spent 3.4 ms in the shared LM head, 0.75 ms in the Markov head and 1.1 ms in the draft experts. Verification spent 31.8 ms in MMVQ, 22.4 ms in the routed experts and 6.2 ms in the grouped projection. MMVQ streamed the same 6.9 GB as one-row decode at 219 instead of 240 GB/s; the 2,048-row matrices fell from 223 to 192 GB/s and q_up from 253 to 223.

**D12 · One row per Q8 GEMV CTA at verify widths (`DS4_ERNIE55_Q8_ROWS`).** The vendored MMVQ gives each CTA two rows for two to eight columns, halving the grid that one-row decode uses. At two to four columns each CTA now takes one row. Per verify cycle q_up went from 5.89 to 5.31 ms (248 GB/s against 253 at one row), the 2,048-row matrices from 5.81 to 5.39 ms and the 4,096-row matrices from 11.38 to 11.06 ms; the 512-row matrices lost 0.04 ms. Every row keeps the two-row CTA's lane and warp split, so its sum is bit-identical; `tests/test_mmq_parity` checks one-row against two-row output for 2–4 columns with plain and dependent launches. Other families' 285 MMVQ instantiations kept their SASS.

**D13 · Grouped projection inputs in 16-byte reads (`DS4_ERNIE55_X_VECTORS`).** Each lane read each token's 32 quantized inputs per block as eight 4-byte loads (27 loads per block for three rows). Two 16-byte loads feed the same dot.

**D14 · Staged Markov rows (`DS4_ERNIE55_MARKOV_ROWS`).** The Markov head read each 272-byte Q8_0 vocabulary row by byte loads in a loop the compiler left rolled, 0.37 ms per proposal (146 GB/s over 54.7 MB). A CTA now copies its eight rows to shared memory in 16-byte pieces before the same FMA chain and warp sum.

| Round | DSpark-2 decode tok/s, switch off → all on | Gain | Values |
|---|---:|---:|---|
| D12 | 22.45, 22.47 → 22.78, 22.94; 22.73, 22.89 → 23.38, 23.39 | +1.5–2.9% | Identical |
| D13 | 23.31, 23.31 → 23.38, 23.39 | +0.3% | Identical |
| D14 | 23.30, 23.33 → 23.38, 23.39 | +0.3% | Identical |

Two traces in fresh processes, all three off then all on, measured 24.81 → 25.53 tok/s over 32 identical cycles. Verify time per cycle fell from 69.17 to 67.08 ms: MMVQ 31.65 → 30.11 ms and the grouped projection 6.10 → 5.47 ms. The Markov head fell from 0.74 to 0.49 ms per cycle. Back-to-back traces in the opposite order inverted the totals through slower routed experts in the first process (gate/up 15.73 versus 14.51 ms) while the targeted kernels kept their savings; the expert kernels are the same code in both arms.

## Rejected rounds

| Round | Change | Switch off, tok/s (on: 19.63, 19.64) | Why it was removed |
|---|---|---:|---|
| D2 | Decode experts launched with PDL; the router opened the dependent launch | 19.65 | No gain: the router and gate/up tails it hid were a few microseconds |
| D3 | The down kernel loaded each task's block under the previous dot | 19.68 | No gain; sixteen warps per SM already hid the load latency |
| D4 | HCA decode attention over sixteen warps instead of eight | 19.67 | No gain at 2K; the doubled merge cancelled the shorter key walk |
| D6 | Decode mHC dots over 128 mapping slices | 19.71 | Slower: a runtime slice count stopped the split from issuing its 32 partial loads together |
| D8 | The ten-expert selection on one warp | 19.86 | Slower: one warp ran the 2,448-instruction selection serially where 512 threads shared it |
| D11 | Verify rows walk each expert matrix in order (DSpark-2: on 22.78, 22.94) | 23.37, 23.26 | Slower: interleaved verify rows meet shared experts in L2 |

At width three, 82% of a layer's 30 (row, expert) pairs name distinct experts (62,086 of 75,600 over 2,520 layers). D11's loss confirms that the interleaved order already serves the other 18% from L2, but each pair still decodes its codes.

## Numerical gates

Bit-identical rounds kept byte-identical frontier logits and greedy IDs against their switch. Teacher-forced novel text after 8K and 32K story prefixes (64 positions each) compared the start configuration with the final values, beside configuration switches this family already accepted.

| Comparison | 8K mean NLL | 32K mean NLL | Mean abs. paired ΔNLL, 8K / 32K | Changed top-1 IDs, 8K / 32K |
|---|---:|---:|---:|---:|
| Accepted 1,024-row chunks | 1.9113 → 1.8157 | 2.9123 → 2.9422 | 0.170 / 0.182 | 6 / 2 |
| Accepted `DS4_ERNIE55_HCA_SPLIT=0` | 1.9113 → 1.8724 | 2.9123 → 2.9317 | 0.113 / 0.106 | 2 / 2 |
| Accepted `DS4_ERNIE55_MLA_PROJ=0` | 1.9113 → 1.8971 | 2.9123 → 2.9640 | 0.139 / 0.167 | 3 / 3 |
| Prefill rounds | 1.9113 → 1.8627 | 2.9123 → 2.9573 | 0.151 / 0.163 | 4 / 5 |
| Decode rounds after the prefill rounds | 1.8627 → 1.8978 | 2.9573 → 2.9337 | 0.152 / 0.107 | 6 / 6 |
| Start → final | 1.9113 → 1.8978 | 2.9123 → 2.9337 | 0.189 / 0.136 | 7 / 5 |

These runs used the round-4 build; D12–D14 and P3 are bit-identical. The final chose the corpus token at 41 of 64 positions at 8K (start 39) and 30 at 32K (start 30). Each phase alone stays within the accepted references; together the 8K movement (0.189) exceeds the largest reference (0.170) by 0.019, as two independent perturbations add. The P6 8K frontier moved by KL 2.47e-7 with the same 16 greedy IDs, below the 2.73e-7 between 2,048- and 1,024-row chunks on the same binary.

## Final comparison

Main and the final build ran back to back in fresh processes, one run per workload and build.

| Workload | Main `1feba973` | Final | Change |
|---|---:|---:|---:|
| 2K–64K mean prefill, six frontiers | 1,029.67 | 1,173.73 | +14.0% |
| 2K–64K mean plain decode | 19.04 | 19.92 | +4.6% |
| Cold 8K prefill | 1,018.28 | 1,172.44 | +15.1% |
| Cold 2K prefill, then 128 plain decode | 901.01, 19.28 | 1,040.88, 20.16 | +15.5%, +4.6% |
| Two proposals, 128 outputs (ms/step, steps) | 21.42 (81.9, 73) | 23.46 (75.8, 72) | +9.5% |
| Three proposals, 128 outputs | 20.26 (92.9, 68) | 21.35 (84.4, 71) | +5.4% |
| 1M allocation: cold 131,072 prefill, then 32 decode | 1,013.02, 18.11 | 1,128.59, 19.18 | +11.4%, +5.9% |
| 1M allocation: 4,096-token append to 135,168, then 32 decode | 945.91, 18.43 | 1,043.69, 19.26 | +10.3%, +4.5% |

At 131,072 and 135,168 tokens the frontier KL was 3.0e-9 and 1.9e-10, and both 32-token streams matched. The changed values moved the 2K 128-token greedy streams from token 81, and with them the verify steps; time per step fell 7.4% with two proposals and 9.1% with three. Two proposals stay ahead of three, so the server's automatic depth is unchanged.

| Frontier | Main prefill | Final prefill | Main decode | Final decode | Frontier KL(main ‖ final) |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 893.75 | 1,050.04 | 19.07 | 20.09 | 9.9e-7 |
| 4,096 | 1,065.52 | 1,218.11 | 19.14 | 20.05 | 9.0e-7 |
| 8,192 | 1,069.14 | 1,215.47 | 19.10 | 19.98 | 2.5e-7 |
| 16,384 | 1,069.60 | 1,205.93 | 19.06 | 19.95 | 1.4e-6 |
| 32,768 | 1,047.79 | 1,187.43 | 19.03 | 19.82 | 6.1e-8 |
| 65,536 | 1,032.24 | 1,165.43 | 18.83 | 19.62 | 2.7e-9 |

The highest-scoring ID matched at all six frontiers, and five of the six 32-token greedy streams matched. At 16,384 tokens the streams first differed at output token 2, the near tie where the previous campaign's streams also parted. [Raw CSV](../../../../speed-bench/gb10_spark_ernie55_hvq_02d451e4.csv) · [Run conditions](../../../../speed-bench/gb10_spark_ernie55_hvq_02d451e4.meta.txt)

## Serving checks

`ds4 --serving-check` on the final binary with the 2,750-token checklist prompt passed all ten target items, and all eleven DSpark items at two and at three proposals, with no undeclared or wrong items.

## Where the final run spends time

A plain decode token now takes 50.7 ms against the 44 ms read floor. MMVQ streams its 6.89 GB at 240 GB/s and the grouped projection at 250 GB/s; the routed experts remain the slowest stream at 192 GB/s.

A two-proposal cycle verifies three rows for 67.1 ms and proposes for 8.7 ms. Three levers remain measured but open:

- Shared verify experts. 18% of the 30 (row, expert) pairs repeat an expert another row selected. Decoding each shared expert's codes once per weight row for every selecting row would remove at most about 4 of the 22.4 ms of verify experts, if code decoding rather than DRAM bounds them.
- Host gaps. The host spends 0.94 ms per cycle between proposal and verify. In nine of 32 cycles it took about 1.7 ms to gather the verify rows' BF16 embeddings from the mapped file. After each commit's 805 KB logits-row read, which the host checks value by value for finiteness, 0.12 ms pass before the next upload. Keeping the 1.65 GB embedding table resident would trade memory for the first item.
- Small Q8 matrices at verify width. The 512-row matrices lost 0.04 ms per cycle to one-row CTAs; a row-count threshold could keep their two-row CTAs.
