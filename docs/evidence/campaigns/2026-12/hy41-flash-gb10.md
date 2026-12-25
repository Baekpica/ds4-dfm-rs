# Hy4.1-flash VQ on GB10

The release holds a Q8_0 body, 41 expert files in the sign-split `HSS4` code, four BF16 Engram tables, the vision tower and two DFly2.1 files. The measurements use the public release at `f881ea63a1ae22e9df018ec7aebeb507cc302097` and the source at `e08355106a4203e212bc512c809912a28d2509ff`. [GGUF revision](https://huggingface.co/Baekpica/Hy4.1-flash-VQ-GGUF/tree/f881ea63a1ae22e9df018ec7aebeb507cc302097) · [Source revision](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff)

One DGX Spark ran CUDA 13.5.79, driver 620.70.10 and `sm_121a`. The clock service held 300–2200 MHz and busy samples read 2184–2190 MHz. Each run used a fresh process, one GPU owner, the 2 GiB host reserve and trip floor unless stated, and the repository's `speed-bench/promessi_sposi.txt`. Rates exclude weight loading. Prefill counts the tokens since the preceding frontier.

## What the Hy4 graph needed

Hy4.1-flash keeps Hy4-flash's trunk, tokenizer and output protocol. Three parts differ.

| Part | Hy4-flash MXQ | Hy4.1-flash VQ |
|---|---|---|
| Routed experts | Q4_K / Q5_K blocks | `HSS4`: 12-bit magnitude index, 4 signs and a 4-bit residual index per four weights, F16 gain per 128 columns |
| Engram rows | 96 E4M3 codes and a BF16 scale, 41 per 4 KiB page | 96 BF16 values, 21 per page, normalized once |
| Drafter | DFly2: five drafts, one fused cache row | DFly2.1: seven drafts, three fused rows, a rank-128 logit correction per slot |

The server maps the new variant to Hy4's output syntax. Before the mapping an answer stayed in `reasoning_content` behind an unsplit `</think:opensource>`, and an image request returned 503.

## Expert kernel

A block on GB10 can opt in to 101,376 bytes of shared memory. Hy4's tile kernel fills it with four stages of 24,592 bytes. The books as FP16 take 32.9 KiB a projection and do not fit beside them. As E4M3 they take 16.5 KiB: 4,096 magnitude words of four bytes and 16 residual entries kept in FP16. One XOR flips the four signs of a magnitude word. The down and unfused kernels keep three stages beside one book (90,288 bytes), the fused gate and up kernel two stages beside two books (82,208 bytes).

Against the conversion's FP32 outputs for three experts of layer 6, the kernel's relative L2 error was at most 0.0041 with BF16 rows and 0.0037 with F32 rows, at 1, 2, 5 and 70 rows, fused or not. The up projection alone differed by 0.0003, and a NumPy model of FP16 weights and operands by 0.0005. The rest is Hy4's SwiGLU, which rounds gate, up and the product to BF16.

On layer 1's weights with skewed routes, 2,048 tokens took 14.8 ms for gate, up and down. Hy4's Q5_K experts took 11.0 + 7.5 ms on its layer 10 in the [Hy4 record](../2026-11/hy4-optimization-2026-11-19.md).

Fusing gate and up raised prefill at 4K–10K by 6.0 % (1,104.1 against 1,041.5 tok/s, four frontiers each, one pair).

With 16 fresh experts per token and repeat, so that no row comes from L2:

| Rows | ms per layer | Expert bytes | GB/s |
|---:|---:|---:|---:|
| 1 | 0.396 | 72.7 MB | 184 |
| 2 | 0.732 | 145.5 MB | 199 |
| 4 | 1.326 | 291.0 MB | 219 |
| 8 | 2.282 | 582.0 MB | 255 |

One row lies 0.11 ms above the eight-row rate. A direct lookup-and-dot kernel for one row is not built. [Kernel](../../../../cuda/hy4_moe.cuh) · [Test](../../../../tests/test_hy4_cuda.cu) · [hVQ mechanism](../../../knowledge/quantization/hvq.md)

## Where the time goes

A cold 2K–16K prefill at 1,069–1,116 tok/s spent its kernel time as follows.

| Kernel | Share |
|---|---:|
| Routed gate and up | 26.3 % |
| Routed down | 13.8 % |
| Q8_0 dense projections, 2,048 rows | 10.3 % |
| Sparse MLA, 32 keys | 7.6 % |
| Q8_0 MMQ | 6.5 % |
| Residual stream mix | 6.3 % |
| Window attention | 4.8 % |
| Router Q8 gate | 3.9 % |

One decoded token at 2K context took 54.8 ms: 23.1 ms in the Q8_0 dense projections, 18.3 ms in the routed experts, 2.9 ms in the head. The dense kernel reads its 6.18 GB of aligned copies at 268 GB/s. The experts read 2.98 GB at 163 GB/s; at the eight-row rate they would take 11.7 ms.

## Engine against the reference

The conversion's FP32 forward of the main configuration gives the reference. On a 32-token trace the engine's top token matched it at 30 of 31 decode positions. The other is the position after BOS, where the reference separates the two candidates by 0.047.

Teacher-forced one row at a time over the conversion's 26 held-out documents, 50,159 positions, the engine's mean NLL was 2.85840 (perplexity 17.43).

| Forward | Mean NLL | Against the original |
|---|---:|---:|
| Original weights, FP32 reference | 2.85053 | |
| This release, FP32 reference | 2.86214 | +0.0116 ± 0.0038 |
| This release, engine on GB10 | 2.85840 | +0.0079 |

The engine lies 0.0037 below the reference of its own weights. The original weights move by 0.0005 ± 0.0035 between FP32 and BF16 arithmetic. The engine's top token was the actual next token at 59.4 % of positions. The reference's per-position outputs are not published, so KL and top-token agreement against it were not measured. The run kept 12.40 GiB available. [Reference measurements](https://huggingface.co/Baekpica/Hy4.1-flash-VQ-GGUF#whole-model-measurements)

## DFly2.1

With both drafter files the engine reproduced the reference implementation's intermediate values on one prompt: the fused row's norm and its three gates' norms to four digits, and the first and seventh slots' largest and smallest corrected logits at the same token ids, within 1 % in value for the BF16 file and 3 % for Q8_0.

Teacher-forced over the last 64 positions of 26 held-out documents at depth seven, 1,482 full-width trials accepted 2.20 drafts on average.

| Draft slot | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trials reaching it | 62.7 % | 42.0 % | 32.4 % | 26.3 % | 21.8 % | 18.8 % | 16.4 % |

A verify row costs its own 16 experts in every layer, 2.98 GB of weights. Depth two is the release setting.

| 2K–64K, 32 frontiers, 128 greedy tokens | Prefill tok/s | Decode tok/s | Decode range |
|---|---:|---:|---:|
| Target alone | 1,102.17 | 17.91 | 17.48–18.30 |
| Q8_0 DFly2.1, depth 2 | 1,105.43 | 19.85 | 16.90–24.42 |
| Depth 3 | 1,106.96 | 19.03 | 15.99–24.63 |
| Depth 4 | 1,102.90 | 16.37 | 14.37–19.10 |

## Throughput record

At `df19a8aa` the depth-two sweep ran a second time with its verify cycles recorded: 32 frontiers averaged 1,107.99 prefill (1,076.29–1,133.85) and 19.82 decode tok/s (16.79–24.21), 1.64 tokens per verify over 2,495 verifies. The first run measured 1,105.43 and 19.85. At least 9.70 GiB stayed available with memory PSI at 0; the target alone kept 10.33 GiB. A decoded token reads 10.20 GB of weights, which bounds plain decode near 23.5 tok/s at 240 GB/s: the target alone reached 76 % of it. [Raw CSV](../../../../speed-bench/gb10_spark_hy41_vq_74f2909a.csv) · [Receipt](../../../../speed-bench/gb10_spark_hy41_vq_74f2909a.meta.txt) · [Graph](../../../benchmarks/performance.md#hy41-flash-vq)

## Serving checks

`ds4 --serving-check` with a 3,024-token prompt at 4,096 context passed all 11 items with the Q8_0 DFly2.1 at depth three, and all 10 without a drafter: prefix, rewind and continuation reuse, session disk and snapshot restores, warm, forked, partial and disk-restored banks, two banks at once, and the drafter's target rows. The drafted seeded stream equalled one-row decoding. The drafted greedy stream did not, and the continuation item left one near tie: both come from the verify width's arithmetic.

At 8,192 context with two text banks and DFly2.1 at depth three, an HTTP client received `Paris` and `서울`, a reasoned `391` for 17 × 23, `Red` and `Blue` for two stills and `Green` for a two-second MP4. A weather tool call carried the function name and the Seoul argument, and the following turn used the returned temperature. An identical 1,382-token request reused 1,381 tokens. Its continuation reused 1,407 of 1,445.

With `DS4_CUDA_NO_Q8_ALIGNED=1`, one native-context history, the Q8_0 DFly2.1 at depth two, disk KV, 2,048-row chunks and a 1 GiB reserve, a 1,048,147-token HTTP request returned the exact reference string planted near token 262,274. Cold prefill averaged 762.0 tok/s (1,376 s) and the 13 output tokens 20.1 tok/s at 2.6 tokens per verify. At least 8.61 GiB stayed available. Memory PSI was 0 through the prefill and peaked at 0.47 % after the answer, when the server wrote its 8.3 GiB of disk KV. The identical request then reused 1,048,146 tokens and answered in 14 s.

That plan quotes 118.85 GB against 127.0 GB available. With the 5.76 GiB of aligned Q8 copies it quotes 125.04 GB and still opens at the 4 GB floor; it was not run at this length. `common/body-q8_0.gguf` loaded with 98.43 GiB mapped and answered a short prompt.

## Limits

- One row of routed experts streams at 163–184 GB/s. A direct one-row kernel is the next decode lever.
- Verify rows of five and more use cuBLAS for the BF16 projections. Depths above three are not tuned.
- DFly2.1's confidence head is not read.
- `common/body-q8_0.gguf` and `hVQ/dense-overlay.gguf` were not measured.
