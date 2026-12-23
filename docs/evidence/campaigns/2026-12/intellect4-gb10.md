# INTELLECT-4 hVQ on GB10

INTELLECT-4 keeps DeepSeek V4 Flash's architecture. This record covers the choice of its expert format, the changes the Flash graph needed, and the release's fidelity, speed and serving checks on one DGX Spark. [Release](https://huggingface.co/Baekpica/INTELLECT-4-VQ-GGUF) · [Source at `c3971e3c`](https://huggingface.co/PrimeIntellect/INTELLECT-4/tree/c3971e3c25929870745a9fc18238ad3150330f52) · [Model contract](../../../models/intellect4-vq.md)

## Expert format pilot

DeepSeek V4 Flash's mixed-quant release stores experts as IQ2_XXS (gate, up) and Q2_K (down) with an importance matrix. The pilot converted 16 of 256 experts in layers 3 and 6 to that format, to Q2_K throughout and to R13+8 hVQ, all from the same 999,912 calibration tokens. It then compared the router-weighted expert outputs on 199,838 held-out tokens, giving every format the source's own inputs and routes. The error is `Σ‖Δy‖² / Σ‖y‖²`.

| Routed experts | Bits per weight | Layer 3 | Layer 6 |
|---|---:|---:|---:|
| IQ2_XXS gate/up, Q2_K down | 2.25 | 0.1217 | 0.1022 |
| Q2_K | 2.625 | 0.0960 | 0.0813 |
| hVQ, 13-bit words alone | 1.625 | 0.1293 | 0.1010 |
| hVQ R13+8, second word fitted after the first pass | 2.625 | 0.0483 | 0.0372 |
| hVQ R13+8, both words chosen together, one candidate | 2.625 | 0.0400 | 0.0314 |
| hVQ R13+8, eight candidates | 2.625 | 0.0359 | 0.0281 |
| hVQ R13+8, books refitted once for the chosen words | 2.625 | 0.0349 | 0.0274 |
| hVQ R13+8, four refits and 16 candidates | 2.625 | 0.0345 | 0.0271 |

At equal bits hVQ leaves a third of Q2_K's error. Choosing the 13-bit and 8-bit words of a block together accounts for most of the gain over the two-pass residual fit. The release takes three passes of 8, 8 and 16 candidates and refits the 13-bit book after the first and the 8-bit book after the second.
