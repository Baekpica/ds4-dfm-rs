# Hy4.1-flash VQ optimization on GB10

The [original port](hy41-flash-gb10.md) reached 1,107.99 prefill and 19.82 decode tok/s with DFly2.1. Its 32-point sweep is a different workload from the short comparisons below.

## Protocol

- Base `4ffdc641`, [Baekpica/Hy4.1-flash-VQ-GGUF at f881ea63](https://huggingface.co/Baekpica/Hy4.1-flash-VQ-GGUF/tree/f881ea63a1ae22e9df018ec7aebeb507cc302097), `common/body-q8_0-all.gguf`, HSS4, BF16 SSD Engram, aligned Q8 copies, FP8 sparse KV and BF16 window. The 111-file list and manifest match the [port receipt](../../../../speed-bench/gb10_spark_hy41_vq_74f2909a.meta.txt). All large-file download hashes match the list. No payload rehash.
- One DGX Spark, 48 SMs, boot `24b100b7-8a3f-4e6d-9dec-cf4b19c0a358`, active 300–2,200 MHz policy. Driver 620.70.10, CUDA 13.5.79, sm_121a, loaded runtime 13.5.76 and cuBLAS/Lt 13.11.0.59. Rust 1.100.0. Cores 5–9 and 15–19. One owner at a time under `tools/host_memory_guard.py` with 2 GiB reserve and trip, PSI full limit 20%. Cleared page cache between owners.
- Fresh Rust processes and empty KV. `DS4_HY4_PREFILL_CHUNK=2048 ./ds4-bench --cuda -m "$model" --prompt-file speed-bench/promessi_sposi.txt --ctx-start 2048 --ctx-max 8192 --step-incr 2048 --gen-tokens 24 --dump-frontier-logits-dir "$dump" --csv "$csv"`. No drafter unless specified. Each rate averages the four frontiers in one process. The first includes lazy allocation and cold reads. Setup, snapshot and restore sit outside the measured ranges.
- Run order AB, BA, AB. A disables only the named optimization. Compare all 120,832 finite logits per frontier, generated IDs and cycle records. Nsight Systems measures structure separately. Nsight Compute runs only on the isolated kernels, with clock and cache control disabled.

## HSS4 matrix dimensions

In a 2,048-token trace the 41 gate/up launches took 441.42 ms, down took 231.21 ms. Together that is 41.8% of 1,609.88 ms of kernels. The 1,997.60 ms host range includes a diagnostic readback of layer one's inputs, routes and books. At 2.19 GHz the useful FP16 products need at least 4.30 ms per layer at 107.8 TFLOPS. Layer one's 32,768 routes used 511 experts and 785 tiles of 64 rows. Reading each selected expert once costs 9.68 ms at 240 GB/s.

Replaying that layer from device memory, NCU reported 126/128 registers per thread, 82/90 KB of dynamic shared memory and one 512-thread block per SM. Gate/up issued in 29.7% of slots. Waiting warps accounted for 32.4% of cycles between issued instructions. Of the global sectors 23% were excess. Combining pairs of word loads with a lane shuffle took 18.66–19.32 ms per layer, up from 15.09–15.84. Widening to 128 rows spilled 104–112 bytes of stores per thread and took 16.23–16.56 ms.

`hy4m_gemm` now knows the HSS4 matrix dimensions at compile time. Plane strides, stage counts and divisions for the next tile become constants. The same two layer replays took 14.21–15.07 ms with 122/125 registers and no spills. The input scale, FP16 operands, F32 accumulation and BF16 boundaries stay the same. `tests/test_hy4_cuda` compares against the FP64 format formula and checks the first token across one, three and 70 input rows.

Fresh process means with binary `026cdbd78435`, tok/s. Set `DS4_HY41_HSS_FIXED=0` for A.

| Run | Prefill A | Prefill B | Decode A | Decode B |
|---|---:|---:|---:|---:|
| AB | 1086.33 | 1117.67 | 17.933 | 17.760 |
| BA | 1096.50 | 1110.32 | 17.867 | 17.895 |
| AB | 1084.77 | 1110.15 | 17.900 | 17.878 |

Median prefill rose 2.21%, and 2.19% excluding the first chunk. Decode moved −0.13%, with mixed signs (−0.96 to +0.15%). All frontier logits, IDs and cycles matched. Busy clocks 2,184–2,190 MHz, peak 60.8 °C, minimum available 11.73 GiB, full PSI 0.00%. No extra workspace.

In the retained 2K trace the same 41 calls took 414.38 and 214.56 ms (628.94 ms total, down 6.50%). This trace has no diagnostic readback. The wall range was 1,914.41 ms including 216.96 ms before embedding and 100.38 ms before the first Engram unpack. Use the unprofiled pairs for speed.
