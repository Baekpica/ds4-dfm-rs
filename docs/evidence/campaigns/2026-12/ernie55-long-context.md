# ERNIE 5.5 Flash Preview hVQ at long context on GB10

## Measurement

Base `9f605a5e`, [Preview R13+8](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF/tree/ea01bb256530b6f78395cbc9cf825d1a1b5a18ac)
([part hashes](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF/blob/ea01bb256530b6f78395cbc9cf825d1a1b5a18ac/release.json),
manifest SHA-256 `fdd0677983509765036d4e585a72c6e638307b49f0c68271f2f1c9ab1b39a958`).
One DGX Spark, 48 SMs, driver 620.70.10, CUDA 13.5.79, runtime
13.5.76, cuBLAS and cuBLASLt 13.11.0.59. The enabled clock service
applied 300–2,200 MHz on boot `bd9b2e59-46c4-4905-a6c3-c20c5a63d080`.
Build with `make -j6 CUDA_ARCH=sm_121 ds4-bench-perf`.

Each arm starts a fresh process on cores 5–9 and 15–19 after dropping the
page cache. One bank, native 1,048,576 allocation, 2,048-row chunks,
resident input embedding, no disk KV. The host guard reserves 2 GiB,
trips at 2 GiB available or 40% full PSI and caps the scope at available
memory minus the reserve. The allocation describes capacity. The actual
prompts are shorter.

For each change, set just its `DS4_ERNIE55_*` switch to 0 or 1 in the same
binary with the preceding changes enabled. Run off/on, on/off, off/on.
The first frontier starts empty. The next restores the prompt snapshot
and appends 4,096 tokens. Plain greedy generation includes the first step.
Tables give tok/s in pair order. Each frontier dump contains 201,216
logits, the greedy IDs and per-step emitted counts.

```sh
python3 -c 'from pathlib import Path; p = Path("tests/long_context_story_prompt.txt"); Path("story.txt").write_bytes((p.read_bytes()+bytes([10]))*4)'
python3 tools/host_memory_guard.py --max-gib 128 --high-gib 128 \
  --reserve-gib 2 --trip-gib 2 --psi-full-limit 40 --log "$log" -- \
  taskset -c 5-9,15-19 ./ds4-bench-perf --cuda -m "$model" \
    --prompt-file story.txt --ctx-alloc 1048576 --ctx-start 32768 \
    --ctx-max 36864 --step-incr 4096 --gen-tokens 32 \
    --dump-frontier-logits-dir "$dump" --csv "$csv"
```

Nsight Systems 2026.5.2 (`--sample=none --cpuctxsw=none --trace=cuda,nvtx
--cuda-graph-trace=node`) attributes the 65,536-token cold prompt,
4,096-token append and 16-token decodes within Rust NVTX ranges.
Only unprofiled runs enter the speed comparisons. Nsight Compute 2026.4.1
ran on isolated kernels only, with `--clock-control none --cache-control none`.
Use 240 GB/s streaming and 107.8 BF16 TFLOP/s at 2,190 MHz as
[reference ceilings](../../../hardware/gb10.md).

## Gate and quantize the attention output

In the base trace the GPU was busy for 99.13% of the 56.15 s cold
prefill. Routed MMAs took 28.03% and dense MMQ took 17.38%. For the
attention output, a separate sigmoid gate and MMQ activation quantizer
took 1,290 and 585 ms together across 37 HCA and six DSA layers per
chunk. They took 80.9 and 36.8 ms in the 3.62 s append.

Replaying the same kernels on synthetic 2,048 × 8,192 rows took 826 and
355 µs in NCU. The two working sets exceed L2. Their logical traffic
(201 and 86 MB) implies 244 and 242 GB/s. A faster copy had little room.
`ernie_gate_q8` writes the four scales and 128 signed codes of each MMQ
D4 block in the released expert intermediate, saving an F32 store and
load per element. The prequantized MMQ adapter zeros its tail and uses
the same finite BF16 write-back. No extra allocation. Up to eight rows
retain the previous path.

For HCA the input rounds before the gate. DSA gates the unrounded
head mix. Both round the product. `tests/test_ernie55_group` compared
every packed byte with the separate gate and stock quantizer, including
zero groups at 9 and 2,048 rows for both widths.

In separate CUDA event runs, 2,048-row HCA fell from 1.18–1.24 to
0.67–0.69 ms and DSA from 2.36–2.41 to 1.33–1.34 ms. All six runs
with `DS4_ERNIE55_GATE_Q8` (binary SHA-256
`ab5882828397b7a04d821bb4b81fb1c33aaa1216b12a6fbaf2237bb12bacc1e7`)
matched all dumped logits and IDs. The decode path was unchanged.

| Workload | Off | On | Median change |
|---|---|---|---:|
| Cold prefill | 1,179.59, 1,179.66, 1,175.65 | 1,200.20, 1,189.60, 1,195.57 | +1.35% |
| Decode after cold | 19.58, 19.61, 19.59 | 19.58, 19.61, 19.64 | +0.10% |
| Append | 1,177.31, 1,181.70, 1,178.95 | 1,205.24, 1,190.92, 1,197.45 | +1.57% |
| Decode after append | 19.72, 19.73, 19.73 | 19.71, 19.71, 19.72 | -0.10% |

At 64K the fused kernel took 1,059 ms cold and 66.2 ms on append.
The other activation quantizers still ran. Both profiled frontiers
matched the baseline dumps.
