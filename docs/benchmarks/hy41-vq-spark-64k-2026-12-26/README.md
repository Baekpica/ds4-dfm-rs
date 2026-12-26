# Hy4.1-flash VQ on one DGX Spark

Two different questions need different timers. A cold request starts with empty KV. In a growing conversation, measure how fast the server processes the new text after each reuse hit. K means 1,024 tokens.

## Cold prefill

![Cold prefill and decode over 32 full prompts](throughput.png)

[All 32 requests](run-1.csv) · [Chart settings](plot.json) · [Renderer](../plot-ds41-64k.py)

The 32 requests averaged **1,347.2 prefill and 21.32 decode tok/s**. The range was 1,236.7–1,373.5 prefill and 18.9–24.8 decode. All 32 emitted 128 tokens. The server reported no fallback, no memory census faults and zero prefix hits. Minimum host availability was 9.40 GiB, peak full PSI avg10 was zero and busy clocks were 2,177–2,190 MHz.

Use the released model directory, Q8_0 DFly2.1 at depth two and a 4,096-token cap. The server stays loaded. The 512-token warm-up with 12 output tokens is excluded. Send 32 separate `/v1/completions` calls, temperature zero, non-streaming, up to 128 tokens each. Every call starts with zero cached tokens. The 2K point uses one 2K pass. The 6K point uses 4K then 2K. The two curves show server prefill and decode rates, with arithmetic means across lengths. `first_token_sec` is server TTFT. `wall_s` includes the whole local HTTP exchange.

```sh
make CUDA_ARCH=sm_121 NVCC_EXTRA_FLAGS=--split-compile=8 ds4-server
./ds4-server --cuda -m "$model" --mtp "$model/common/dfly21-q8_0.gguf" \
  --mtp-mode on --mtp-draft 2 --ctx 65665 --max-seqs 1 --prefix-reuse off \
  --model-id hy41 --no-update-check --host 127.0.0.1
```

Take the first 320,000 characters of [the novel](../../../speed-bench/promessi_sposi.txt). Encode with the release's `common/tokenizer.json` without adding specials. Decode the first N IDs without skipping specials. Check that encoding the result reproduces those N IDs. N runs from 2,048 to 65,536 in steps of 2,048. The last prompt's SHA-256 is `1e3f2144ec12864d0288ad40f3c732fc2024fc56988c11e1487c081e56e2caa4`.

### Isolating the cap

The [earlier paired run](chunk.csv) at `138ebc32` (server SHA-256 prefix `d214a176f9a2`) used the same HTTP settings on fresh servers, first the default 4K cap and then `DS4_HY4_PREFILL_CHUNK=2048`. The six lengths doubling from 2K to 64K averaged 1,245.72 tok/s at 2K and 1,339.83 at 4K. The raw file includes both runs' five extra probes around the boundaries. Outputs matched at 1,024, 1,536 and 2,048. Moving a split can change the generated text and draft acceptance. The 8K, 16K, 32K and 64K rates rose by 9.35–9.78%. The 64K TTFT fell from 54.08 to 49.31 s. Minimum host availability was 8.27 GiB at 4K and 10.16 GiB at 2K.

The [original 32-point series](../../../speed-bench/gb10_spark_hy41_vq_77f0d9fe.csv) added 2,048 new tokens to an existing history at each frontier. Use the paired cold requests above for a like-for-like cap comparison.

## Growing one history

![New-token throughput in 20-request intervals to 1M](history.png)

[Before the three index changes](native4.csv) · [After](nativeopt.csv) · [Matched CLI measurements](index.csv) · [Profiler and correctness checks](../../evidence/campaigns/2026-12/hy41-optimization.md#long-history-on-gb10)

Replace the three size and reuse arguments above with `--ctx 1048576 --max-seqs auto --prefix-reuse auto`. Both servers selected 4,096 rows, one serial history, exact reuse and 170 aligned Q8 copies. The earlier server (`57ffd36986fb`) includes the same memory changes through `ec2700fa`. No disk KV. Repeat the novel three times without a separator, tokenize once, then use the character offset at the end of the Nth token for each growing prefix. Append 1,024, 2,048, 5,120, 4,096 and 4,096 tokens per cycle for 64 cycles. Shorten only the final step to 3,840 to leave room for generation. The final prompt hashes to `c53c9eed22b1d06d754eaefc79cf7fd674436bd258c35e5acae3389202cb3b5d`.

Request one greedy token per turn, then 128 on turn 320. All 319 continuations reused the previous prompt. Where the single generated token matched the next token in the story, it too was reused. Both processes computed 1,048,049 new tokens, matched every prompt hash, cache count and response text, and reported zero memory census faults. In these CSVs, zero decode rate means the request ended on its first token.

Divide the sum of `prefill_tokens` by the sum of `prefill_tokens / prefill_tps`. Each point covers 20 requests, including all append sizes. The last interval ends at 1,048,320. Rates below are tok/s.

| History | Before | After | Change |
|---|---:|---:|---:|
| 0–64K | 1,212.5 | 1,223.2 | +0.9% |
| 64K–128K | 1,144.6 | 1,178.1 | +2.9% |
| 128K–192K | 1,082.0 | 1,132.6 | +4.7% |
| 192K–256K | 1,025.7 | 1,101.3 | +7.4% |
| 256K–320K | 972.8 | 1,070.8 | +10.1% |
| 320K–384K | 929.3 | 1,037.1 | +11.6% |
| 384K–448K | 886.7 | 1,016.8 | +14.7% |
| 448K–512K | 846.4 | 994.6 | +17.5% |
| 512K–576K | 810.0 | 966.2 | +19.3% |
| 576K–640K | 775.9 | 944.0 | +21.7% |
| 640K–704K | 745.4 | 924.7 | +24.1% |
| 704K–768K | 717.1 | 911.1 | +27.1% |
| 768K–832K | 690.1 | 888.2 | +28.7% |
| 832K–896K | 666.0 | 869.1 | +30.5% |
| 896K–960K | 642.6 | 850.2 | +32.3% |
| 960K–1,048,320 | 620.9 | 832.4 | +34.1% |

Whole history 825.3 → 983.3 tok/s. The prefill estimates sum to 1,269.9 → 1,065.8 s. On the last request the server reported 6.93 → 5.25 s to first token and 19.7 → 25.3 decode tok/s, with 2.91 tokens per verification in both runs. These decode rates cover one matched completion per build. The [separate nine-frontier test](../../evidence/campaigns/2026-12/hy41-optimization.md#select-once-for-decode) controls for draft acceptance and run order.

The shorter [2K](d2r2.csv) and [4K](d2r4.csv) controls retain the prefill copies. These [2K](lean2.csv) and [4K](lean4.csv) controls omit all copies. Each covers the first 20 requests at native context, with 128 generated tokens on request 20. [Layout and teacher-forcing results](../../evidence/campaigns/2026-12/hy41-optimization.md#fitting-native-history)

## Host and limits

- 2026-12-26, one GB10, 48 SMs, 121.6 GiB unified, CUDA 13.5.79, sm_121a, driver 620.70.10. Boot `24b100b7-8a3f-4e6d-9dec-cf4b19c0a358`. Clock service active at 300–2,200 MHz. Busy samples in the 1M runs reached 2,177–2,197 MHz. Peak temperature was 79.6 °C.
- Final source `20424ba297c669b4762c5a2f8b13b235b9ddac77`, server SHA-256 `2ea54d904221f8d3cf3f0cc34b3f08b39088854751b2fa15858fefef6f7e0bb8`. [Release files, manifest and corpus hashes](../../../speed-bench/gb10_spark_hy41_vq_77f0d9fe.meta.txt). Same `body-q8_0-all`, HSS4 5.125-bit routed experts, BF16 SSD Engram, FP8 sparse KV and BF16 local window throughout.
- One process at a time under the [host guard](../../serving/host-memory-guard.md). Both 1M runs used a [4 GiB server floor](../../serving/contract.md) and 4 GiB reserve and trip, polling every 50 ms with full PSI avg10 limit 10%. Minimum logged host availability was 4.34 → 4.84 GiB and peak full PSI avg10 was 0.26% → 0%. Minimum CUDA free after requests was 2.90 → 3.88 GiB. On GB10 the server uses the larger available reading. These readings share the same physical memory and cannot be added.
- This tests one prefix that grows for 320 requests. It does not qualify concurrent 1M histories, a cold 1M rebuild, disk restores at 1M or sustained uptime beyond this run.
