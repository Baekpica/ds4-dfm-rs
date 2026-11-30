# Gemma-4 26B A4B hVQ on one DGX Spark: 2K–128K

Three fresh `ds4-bench` processes per frontier, one process per frontier, so
every request prefills its whole prompt with zero reused tokens and generates
128 greedy tokens. The whole release stays resident in unified memory and no
`--ssd-streaming` flag is passed.

![Gemma-4 26B A4B hVQ prefill and decode on one DGX Spark](../../../speed-bench/gb10_spark_gemma4_hvq_bf16_28ff2df3_ts.png)

| Metric | Median of three run means |
|---|---:|
| Full prompt prefill | 1,540.02 tok/s |
| Decode, MTP draft 2 | 44.30 tok/s |

Decode peaks at **62.4 tok/s at 8K**; prefill peaks at **1,717.4 tok/s at
16K** and holds 1,236.9 at 128K. The [tables](tables.md) retain every sample.
Curves show the per-frontier median; shading is the observed minimum–maximum
of the three processes, not a confidence interval.

| Frontier | Actual input | Prefill median | Decode median |
|---:|---:|---:|---:|
| 2K | 2,048 | 1,390.8 | 45.9 |
| 4K | 4,096 | 1,585.2 | 59.6 |
| 8K | 8,192 | 1,696.2 | 62.4 |
| 16K | 16,384 | 1,717.4 | 40.1 |
| 32K | 32,768 | 1,652.2 | 47.5 |
| 64K | 65,536 | 1,494.3 | 31.7 |
| 128K | 131,072 | 1,236.9 | 22.9 |

## Conditions

- One DGX Spark / GB10, 121 GiB unified memory, `sm_121`, under the
  300–2200 MHz clock policy. The policy service was active; sampled SM clocks
  read 2,190 MHz median (2,190 maximum, 201 idle) across the campaign.
- Source: the submission's binary, whose only later change is this
  documentation. `ds4-bench`
  SHA-256 `299dbbbaaabe145907fbc49a2591d4acd8422a19bb4e90bb6db33447ba82f271`.
- Release `gemma-4-26b-a4b-hvq-gguf`, 7.29 GiB in three parts, with the
  assistant drafter; hashes are in its `release.json` and model card.
- Pinned `speed-bench/promessi_sposi.txt`, SHA-256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
- `DS4_GEMMA4_PREFILL_CHUNK=2048`, `DS4_GEMMA4_Q8_DOWN_TOK=32`,
  `DS4_GEMMA4_DRAFTER_DEVICE=1`. Compressed KV is FP8 by default; the five
  full-attention layers keep bf16 raw KV in this bench arm.
- MTP draft 2, `--gen-tokens 128`, `--ctx-start` equal to `--ctx-max` at each
  frontier. Each process maps the release fresh; page cache was warm.

## Validation and limits

Every row reports `prefill_tokens == ctx_tokens`, so no frontier reused a
prefix, and all 21 requests generated 128 tokens with finite positive rates.
The three processes agree within the bands shown except the per-frontier
decode scatter, which is draft acceptance: decode rate is the verifier's kept
tokens per round, so it tracks the continuation rather than the context alone.
The 16K dip (40.1 against 47.5 at 32K) is that effect, not a kernel change.

This is one serial text workload at 2K–128K. It does not establish
concurrency, other prompts, answer quality, or the server's warm long-context
path.
The 128K frontier here uses bf16 full-layer raw KV, because the bench arm
predates the FP8 full-layer drafter read; the server's 128K lane can store
those rows as E4M3 and return 1.25 GiB to the expert pool. The model's native
262,144 context is measured separately; the
[native-width record](../gemma4-hvq-spark-native-262k-2026-11-30/README.md)
prefills the whole frontier at 929.37 tok/s.

For comparison on the same corpus and build family, the RTX 4070 SUPER
[2K–16K record](../gemma4-hvq-4070-16k-2026-11-29/README.md) peaks at 109.6
tok/s decode and 2,787.8 prefill. The Spark is slower per token for this
family; its advantage is a 128K lane in unified memory with no expert pool.

## Reproduce

Run one process per frontier, three times each:

```sh
env DS4_GEMMA4_PREFILL_CHUNK=2048 DS4_GEMMA4_Q8_DOWN_TOK=32 \
    DS4_GEMMA4_DRAFTER_DEVICE=1 \
  ds4-bench --cuda -m "$MODEL" --prompt-file speed-bench/promessi_sposi.txt \
    --ctx-start "$CTX" --ctx-max "$CTX" --gen-tokens 128 \
    --mtp "$MODEL/gemma4-hvq8-mtp.gguf" --mtp-draft 2 --csv "run-$N.csv"
```

Published data: [run 1](../../../speed-bench/gb10_spark_gemma4_hvq_bf16_28ff2df3_1.csv), [run 2](../../../speed-bench/gb10_spark_gemma4_hvq_bf16_28ff2df3_2.csv), [run 3](../../../speed-bench/gb10_spark_gemma4_hvq_bf16_28ff2df3_3.csv), with the receipt in [gb10_spark_gemma4_hvq_bf16_28ff2df3.meta.txt](../../../speed-bench/gb10_spark_gemma4_hvq_bf16_28ff2df3.meta.txt). The chart is [gb10_spark_gemma4_hvq_bf16_28ff2df3_ts.png](../../../speed-bench/gb10_spark_gemma4_hvq_bf16_28ff2df3_ts.png). Per-frontier logs and raw clock samples stay outside the tree.
