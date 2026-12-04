# Gemma-4 26B A4B hVQ on one DGX Spark: 2K–16K with E4M3 full-layer KV

Three fresh `ds4-bench` processes per frontier, one process per frontier, so
every request prefills its whole prompt with zero reused tokens and generates
128 greedy tokens. The whole release stays resident in unified memory and no
`--ssd-streaming` flag is passed. The five full-attention layers store E4M3
rows, which the drafter reads through the same split FP8 attention.

![Gemma-4 26B A4B hVQ 2K-16K with E4M3 full-layer KV on one DGX Spark](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_16k_a47298e0_ts.png)

| Metric | Median of three run means |
|---|---:|
| Full prompt prefill | 1,554.92 tok/s |
| Decode, MTP draft 2 | 52.80 tok/s |

Prefill peaks at **1,647.5 tok/s at 8K** and reads 1,587.8 at 16K; decode
peaks at **60.6 tok/s at 4K** and reads 53.3 at 16K. The [tables](tables.md)
retain every sample. Curves show the per-frontier median; shading is the
observed minimum–maximum of the three processes, not a confidence interval.

| Frontier | Actual input | Prefill median | Decode median |
|---:|---:|---:|---:|
| 2K | 2,048 | 1,399.8 | 53.4 |
| 4K | 4,096 | 1,589.5 | 60.6 |
| 8K | 8,192 | 1,647.5 | 43.9 |
| 16K | 16,384 | 1,587.8 | 53.3 |

## Conditions

- One DGX Spark / GB10, 121 GiB unified memory, `sm_121`, under the
  300–2200 MHz clock policy. The policy service was active; this short
  campaign did not run its own clock sampler, and the same host read a
  2,190 MHz busy median in the native-262,144 record earlier the same day.
- Source: the submission's binary; `ds4-bench` SHA-256
  `a47298e07278828ce31d65982ff69c8df8d44e4fcaa4dfbb1901dc25c3804222`,
  built by `make cuda-spark` at `f9bce303`.
- Release `gemma-4-26b-a4b-hvq-gguf`, 7.29 GiB in three parts, with the
  assistant drafter; hashes are in its `release.json` and model card.
- Pinned `speed-bench/promessi_sposi.txt`, SHA-256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
- `DS4_GEMMA4_FULL_KV=fp8`, `DS4_GEMMA4_PREFILL_CHUNK=2048`,
  `DS4_GEMMA4_Q8_DOWN_TOK=32`, `DS4_GEMMA4_DRAFTER_DEVICE=1`. The 16K
  request carries 800,013,404 bytes of KV.
- MTP draft 2, `--gen-tokens 128`, `--ctx-start` equal to `--ctx-max` at each
  frontier. Each process maps the release fresh; page cache was warm.

## Validation and limits

Every row reports `prefill_tokens == ctx_tokens`, so no frontier reused a
prefix, and all 12 requests generated 128 tokens with finite positive rates.
The three processes agree within the narrow bands shown except the
per-frontier decode scatter, which is draft acceptance: decode rate is the
verifier's kept tokens per round, so it tracks the continuation rather than
the context alone. The 8K dip (43.9 against 53.3 at 16K) is that effect, not
a kernel change.

This record does not carry a quality verdict for the E4M3 rows; the family's
long-context NLL and top-1 gate is not recorded. It is the short range of the
E4M3 lane: the [2K–128K FP8 record](../gemma4-hvq-spark-fp8-128k-2026-11-29/README.md)
carries 32K–128K and reads 1,354.26 / 44.06 over the whole sweep. Against the
bf16 2K–16K subset of the Spark bf16 [2K–128K record](../gemma4-hvq-spark-128k-2026-11-29/README.md)
(1,597.99 / 51.98 by the same median-of-run-means method), E4M3 costs about
2.7 % prefill and its decode median is 1.6 % higher, which is acceptance, not
a format gain. The 4070 FP8 test stays at the max 128K lane; this record does
not change that.

## Reproduce

Run one process per frontier, three times each:

```sh
env DS4_GEMMA4_FULL_KV=fp8 DS4_GEMMA4_PREFILL_CHUNK=2048 \
    DS4_GEMMA4_Q8_DOWN_TOK=32 DS4_GEMMA4_DRAFTER_DEVICE=1 \
  ds4-bench --cuda -m "$MODEL" --prompt-file speed-bench/promessi_sposi.txt \
    --ctx-start "$CTX" --ctx-max "$CTX" --gen-tokens 128 \
    --mtp "$MODEL/gemma4-hvq8-mtp.gguf" --mtp-draft 2 --csv "run-$N.csv"
```

Published data: [run 1](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_16k_a47298e0_1.csv), [run 2](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_16k_a47298e0_2.csv), [run 3](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_16k_a47298e0_3.csv), with the receipt in [gb10_spark_gemma4_hvq_fp8_16k_a47298e0.meta.txt](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_16k_a47298e0.meta.txt). The chart is [gb10_spark_gemma4_hvq_fp8_16k_a47298e0_ts.png](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_16k_a47298e0_ts.png). Per-frontier logs stay outside the tree.
