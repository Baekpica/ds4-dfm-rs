# Gemma-4 26B A4B hVQ on one DGX Spark: 2K–128K with E4M3 full-layer KV

Three fresh `ds4-bench` processes per frontier, one process per frontier, so
every request prefills its whole prompt with zero reused tokens and generates
128 greedy tokens. The whole release stays resident in unified memory and no
`--ssd-streaming` flag is passed. The five full-attention layers store E4M3
rows, which the drafter reads through the same split FP8 attention.

![Gemma-4 26B A4B hVQ 2K-128K with E4M3 full-layer KV on one DGX Spark](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_e583f87f_ts.png)

| Metric | Median of three run means |
|---|---:|
| Full prompt prefill | 1,354.26 tok/s |
| Decode, MTP draft 2 | 44.06 tok/s |

Prefill peaks at **1,636.0 tok/s at 8K** and reads 799.2 at 128K; decode peaks
at **59.9 tok/s at 4K** and reads 21.5 at 128K. The [tables](tables.md) retain
every sample. Curves show the per-frontier median; shading is the observed
minimum–maximum of the three processes.

| Frontier | Actual input | Prefill median | Decode median |
|---:|---:|---:|---:|
| 2K | 2,048 | 1,387.0 | 53.4 |
| 4K | 4,096 | 1,570.3 | 59.9 |
| 8K | 8,192 | 1,636.0 | 43.7 |
| 16K | 16,384 | 1,572.7 | 52.7 |
| 32K | 32,768 | 1,396.7 | 43.2 |
| 64K | 65,536 | 1,122.1 | 33.8 |
| 128K | 131,072 | 799.2 | 21.5 |

## Conditions

- One DGX Spark / GB10, 121 GiB unified memory, `sm_121`, under the
  300–2200 MHz clock policy. The policy service was active; sampled SM clocks
  read 2,184 MHz median (2,190 maximum, 208 idle).
- Source: the submission's binary; `ds4-bench` SHA-256
  `0d40c54229de5e6ba9bfb043838d82c689be1414e762e7be812eb4b287665f2b`.
- Release `gemma-4-26b-a4b-hvq-gguf`, 7.29 GiB in three parts, with the
  assistant drafter; hashes are in its `release.json` and model card.
- Pinned `speed-bench/promessi_sposi.txt`, SHA-256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
- `DS4_GEMMA4_FULL_KV=fp8`, `DS4_GEMMA4_PREFILL_CHUNK=2048`,
  `DS4_GEMMA4_Q8_DOWN_TOK=32`, `DS4_GEMMA4_DRAFTER_DEVICE=1`. The 128K cache
  is 1.98 GB of full-layer rows against 3.32 GB with bf16 rows.
- MTP draft 2, `--gen-tokens 128`, `--ctx-start` equal to `--ctx-max` at each
  frontier. Page cache was warm across processes.

## Validation and limits

Every row reports `prefill_tokens == ctx_tokens`, so no frontier reused a
prefix, and all 21 requests generated 128 tokens with finite positive rates.
The three processes agree within narrow bands.

This record does not carry a quality verdict for the E4M3 rows; the format
moves logits and the family's long-context NLL and top-1 gate is not recorded.
Decode rate is the verifier's kept tokens per round, so it follows draft
acceptance and the continuation: 8K (43.7) sits below 4K (59.9) and 16K (52.7)
for that reason, not because of a kernel change.

E4M3 rows are the 12 GiB enabler, not a GB10 gain. The bf16
[Spark record](../gemma4-hvq-spark-128k-2026-11-29/README.md) is the faster
arm on this host: 1,540.02 prefill / 44.30 decode median of run means, 62.4 at
8K, and 1,236.9 prefill at 128K against 799.2 here. The 1.34 GB the E4M3 rows
save is irrelevant on a 128 GiB machine, so the Spark should serve bf16 rows
and this record exists to show what the portable format costs there.

This is one serial text workload at 2K–128K; concurrency, other prompts,
answer quality and the native 262,144 context are not measured here (the
[native-width record](../gemma4-hvq-spark-native-262k-2026-11-30/README.md)
prefills that frontier on bf16 rows).

## Reproduce

Run one process per frontier, three times each:

```sh
env DS4_GEMMA4_FULL_KV=fp8 DS4_GEMMA4_PREFILL_CHUNK=2048 \
    DS4_GEMMA4_Q8_DOWN_TOK=32 DS4_GEMMA4_DRAFTER_DEVICE=1 \
  ds4-bench --cuda -m "$MODEL" --prompt-file speed-bench/promessi_sposi.txt \
    --ctx-start "$CTX" --ctx-max "$CTX" --gen-tokens 128 \
    --mtp "$MODEL/gemma4-hvq8-mtp.gguf" --mtp-draft 2 --csv "run-$N.csv"
```

Published data: [run 1](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_e583f87f_1.csv), [run 2](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_e583f87f_2.csv), [run 3](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_e583f87f_3.csv), with the receipt in [gb10_spark_gemma4_hvq_fp8_e583f87f.meta.txt](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_e583f87f.meta.txt). The chart is [gb10_spark_gemma4_hvq_fp8_e583f87f_ts.png](../../../speed-bench/gb10_spark_gemma4_hvq_fp8_e583f87f_ts.png). Per-frontier logs and raw clock samples stay outside the tree.
