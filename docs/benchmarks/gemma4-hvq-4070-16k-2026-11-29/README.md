# Gemma-4 26B A4B hVQ on one RTX 4070 SUPER: 2K–16K

Three fresh `ds4-bench` processes per frontier, one process per frontier, so
every request prefills its whole prompt with zero reused tokens and generates
128 greedy tokens. No `--ssd-streaming` flag is passed: the family maps the
release and keeps a 4 GiB device expert cache, and the 8K run reports
1,996,343 cache hits against 3,337 misses, so the routed experts are served
from the card.

![Gemma-4 26B A4B hVQ prefill and decode on one RTX 4070 SUPER](../../../speed-bench/rtx4070_super_gemma4_hvq_bf16_834d4136_ts.png)

| Metric | Median of three run means |
|---|---:|
| Full prompt prefill | 2,440.34 tok/s |
| Decode, MTP draft 2 | 87.88 tok/s |

The decode peak is **109.6 tok/s at 8K**; prefill reaches **2,787.8 tok/s at
16K**. The [tables](tables.md) retain every sample. Curves show the
per-frontier median; shading is the observed minimum–maximum of the three
processes, not a confidence interval.

| Frontier | Actual input | Prefill median | Decode median |
|---:|---:|---:|---:|
| 2K | 2,048 | 1,797.2 | 97.1 |
| 4K | 4,096 | 2,273.4 | 71.7 |
| 8K | 8,192 | 2,629.2 | 109.6 |
| 12K | 12,288 | 2,752.4 | 84.9 |
| 16K | 16,384 | 2,787.8 | 79.2 |

## Conditions

- One NVIDIA GeForce RTX 4070 SUPER, 12,282 MiB, driver 610.43.03, CUDA
  compiler 13.3.73, `sm_89`. SM clocks were not pinned; samples during the
  campaign read a 2,505 MHz median (2,805 maximum, 210 idle).
- Source `834d4136` (branch `gemma4-hvq`); `ds4-bench` SHA-256
  `9defa97dbe45be2de6582fdc28de53a048373b5334b844b9d7f76a758b36e47e`.
  No rebuild during the campaign.
- Release `gemma-4-26b-a4b-hvq-gguf`, 7.29 GiB in three parts, with the
  assistant drafter; hashes are in its `release.json` and model card.
- Pinned `speed-bench/promessi_sposi.txt`, SHA-256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
- `DS4_GEMMA4_PREFILL_CHUNK=2048`, `DS4_GEMMA4_Q8_DOWN_TOK=32`,
  `DS4_GEMMA4_DRAFTER_DEVICE=1`, `DS4_GEMMA4_MOE_CACHE_MIB=4096`. Compressed
  KV is FP8 by default; the five full-attention layers stay bf16, which the
  drafter reads.
- MTP draft 2, `--gen-tokens 128`, `--ctx-start` equal to `--ctx-max` at each
  frontier. Page cache was warm across processes; the model was still mapped
  fresh in each.

## Validation and limits

Every row reports `prefill_tokens == ctx_tokens`, so no frontier reused a
prefix. All 15 requests generated 128 tokens with finite positive rates, and
the three processes agree within the bands shown. The 4K decode dip is the
verifier's kept tokens per round on that continuation, not a kernel change:
decode rate depends on draft acceptance and therefore on the text.

This is one serial text workload at 2K–16K. It does not establish 32K–262K
throughput, concurrency, other prompts or answer quality. On this card the
server qualifies 32K with a 4,096 MiB pool; 64K and the native 262,144-token
context are not qualified with the drafter, because bf16 full-layer KV and
the session workspace exceed the free memory left by the expert cache. The
release's routed experts are v1-hVQ with no residual stage; the R13+8
artifact is the separate `-vq` release.

## Reproduce

Run one process per frontier, three times each:

```sh
env DS4_GEMMA4_PREFILL_CHUNK=2048 DS4_GEMMA4_Q8_DOWN_TOK=32 \
    DS4_GEMMA4_DRAFTER_DEVICE=1 DS4_GEMMA4_MOE_CACHE_MIB=4096 \
  ds4-bench --cuda -m "$MODEL" --prompt-file speed-bench/promessi_sposi.txt \
    --ctx-start "$CTX" --ctx-max "$CTX" --gen-tokens 128 \
    --mtp "$MODEL/gemma4-hvq8-mtp.gguf" --mtp-draft 2 --csv "run-$N.csv"
```

Published data: [run 1](../../../speed-bench/rtx4070_super_gemma4_hvq_bf16_834d4136_1.csv), [run 2](../../../speed-bench/rtx4070_super_gemma4_hvq_bf16_834d4136_2.csv), [run 3](../../../speed-bench/rtx4070_super_gemma4_hvq_bf16_834d4136_3.csv), with the receipt in [rtx4070_super_gemma4_hvq_bf16_834d4136.meta.txt](../../../speed-bench/rtx4070_super_gemma4_hvq_bf16_834d4136.meta.txt). The chart is [rtx4070_super_gemma4_hvq_bf16_834d4136_ts.png](../../../speed-bench/rtx4070_super_gemma4_hvq_bf16_834d4136_ts.png). Per-frontier logs and raw clock samples stay outside the tree.
