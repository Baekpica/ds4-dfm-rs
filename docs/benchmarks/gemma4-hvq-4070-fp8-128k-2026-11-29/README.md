# Gemma-4 26B A4B hVQ on one RTX 4070 SUPER: 2K–128K with E4M3 full-layer KV

Three fresh `ds4-bench` processes per frontier, one process per frontier, so
every request prefills its whole prompt with zero reused tokens and generates
128 greedy tokens. No `--ssd-streaming` flag: the family maps the release and
keeps a 4,096 MiB device expert cache. The five full-attention layers store
E4M3 rows, which the drafter reads through the same split FP8 attention.

![Gemma-4 26B A4B hVQ prefill and decode on one RTX 4070 SUPER](../../../speed-bench/rtx4070_super_gemma4_hvq_fp8_e583f87f_ts.png)

| Metric | Median of three run means |
|---|---:|
| Full prompt prefill | 2,153.06 tok/s |
| Decode, MTP draft 2 | 82.88 tok/s |

Decode peaks at **107.9 tok/s at 8K** and holds **58.1 tok/s at 128K**;
prefill peaks at **2,580.2 tok/s at 16K** and holds **1,668.3 at 128K**. The
[tables](tables.md) retain every sample. Curves show the per-frontier median;
shading is the observed minimum–maximum of the three processes.

| Frontier | Actual input | Prefill median | Decode median |
|---:|---:|---:|---:|
| 2K | 2,048 | 1,715.1 | 95.0 |
| 4K | 4,096 | 2,138.2 | 90.2 |
| 8K | 8,192 | 2,433.5 | 107.9 |
| 16K | 16,384 | 2,580.2 | 87.4 |
| 32K | 32,768 | 2,461.5 | 68.4 |
| 64K | 65,536 | 2,138.7 | 73.9 |
| 128K | 131,072 | 1,668.3 | 58.1 |

## Conditions

- One NVIDIA GeForce RTX 4070 SUPER, 12,282 MiB, driver 610.43.03, CUDA
  compiler 13.3.73, `sm_89`. SM clocks were not pinned; samples during the
  campaign read a 2,775 MHz median (2,805 maximum, 210 idle).
- Source `e583f87f` (branch `gemma4-hvq`); `ds4-bench` SHA-256
  `9f840e48303a376f7437fd0c2ab8c7e24a2def15007d0e2a46a6fb90aed228a1`.
- Release `gemma-4-26b-a4b-hvq-gguf`, 7.29 GiB in three parts, with the
  assistant drafter; hashes are in its `release.json` and model card.
- Pinned `speed-bench/promessi_sposi.txt`, SHA-256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
- `DS4_GEMMA4_FULL_KV=fp8`, `DS4_GEMMA4_MOE_CACHE_MIB=4096`,
  `DS4_GEMMA4_PREFILL_CHUNK=1024`, `DS4_GEMMA4_Q8_DOWN_TOK=32`,
  `DS4_GEMMA4_DRAFTER_DEVICE=1`. The 128K cache is 1.65 GiB of full-layer rows.
- MTP draft 2, `--gen-tokens 128`, `--ctx-start` equal to `--ctx-max` at each
  frontier. Page cache was warm across processes; the model was still mapped
  fresh in each.

## Validation and limits

Every row reports `prefill_tokens == ctx_tokens`, so no frontier reused a
prefix, and all 21 requests generated 128 tokens with finite positive rates.
The three processes agree within narrow bands.

This record does not carry a quality verdict for the E4M3 full-layer rows. The
format moves logits, and the family's paired long-context NLL and top-1 gate
for the FP8 drafter read is not recorded yet; acceptance and the generated
text are the only signals here. Treat the FP8 lane as the 128K serving
default, not as a quality-qualified replacement for the bf16 arm.

Decode rate is the verifier's kept tokens per round, so it follows draft
acceptance and the continuation: the 32K point (68.4) sits below 64K (73.9) for
that reason, not because of a kernel change. The earlier
[bf16 2K–16K record](../gemma4-hvq-4070-16k-2026-11-29/README.md) used
2,048-row chunks and reads 2,629.2 prefill at 8K; the 1,024-row chunk here
costs part of that, and is what lets 128K fit beside the same expert pool.
This is one serial text workload; concurrency, other prompts and the native
262,144 context are not measured.

## Reproduce

Run one process per frontier, three times each:

```sh
env DS4_GEMMA4_FULL_KV=fp8 DS4_GEMMA4_MOE_CACHE_MIB=4096 \
    DS4_GEMMA4_PREFILL_CHUNK=1024 DS4_GEMMA4_Q8_DOWN_TOK=32 \
    DS4_GEMMA4_DRAFTER_DEVICE=1 \
  ds4-bench --cuda -m "$MODEL" --prompt-file speed-bench/promessi_sposi.txt \
    --ctx-start "$CTX" --ctx-max "$CTX" --gen-tokens 128 \
    --mtp "$MODEL/gemma4-hvq8-mtp.gguf" --mtp-draft 2 --csv "run-$N.csv"
```

Published data: [run 1](../../../speed-bench/rtx4070_super_gemma4_hvq_fp8_e583f87f_1.csv), [run 2](../../../speed-bench/rtx4070_super_gemma4_hvq_fp8_e583f87f_2.csv), [run 3](../../../speed-bench/rtx4070_super_gemma4_hvq_fp8_e583f87f_3.csv), with the receipt in [rtx4070_super_gemma4_hvq_fp8_e583f87f.meta.txt](../../../speed-bench/rtx4070_super_gemma4_hvq_fp8_e583f87f.meta.txt). The chart is [rtx4070_super_gemma4_hvq_fp8_e583f87f_ts.png](../../../speed-bench/rtx4070_super_gemma4_hvq_fp8_e583f87f_ts.png). Per-frontier logs and raw clock samples stay outside the tree.
