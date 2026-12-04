# Gemma-4 26B A4B hVQ on DGX Spark: 2K–128K throughput

Tokens/second on one DGX Spark / GB10 under the 300–2200 MHz clock policy (busy clocks recorded).
Three fresh processes; all samples retained. Each request has
zero reused tokens and 128 generated tokens. Every frontier is a fresh
process with its whole prompt; the input column is the token count.

[Conditions and evidence](README.md).

## Full prompt prefill

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 1,390.8 | 1,383.3 | 1,394.5 | **1,390.8** | 1,383.3–1,394.5 |
| 4K | 4,096 | 1,585.2 | 1,601.3 | 1,579.1 | **1,585.2** | 1,579.1–1,601.3 |
| 8K | 8,192 | 1,694.4 | 1,701.7 | 1,696.2 | **1,696.2** | 1,694.4–1,701.7 |
| 16K | 16,384 | 1,721.5 | 1,715.1 | 1,717.4 | **1,717.4** | 1,715.1–1,721.5 |
| 32K | 32,768 | 1,654.5 | 1,647.5 | 1,652.2 | **1,652.2** | 1,647.5–1,654.5 |
| 64K | 65,536 | 1,497.2 | 1,494.3 | 1,492.8 | **1,494.3** | 1,492.8–1,497.2 |
| 128K | 131,072 | 1,236.4 | 1,236.9 | 1,237.2 | **1,236.9** | 1,236.4–1,237.2 |

Median of the three run means: **1,540.02 tok/s**.

## Decode (MTP draft 2)

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 45.9 | 45.8 | 46.0 | **45.9** | 45.8–46.0 |
| 4K | 4,096 | 60.1 | 59.6 | 59.4 | **59.6** | 59.4–60.1 |
| 8K | 8,192 | 62.0 | 62.4 | 62.4 | **62.4** | 62.0–62.4 |
| 16K | 16,384 | 40.4 | 40.1 | 40.1 | **40.1** | 40.1–40.4 |
| 32K | 32,768 | 47.5 | 47.3 | 47.6 | **47.5** | 47.3–47.6 |
| 64K | 65,536 | 31.8 | 31.7 | 31.6 | **31.7** | 31.6–31.8 |
| 128K | 131,072 | 22.8 | 22.9 | 23.0 | **22.9** | 22.8–23.0 |

Median of the three run means: **44.30 tok/s**.
