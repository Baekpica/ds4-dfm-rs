# Gemma-4 26B A4B hVQ: 2K–16K throughput

Tokens/second on one NVIDIA GeForce RTX 4070 SUPER 12 GiB, SM clocks unpinned.
Three fresh processes; all samples retained. Each request has
zero reused tokens and 128 generated tokens. Every frontier is a fresh
process with its whole prompt; the input column is the token count.

[Conditions and evidence](README.md).

## Full prompt prefill

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 1,730.0 | 1,797.2 | 1,798.6 | **1,797.2** | 1,730.0–1,798.6 |
| 4K | 4,096 | 2,280.5 | 2,268.4 | 2,273.4 | **2,273.4** | 2,268.4–2,280.5 |
| 8K | 8,192 | 2,629.2 | 2,623.4 | 2,630.3 | **2,629.2** | 2,623.4–2,630.3 |
| 12K | 12,288 | 2,786.2 | 2,520.3 | 2,752.4 | **2,752.4** | 2,520.3–2,786.2 |
| 16K | 16,384 | 2,775.8 | 2,787.8 | 2,798.9 | **2,787.8** | 2,775.8–2,798.9 |

Median of the three run means: **2,440.34 tok/s**.

## Decode (MTP draft 2)

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 93.3 | 97.1 | 97.2 | **97.1** | 93.3–97.2 |
| 4K | 4,096 | 71.7 | 71.5 | 71.9 | **71.7** | 71.5–71.9 |
| 8K | 8,192 | 109.4 | 109.6 | 110.0 | **109.6** | 109.4–110.0 |
| 12K | 12,288 | 85.9 | 80.0 | 84.9 | **84.9** | 80.0–85.9 |
| 16K | 16,384 | 79.2 | 79.0 | 79.2 | **79.2** | 79.0–79.2 |

Median of the three run means: **87.88 tok/s**.
