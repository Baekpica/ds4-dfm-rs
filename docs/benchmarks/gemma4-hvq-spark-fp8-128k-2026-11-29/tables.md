# Gemma-4 26B A4B hVQ on DGX Spark: 2K–128K with E4M3 full-layer KV

Tokens/second on one DGX Spark / GB10 under the 300–2200 MHz clock policy (busy clocks recorded).
Three fresh processes; all samples retained. Each request has
zero reused tokens and 128 generated tokens. Every frontier is a fresh
process with its whole prompt; the input column is the token count.

[Conditions and evidence](README.md).

## Full prompt prefill

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 1,387.0 | 1,381.2 | 1,404.7 | **1,387.0** | 1,381.2–1,404.7 |
| 4K | 4,096 | 1,569.2 | 1,570.3 | 1,571.2 | **1,570.3** | 1,569.2–1,571.2 |
| 8K | 8,192 | 1,636.0 | 1,633.5 | 1,636.5 | **1,636.0** | 1,633.5–1,636.5 |
| 16K | 16,384 | 1,569.7 | 1,574.4 | 1,572.7 | **1,572.7** | 1,569.7–1,574.4 |
| 32K | 32,768 | 1,396.2 | 1,399.1 | 1,396.7 | **1,396.7** | 1,396.2–1,399.1 |
| 64K | 65,536 | 1,122.9 | 1,122.1 | 1,120.5 | **1,122.1** | 1,120.5–1,122.9 |
| 128K | 131,072 | 797.5 | 799.2 | 800.0 | **799.2** | 797.5–800.0 |

Median of the three run means: **1,354.26 tok/s**.

## Decode (MTP draft 2)

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 53.4 | 53.4 | 53.5 | **53.4** | 53.4–53.5 |
| 4K | 4,096 | 60.2 | 59.9 | 59.9 | **59.9** | 59.9–60.2 |
| 8K | 8,192 | 43.9 | 43.7 | 43.7 | **43.7** | 43.7–43.9 |
| 16K | 16,384 | 52.6 | 52.9 | 52.7 | **52.7** | 52.6–52.9 |
| 32K | 32,768 | 43.0 | 43.4 | 43.2 | **43.2** | 43.0–43.4 |
| 64K | 65,536 | 34.0 | 34.2 | 33.8 | **34.0** | 33.8–34.2 |
| 128K | 131,072 | 21.4 | 21.6 | 21.5 | **21.5** | 21.4–21.6 |

Median of the three run means: **44.06 tok/s**.
