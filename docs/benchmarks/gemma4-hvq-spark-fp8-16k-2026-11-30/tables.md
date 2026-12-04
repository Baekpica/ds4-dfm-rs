# Gemma-4 26B A4B hVQ: 2K–16K E4M3 throughput

Tokens/second on one DGX Spark; the 300–2,200 MHz clock policy was active.
Three fresh passes; all samples retained. Each request has zero reused tokens
and 128 generated tokens. Frontiers are exact prompt lengths; the input column
is the actual token count.

[Conditions, graph and evidence](README.md).

## Full prompt prefill

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 1,399.8 | 1,402.5 | 1,393.7 | **1,399.8** | 1,393.7–1,402.5 |
| 4K | 4,096 | 1,581.9 | 1,589.5 | 1,589.5 | **1,589.5** | 1,581.9–1,589.5 |
| 8K | 8,192 | 1,643.2 | 1,652.2 | 1,647.5 | **1,647.5** | 1,643.2–1,652.2 |
| 16K | 16,384 | 1,587.6 | 1,587.8 | 1,589.0 | **1,587.8** | 1,587.6–1,589.0 |

Median of the three run means: **1,554.92 tok/s**.

## Decode (MTP draft 2)

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 53.4 | 53.8 | 53.4 | **53.4** | 53.4–53.8 |
| 4K | 4,096 | 60.6 | 60.2 | 60.8 | **60.6** | 60.2–60.8 |
| 8K | 8,192 | 43.9 | 43.8 | 43.9 | **43.9** | 43.8–43.9 |
| 16K | 16,384 | 53.3 | 53.0 | 53.4 | **53.3** | 53.0–53.4 |

Median of the three run means: **52.80 tok/s**.
