# Gemma-4 26B A4B hVQ on RTX 4070 SUPER: 2K–128K with E4M3 full-layer KV

Tokens/second on one NVIDIA GeForce RTX 4070 SUPER 12 GiB, SM clocks unpinned.
Three fresh processes; all samples retained. Each request has
zero reused tokens and 128 generated tokens. Every frontier is a fresh
process with its whole prompt; the input column is the token count.

[Conditions and evidence](README.md).

## Full prompt prefill

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 1,657.7 | 1,715.1 | 1,718.0 | **1,715.1** | 1,657.7–1,718.0 |
| 4K | 4,096 | 2,085.9 | 2,138.2 | 2,153.9 | **2,138.2** | 2,085.9–2,153.9 |
| 8K | 8,192 | 2,453.2 | 2,433.5 | 2,392.1 | **2,433.5** | 2,392.1–2,453.2 |
| 16K | 16,384 | 2,580.2 | 2,582.7 | 2,496.2 | **2,580.2** | 2,496.2–2,582.7 |
| 32K | 32,768 | 2,439.8 | 2,461.5 | 2,481.4 | **2,461.5** | 2,439.8–2,481.4 |
| 64K | 65,536 | 2,137.5 | 2,138.7 | 2,155.2 | **2,138.7** | 2,137.5–2,155.2 |
| 128K | 131,072 | 1,667.8 | 1,668.3 | 1,674.6 | **1,668.3** | 1,667.8–1,674.6 |

Median of the three run means: **2,153.06 tok/s**.

## Decode (MTP draft 2)

| Frontier | Input tokens | Run 1 | Run 2 | Run 3 | Median | Min–max |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 2,048 | 93.2 | 95.0 | 97.1 | **95.0** | 93.2–97.1 |
| 4K | 4,096 | 86.1 | 90.2 | 91.2 | **90.2** | 86.1–91.2 |
| 8K | 8,192 | 107.9 | 108.5 | 106.3 | **107.9** | 106.3–108.5 |
| 16K | 16,384 | 87.4 | 87.8 | 84.2 | **87.4** | 84.2–87.8 |
| 32K | 32,768 | 68.2 | 68.4 | 68.9 | **68.4** | 68.2–68.9 |
| 64K | 65,536 | 73.7 | 73.8 | 73.9 | **73.8** | 73.7–73.9 |
| 128K | 131,072 | 58.2 | 58.1 | 58.6 | **58.2** | 58.1–58.6 |

Median of the three run means: **82.88 tok/s**.
