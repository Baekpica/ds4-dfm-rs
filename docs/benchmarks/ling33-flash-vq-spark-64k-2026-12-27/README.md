# Ling-3.3-flash VQ on one DGX Spark, December 27

Three fresh Rust benchmark processes per mode ran on the same GB10. Each frontier adds 2,048 prompt tokens to the preceding snapshot, generates 128 greedy non-EOS tokens and restores that snapshot. Curves show the per-frontier median and the range of the three measurements.

![Ling-3.3-flash VQ prefill and decode at 32 context frontiers](throughput.png)

| Configuration | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| DSpark off, 2K–32K | 1,348.6 | 19.44 |
| DSpark off, 2K–64K | 1,346.7 | 19.42 |
| DSpark, 2K–32K | 1,343.0 | 25.89 |
| DSpark, 2K–64K | 1,341.8 | 25.85 |

Each entry is the median of the three run means. Run means over 2K–64K, prefill / decode: DSpark off 1,348.1 / 19.42, 1,346.7 / 19.42, 1,345.0 / 19.42; DSpark 1,320.1 / 25.82, 1,341.8 / 25.85, 1,343.2 / 25.86.

| Context | Plain prefill | Plain decode | DSpark prefill | DSpark decode |
|---:|---:|---:|---:|---:|
| 2K | 1,167.6 | 19.41 | 1,157.1 | 28.89 |
| 4K | 1,359.1 | 19.35 | 1,352.7 | 22.07 |
| 8K | 1,360.5 | 19.44 | 1,352.7 | 22.74 |
| 16K | 1,363.0 | 19.45 | 1,356.0 | 23.68 |
| 32K | 1,356.6 | 19.43 | 1,355.9 | 26.25 |
| 48K | 1,335.5 | 19.40 | 1,332.1 | 24.24 |
| 64K | 1,336.6 | 19.38 | 1,337.3 | 27.19 |

DSpark drafts five tokens a call and verifies those its confidence head rates worth their row, so its decode follows the text: 21.2 to 41.8 tok/s over the frontiers.

## Setup

- Source `c45751bec47a84aff48ad5434d9257b56fd1395e`, `make CUDA_ARCH=sm_121 ds4-bench`, CUDA 13.5.79 (`sm_121a`), driver 620.70.10. `ds4-bench` SHA-256 `4965fcc7698c13cbdc28af3fcf03a828fd6c701ce73ebd9a2760cca7b866589f`.
- Artifact [Baekpica/Ling-3.3-flash-VQ-GGUF](https://huggingface.co/Baekpica/Ling-3.3-flash-VQ-GGUF), default profile, drafter `75169994`; `release.json` SHA-256 `6f398101559354d8dbdf6a96c1496b435ed301398f326ea97a54575fc56d1e10`.
- Corpus `speed-bench/promessi_sposi.txt`, SHA-256 `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
- 300–2,200 MHz clock service, cores 5–9 and 15–19, 4,096-row chunks, context 65,665. At least 4.54 GiB stayed available, PSI full avg10 at most 0.00%.
- `ds4-bench --cuda -m "$MODEL" --prompt-file speed-bench/promessi_sposi.txt --ctx-start 2048 --ctx-max 65536 --step-incr 2048 --gen-tokens 128 --csv "$CSV"`, with `--mtp-draft 5` for DSpark.

[Rounds, output checks and the 1M session](../../evidence/campaigns/2026-12/ling33-gb10.md)
