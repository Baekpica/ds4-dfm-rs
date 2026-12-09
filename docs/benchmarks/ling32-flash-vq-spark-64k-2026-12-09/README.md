# Ling-3.2-flash VQ on one DGX Spark: 2K–64K, December 9

The [README sweep](../../../speed-bench/README.md) on the
[Ling-3.2-flash VQ release](https://huggingface.co/Baekpica/Ling-3.2-flash-VQ-GGUF)
at `c7217b96` (branch `feat/add-ling-32`, [#172](https://github.com/Baekpica/ds4-dfm-rs/pull/172)):
three fresh `ds4-bench` processes per variant, in the order MTP off, two
drafts, two drafts, off, off, two drafts. Every frontier prefills 2,048 new
tokens on top of the cached prefix and generates 128 forced greedy tokens;
the session then restores the prompt snapshot before the next frontier.

![Ling-3.2-flash VQ prefill and decode on one DGX Spark](throughput.png)

| Configuration (median of three run means) | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| MTP off, 2K–64K | 1,025.5 | 18.58 |
| MTP off, 2K–32K | 1,153.8 | 18.73 |
| Two embedded MTP drafts, 2K–32K | 1,147.3 | 23.93 |
| Two embedded MTP drafts, 2K–64K | 1,020.8 | 23.49 |

Curves show the median at each frontier; shading is the observed minimum–maximum
of the three runs, not a confidence interval. [All samples](tables.md), the
[summary](summary.json) and the [clock samples](clocks.csv) are retained.

| Frontier | Prefill, MTP off | Decode, MTP off | Prefill, MTP 2 | Decode, MTP 2 |
|---:|---:|---:|---:|---:|
| 2K | 1,126.5 | 18.75 | 1,114.1 | 23.57 |
| 4K | 1,314.5 | 18.87 | 1,306.5 | 25.19 |
| 8K | 1,254.9 | 18.78 | 1,250.3 | 24.53 |
| 16K | 1,163.6 | 18.73 | 1,161.9 | 24.11 |
| 32K | 1,019.3 | 18.59 | 1,014.3 | 22.15 |
| 48K | 892.9 | 18.41 | 890.4 | 23.25 |
| 64K | 806.0 | 18.28 | 804.5 | 23.17 |

## Conditions

- One NVIDIA DGX Spark / GB10, driver 620.70.10; CUDA 13.5 (V13.5.79),
  `sm_121a`; Rust 1.100.0; Linux 7.0.0-1027-nvidia. Clock range
  300–2200 MHz (`nvidia-clocks.service` active, boot
  `22dcda53-f797-46f8-baa9-1c01917bd234`); busy SM clocks 2,177–2,190 MHz in
  3,127 samples taken every 500 ms during the runs.
- Source `c7217b96`, `ds4-bench` SHA256
  `739aaca95e566026978782b5bbbc076918d5dea935b5bdc9429235a50b563838`.
- Model: the release directory of recipe
  `ling32-hvq8-all12-q4k-visbf16-embssd-v1` at Hub revision `856b1a91`,
  `release.json` SHA256
  `e57f32d7feab56f90f5e2239672acbf4814d7496f476c113c352e3516373c973`. One
  model process at a time under `tools/host_memory_guard.py` (1 GiB reserve
  and trip, PSI 40%). Page cache and the driver's freed pages were dropped
  before each launch, which waited for 117 GiB available; MemAvailable stayed
  at least 5.20 GiB, PSI 0.
- Prompt `speed-bench/promessi_sposi.txt`, SHA256
  `f53e0d80cb2d4492d24ebd63c7000c397b16ae70f9bf09b3763e5d8323ec209f`.
- `--ctx-start 2048 --ctx-max 65536 --step-incr 2048 --gen-tokens 128`,
  once without and once with `--mtp-draft 2`; temperature 0 with EOS
  excluded so every frontier generates 128 tokens. Default 4,096-row prefill
  chunk; no warm-up besides the first frontier.

## Reading the curves

Prefill peaks at 4K (1,314.5 tok/s; the first 2K chunk includes first-use
allocation) and falls to 806.0 at 64K as MLA attention grows with the
context. With MTP on, prefill also fills the MTP layer's rows and stays
within 1.1% of MTP off.

Greedy drafting is deterministic, so each frontier's MTP decode repeats
within 0.25 tok/s across runs. Its 20.9–27.3 tok/s range follows how
predictable the 128 tokens at that frontier are, not context length.

MTP-off decode falls from 18.8 to 18.3 tok/s over the sweep. The second
process decoded 5.4% slower at every frontier, with the same prefill,
clocks, memory and PSI and no other GPU or CPU work: a process-to-process
spread that Ling-3.1-1019 also shows and that remains unexplained. The
headline is the median of the three run means.
