# NemoChonk-Flash hVQ on GB10

[Release](https://huggingface.co/Baekpica/NemoChonk-Flash-422B-A24B-Preview-VQ-GGUF/tree/3a7b3b4a504739533035294fcaa9db0a57a77439)
from Mistral revision `418b84aa0a1f4c912fe220f544f515a44b259389`.
The manifest SHA-256 is `ae425d434c17107f88045cd6b143273ee0e808bc6fcc8ba863294fe9fede5ae4`.
One GB10, CUDA 13.5.79, driver 620.70.10, SM 121a, 300–2,200 MHz
clock service, 2,184–2,190 MHz at ≥90% utilization during the chunk pairs.
Each arm starts a new process with two GiB reserved and a two GiB trip.
Model hashing and cache setup precede timing.

## Chunk size

At `ab223315`, run `ds4-bench --cuda -m "$MODEL" --prompt-file "$STORY"
--ctx-alloc 65664 --ctx-start 2048 --ctx-max 65536 --step-mul 2
--gen-tokens 32 --csv "$CSV" --dump-frontier-logits-dir "$OUT"`.
Concatenate four copies of `tests/long_context_story_prompt.txt` with a
newline after each (SHA-256 `4db3453fb18ec777708d140a22609e47398ff9b811524fcf6d107f0122dccb15`).
Set `DS4_NEMOCHONK_PREFILL_CHUNK` to 2048 then 4096, reverse through 16K.
Prefill measures only the extension from the prior frontier. Each decode
is greedy with drafting disabled. Values in tokens/s follow run order.

| Context | Added | Prefill A | Prefill B | Decode A | Decode B |
|---:|---:|---:|---:|---:|---:|
| 2K | 2K | 825.97 / 829.19 | 823.05 / 822.97 | 17.44 / 17.43 | 17.49 / 17.57 |
| 4K | 2K | 729.57 / 730.13 | 726.80 / 728.58 | 17.67 / 17.73 | 17.79 / 17.79 |
| 8K | 4K | 725.95 / 728.92 | 761.07 / 762.72 | 17.65 / 17.66 | 17.78 / 17.77 |
| 16K | 8K | 725.55 / 728.11 | 759.57 / 760.36 | 17.68 / 17.67 | 17.76 / 17.72 |
| 32K | 16K | 718.22 | 753.73 | 17.57 | 17.66 |
| 64K | 32K | 707.76 | 743.10 | 17.44 | 17.51 |

In the first 8K Systems trace the expert MMAs took 2,596 of 10,692
kernel ms. An isolated R13 gate with 1,536 input and 7,168 output channels,
512 experts, ten picks, synthetic uniform routes and 16 distinct weight
sets took 7.26 / 11.44 ms per 2,048 / 4,096 rows under Compute.
SM throughput rose from 34.5% to 40.1%. Useful FP8 work rose from 62 to
79 TFLOP/s. Actual routing and residual books differ. Wider chunks cost
1.03 GiB of shared scratch. The 2K additions use the same kernels and
lost up to 0.75%. Every larger addition gained over 4%. Full-vocabulary
KL(A || B) averaged 7.18e-8 at six frontiers. All 320 generated IDs
matched across both pairs.

On the retained 4,096-row setting, Systems at 8K with one decode token
recorded 2,029 ms in expert MMAs, 2,695 ms in Q4_K, 1,531 ms in GDP
and 824 ms gathering selected rows in 10,213 kernel ms overall. These
kernel totals include setup launches. Throughput comes from unprofiled runs.
