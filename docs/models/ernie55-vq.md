# ERNIE 5.5 Flash Preview hVQ

This release serves text, reasoning and function calls. The CUDA runtime accepts the release directory containing `release.json`, `config.json`, `tokenizer.json` and the named GGUF parts. The manifest pins the allowed names, layout and SHA-256 digests. Each process hashes the selected parts and reuses the verdict for files with unchanged metadata. The tokenizer and chat controls follow the Preview checkpoint at revision `be26a1d08b6153aed72a047e8690e1df2d02843b`. [hVQ release](https://huggingface.co/Baekpica/ERNIE-5.5-Flash-Preview-VQ-GGUF) · [Baidu checkpoint](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-FP8/tree/be26a1d08b6153aed72a047e8690e1df2d02843b)

| Part | Placement and use |
|---|---|
| `body-nonexpert.gguf`, `layer-01-experts.gguf` through `layer-42-experts.gguf` | GPU-resident trunk. Layer 0 has a dense feed-forward block. Each of the other 42 layers routes to 10 of 512 experts with a 2,048-wide latent. Each expert dot uses its 13-bit codebook, 8-bit residual and row gain. |
| `embed-tokens-bf16.gguf` | The engine copies the table to host memory after binding the CUDA weights and gathers the selected 8 KiB rows for prefill, decode and draft input. |
| `dspark-q8_0.gguf`, `layer-43-experts.gguf` through `layer-45-experts.gguf` | The optional three-block DSpark drafter runs on the GPU and shares the target's input embedding and language-model head. |

## Running the model

```sh
model=ERNIE-5.5-Flash-Preview-VQ-GGUF
./ds4-server --cuda -m "$model" --check-config
./ds4-server --cuda -m "$model" --host 127.0.0.1 --port 8000 --model-id ernie
```

Set `-c` to choose a context length. The default follows the checkpoint at 1,048,576 tokens. At the 2,048-row native chunk, one bank's cache is about 5.30 GiB at that capacity. The 37 HCA layers retain a sliding window and a BF16 row per 128 positions. The six DSA layers retain 656 bytes of latent and rotary state and 132 bytes of index state per position and layer. DSA scores the 64 index heads and selects up to 2,048 older positions in addition to the recent window. Score workspace is bounded separately from the per-position cache. Use the [host memory guard](../serving/host-memory-guard.md) for resident GPU runs.

On one serial lane, the server's automatic mode selects two DSpark proposals. That depth increased decode from 20.18 to 23.67 tok/s for 128 greedy outputs after a 2K story prefix; three proposals reached 21.35 on the previous build. It also led on four short chats in the initial qualification. Set `--mtp-mode off` for plain decode or use `--mtp-mode on --mtp-draft N --max-seqs 1` for an explicit depth. The CLI and benchmark select DSpark with `--mtp-draft N` for two through seven proposals. Two server banks use the target alone.

The draft consumes the target features produced after layers 39–41. Its three blocks attend to recent committed context and the noncausal query block. A rank-256 Markov head conditions each proposal on its predecessor. The host verifies at the configured width and commits the accepted target prefix, observing stop tokens and the remaining generation budget. The release includes a confidence head for adaptive depth. This implementation uses a fixed proposal count.

The Preview release supplies a segmented Python encoder. The Rust renderer follows its ordinary-text and control-token boundaries. Six fixtures pin the official rendered bytes and token IDs across chat, reasoning and tools. [Reference fixtures](../../tests/fixtures/ernie55/chat.json)

The chat API renders roles, thinking and tools using that protocol. A literal control marker inside user text passes through the ordinary BPE. The server returns reasoning in `reasoning_content` and a parsed function request in `tool_calls`. Clients send a tool result back as a `tool` message with the call ID. Scalar JSON Schema types and type arrays distinguish verbatim strings from JSON arguments. Ambiguous values and malformed envelopes remain visible as text. Clients validate further schema constraints before executing a function.

With a 1M allocation on GB10, extending a 128K story to 256K ran at 987.16 prefill and 18.90 plain decode tok/s. Two DSpark proposals measured 981.24 prefill and 24.89 decode tok/s. These are single incremental runs with 64 greedy outputs at each length. [2K–256K results and scope](../evidence/campaigns/2026-12/ernie55-long-context.md#matched-long-context-sweep)

For a cold 2K prefix and 128 greedy output tokens, use the story fixture from the draft comparison.

```sh
./ds4-bench --cuda -m "$model" --prompt-file tests/long_context_story_prompt.txt \
  --ctx-alloc 2304 --ctx-start 2048 --ctx-max 2048 --gen-tokens 128 --csv ernie-2k.csv
```

## Verification

```sh
make CUDA_ARCH=sm_121 ds4 ds4-server ds4-bench tests/ernie55_quality
python3 -c 'from pathlib import Path; s = Path("tests/long_context_story_prompt.txt").read_bytes()[:12600]; Path("ernie-check.txt").write_bytes(s[:s.rfind(b".") + 1] + b"\n\nSummarize what happened in the story so far in three sentences.\n")'
./ds4 --cuda -m "$model" --serving-check --nothink --prompt-file ernie-check.txt
for depth in 2 3; do
  ./ds4 --cuda -m "$model" --serving-check --mtp-draft "$depth" --nothink --prompt-file ernie-check.txt
done
```

Run `DS4_ERNIE55_MODEL="$model" make CUDA_ARCH=sm_121 gate-ernie55` for GPU routing, projections and attention, the six official token-ID comparisons and the host tool fixtures. The standalone ordinary-text tokenizer cases run with `DS4_ERNIE55_MODEL="$model" cargo test -p ds4-core released_ordinary_token_ids -- --ignored`.

At a 4,096-token allocation and the 2,750-token prompt, the target passed all ten cache and bank checks, and DSpark passed all eleven checks independently at two and three proposals. This fixture places the bank fork at a 2,048-row boundary. The previous 852-token fixture forked at 426, and its bank comparison used different prefill chunkings. Disk and snapshot restore and partial continuation matched 17/17 next-token IDs. At each depth, DSpark's width-matched target replay agreed on 16 greedy outputs and eight sampled outputs at temperature 0.8. Both runs also checked a stop inside an accepted block. Ordinary one-row decoding diverged from both drafted streams on this prompt, since verify rows round apart from one-row rows. [Qualification at 2,048-row chunks](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md#serving-at-2048-row-chunks)

Two target banks also served real HTTP requests at the default 1,048,576-token allocation. A cold 329-token chat used all 329 rows. Its identical resend reused 328 and the next turn reused 330 of 359. A new server process restored 360 of 391 tokens from disk on its first request. Reasoning deltas, a streamed function call, the client's tool result and two simultaneous arithmetic completions passed. The one-bank DSpark server also completed the tool exchange. A bank's common partial-prefix minimum is 192 tokens.

At the native allocation, a serial server using two automatic DSpark proposals retrieved the exact code from 1,048,512 tokens at 566.6 prefill tok/s. A fresh target-only server retrieved a different code from 65,536 tokens at 1,036.1 tok/s. Both used 2,048-row chunks, zero cached prompt tokens and disk KV disabled. [Retrieval measurements](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md#serving-at-2048-row-chunks)

On Chat Completions, Messages and Responses, the three-proposal server passed all 18 requests in the common HTTP check. Each API answered a question and a follow-up, returned a named function with its arguments in buffered and streaming mode, and accepted the client's result under the exact call ID it had sent. All six tool exchanges returned the supplied Seoul temperature of 21°C. [HTTP check](../../tests/chat_template_live.py)

The teacher-forcing example accepts `tests/ernie55_quality "$model" cases.json result.jsonl [drafts]`. Each case holds a `case` name, token `ids` and ordered `positions`. A position is the zero-based index of the last consumed token. Its `nll` is the reference negative log probability of the following corpus token. `top1` may hold the reference token ID, or a boolean for whether the reference selected the corpus token. The output records both the supplied reference and the runtime's greedy ID and NLL. With a drafter, consecutive positions also report the trial width and prefix accepted by the target.

## Memory and runtime controls

At 1,048,576 tokens the one-bank DSpark plan quotes 99.624 GiB of shared weights, including the 1.535 GiB resident input embedding, 5.295 GiB per target bank, 0.011 GiB of draft state and 1.999 GiB of scratch. With the 2 GiB memory floor the total is 108.929 GiB. Under the same floor the plain target quotes 102.295 GiB for one bank and 109.590 GiB for two banks with partial reuse and disk KV. Two target banks with partial reuse and disk KV use `--max-seqs 2 --prefix-reuse partial --kv-disk-dir "$cache" --kv-disk-space-mb 1024`. The dedicated DSpark lane uses `--max-seqs 1`. The host gathers BF16 embedding rows from a resident copy of the separate file. Target and draft weights and the active KV reside in GPU-accessible memory, while disk KV holds restorable session snapshots.

| Variable | Default and effect |
|---|---|
| `DS4_ERNIE55_PREFILL_CHUNK` | 2,048 rows, with 1–2,048 accepted. Sets the native row capacity and affects both the memory quote and prefill dispatch. |
| `DS4_ERNIE55_BATCH` | The server sets `1` for the resolved bank plan. Without it the native backend uses the serial lane. |
| `DS4_ERNIE55_EXPERT_MMA` | Enables routed FP8 tensor-core prefill for at least 32 rows. `0` selects the scalar expert path. |
| `DS4_ERNIE55_GROUP_Q8` | Enables grouped Q8 vector products at narrow widths and batched BF16 GEMMs at larger widths. `0` selects the scalar projection. |
| `DS4_ERNIE55_MLA_FLASH` | Enables tiled BF16 attention over the selected FP8 MLA rows during prefill. `0` selects scalar attention. |
| `DS4_ERNIE55_MLA_SPLIT` | Runs decode and verify rows on the same tile, their keys split over the SMs and merged. `0` selects scalar attention for rows below 32. |
| `DS4_ERNIE55_INDEX_MMA` | Enables BF16 tensor-core scoring when the FP8 scorer is disabled or unavailable. Set both index switches to `0` for scalar scoring. |
| `DS4_ERNIE55_INDEX_FP8` | Scores sparse-index rows on FP8 tensor cores from the stored E4M3 query and key codes; their power-of-two scales apply after the dot. `0` falls back to the scoring path selected by `DS4_ERNIE55_INDEX_MMA`. |
| `DS4_ERNIE55_SCORE_STRIDE` | Strides each index score row by the chunk's candidates, so a 1M allocation scores as many rows per tile as its depth allows. `0` strides by the allocation. |
| `DS4_ERNIE55_SCORE_MID` | At 32K or more candidates, GB10 FP8 prefill tiles scoring and top-k for L2 reuse and uses the idle expert buffer when the tile exceeds the dedicated buffer. `0` uses the dedicated buffer at its full tile width. |
| `DS4_ERNIE55_TOPK_WIDE` | Splits each selection row across up to 48 CTAs for 1–8 rows and at least 49,152 candidates. `0` selects one CTA per row. |
| `DS4_ERNIE55_HCA_FLASH` | Enables tiled attention over the raw window and compressed history for at least 32 rows. `0` selects scalar attention. |
| `DS4_ERNIE55_HCA_SPAN` | From position 32,768, tiled HCA prefill with BF16 queries and output reads the window and compressor rows as two spans. `0` keeps per-key indexing. |
| `DS4_ERNIE55_HCA_SPLIT` | Uses tiled HCA attention for narrow rows when the window and compressed history supply at least six splits. Shorter histories use scalar attention. `0` selects scalar attention for rows below 32. |
| `DS4_ERNIE55_HCA_VHA` | Prefill rows mix the 64 HCA heads in FP32, after the inverse rotary step, straight into the grouped projection's BF16 input. `0` restores the TF32 BLAS mix. |
| `DS4_ERNIE55_MLA_PROJ` | Batches sparse-layer key and value projections when the existing expert scratch can hold their decoded weights and at least 32 query rows are present. `0` uses scalar projection. |
| `DS4_ERNIE55_VERIFY_GRID` | Chooses the measured expert grid for rows 1–8 on the 48-SM GB10. `0` restores the previous grid. |
| `DS4_ERNIE55_DECODE_EXPERTS` | Runs decode and verify rows 1–8 on persistent expert kernels with bit-identical outputs. `0` selects the per-pair kernels. |
| `DS4_ERNIE55_HC_DOTS` | Forms the hyper-connection mix in two launches: split FP32 dots, then each row's weights, combined stream and RMSNorm. `0` restores the BLAS projection and the three following kernels. |
| `DS4_ERNIE55_HC_PREFETCH` | Loads the hidden row and RMSNorm weights while computing the block mix for 1–8 query rows. `0` uses the ordinary block mix at every width. |
| `DS4_ERNIE55_HIDDEN_BF16` | Stores the four mHC streams as BF16, the values they already hold. Requires `DS4_ERNIE55_HC_DOTS`. `0` keeps F32 streams. |
| `DS4_ERNIE55_MIX_PACK` | The block mix writes its input's BF16 copy for the compressor, index and router projections. `0` packs before each projection. |
| `DS4_ERNIE55_POST_ADD` | The mHC post adds the shared expert's output as it reads the routed branch. `0` restores the separate add. |
| `DS4_ERNIE55_HC_ROWS` | Prefill mixes above 256 rows give each dot warp eight rows of one staged mapping slice. `0` stages the slice for every eight rows. |
| `DS4_ERNIE55_QUP_BF16` | Chunks of at least 1,024 rows run q_up as one BF16 GEMM over Q8 weights decoded into the idle expert buffer, then one head norm and RoPE pass. `0` keeps MMQ. |
| `DS4_ERNIE55_GATE_Q8` | Above eight rows the HCA and DSA output gates write Q8_1 blocks directly for MMQ. `0` restores separate gating and quantization. |
| `DS4_ERNIE55_QUERY_BF16` | The tiled HCA attention reads the BF16 queries of that pass. `0` stores F32 queries. |
| `DS4_ERNIE55_EMBED_PREFETCH` | Asks the kernel to read each multi-row gather's embedding rows and the next chunk's ahead (`MADV_WILLNEED`). `0` faults them in on use. |
| `DS4_ERNIE55_LATENT_NORM` | One through eight rows reduce the ten expert projections and normalize the rounded latent in one pass. `0` restores separate kernels. |
| `DS4_ERNIE55_ROUTER_WARP` | On SM80 and later, 16 warps select the top ten by biased score and then lowest expert ID. Nonfinite ranks and `0` use the original comparisons. |
| `DS4_ERNIE55_BF_GEMV` | One to four rows run the BF16 router, compressor and index projections as one pass over the F32 input. `0` restores a pack and cuBLAS. |
| `DS4_ERNIE55_NORM_FUSE` | One launch normalizes both HCA latents and rotates kv; the query head norm and RoPE share another. `0` restores five launches. |
| `DS4_ERNIE55_Q8_PDL` | Decode and verify Q8_0 GEMVs launch with programmatic dependence and prefetch their first weight blocks before waiting. `0` launches them plainly. |
| `DS4_ERNIE55_Q8_ROWS` | At two to four rows each Q8_0 GEMV CTA computes one weight row instead of two; sums are bit-identical. `0` restores the pair. |
| `DS4_ERNIE55_GROUP_ROWS` | Decode and verify grouped HCA projections stage each 4,352-byte weight row with 16-byte copies; sums are bit-identical. `0` restores byte loads. |
| `DS4_ERNIE55_X_VECTORS` | The staged grouped projection reads each token's quantized inputs in 16-byte loads. `0` reads 4-byte words. |
| `DS4_ERNIE55_MLA_FULL` | From position 2,176, unsplit DSA batches of at least 32 rows stage selected IDs ahead of the key copies. `0` keeps the masked tile. |
| `DS4_ERNIE55_MLA_ROWS` | Decode and verify MLA key absorption and value expansion stage each weight slice once for every row; sums are bit-identical. `0` restores the per-row kernels. |
| `DS4_ERNIE55_MARKOV_ROWS` | DSpark's Markov head stages eight vocabulary rows per CTA with 16-byte copies; logits are bit-identical. `0` restores byte loads. |
| `DS4_ERNIE55_EXPERT_PREFETCH` | At two and three decode rows each expert task asks L2 for the next task's rows; values are unchanged. `0` keeps the previous kernels at every width. |
| `DS4_ERNIE55_EMBED_RESIDENT` | Keeps a 1.65 GB host copy of the input embedding, made after the CUDA weight binding. `0` reads each row from the mapped part. |

The reports cover the cold and incremental workloads, draft depths, and numerical comparisons. [Long-context CUDA measurements](../evidence/campaigns/2026-12/ernie55-long-context.md) · [Prefill, decode and DSpark rounds](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r3.md) · [Long-context measurements](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30-r2.md) · [Initial GB10 measurements](../evidence/campaigns/2026-11/ernie55-optimization-2026-11-30.md)
