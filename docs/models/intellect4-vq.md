# INTELLECT-4 hVQ

INTELLECT-4 is Prime Intellect's reasoning model on the DeepSeek V4 Flash architecture: 43 layers, 256 routed experts per layer with six per token, 1,048,576 positions, text only. The CUDA hosts run the Flash graph on it and replace two parts: the routed experts, stored as R13+8 hVQ, and the prompt and output format. [hVQ release](https://huggingface.co/Baekpica/INTELLECT-4-VQ-GGUF) · [Source at `c3971e3c`](https://huggingface.co/PrimeIntellect/INTELLECT-4/tree/c3971e3c25929870745a9fc18238ad3150330f52)

| Part | Placement and use |
|---|---|
| `INTELLECT-4-VQ-00001-of-00010.gguf` | Metadata, tokenizer and every tensor but the routed experts: Q8_0 attention, shared experts and output head, F16 embedding, router, compressors, indexers and hyper-connections, F32 norms. |
| `…-00002-of-00010.gguf` to `…-00010-of-00010.gguf` | The routed experts of up to five layers each, as `GVE8` tensors. |

Pass the first shard as the model. The host opens the others beside it and maps all ten as one address range.

## Checkpoint contract

The files declare `general.architecture=deepseek4` with Flash's shape. DeepSeek V4 Flash keeps placeholder tokens at IDs 128000–128016, where INTELLECT-4 has its tags, so the vocabulary selects the family. The release has no MTP block and no drafter.

`GVE8` is a private GGUF tensor type (`0x47564538`) with dimensions `[columns, rows, 256]`. One tensor holds a layer's gate, up or down matrices for all 256 experts: the 8,192-word and 256-word E4M3 books (67,584 bytes), then for each expert a GVQ1 record (header, one F16 gain per row, 13-bit codes) and a GVR1 record (header, 8-bit codes). A weight vector of eight is `gain[row] · (C1[i1] + C2[i2])`. Gate and up share one book pair per layer. At load the host checks every tensor's shape and size, its first expert's two headers, and that a layer's three projections share the type and gate and up the books. It does not hash the payload: compare the files with the release's `SHA256SUMS`. A layer's three tensors must be in one shard. [Format checks](../../crates/ds4-core/src/gve8.rs)

## Running the model

```sh
model=INTELLECT-4-VQ-GGUF/INTELLECT-4-VQ-00001-of-00010.gguf
./ds4-server --cuda -m "$model" --check-config
./ds4-server --cuda -m "$model" --host 127.0.0.1 --port 8000 --model-id intellect-4
```

The context defaults to the source's 1,048,576 tokens. Set `-c` for less. Use the [host memory guard](../serving/host-memory-guard.md) for resident GPU runs. The weight server does not read `GVE8`, so every process maps the release itself.

## Chat format

INTELLECT-4 ships no Jinja template. The renderer follows the training encoder as vLLM ports it (`vllm/renderers/intellect4_encoding.py` at `641c85ec`); fixtures pin its bytes and token IDs. [Reference fixtures](../../tests/fixtures/intellect4/chat.json) · [Input templates](../serving/chat-templates.md)

- The model always reasons. Text outside any tag is reasoning, returned as `reasoning_content`; its message to the user is a tagged block, returned as `content`.
- `reasoning_effort` takes `low`, `high` or `max`, the depths 16, 32 and 128 the model was trained with. `max` is the default. `xhigh` runs as `high`, `medium` and `minimal` as `low`. With thinking disabled the model still reasons, at depth 16, and `reasoning_content` still carries it. The server ignores `chat_template_kwargs.depth`, which the vLLM renderer reads.
- The CLI reasons at `high` by default, at `max` with `/think-max` and at `low` with `/nothink`.
- A tool call is a tagged block with a name and tagged arguments, returned in `tool_calls`. The client runs the tool and sends its result with the call ID. The prompt carries each tool's name, description, parameters and `strict`, and no message metadata.
- A call the server cuts short, by the token limit or a stop string, is not returned.
- Only tags the renderer writes become tag tokens. The same characters in caller text stay ordinary text. In the model's output, a tag spelled in ordinary tokens counts as the tag.
- With `tool_choice: required` the model can still end its turn without a call.

The GGUF stores Prime Intellect's recommended sampling, temperature 1.0 and top-p 0.95. Each fills a value that neither the request nor a server flag sets.

## Runtime controls

| Variable | Default and effect |
|---|---|
| `DS4_FLASH_HVQ_TILES` | A batch groups its token/expert pairs by expert and runs them on 8-bit tensor-core tiles. `0` runs the batch token by token. |
| `DS4_FLASH_HVQ_ROW` | One token runs on the persistent decode kernels, which read each selected expert row once. `0` runs it through the tiles. |
| `DS4_FLASH_ATTN` | A run of 128 or more rows in one bank attends on E4M3 tiles, one block per token, and up to eight decoded tokens split their rows over the GPU. `0` uses V4 Flash's shared kernels. The latter part is shared with DeepSeek V4 Flash. |
| `DS4_FLASH_DENSE` | The dense matrices go to 8 bits at load: S8 for `attn_output_a`, E4M3 for the rest. The source keeps most of those in E4M3, the compressors and the index query in BF16. `0` keeps the file's Q8_0 and F16, with 6.2 GiB more device memory, and turns the next two paths off. |
| `DS4_FLASH_HC` | Such a run keeps its hyper-connection state in BF16, as the source does, and visits it once between blocks. `0` keeps it in F32. Takes effect with `DS4_FLASH_HVQ_TILES`, `DS4_FLASH_ATTN` and `DS4_FLASH_DENSE` on. |
| `DS4_FLASH_INDEX` | A run of 64 or more rows picks its compressed rows on MXF4 tiles and writes no scores; up to eight decoded tokens score and pick one by one. `0` uses V4 Flash's shared kernels. Shared with DeepSeek V4 Flash. |

The other switches are DeepSeek V4 Flash's. [CUDA variables](../../misc/cuda-env-vars.md)

## Memory

The release takes 92.8 GiB on the device. `--check-config` quotes a session of 64K, 256K or 1M tokens at 104.0, 105.0 or 108.8 GiB in all, with 4,096-row chunks and 6 GiB left to the host. A second session adds 0.8, 1.6 or 4.9 GiB. [Quotes](../evidence/campaigns/2026-12/intellect4-gb10.md#memory)

## Prefix reuse

A request that shares a prefix with the live session or a stored one resumes there. Compressed rows keep every position, so a changed prompt replays from a 128-token boundary while the 128-row raw window under it is still in the ring, at most 4,224 rows below the newest. A disk record keeps only the window at its end: it serves an extension of its own tokens, not a cut. [How and measurements](../evidence/campaigns/2026-12/intellect4-gb10.md#prefix-reuse)

## Verification

```sh
make CUDA_ARCH=sm_121 ds4 ds4-server ds4-bench tests/intellect4_quality
make CUDA_ARCH=sm_121 gate-intellect4
head -c 23600 tests/long_context_story_prompt.txt > check.txt
./ds4 --cuda -m "$model" --serving-check --prompt-file check.txt
```

`tests/intellect4_quality MODEL cases.json result.jsonl` scores held-out text through the engine: each case has a `case` name, token `ids` and `positions`, with a reference's `nll` and `top1` at each. [Fidelity, engine scores and serving checks](../evidence/campaigns/2026-12/intellect4-gb10.md) · [Speed](../benchmarks/performance.md#intellect-4-hvq)

## Limits

- Text only. No drafter: the source publishes no MTP weights.
- Two sessions at a time are qualified. `--max-seqs auto` takes both when memory allows, at the native context too.
- The routed experts hold 2.625 bits a weight. Against the source the release keeps 93.0% of the next tokens on held-out text, 94.8% in reasoning, answers and tool calls.
- No weight server and no distributed run.
