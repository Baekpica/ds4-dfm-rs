# NemoChonk-Flash 422B-A24B Preview hVQ

The CUDA Rust hosts open the [Baekpica release](https://huggingface.co/Baekpica/NemoChonk-Flash-422B-A24B-Preview-VQ-GGUF/tree/3a7b3b4a504739533035294fcaa9db0a57a77439)
as a directory. Keep the manifest, config, Tekken tokenizer and named GGUF
parts together. The loader checks their pinned hashes, tensor shapes, offsets
and codebook links. It maps the BF16 input embedding and reads selected rows
on demand. Each process verifies the parts it uses before serving.

## Execution

Three residual streams feed 40 Gated DeltaProduct (GDP) mixers, 12 sparse
attention mixers, four dense feed-forward blocks and 36 routed blocks. Each
routed block selects ten of 512 experts with a 1,536-wide latent input and
7,168 intermediate channels. The release uses Q4_K body projections and
eight-value expert vectors with 13-bit indices. Twelve routed layers add
an eight-bit residual code. The embedded predictor uses one more 13-bit block.

Each sparse layer retains a 132-byte index key per token and at most 524,288
recent 528-byte K/V rows. Queries select up to 2,048 causal rows from the
whole history, so rows outside that ring are read back wherever they are
chosen. Larger contexts reserve an unlinked local file of
`12 × context × 528` bytes per history on a disk-backed filesystem. Set
`DS4_KV_OFFLOAD_DIR` to an existing SSD directory or use the default under
the user's cache. The file holds live spill rows. The operator's disk KV
directory holds persistent checkpoints.

A prefill chunk past the ring reads each layer's spilled rows once, in
order, into a buffer of `(context − ring) × 528` bytes. Decode reads the
selected spilled rows individually. `DS4_NEMOCHONK_KV_RESIDENT_ROWS` sets
the ring from 4,096 to 1,048,576 rows at 6,336 bytes per row. The admission
plan prices the ring and the buffer.

## Serving

Set `MODEL` to the release directory. Inspect the admission plan before loading.
The native default is 1,048,576 tokens. The explicit sizes below bound the run.

```sh
make cuda-spark
make gate-nemochonk
./ds4-server --cuda -m "$MODEL" --check-config -c 8192 --max-seqs 1 --mtp-mode on --mtp-draft 3
./ds4-server --cuda -m "$MODEL" -c 8192 --max-seqs 1 --mtp-mode on --mtp-draft 3 --port 8000
```

For two text histories use `--max-seqs 2 --mtp-mode off --prefix-reuse partial`.
The banks share forward scratch and execute in turn. Each owns its index,
K/V rows, GDP matrices and three convolution rows. A fork resumes from a
saved recurrent boundary and replays the suffix. Restore disk state by
extending the saved history.

The serial lane keeps the prompt's final logits with its recurrent state.
An identical resend can reuse that whole prompt after generation, even
when it fits in one chunk. A checkpoint taken between chunks only supports
reuse when the new input has a suffix to process.

A serial session defaults to two recursive proposals and supports three. Each step uses
the preceding hidden row and the next token embedding. The predictor owns
BF16 K/V rows and separate index keys. The target verifies the proposed
block with the request sampler. Each possible cut saves the GDP matrices,
convolution history and hidden row. A rejection restores that cut and
rewinds the sparse cache. Use `--mtp-mode off` for plain decoding.

## Requests and output

The [Tekken V15 reference cases](../../tests/fixtures/nemochonk/README.md)
pin ordinary bytes and encoder controls separately. The model can reason at
every effort. The server separates `[THINK]` blocks from visible text and
frames `[TOOL_CALLS]name[ARGS]{...}` as OpenAI calls. Streams wait for
the complete group. If any call is malformed, the whole group stays
in the answer as text. Clients execute tools and return their results.

Send up to four base64 still images on the serial lane. Pixtral normalizes
RGB, groups four 14-pixel patches per image token and stages its weights
as needed. Media requests prefill from zero. Media snapshots, video, audio,
distributed execution, CPU and Metal inference are unsupported.

## Validation

The [GB10 record](../evidence/campaigns/2026-12/nemochonk-optimization.md)
separates incremental text throughput, reference logits and serving checks.
The [declared bounds](../serving/capabilities.md) retain the initial
2,048-token context, 686-token prompt and two text banks. The 8,192-token
example above warns about that bound. With a 4,588-token prompt and three
proposals, `ds4 --serving-check` passed all 11 [serving checks](../evidence/campaigns/2026-12/nemochonk-optimization.md#serving-checks).

For the pinned assets, also run
`DS4_NEMOCHONK_MODEL="$MODEL" cargo test -p ds4-core --lib nemo -- --ignored --test-threads=1`
under the [memory guard](../serving/host-memory-guard.md).
At the native allocation, [one retrieval](../evidence/campaigns/2026-12/nemochonk-optimization.md#native-allocation-and-ring-boundary)
with 131,151 uncached prompt tokens returned the requested code. A
1,047,552-token story has been prefilled and decoded for throughput.
Answer quality at that length remains unqualified.

### Text throughput

At `68a3b46d` the 64K incremental frontier on one GB10 processed
32K new tokens at 1,542.16 tok/s with 3 MTP proposals and
generated 64 greedy tokens at 37.03 tok/s. At the native allocation the
256K → 512K step ran at 1,361.69 tok/s and the 512K → 1M step, which
stages spilled rows, at 1,109.67 tok/s with 17.73 tok/s decode. Plain
decode reached 17.45 tok/s at 64K on an earlier build.
[Workload and plot](../benchmarks/performance.md#nemochonk-flash-preview-hvq) ·
mechanisms: [fused GDP recurrence](../knowledge/recurrent/gdn.md),
[producer-written Q4_K inputs](../knowledge/kernels/fused-dequant.md)

## Diagnostics

| Variable | Effect |
|---|---|
| `DS4_NEMOCHONK_PREFILL_CHUNK` | Rows per chunk, up to 4,096 by default |
| `DS4_NEMOCHONK_BATCH` | Native bank enablement set by the server plan |
| `DS4_NEMOCHONK_Q4F8=0` | Keep FP16 activations in the GB10 Q4_K prefill path |
| `DS4_NEMOCHONK_Q4P=0` | Use MMQ for wide Q4_K projections |
| `DS4_NEMOCHONK_EXACT=1` | Expand Q4_K to BF16 for a projection reference |
| `DS4_NEMOCHONK_GDP_PAIR=0` | One GDP state row per warp |
| `DS4_NEMOCHONK_FLASH=0` | Gather sparse K/V rows and use separate BF16 products |
| `DS4_NEMOCHONK_KV_RESIDENT_ROWS` | K/V rows kept per sparse layer, 524,288 by default |
| `DS4_NEMOCHONK_PICK=0` | Store full index score rows for wide long-context appends |
| `DS4_NEMOCHONK_STREAMS=0` | Write and read the residual streams in separate passes |
| `DS4_NEMOCHONK_GDP_BF16=0` | Keep F32 GDP projection rows |
| `DS4_NEMOCHONK_ACT=0` | Activate and quantize expert rows in a second pass |
| `DS4_NEMOCHONK_GDP_FUSE=0` | Convolve GDP rows in a pass before the recurrence |
| `DS4_NEMOCHONK_FFN_ACT=0` | Activate shared and dense FFN rows in a separate pass |
| `DS4_NEMOCHONK_RELU_FP8=0` | Keep FP16 inputs for the shared and dense down products |
| `DS4_NEMOCHONK_NORM_FP8=0` | Prepare the E4M3 inputs of normed rows in separate passes |
| `DS4_NEMOCHONK_DSA_BF16=0` | Round sparse queries to BF16 in a separate pass |
| `DS4_NEMOCHONK_GDP_OUT8=0` | Prepare the GDP output projection's E4M3 input separately |
| `DS4_NEMOCHONK_ROWS_BF16=0` | Keep F32 update and FFN gate rows from wide Q4_K products |
