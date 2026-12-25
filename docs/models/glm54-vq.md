# GLM-5.4 hVQ

The CUDA Rust hosts open the [Baekpica release](https://huggingface.co/Baekpica/GLM-5.4-VQ-GGUF/tree/94bedcf2143d21b8e5d5d0191fc53cf17b406e57)
as a directory. Keep the manifest, config, tokenizer and all 80 GGUF parts
together. The loader checks the format, every tensor's shape and type, and
the offsets of all 19,456 expert records.

## Execution

GLM-5.4 has 78 layers and runs layers 26 to 53 twice, so a token takes 106
layer evaluations. After each pass through the loop a learned gate mixes the
result with the loop's input. Every layer uses latent attention (MLA) over
at most 2,048 rows that an indexer selects from the whole history (DSA). The
second pass reuses the first one's selection and adds a causal window of its
own last 128 rows. Layers 3 and up route each token to eight of 256 experts.
A further block predicts up to two tokens (MTP). A draft goes on to
verification while the block's own probability, times that of the draft
before it, stays over 0.65; without one the step is an ordinary one.

The projections are Q4_K. The experts are 8-value codewords with 12-bit
indices, 13-bit in the loop, one codebook per layer.

### Memory

The experts take 131.1 GiB, more than GB10 has free. They sit in a pool that
fills the memory the fixed weights, the K/V rows and an 8 GiB host reserve
leave over, 94–95.5 GiB at short contexts. An expert is resident or absent
as a whole:

| | Resident expert | Absent expert |
|---|---|---|
| Prefill, 512 rows and more | read in place | streamed from SSD past the pool, in the order the layers run |
| Decode and shorter appends | read in place | read into the slot of the least used expert, one layer ahead |

A decaying use count, seeded from the release's calibration, picks the
victims. The K/V rows are mapped 4,096 at a time as a conversation grows, and
the pool gives up 512 MiB segments to pay for them. It grows back when a
later prompt is shorter. Layer sums run in expert order whatever is resident,
so the same prompt gives the same logits on every run.

The release has to be on a local NVMe SSD. Reads bypass the page cache.

## Serving

Set `MODEL` to the release directory. Inspect the admission plan before loading.
The native default is 1,048,576 tokens.

```sh
make cuda-spark
make gate-glm54
./ds4-server --cuda -m "$MODEL" --check-config --max-seqs 1 --mtp-mode on --mtp-draft 2
./ds4-server --cuda -m "$MODEL" --max-seqs 1 --mtp-mode on --mtp-draft 2 --port 8000
```

For two text histories use `--max-seqs 2 --mtp-mode off --prefix-reuse partial`.
The banks share the forward scratch and the pool, and execute in turn.

The latent rows and index keys are positional, so a request resumes at the
last row it shares with the live history. The second pass's window is a ring of
8,192 rows with a saved copy every 4,096 rows; a cut further back resumes from
the copy before it. In a chat with images the shared part ends at the first
image whose pixels or place differ, and only later images run the tower. The
server reports `cached_tokens` 0 for such requests whatever they reused, and
stores none of them on disk.

## Requests and output

The prompt follows the release's [official template](../serving/chat-templates.md).
Reasoning and tool calls use GLM's tags, which the server returns as
reasoning text and OpenAI tool calls. Clients execute tools and return their
results.

The template always lets the model think and knows three efforts: `low`, `high`
and `max`, the default. With thinking disabled the server closes the span and
asks for `low`.

Send base64 images on the serial lane. The tower is GLM-5.3's with a wider
merger. The pool lends it memory while it runs, so images reserve nothing.
Image tokens take time, height and width positions that alternate between
rotary pairs.

Distributed execution, CPU and Metal inference are unsupported.

## Validation

`ds4 --serving-check --mtp-draft 2` passes all eleven reuse, disk, snapshot,
bank and MTP items on an 8,292-token prompt. Against the release's PyTorch
logits over 27,561 held-out positions the engine has a KL of 0.2251 and the
same top token at 90.3%. `make gate-glm54` compares the kernels with plain
evaluations and needs no model. [Rounds, speed and serving checks](../evidence/campaigns/2026-12/glm54-gb10.md)

## Limits

- K/V rows stay in memory, about 53 GiB at 1M tokens. They displace experts,
  so decode slows past 256K tokens.
- Measured to 512K tokens. A 1M context is admitted and allocated, but no run
  has filled it.
- A new prompt of 2K–4K tokens waits about 10 seconds for the SSD.
- On the serial lane only chats without thinking and tools resume from disk, as
  in every family.
- Image chats resume in memory only. Video was not tested.

## Diagnostics

| Variable | Effect |
|---|---|
| `DS4_GLM54_PREFILL_CHUNK` | Rows per prefill call, 16,384 by default and 32,768 at most |
| `DS4_GLM54_POOL_GIB` | Expert pool size; the plan's remainder by default |
| `DS4_GLM54_BATCH` | Native bank enablement set by the server plan |
| `DS4_GLM54_Q4F8=0` | Use MMQ for wide Q4_K projections |
| `DS4_GLM54_SPREAD=0` | Give a decoded row's attention one block, as in prefill |
| `DS4_GLM54_AHEAD=0` | Read absent experts only once a row is routed to them |
| `DS4_GLM54_FLOOR=0` | Rank index keys from score rows past 32K keys too |
| `DS4_GLM53_VIT_FLASH=0` | Separate Q, K and V products in the vision tower |
