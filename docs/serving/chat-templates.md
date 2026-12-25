# Model chat templates

For Jinja-backed artifacts, production Chat, Messages, Responses, one-shot
CLI and REPL input use `ds4-core::chat_template::Template`. The local adapter
wraps pinned `hf-chat-template` 1.0.0 with Python compatibility enabled.
Models compile their template once at load time; inference does not contact HF.
`strftime_now` uses the host's local timezone, matching Transformers. Fixed
reference clocks remain UTC.

```text
API / CLI messages and tools
        |
Normalize roles, JSON arguments, reasoning and media content
        |
Local adapter -> model Jinja -> rendered prompt
        |
Model tokenizer + image/audio processor -> token IDs / feature spans
        |
Native inference -> family output protocol -> API / CLI output
```

New families should start with architecture/tensor layout, loading, tokenizer
and output protocol. Supply the official template as an artifact and verify it
against Python. Do not translate its role delimiters, tool schemas, thinking
rules or message ordering into another imperative Rust renderer. Output stop
tokens, streamed reasoning/tool parsing and media processing remain explicit
family contracts; a Jinja file does not implement those capabilities.

## Finding the template

Selection uses the directory containing the opened GGUF (the first shard for
a split model), in this order:

1. `chat_template.jinja`.
2. `tokenizer_config.json`'s `chat_template` string or `default` template
   from a named array or object.
3. GGUF `tokenizer.chat_template`.

A selected empty, invalid or unsupported template fails loading. A Jinja-backed
family with a missing template can serve raw Completions. Chat requires its template.
Special token values come from the local
tokenizer configuration and GGUF token metadata. Rendered chat is tokenized
without adding a second BOS/EOS wrapper.

For a missing sidecar, resolve the GGUF's base-model source revision, download
that revision's official template, and put it next to the GGUF. Pin the source
revision and record its SHA-256; a quantization repository's current `main`
may refer to a different source revision. For example:

```sh
hf download thinkingmachines/Inkling-Small chat_template.jinja \
  --revision 8cc5877b44d343f88b92086aa1fb72897950f06a \
  --local-dir ./models/Inkling-Small/MQ85GB
sha256sum ./models/Inkling-Small/MQ85GB/chat_template.jinja
```

The [fixture manifest](../../tests/fixtures/chat-template/README.md) records the
official sources, licenses and exact bytes used by the reference tests. The
local qualification also stores `chat_template.provenance.json` beside each
downloaded template. K2's pinned official file differs from its GGUF's embedded
template; the verified sidecar takes precedence.

**DeepSeek V4 is an encoder exception.** Its pinned official tree provides
[`encoding_dsv4.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/encoding/encoding_dsv4.py),
not an official Jinja. The host encodes it with a Rust port of the native
encoder, checked against `ds4.c` by the tokenizer oracle; the
historical embedded Jinja is not selected automatically. No replacement Jinja
was invented or downloaded from a different family.

**NemoChonk-Flash Preview uses Tekken V15.** The Rust adapter follows
`mistral-common` 2.0.0rc1. Caller text stays in ordinary BPE even if it
spells a control. [Reference cases](../../tests/fixtures/nemochonk/README.md)
cover message and tool boundaries, effort, non-ASCII text and image grids.

**INTELLECT-4 ships no template.** Its Rust adapter follows the encoder
vLLM serves the model with
([`intellect4_encoding.py`](https://github.com/vllm-project/vllm/blob/641c85ecab2332a8dafcb8bdd91d6456c5d0cdd6/vllm/renderers/intellect4_encoding.py)).
Every tag is one token (IDs 128000–128016) that only the renderer writes;
the same spelling in caller text stays ordinary BPE. The release vocabulary
selects the family, since DeepSeek V4 Flash keeps placeholders at those IDs.
Five reference prompts pin the text and every token ID; set
`DS4_INTELLECT4_MODEL` to the GGUF to run the ordinary-text IDs too.
[Reference cases](../../tests/fixtures/intellect4/chat.json) · [Family guide](../models/intellect4-vq.md)

**ERNIE 5.5 Flash Preview ships a segmented Python encoder.** Its Rust
adapter recognizes a control token only where the renderer introduced
it. The same spelling inside a user message passes through ordinary BPE.
Six reference conversations cover thinking, tools, literal markers and a
leading system turn. Set `DS4_ERNIE55_MODEL` to the release directory
when running `cargo test -p ds4-core released_chat_reference` to compare
every token ID as well as the rendered bytes and controls. [Release encoder](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-FP8/blob/be26a1d08b6153aed72a047e8690e1df2d02843b/encoding_ernie.py) · [Reference cases](../../tests/fixtures/ernie55/chat.json) · [Family guide](../models/ernie55-vq.md)

## Normalization and continuation

The adapter receives structured messages and JSON tool arguments. API
normalization preserves tool IDs, reasoning and the order of media parts;
Anthropic tool results become individual `tool` messages. Missing assistant
reasoning becomes an empty string when no thinking field was supplied.

The common render context supplies `tools`, `add_generation_prompt`,
`enable_thinking`, `reasoning_effort` and tokenizer special tokens. Existing
effort aliases remain output-policy choices. GLM and K2 always open a thinking
channel in their official templates; disabled thinking closes that channel
with an output prefill. Their source templates remain unchanged. GLM-5.4 then
gets `Reasoning Effort: Low`: told to reason at max and denied the span, it
fell into repetition.

[IQuest-Q1](../models/iquest-q1.md#input-and-output-protocol) keeps its official
`developer` role distinct from `system`. Its Jinja renders JSON tool schemas
and tool history; the output parser handles IQuest XML calls separately.
JSON numbers retain their numeric type through rendering and continuation,
including integer values beyond 64 bits. Its tokenizer applies NFC before
the official ordered splits; EOS is `<|iquest_end|>` (ID 0).

Qwen and Inkling templates render their media placeholders. GLM's official
text template does not accept media arrays, so its image processor supplies
placeholder text before rendering. Native processing expands placeholders
into feature spans afterward. Existing modality and lane limits still apply.
MiMo uses its official Jinja the same way: one `<|image_pad|>`, `<|audio_pad|>`,
or `<|video_pad|>` per part. The host expands those pads. A still image
duplicates its temporal frame. Video uses two-frame groups and `MM:SS`
timestamps. Joint video and audio interleaves each pair with its audio
interval once, on ordinary 1-D positions.

Messages/Responses tool-only continuation restores the retained structured
conversation before rendering. Chat Completions clients replay full history.
A continuous bank must still match its saved generation/frontier.
Full caller history remains authoritative. REPL turns also retain structured
messages and reuse the server's output parser; the CLI therefore has a host
dependency on `ds4-server`, without starting an HTTP server.

Templates may change earlier text between turns. KV reuse is validated against
the complete rendered token sequence; a matching text prefix alone is not
sufficient. Changed prefixes are refilled. Invalid tool output is discarded
before a non-streaming correction retry re-renders the valid conversation.

Tool loops run in HTTP clients for each family's output protocol; the
server frames calls and never executes them. The DeepSeek, INTELLECT-4 and
ERNIE encoders and C parity fixtures have their own rendering paths.

## Verification

The pure `Template::render` API executes supplied context without API
normalization. `Template::render_chat` adds canonical defaults and output
prefill policy. Inspect a local artifact without loading weights or a GPU:

```sh
cargo run -p ds4-core --example chat_template -- MODEL.gguf CONTEXT.json
cargo test -p ds4-core --test chat_corpus --test chat_json --test chat_assets --test chat_options
cargo test -p ds4-server --test chat_input
```

The corpus compares 76 renders/errors against independently generated Python
Jinja results, covering all nine local Jinja source variants. JSON regressions
cover Python keyword behavior, Unicode, key order and float representation.
The vendored dependency needs small generic JSON/float compatibility patches;
see [upstream pin and patch rationale](../../vendor/hf-chat-template/VENDOR.md).
Templates are preserved byte-for-byte. Do not update goldens to hide drift.

IQuest adds pinned official-template and thinking-control tests outside the
nine-variant corpus. Its vocabulary test is explicitly ignored unless a local
GGUF is supplied; it reads token metadata without loading model weights:

```sh
cargo test -p ds4-core --test iquest_tokenizer --locked
cargo test -p ds4-server --test iquest_output --test chat_input --locked
DS4_IQUEST_TOKENIZER_FIXTURE=/absolute/path/to/first-shard.gguf \
  cargo test -p ds4-core --test iquest_tokenizer --locked -- --ignored
```

Live artifact results and limits belong to the [v0.1.2 ledger](../releases/v0.1.2.md).
