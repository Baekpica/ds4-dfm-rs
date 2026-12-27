# hf-chat-template

Published crate 1.0.0, MIT OR Apache-2.0, from
[GregoryBolshakov/hf-chat-template](https://github.com/GregoryBolshakov/hf-chat-template).
Crates.io archive SHA-256:
`ed4c5f2a8f34e7371a60a73bf129b13f698db5f9e0ba4cd583ff25bae285e166`.

Source, published tests, documentation and licenses are retained. Cargo.toml
is the published Cargo.toml.orig. Registry metadata and the upstream lockfile
are omitted; the workspace lockfile pins dependencies. The published archive excludes
the upstream CI corpus and its test runner. Local documentation links to them at
the commit recorded in the archive, `8608f4a381eb7768f38258ab566e478c2fea04e5`.

Local patches: `src/json.rs` honors Python `tojson` sorting, separators, ASCII
escaping and integer/string indentation, rejects unsupported options, and
matches Python float spelling. Indentation allocation is capped at 4096.
`src/engine.rs` applies the same float spelling to ordinary output and the
`string` filter; K2's official tool schema uses ordinary numeric output.
It also registers `fromjson` for serialized tool arguments in the unchanged
Step 3.7 template; malformed JSON aborts rendering.
Lists gain Python's `index`, which Ling-3.3's template uses to put parallel
tool results in call order; a missing value aborts rendering.
The host enables serde_json `float_roundtrip` to preserve parsed float values.
`arbitrary_precision` preserves tool argument integers. Explicit JSON-to-engine
conversion avoids serde_json's private number wrapper becoming template text.
Integers in signed 128-bit range use native engine values. Larger magnitudes
preserve decimal display, `tojson`, integer/number tests and comparisons with
other wide integers; arithmetic rejects them rather than wrapping or rounding.
Mixed wide/native numeric ordering is unsupported: MiniJinja orders those
representations before invoking object comparison hooks. This is exact
protocol/history serialization, not general Python integer arithmetic.
Independent Python fixtures live in `tests/fixtures/chat-template` at the
workspace root; official Inkling vectors exercise these options together.

To update, replace from a pinned published crate, reapply only patches still
needed, and run the adapter JSON, official-template and upstream tests before
changing the version. Model templates must remain unmodified.

The resolved MiniJinja 2.24 prints booleans as Python `True` / `False`.
Four published tests expected the older lowercase spelling; their five
assertions are corrected against Python Jinja2 3.1.2 (no runtime change).
JSON booleans remain lowercase, covered by the independent JSON oracle.
