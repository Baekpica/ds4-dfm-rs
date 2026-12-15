# Repository instructions

`ds4-dfm-rs` is the independent Rust-host continuation of DwarfStar DFM.
The default `ds4`, `ds4-server` and `ds4-bench` are Rust hosts; ds4 is a
serving engine, and agents or frameworks connect over HTTP.
CUDA/MMQ/VMM and hardware-specific kernels remain native. C executables
with `-c` suffixes are deprecated: they keep the C sampler and the old
sampling policy and no longer track the Rust hosts.

Start with [README.md](README.md), the [documentation index](docs/README.md),
and the [architecture](docs/architecture/runtime.md).
The [v0.1.0 gate ledger](docs/releases/v0.1.0.md) records verified production
qualification and workload limits; the [v0.1.1 ledger](docs/releases/v0.1.1.md)
records the performance workflow. Dated reports establish only their
recorded commit, artifact and workload; old PIDs and handoffs are not live state.
The [v0.1.2 ledger](docs/releases/v0.1.2.md) records shared Jinja qualification.
New families use [official input templates](docs/serving/chat-templates.md); keep
tokenizer/media processing and output protocol work outside input grammar.

## Required reading by task

Read these before starting the task; a brief handed to another agent must
name them too.

| Task | Read first |
|---|---|
| Any change that alters rounding, precision or accumulation order | [Goals](#goals) (mixed-quant acceptance), [numerical validation](docs/playbooks/numerical-validation.md), [playbook §5 change classes](docs/playbooks/optimization.md#5-numerics-the-contract-per-class-of-change). Bit identity is not a requirement (VQ weights are approximate already): gate on final output against a noise floor measured on this host from an existing configuration change |
| Performance optimization | [Optimization guidelines](#inference-performance-optimization-guidelines) and phase order, [GB10 know-how](#gb10-dgx-spark-bottleneck-know-how), [playbook](docs/playbooks/optimization.md), [GB10 limits](docs/hardware/gb10.md), [profiling guide](docs/playbooks/profiling.md), the family doc from the [model index](docs/models/README.md), and the [mechanism pages](docs/knowledge/README.md) for the measured path |
| Builds, probes, profiling, or a brief that names tools | Check the live toolchain first (`nvcc --version`, `readlink -f /usr/local/cuda`, `nvidia-smi`); call tools as `/usr/local/cuda/bin/{nvcc,nsys,ncu}` (the Makefile's `CUDA_HOME`), never a versioned path copied from notes |
| Anything that loads a model (bench, server, resident tests, nsys) | [Safety](#safety), [host-memory-guard.md](docs/serving/host-memory-guard.md) (resident-model runs: 2 GiB reserve/trip). One GPU job at a time; never ncu on a full-model process |
| Model family serving or a new family | [Model porting and architecture fingerprint](docs/playbooks/model-porting.md), [serving contract](#new-model-family-serving-contract), [family contribution checklist](CONTRIBUTING.md#model-families-and-large-contributions), [model families](docs/models/families.md), [sampled speculation](docs/serving/speculative-sampling.md) for MTP and drafters |
| C sources, the native bridge or host logic still in C | [Architecture](docs/architecture/runtime.md), [FFI contract](docs/architecture/ffi-contract.md), [C continuation](docs/architecture/native-backend.md): move host logic to Rust; never extend deprecated C |
| Commits | [Common Rules](#common-rules), [CONTRIBUTING.md](CONTRIBUTING.md) |

### Knowledge feedback

For a new artifact, identify its attention and recurrence, expert geometry,
KV layout, quantization, media inputs and drafter before choosing a sibling.
Use the [model index](docs/models/README.md) to locate the artifact contract and
the [mechanism index](docs/knowledge/README.md) to find applicable techniques
and prior rejections across families. Follow the [phase order](docs/playbooks/optimization.md#phase-order)
after the input paths work.

When a port or optimization establishes a technique or a failure, update the
owning mechanism page in the same change. Record the applicability predicate,
measured effect or rejection cost, numerical gate, implementation and test,
and link the original report with its commit, artifact, hardware and workload.
Put family-only semantics and limits in the model contract. Keep the full
campaign in [evidence](docs/evidence/README.md) and link new mechanisms from
the applicable model and phase routes. A new report alone leaves the next
port without the result.

Parallel analysis agents: one kernel or scope per agent; read-only (no GPU
runs, builds or repository edits while a model or measurement runs; notes
under their own scratch directory); the brief carries the documents above,
the commit and artifact measured, current numbers, profile paths, and what
was already done or rejected. Each report gives the kernel's floor against
GB10 peaks, measured fraction, causes ranked by recoverable time with
evidence, each change's numerical class, and the cheapest measurement that
confirms it.

## DeepSeek V4.1 (ds41) — the port's reference is /data/YoungAi

The `ds41` family is a port of the DeepSeek V4.1 Flash engine kept at
`/data/YoungAi` (READ-ONLY reference, pinned at commit
`7fb26cc332d740416792204a29c7d13d2986caf5`). Every ported function mirrors
that engine with file:line citations, every deviation is named and measured
against it, and `/data/YoungAi` is the source of truth for ds41 behavior —
not the upstream ds4 tree, not any summary, comment, or memory note. Read
the engine source (and its own records: `bug.md`, `fable5.md`, `speed.md`,
`mtp*.md`, `log.md`) before changing, explaining, or planning anything the
port covers. Never modify `/data/YoungAi`; a behavior question is answered
by its code, and when the port and the engine disagree, the engine wins and
the port is fixed.

The DSML carriage (prompt bytes and the completion shape) has its own
reference: the official V4.1 encoding at `tests/ds41_ref/oracle/encoding.py`,
vendored byte-identical from `deepseek-ai/DeepSeek-V4.1-Flash` (MIT) and
pinned by sha256 in `tests/ds41_ref/ref_drive.py`. Token ids follow the 1214
release's `tokenize_prompt` (`encoding_1214.py`, pinned beside it): a
special-token spelling in caller text stays ordinary text, except grounding
markers in assistant text. Every carriage deviation
from it is named and measured; the record is
[the DSML coverage matrix](docs/models/ds41-dsml-reference-matrix.md) and [function map](docs/models/ds41-dsml-function-map.md).

## The ds41 DSML carriage executes nothing

The server renders the prompt, samples, parses the DSML out of the sampled
bytes, and frames it as OpenAI tool calls. It never executes a tool, never
resolves a client-supplied path, and never fetches a URL. Whoever calls it
owns the tool loop.

- The client-visible contract is the OpenAI wire alone (chat completions,
  completions, messages, responses). No request may require a field, a
  header, or a call sequence that only one client emits, and no
  caller-specific branch enters the server.
- No tool implementation enters `crates/ds4-server`: no filesystem read or
  write, no process spawn, and no network fetch reachable from a request
  body. Tool handling stops at framing, carrying tool results back into the
  transcript, and the on-disk replay store of (call id, exact DSML bytes)
  (`crates/ds4-server/src/tool_memory.rs`).
- Pixels arrive base64-only (`image_url`, Anthropic image sources and
  `video_url` must be base64). The oracle's path and URL image forms belong
  to the training-side encoder and are not served.
- Server filesystem writes stay limited to operator-configured state: the
  SSD/disk KV directory (which also carries the replay store), the file named
  by `--expect-plan`, and the opt-in `--trace` file (full prompts and outputs
  in plain text).
- The one piece of conversation text the server authors is the malformed-call
  retry suffix in `crates/ds4-server/src/retry.rs`; it is prompt-side repair,
  not a tool.

## New model-family serving contract

- Meet the [family contribution checklist](CONTRIBUTING.md#model-families-and-large-contributions)
  before a PR: no one-off experiments, launcher scripts, host paths or
  out-of-tree references; declarations, defaults and docs match evidence.
- Keep serving commands, flags, and client-visible behavior common across
  families. A new MoE family must implement every applicable serving option:
  context length, `max_seqs`, continuous banks, partial prefix reuse, session
  snapshots, SSD/disk KV directory and capacity, and MTP enablement and draft
  controls when the model provides MTP. Integrate a separate drafter such as
  DFlash at initial support when the artifact provides one; if both embedded
  MTP and the sidecar exist, expose and verify both modes. Parsing a flag
  alone is not support.
- Implement family-specific state, admission, and kernels behind that common
  surface. Report requested, effective, and qualified limits; reject forced
  unsupported settings and qualify each combination with live serving gates.
  Consult original upstream ds4 for serving flag conventions, without assuming
  that it implements the new model family.
- Run `ds4 --serving-check` on every family's artifact: it runs each reuse,
  disk KV, snapshot and bank item whatever `serving_caps` declares and prints
  both. A declared item that fails is fixed or no longer declared; one that
  works undeclared is a declaration gap. Reuse, disk, snapshot and bank
  support is qualified by this check, not by hand.
- Keep per-kernel diagnostic knobs and kill switches family-specific. Select
  optimizations from each family's measured prefill and decode bottlenecks.
- Context length defaults to the model's native maximum (for example
  `max_position_embeddings`). A quantized or VQ artifact changes weights, not
  the context contract: size scratch so it never scales with rows x keys
  instead of capping context to fit it.
- Price what grows with context before fixed weights: Ling-3.1's BF16 latent
  KV (2.53 GiB per 262K bank) forced serial 512-row prefill; FP8 rows admit
  2,048-row banks.
- A serial lane must resume at the common prefix, not only on extension:
  agent clients re-render the last answer, so an extend-only sync prefilled
  every MiMo turn from zero (cached_tokens 0 even for an identical resend).
  Positional and SWA state rewinds while the ring, counted from the newest
  row written, holds the window, never below a restored snapshot (it holds
  one window); drafter windows re-run below the prefix. The host asks native
  for the kept rows: a host mirror lost the high-water mark across rewinds.
  Gate with an identical resend and a re-rendered continuation.
- Recurrent-state (KDA, linear-attention) payloads restore only a prompt that
  extends the saved history: test disk restore with the next turn; re-sending
  a turn always misses.
- Send only valid UTF-8. Models sample a character's lead bytes and then ASCII
  (GLM, DeepSeek and Beam all did in Korean), and openai-python clients such as
  Hermes decode every SSE line strictly, so one such delta ends the turn.
  `json_escape_bytes` writes U+FFFD; streams hold back a character cut between
  tokens only while the next token can still complete it.

## Inference Performance Optimization Guidelines

When optimizing inference performance, prioritize end-to-end execution-path efficiency over isolated kernel micro-optimizations.

- **GB10 clock prerequisite.** Keep the reference host at 300–2200 MHz for stable absolute performance and to reduce the DGX Spark trip risk reported by the operator. The operator-enabled `nvidia-clocks.service` applies persistence mode and this range automatically at boot. Do not ask the user to set clocks on each run or reboot when the service is enabled and successful; verify its status/current-boot journal read-only and record the boot identity and observed busy SM clocks. Do not stop/restart the service (`ExecStop` resets clocks), change/reset its policy, or let a profiler override it. Investigate a missing/failed service or conflicting observations before requesting user action. Missing historical clock metadata does not prove a different policy. See the [clock policy](docs/hardware/gb10.md#clock-policy-and-measurement-stability). (Codex learning)
- **Absolute stability before adoption.** Evaluate absolute prefill/decode rates and their repeat ranges alongside paired gains/losses. If absolute levels drift materially, explain clock/throttling, thermal, memory/PSI, cache, competing-work or speculative-acceptance differences before deciding. Preserve raw samples and disclose unresolved variability; a favorable percentage or smoothed graph cannot establish stability. (Codex learning)

- **Never chase bit identity for speed.** Do not restrict, redesign, delay
  or reject a speed change to keep outputs bit-identical, and do not spend
  effort making a faster path bit-identical. A change that moves rounding or
  accumulation order is judged by its output against a noise floor measured
  on this host from an existing configuration change (prefill: chunk-size
  frontier KL; decode: teacher-forced NLL and top-1 against an accepted
  arithmetic switch). Bit identity is only a free convenience of pure
  scheduling changes. A gate's fixed tie or threshold is not a noise floor:
  when an order change crosses one, compare against the reference before
  calling it a bug.

Follow this evidence-driven sequence for every optimization round, regardless of tool:

1. Measure the complete representative workload with `ds4-perf`, Nsight Systems, or another suitable tool. Establish wall time and separate prefill/decode costs. (Codex learning)
2. Identify a specific bottleneck and quantify its contribution to end-to-end latency. The target may be a kernel, a group of operations, dispatch, data movement, synchronization, or host work. (Codex learning)
3. Profile that target separately in detail: use NCU for GPU kernels or the appropriate profiler for other regions. Prefer a faithful isolated reproducer; use a bounded in-model capture when isolation would change the relevant behavior. Preserve relevant shapes, layouts, routing, cache state, and execution regime, and disclose differences. Narrow the execution scope, not diagnostic context: collect the metrics needed to explain the bottleneck, including broad counter coverage when useful, without repeatedly initializing the whole model when a smaller reproducer suffices. (Codex learning)
4. Derive the optimization hypothesis from those measurements, then implement a scoped change with an explicit numerical contract. Explore alternative explanations across execution structure, thread/tile mapping, memory access and reuse, fusion, numerical representation, and compiler output. Let evidence select the technique; neither this list nor the profiling procedure prescribes an implementation. (Codex learning)
5. Compare optimization off/on under matched conditions using fresh processes and correctness checks. Measure both the target and end-to-end prefill/decode performance; adopt only a reproducible useful gain without unacceptable correctness or performance regressions. After either adoption or rejection, restart whole-workload measurement on the retained baseline, identify its current bottleneck, and narrow detailed profiling again before choosing the next change. (Codex learning)

Do not impose a fixed percentage floor on adoption. A gain below 1% is worth retaining when repeated comparable A/B runs consistently improve performance beyond observed noise, preserve correctness, and show no meaningful regression elsewhere. Prefer such gains when they require no additional VRAM, arithmetic work, or other material resource cost. Check the relevant costs rather than assuming that unchanged tensor shapes imply unchanged work. If costs increase, report the tradeoff and judge it against the measured benefit; neither a small percentage nor one counter alone decides adoption. An automatic tool threshold is a screening heuristic, not the final engineering decision. (Codex learning)

**Adoption rule.** A free-lunch change with a consistent repeated gain is adopted however small; a change with a cost (memory, numerics, a regression elsewhere) is weighed against its gain or left to the user with both numbers; a rejection names the cost that outweighs the gain; when targets conflict, ask the user which to secure first. Cases: [playbook, Adoption](docs/playbooks/optimization.md#adoption).

**Fast-path coverage** is a common opportunity: maximize the fraction of the inference graph executed by the runtime's best hardware-appropriate primitives where measurements support it. The objective is verified end-to-end improvement; no implementation direction is mandatory.

Before optimizing an already-fast kernel, search for:

- operations unexpectedly falling back to slower kernels;
- irregular tensor shapes that can be decomposed into native fast-path tile or iteration sizes;
- repeated quantization, format conversion, normalization, permutation, or activation materialization;
- redundant intermediate writes and subsequent accumulation passes;
- routing, sorting, indexing, or expert-map construction whose complexity grows with tokens or experts;
- separate kernels that can legally share an accumulator, worklist, quantized activation, routing map, or intermediate representation;
- dense operations that can reuse an optimized routed primitive through an identity or single-expert mapping;
- prefill operations incorrectly using decode-oriented kernels, or vice versa.

Prefer eliminating a slow execution path over making an already-fast path incrementally faster.

Treat prefill and decode as distinct workloads. Use explicit width- or shape-dependent dispatch where their optimal execution strategies differ.

Model-specific specialization is acceptable and encouraged when it produces measurable gains, but isolate specialization behind explicit capability predicates based on tensor shape, quantization format, topology, and workload width. Generalize the dispatch policy rather than forcing specialized kernels into a generic implementation.

For every optimization:

1. Record the specific bottleneck and its measured contribution to end-to-end latency.
2. State why the existing path is inefficient.
3. Preserve or explicitly define the numerical contract.
4. Add focused parity or regression tests.
5. Keep a fallback or kill switch for new execution paths where practical.
6. Benchmark with fresh processes and comparable workloads.
7. Report both kernel-level improvement and end-to-end prefill/decode impact.
8. Verify that improving prefill does not regress decode, and vice versa.

### Phase order: optimize what makes the next phase cheaper to measure

Within a family campaign, order the phases so each finished phase speeds up the measurement of the next:

1. **Input paths exist first.** Every input the family accepts (text, and image/video through a vision sidecar) must work end to end before any phase is optimized; the functional implementation is a prerequisite, not a later phase.
2. **Prefill before decode.** Decode measurements on a realistic workload start with a prefill (long prompts, sweeps, cold frontiers); a faster prefill shortens every later run.
3. **TTFT next.** Time to first token also depends on functional reuse (disk KV, partial reuse, cache hits); the compute share of it is optimized here, the rest belongs to those features.
4. **Plain decode before MTP.** The non-speculative decode step is the baseline every MTP comparison divides by, and a verify pass is built from the same kernels; optimize it first, then the drafter, verify widths and acceptance.
5. **Text before vision performance.** Optimization rounds run on text workloads; once the text path is done, optimize the vision encoder and media prefill. Do not feed media into every text round.

Measure each phase against the theoretical upper bound of its dominant work (tensor-core peak for compute-bound kernels, memory bandwidth for streaming ones), stated per kernel class. A campaign runs the number of valid rounds the request names; numeric speed targets are per model and come only with the request, usually when an early implementation is far below its bound.

Use this order as an investigation heuristic, not a fixed optimization sequence; measured contribution and detailed profiling determine priority:

unexpected fallback paths → repeated transformations → redundant memory traffic → routing/indexing overhead → launch fragmentation → fast-path utilization → individual optimized-kernel tuning.

The guiding principle is:

**Measure the whole workload, explain the specific bottleneck, and validate the change end to end.** Consider execution-path topology as well as individual kernels.

## GB10 (DGX Spark) bottleneck know-how

Start each roofline with the [GB10 limits and clocks](docs/hardware/gb10.md).
Consult the [mechanism index](docs/knowledge/README.md) for accepted and rejected
paths with matching tensor and cache layouts. The [GB10 field notes](docs/hardware/field-notes.md)
retain the measured cases, including profiling and allocation pitfalls.

# Agent Notes

Support is limited to explicit model-family/artifact contracts listed in
[README.md](README.md#supported-model-families). Keep the Rust host and native
backend small and direct; this is not a generic GGUF runner.

## Goals

- Keep production inference on the validated GPU execution paths. DGX Spark
  CUDA is the release reference; inherited Metal support needs separate checks.
- Keep model loading mmap-backed; do not eagerly copy the full GGUF.
- Keep the CPU backend CPU-only and use it only as reference/debug code.
- Preserve correctness before speed. Do not keep a faster path with unexplained
  attention, KV cache, or logits drift.
- For mixed-quant artifacts, accept explained arithmetic differences when they
  do not materially affect output quality. Assess logits, representative answers
  and relevant cache state; bit identity or a fixed relative-RMS threshold alone
  is not the acceptance criterion. KV, position and media-layout errors remain
  correctness failures.
- Make long local agent sessions practical through live KV reuse and disk KV
  checkpoints.
- Derive an artifact revision with the converter's quantizer only after it
  reproduces the published bytes: Ling-3.1 v1's Q4_K needed
  `-ffp-contract=off` (aarch64 FMA contraction moved 3 of 244 blocks).

## Quality Rules

- Comment important inference code where the model mechanics, cache lifetime,
  memory policy, or API orchestration are not obvious from the local code.
- Prefer comments beside the implementation over separate design documents.
- Keep comments instructive and compact: explain why a shape, ordering, cache
  boundary, or memory choice exists.
- Keep public APIs narrow. CLI/server code should not know tensor internals.
- Do not add permanent semantic variants behind flags. Diagnostic switches are
  fine when they validate the one release path.
- Keep new host/control-plane code in Rust; do not add a C++ host layer.
  Existing CUDA/MMQ implementation stays native.

## Safety

- The DGX Spark reference host has a user-managed GPU clock range of
  300–2200 MHz (reconfirmed 2026-10-27). Preserve it for benchmarks and
  restored serving; follow the systemd clock-service and stability rules above.
- Avoid large CPU inference runs on macOS; the CPU path has previously exposed
  kernel VM failures with very large mappings.
- Do not load independent huge model copies concurrently. Use the intended
  weight owner and bounded workers; inspect ownership and memory first.
- Preserve unrelated servers and resident owners. Stop only processes owned by
  the task. See [host-memory-guard.md](docs/serving/host-memory-guard.md) for the guard's
  admission rules and documented limits.
- Prefer short GPU smoke tests for build verification
  (Metal on macOS, CUDA on Linux).

## Layout

- `crates/ds4-cli`: production CLI and benchmark.
- `crates/ds4-server`: HTTP, admission, scheduling, streaming and tools.
- `crates/ds4-core`: model/session ownership, host catalog and tokenizer.
- `crates/ds4-kv`, `ds4-dist`: KV policy and distributed runtime.
- `crates/ds4-sys` + `native/bridge`: narrow native inference boundary.
- `crates/ds4-perf`: standalone inspect/scout/compare/optimize workflow.
- `crates/ds4-perf-gpu`: optional profiling-only CUDA calibration/CUPTI helper.
- `ds4.c`: native engine, GPU state/execution and retained compatibility helpers.
- `ds4_cli.c`, `ds4_server.c`, `ds4_bench.c`: deprecated C host oracles.
- `ds4_ling3vl_*.inc` / `ds4_ling3vl_gpu.cuh`: Ling-3.0-flash-VL graph,
  bank runtime, image spans and vision tower. Its KDA, latent-attention and
  routed-MoE stages reuse the Solar/GLM, Motif and Step primitives; only the
  grouped router, the M-RoPE, the fused-row latent RMSNorm and the BF16 MLA
  absorb pair are its own.
- `ds4_metal.m`: Objective-C Metal runtime and kernel wrappers.
- `metal/*.metal`: compute kernels.
- `ds4_cuda.cu`: CUDA backend. Single TU; mirrors `ds4_metal.m`'s role on
  NVIDIA. CUDA env vars and dispatcher behavior are documented in
  `misc/cuda-env-vars.md`; CUDA MTP specifics in `misc/cuda-mtp/README.md`.
- `cuda/mmq/`: vendored llama.cpp ggml-cuda matmul kernels + ds4-side adapter.
  See `cuda/mmq/VENDOR.md` for the upstream pin and re-sync procedure.
- `tools/ds4_weight_server.cu`: optional CUDA weight-server sidecar for
  multi-process testing. See `misc/proof-harness/README.md`.
- `tests/`: unit and live integration tests.
- `misc/`: ignored notes, experiments, and old planning material. A few
  reference docs are force-added (`cuda-env-vars.md`, `cuda-mtp/`,
  `proof-harness/`, `ANTHROPIC_LIVE_CONTINUATION.md`, `RESPONSE_API.md`).

## CUDA captured-decode rules

- Captured decode kernels that consume `pos0`, `n_comp`, `n_index_comp`,
  `raw_start` / `raw_row`, `n_raw`, selected-row counts, or scratch pointers
  MUST read live substrate state (`g_decode_dev` / `g_layer_dev[il]`) or be
  keyed by regime into the graph cache. By-value kernel arguments are baked at
  graph queue time and replay stale. Reference: 7c4b84d, a1cff19, 8fb3c54.
- Long-context captured-vs-eager parity (essay prompt, n=1024, FP32, every
  enabled overlay) is a release gate, not a smoke test. See `make proof-cuda-long`.
- Optimization commits land with a correctness proof AND a speed proof. The
  proof harness records both: `tests/ds4_proof.py --scenario ...`. Skipping the
  correctness proof on the grounds that "we already had it before" is how the
  pos0 regression slipped past three previous commits.

## MTP / compressed-KV decode rules

- Drafts verify against the request's sampler at every temperature; never gate drafting on temperature, thinking or a forced control prefix. A trial draws its verify rows with `spec_sample_rows` (sample-and-match, every draw spent; only an uncut prefix's last draw is the next token); a forced position ends the prefix before commit through the host's `limit`: [sampled speculation](docs/serving/speculative-sampling.md). Greedy-only verification and whole-request prefix gates once left MTP off for every thinking request and every agent turn with tool results.
- `--mtp-mode on` removes `DS4_MTP_SPEC_DISABLE` from the environment: an A/B that sets the switch beside the flag drafts in both runs (MiMo timed the same twice). An off run drops the drafting flags and passes `--mtp-mode off`.
- Lossless = verified tokens AND committed compressed-KV == the accepted-prefix transition. Not bit-identity (cross-width MoE order differs), not tokens alone (carried state sets future logits).
- Emit compressor state in the verify forward, roll back rejects; never re-emit in a second pass (a commit-reforward emit was ~100% wrong).
- Gate on ‖Δcompressed-cache‖ and long context, not short-prompt tokens — short context hides cache corruption behind raw/windowed KV.
- FP vs structural is element-wise magnitude (rel ≈1e-6 vs ≈1); a late token flip is not FP.
- A request finishing inside an accepted draft prefix lands only the rows before its last token: ordinary decode leaves that token pending, and the server keys a retired bank by every generated token but the last. Probe reuse across `max_tokens` so finishes hit each draft position (Ling-3.1 MTP: 2 of 10 follow-ups missed).
- Size GPU-readback buffers to the tensor and fail loud — undersized returns a constant → false "identical".
- At D>=1 the batched verify (width 1+D) is NOT bit-identical to a width-1 decode (cross-width MoE-order FP, same as N=1 vs N=8). At **N=1** the committed cache IS invariant to rejected-draft VALUES (width-matched, no cross-row terms) — validate the rollback there expecting bit-identical cache; comparing D>=1 vs width-1 mode-0 conflates inherent FP with real bugs.
- At **N>1** the committed cache is NOT value-invariant to rejected drafts, and that is NOT a bug: the in-forward verify is itself draft-VALUE-dependent via cross-row MoE-reduction FP — holding cur's input identical, varying a causally-masked rejected draft shifts the verify logits by FP while the argmax (committed token) is unchanged, and that FP rides an expert flip into the committed KV (deep-layer ‖Δ‖ ≈ O(10) while the final logit moves ≈0.03 and the token does not flip). So N>1 losslessness is TOKEN-LEVEL: gate the committed-row FRONTIER (counts) + token stream invariance to rejected-draft values; treat committed-cache VALUES as inherent-FP-noisy (informational), and add a byte-exact restore self-check (read back each restored lane vs its checkpoint source) to guard the capture/restore plumbing independently. Don't chase the N>1 cache-value diff as a rollback bug — bisect: the divergence onset is a cur-row (M=1) logit FP in the forward, not the restore (which is byte-exact).

## Testing

Use the [contribution checks](CONTRIBUTING.md): Rust host parity and serialized
workspace tests are model-free; CUDA/family/proof gates need their exact
fixtures. On Linux, `make` prints help: select `make cuda-spark`,
`make cuda-generic`, or an explicit CUDA architecture for native validation.
Use live server tests only when intentionally testing the API surface.

For ds4-perf, follow [the workflow and evidence contract](docs/playbooks/profiling.md).
Run `cargo test -p ds4-perf`. Build optional instrumentation with
`make ds4-bench-perf` after the CUDA build. Use NVIDIA's official Rust `nvtx`
SDK directly in `ds4-cli` under `perf-nvtx`; keep its default features disabled
and enable only `std` unless a measured need justifies more. Use `LocalRange`
for the measured `ds4.prefill` / `ds4.decode` operations. Do not add custom NVTX
FFI, route it through `ds4-core`/`ds4-sys`/the bridge, or annotate each token or
kernel. Ordinary inference builds remain independent of this optional SDK.

Multi-process testing (proof harness, multi-profile sweeps, MTP correctness
work that loads base + MTP gguf into the same device) goes through
`ds4_weight_server`. See `misc/proof-harness/README.md`. Single-process
runs hit the same prefill ceiling without a sidecar via the in-process
VMM arena, which is on by default.

## Common Rules
- When writing something intended for human consumption, (comment, commit message, reply to prompt) use as few words as possible. Pick every word meticulously to reduce the volume to a strict minimum. Be down to the point. Less is more.

- Avoid magic numbers and strings by extracting recurring or meaningful values into descriptive constants (const) or enums. Keep self-explanatory, one-off values inline to avoid clutter. If a value comes from a spec (e.g. HTTP 200 OK), use a constant regardless.

- Reduce code indentation. Avoid Arrow Anti-Pattern. Leverage early return and continue.

- Keep function names short. Less than 30 characters.

- Use enums instead of booleans for function parameters.

- Let the reader of the code breathe. Add empty lines between logical blocks of code.

- Add a small, to the point, comment to explain *what* the block does and *why*. Use examples when possible. Propose ASCII drawings to explain complete systems.

- Treat member visibility changes as a breaking design shift. Keep all fields and functions private unless external access is strictly required by the design. Prompt the user for explicit approval before changing any access modifier from private to internal or public.

- Program to levels of abstraction. Lower-level mechanics (e.g., raw hardware I/O, sector parsing, direct socket streams) must be encapsulated in a dedicated driver/abstraction layer. Expose clean, high-level APIs to the rest of the application so calling code works with domain concepts, not raw implementation details.

- Don't touch blocks of code unrelated to the feature you implement. e.g. Don't add comments to a block of code if you did not create it or modify it. As much as possible try to minimize the number of changed lines when implementing a feature.

- Preserve the inference boundary: host → ds4-core → ds4-sys → native backend.
  Host-only libraries such as the official NVTX SDK are side dependencies;
  they do not belong in the inference ABI. Keep raw device handles out of
  application code and follow [FFI contract](docs/architecture/ffi-contract.md).

- Always use {}, even on a one-line "if" statement.

When you write a commit message, follow these 7 rules:
Rule 1: Separate the subject line from the body with a single blank line.
Rule 2: Limit the subject line to 50 characters (72 is the absolute hard limit).
Rule 3: Capitalize the first letter of the subject line.
Rule 4: Do not end the subject line with a period.
Rule 5: Use the imperative mood in the subject line (e.g., "Fix bug," "Add feature,"
        not "Fixed" or "Adds"). Test formula: It must complete the sentence: "If applied,
        this commit will [your subject line here]".
Rule 6: Wrap the body text manually at 72 characters to prevent Git formatting issues.
Rule 7: Use the body to explain what and why vs. how. Assume the code explains the how;
        the message must explain the context and reasoning.
