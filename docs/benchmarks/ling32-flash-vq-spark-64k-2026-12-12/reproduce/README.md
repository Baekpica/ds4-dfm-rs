# Reproduce the Ling-3.2 comparisons

Use a GB10 with the [paired artifact](../../../models/ling32-flash-vq.md)
in `MODEL`. See the [campaign](../../../evidence/campaigns/2026-12/ling32-long-vision.md)
for the pinned toolchain, clocks, numerical controls and results. Use one
weight owner at a time. Make sure the previous process has exited and
memory has recovered before each launch. The measurements start with
at least 117 GiB available and a cold page cache. Record cache state
when comparing first-use times. Profile in separate processes.

## Text

Build `make CUDA_ARCH=sm_121 ds4-bench-perf` at each round's commit. For
the joint comparison use `make CUDA_ARCH=sm_121 ds4-bench` at
`11fcbd0d`. Use a fresh directory per run, alternating off/on, on/off,
off/on. For A set only the listed switch to zero. For B unset it.

| Runs | Commit | Switch for A |
|---|---|---|
| p1 | `72aee57c` | `DS4_LING32_SHARED_ROPE` |
| p2 | `712a4da7` | `DS4_LING32_FLAT_K` |
| p3 | `bd954b0d` | `DS4_LING32_WIDE_K` |
| all | `11fcbd0d` | `DS4_LING32_SHARED_ROPE` (full keys also disable the flat GEMM and wider segments) |
| v1 | `90691b37` | `DS4_LING32_VIT_FLASH` |
| v2 | `11fcbd0d` | `DS4_LING32_VIT_PREFETCH` |

```sh
guard_ling_bench() {
    guard_log=$1
    shift
    taskset -c 5-9,15-19 python3 tools/host_memory_guard.py \
        --max-gib 128 --high-gib 128 --reserve-gib 2 --trip-gib 2 \
        --timeout 2700 --log "$guard_log" -- "$@"
}
mkdir "$RUN"
guard_ling_bench "$RUN/guard.jsonl" ./ds4-bench-perf --cuda -m "$MODEL" \
    --prompt-file speed-bench/promessi_sposi.txt --ctx-start 65536 \
    --ctx-max 73728 --step-incr 2048 --gen-tokens 16 \
    --dump-frontier-logits-dir "$RUN/proof" --csv "$RUN/bench.csv"
```

For the p3 noise controls repeat A with `DS4_LING31_PREFILL_CHUNK` set
to 2048 or 1024. For Nsight Systems use `--ctx-max 67584 --gen-tokens 8`,
omit the proof dump and prefix the benchmark command inside the guard
with `/usr/local/cuda/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$RUN/profile"`.
The [32-frontier sweep](../README.md) uses a different command.

## Fixed histories and media

These fixed-history and pixel replay checks exercise the Rust session API. Copy either
`long_prefix.rs` or `media.rs` into an unused example path, then link
against the corresponding runtime objects. Use a fresh checkout or
worktree for this step.

```sh
src=docs/benchmarks/ling32-flash-vq-spark-64k-2026-12-12/reproduce
example=crates/ds4-cli/examples/ling32_measure.rs
test ! -e "$example" && cp "$src/media.rs" "$example" || exit 1
make -f Makefile -f - CUDA_ARCH=sm_121 ling32-measure <<'MAKE'
.PHONY: ling32-measure
ling32-measure: native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example ling32_measure --release --features native,perf-nvtx -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
MAKE
driver=target/release/examples/ling32_measure
```

For the text helper, substitute `long_prefix.rs` for `media.rs` above and run
`guard_ling_bench "$RUN/guard.jsonl" "$driver" "$MODEL" "$RUN/teacher.json"`.
It reuses one set of weights for four schedules with new sessions.
Each case feeds identical target IDs. The held answers use
`tests/fixtures/ling32/evaluation-token-ids.json`. Corpus scoring uses
the [128 targets](../corpus-targets.json) immediately after the first 65,536 corpus tokens.
Compare the NLL and top predictions with the [recorded scores](../long-prefix-teacher.json).

For the media helper use the repository's [image fixtures](../../../../tests/fixtures/qwen-images/README.md).
Build the four-frame video from the two screen states. Use absolute paths
for `INPUTS`, an empty fixture directory, and `RUN`, a fresh output
directory. The measured clip SHA-256 was
`3a8fdea9f6042bdf9a2c66a8589a099fbce16c4ff7898f3263c43bc6dcbffdff`.
Different encoder builds can change the bytes.

```sh
images=tests/fixtures/qwen-images
cp "$images/screen.png" "$INPUTS/frame1.png"
cp "$images/screen-changed.png" "$INPUTS/frame2.png"
cp "$INPUTS/frame2.png" "$INPUTS/frame3.png"
cp "$INPUTS/frame1.png" "$INPUTS/frame4.png"
ffmpeg -framerate 2 -i "$INPUTS/frame%d.png" -frames:v 4 -c:v libx264 \
    -crf 18 -threads 1 -pix_fmt yuv420p "$INPUTS/sequence.mp4"
guard_ling_bench "$RUN/guard.jsonl" "$driver" "$MODEL" "$RUN" normal "$INPUTS"
```

Use the v1 and v2 switches above. The first `warm` row is the cold image
that warms the weights. Sum TTFT over the next six rows separately.
Compare both endpoint arrays and output IDs for every off/on pair for v2.
For v1 repeat the same requests in `teacher` mode. Compare B against A
and two additional A runs with 512- and 256-row chunks. Score the five
unique warm requests, excluding the identical repeat. Teacher timings
include scoring overhead and are excluded from performance results.
`reference` also exports the fixed corpus targets for top-1 accuracy.
The optional `max` run additionally requires `document-2048.png` and
`large-1frame.mp4` in `INPUTS`. The one-off boundary inputs and converter
goldens are outside this timing fixture set.

[Long comparison data](../round-frontiers.csv) · [Proof digests](../round-proof.json) · [Media runs](../media.csv) · [Outputs and digests](../media-proof.json) · [Teacher scores](../media-teacher.json)
