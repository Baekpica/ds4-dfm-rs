# Reproduce the optimization gates

The archived Rust examples use the production session API. Run from the repository root on one GB10 with the release directory in `MODEL`. The timing samples pin the process to cores 5–9 and 15–19. Each launch starts after the previous weight owner exits, under the 2 GiB host-memory reserve and trip threshold.

Build the native CUDA objects at the commit for the round, then link the chosen example against those objects. Use the appropriate source and supply a fresh output path for each run.

```sh
make -j2 CUDA_ARCH=sm_121 ds4-bench-perf
src=docs/benchmarks/ling32-flash-vq-spark-64k-2026-12-10/reproduce
cp "$src/decode.rs" crates/ds4-cli/examples/ling32_pair_work.rs
make -f Makefile -f - CUDA_ARCH=sm_121 ling32-pair <<'MAKE'
.PHONY: ling32-pair
ling32-pair: native/bridge/ds4_bridge.o $(CORE_OBJS)
	cargo rustc -p ds4-cli --example ling32_pair_work --release --features native -- \
		-C metadata=$(DS4_RS_LINK_FINGERPRINT) \
		$(patsubst %,-C link-arg=$(DS4_RS_ROOT)/%,$(DS4_RS_LINK_OBJS)) \
		$(DS4_RS_LIBS)
MAKE
```

Each owner reads the first 4,096 tokens of `speed-bench/promessi_sposi.txt` and emits 128 greedy non-EOS tokens per fresh session. The first digit sets the warm-up mode. The remaining six digits alternate off/on in adjacent pairs. Use order `0011001`, then `1100110`, then `0011001` in three separate processes. MTP off and two drafts open different weight owners. The JSON records the full token and cycle sequences. The two binary files store the first session's complete little-endian F32 logits at both ends. The helper checks each session against those bytes.

```sh
pair=target/release/examples/ling32_pair_work
guard() {
  guard_log=$1
  shift
  taskset -c 5-9,15-19 python3 tools/host_memory_guard.py \
    --max-gib 128 --high-gib 128 --reserve-gib 2 --trip-gib 2 \
    --timeout 2700 --log "$guard_log" -- "$@"
}
guard d1-memory.jsonl "$pair" "$MODEL" DS4_LING32_GROUP_ROUTER 0011001 0 4096 128 d1.json
guard d2-memory.jsonl "$pair" "$MODEL" DS4_LING32_Q4_VERIFY 0011001 2 4096 128 d2.json
```

The independent single-frontier controls use separate `ds4-bench-perf` processes with the same environment switch set before launch. Pass `--cuda -m "$MODEL" --prompt-file speed-bench/promessi_sposi.txt --ctx-start 4096 --ctx-max 4096 --gen-tokens 128 --dump-frontier-logits-dir "$PROOF" --csv "$CSV"`. Add `--mtp-draft 2` for the second round.

For the Prefill A/B use the parent and feature commit, with the stock incremental benchmark and `--step-incr 2048`. Use 2K–8K and 32 greedy tokens for the activation layout, then 32K–40K and 16 greedy tokens for the two MLA changes. The quality control repeats the latter with the original key segments and `DS4_LING31_PREFILL_CHUNK` set to 2,048 or 1,024. For fixed-history NLL, copy `long_prefix.rs` instead of `decode.rs`, rebuild the same example, then run `guard teacher-memory.jsonl "$pair" "$MODEL" teacher.json`. The helper reads the checked-in Ling-3.2 evaluation IDs and appends each target token to the same history in all three modes.


[Complete frontier, token and cycle comparisons](../round-proof.json) · [Decode proof hashes](../decode-proof.json) · [Per-token teacher scores](../long-prefix-teacher.json)
